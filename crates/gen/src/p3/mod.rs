use std::collections::BTreeMap;

use lexq_core::pack::schema::{
    ClaimRec, DATE_FLAG_HAS_DAY, DATE_FLAG_HAS_MONTH, VAL_KIND_DATE_ISO, VAL_KIND_ENTITY_IDX,
    VAL_KIND_INT, VAL_KIND_QTY, VAL_KIND_SCALED_DECIMAL, VAL_KIND_STR,
    WIKI_SENT_FLAG_PARA_START,
};
use lexq_core::units::{UNIT_REGISTRY, parse_unit, to_si_rational, unit_by_id};
use lexq_core::{
    AnswerStyle, DifficultyTier, Domain, FamilyId, GenMode, KnowledgePack, PackedStr, Pillar,
    SplitMix64, TraceStyle, completed_years, count_words_bytes, days_from_civil, hist_to_astro,
};
use lexq_verify::{VerifierSpec, write_json_str};

use crate::index::PackGenIndex;
use crate::p1::choose_answer_style;
use crate::sample::SyntheticSample;

pub fn generate_p3_sample(
    id: u64,
    family: FamilyId,
    tier: DifficultyTier,
    mode: GenMode,
    pack: &KnowledgePack,
    index: &PackGenIndex,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let answer_style = choose_answer_style(family, mode, rng.next_u64());
    match family {
        FamilyId::WorldCleanSummary => {
            gen_world_clean_summary(id, tier, mode, answer_style, pack, index, rng)
        }
        FamilyId::WorldTemporalMath => {
            gen_world_temporal_math(id, tier, mode, answer_style, pack, index, rng)
        }
        FamilyId::WorldTwoHopGraph => {
            gen_world_two_hop_graph(id, tier, mode, answer_style, pack, index, rng)
        }
        FamilyId::WorldQuantCompare => {
            gen_world_quant_compare(id, tier, mode, answer_style, pack, index, rng)
        }
        _ => None,
    }
}

pub fn format_claim_value(pack: &KnowledgePack, c: &ClaimRec) -> Option<(String, Vec<String>)> {
    match c.val_kind {
        VAL_KIND_ENTITY_IDX => {
            let idx = usize::try_from(c.val_a).ok()?;
            let target = pack.entities().get(idx)?;
            let label = pack.str_at(target.label).to_owned();
            let aliases: Vec<String> = pack
                .entity_aliases(target)
                .iter()
                .map(|a| pack.str_at(a.alias).to_owned())
                .collect();
            Some((label, aliases))
        }
        VAL_KIND_INT => Some((c.val_a.to_string(), Vec::new())),
        VAL_KIND_SCALED_DECIMAL => {
            if c.val_b <= 0 {
                Some((c.val_a.to_string(), Vec::new()))
            } else {
                let width = c.val_b as usize;
                let scale = 10i128.checked_pow(c.val_b as u32)?;
                let abs_v = (c.val_a as i128).abs();
                let whole = abs_v / scale;
                let frac = abs_v % scale;
                let sign = if c.val_a < 0 && abs_v > 0 { "-" } else { "" };
                if frac == 0 {
                    Some((format!("{sign}{whole}"), Vec::new()))
                } else {
                    let mut s = format!("{sign}{whole}.{frac:0width$}");
                    while s.ends_with('0') {
                        s.pop();
                    }
                    if s.ends_with('.') {
                        s.pop();
                    }
                    Some((s, Vec::new()))
                }
            }
        }
        VAL_KIND_DATE_ISO => {
            let (year, month, day) = ClaimRec::unpack_date_iso(c.val_a);
            if year == 0 {
                return None;
            }
            let formatted = format_hist_date(year, month, day, c.val_flags);
            let mut aliases = Vec::new();
            if year < 0 {
                aliases.push(format!("{} BC", -year));
                aliases.push(format!("{} BCE", -year));
            } else {
                aliases.push(year.to_string());
            }
            Some((formatted, aliases))
        }
        VAL_KIND_QTY => {
            let u = unit_by_id(c.unit_id)?;
            let num_str = format_clean_qty_number(c.val_a as i128, c.val_b.max(1) as u128);
            let val_str = if u.canonical.is_empty() {
                num_str
            } else {
                format!("{num_str} {}", u.canonical)
            };
            Some((val_str, Vec::new()))
        }
        VAL_KIND_STR => {
            let s = pack.str_at(PackedStr(c.val_a as u64)).to_owned();
            if s.is_empty() {
                None
            } else {
                Some((s, Vec::new()))
            }
        }
        _ => None,
    }
}

pub fn format_hist_date(year: i32, month: u8, day: u8, flags: u8) -> String {
    let has_m = (flags & DATE_FLAG_HAS_MONTH) != 0;
    let has_d = (flags & DATE_FLAG_HAS_DAY) != 0;
    if year < 0 {
        let abs_y = -year;
        if has_m && has_d {
            format!("{abs_y}-{month:02}-{day:02} BCE")
        } else if has_m {
            format!("{abs_y}-{month:02} BCE")
        } else {
            format!("{abs_y} BCE")
        }
    } else if has_m && has_d {
        format!("{year:04}-{month:02}-{day:02}")
    } else if has_m {
        format!("{year:04}-{month:02}")
    } else {
        format!("{year}")
    }
}

#[inline]
fn end_dot(s: &str) -> &'static str {
    if s.ends_with('.') { "" } else { "." }
}

#[inline]
pub(crate) fn possessive(name: &str) -> String {
    if name.ends_with('s') || name.ends_with('S') {
        format!("{name}'")
    } else {
        format!("{name}'s")
    }
}

fn prop_label(pack: &KnowledgePack, pid: u32) -> String {
    pack.property_meta(pid)
        .map(|pm| pack.str_at(pm.label).to_owned())
        .unwrap_or_else(|| format!("P{pid}"))
}

fn gen_world_clean_summary(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    answer_style: AnswerStyle,
    pack: &KnowledgePack,
    index: &PackGenIndex,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    // Anti-Swamp #1: In Pretrain/SFT, emit real curated EN Wikipedia leads as gold prose
    // to preserve genuine human English fluency alongside symbolic/logic tasks.
    if mode != GenMode::Rlvr && !index.wiki_lead_docs.is_empty() {
        let doc_idx = index.wiki_lead_docs[rng.gen_range_usize(index.wiki_lead_docs.len())];
        let doc = &pack.wiki_docs()[doc_idx as usize];
        let title = pack.str_at(doc.title);
        let mut lead = String::new();
        for s in pack.doc_sents(doc) {
            let txt = pack.str_at(s.text).trim();
            if txt.is_empty() {
                continue;
            }
            if !lead.is_empty() {
                if (s.flags & WIKI_SENT_FLAG_PARA_START) != 0 {
                    lead.push_str("\n\n");
                } else {
                    lead.push(' ');
                }
            }
            lead.push_str(txt);
        }
        if !title.is_empty() && !lead.is_empty() {
            let t_dot = end_dot(title);
            let prompt = match rng.gen_range_usize(4) {
                0 => format!("Write a concise encyclopedic overview of {title}{t_dot}"),
                1 => format!("Summarize the core historical and factual background of {title}{t_dot}"),
                2 => format!("Provide a clear introductory encyclopedia entry for {title}{t_dot}"),
                _ => format!("Topic overview: {title}"),
            };
            let response = format!("# {title}\n{lead}");
            let wc = count_words_bytes(response.as_bytes());
            let mut sample = SyntheticSample {
                id,
                pillar: Pillar::World,
                domain: Domain::World,
                family: FamilyId::WorldCleanSummary,
                difficulty_tier: tier,
                style: TraceStyle::BridgeTrace,
                template_id: (doc.page_id % 100) as u16,
                answer_style: AnswerStyle::Natural,
                approx_tokens: 0,
                rule_tags: if mode == GenMode::Pretrain {
                    vec!["world_clean_summary", "wiki_lead_prose", "pretrain_prose"]
                } else {
                    vec!["world_clean_summary", "wiki_lead_prose"]
                },
                prompt,
                response: response.clone(),
                steps: Vec::new(),
                final_answer: response,
                verifier_spec: VerifierSpec::ConstraintBundle {
                    min_words: Some(wc.saturating_sub(2)),
                    max_words: Some(wc + 2),
                    exact_sentences: None,
                    min_sentences: Some(1),
                    max_sentences: None,
                    exact_items: None,
                    must_include: vec![title.to_owned()],
                    must_exclude: Vec::new(),
                    require_acrostic: None,
                    require_sorted: false,
                    ending_punct: None,
                    forbid_markdown_bullets: false,
                },
                verified: false,
            };
            sample.recompute_approx_tokens();
            return Some(sample);
        }
    }

    if index.summary_entities.is_empty() {
        return None;
    }
    let ents = pack.entities();
    let ent_idx = index.summary_entities[rng.gen_range_usize(index.summary_entities.len())];
    let ent = ents.get(ent_idx as usize)?;
    let claims = pack.entity_claims(ent);
    let mut attrs: Vec<(String, String, Vec<String>)> = Vec::new();
    for c in claims {
        let pl = prop_label(pack, c.prop_pid);
        if attrs.iter().any(|(k, _, _)| k == &pl) {
            continue;
        }
        if let Some((val_s, aliases)) = format_claim_value(pack, c) {
            attrs.push((pl, val_s, aliases));
        }
    }
    if attrs.len() < 2 {
        return None;
    }
    let take_n = match tier {
        DifficultyTier::Tier1 => 2,
        DifficultyTier::Tier2 => attrs.len().min(3),
        _ => attrs.len().min(4),
    };
    let chosen = &attrs[..take_n];
    let ent_name = pack.str_at(ent.label);
    let req_fields: Vec<&str> = chosen.iter().map(|(k, _, _)| k.as_str()).collect();

    let mut prompt = match rng.gen_range_usize(4) {
        0 => format!(
            "Synthesize a factual attribute profile for `{ent_name}` covering only these verified fields: {}.",
            req_fields.join(", ")
        ),
        1 => format!(
            "Report the exact knowledge-graph values for `{ent_name}` across these attributes: {}.",
            req_fields.join(", ")
        ),
        2 => format!(
            "World Fact Summary (`{ent_name}`): Provide the verified mapping for fields [{}].",
            req_fields.join(", ")
        ),
        _ => format!(
            "Structured Entity Lookup: For `{ent_name}`, look up {}.",
            req_fields.join(", ")
        ),
    };
    if mode == GenMode::Rlvr {
        if answer_style == AnswerStyle::StrictStructured {
            prompt.push_str(" Output a final JSON object mapping each field name to its exact value.");
        } else {
            prompt.push_str(" End with a final line: Final answer: <field1=value1, field2=value2, ...>");
        }
    }

    let mut steps = Vec::with_capacity(chosen.len() + 1);
    let mut expected_map = BTreeMap::new();
    let mut alias_map = BTreeMap::new();
    let mut kv_pairs = Vec::with_capacity(chosen.len());
    let mut json_obj = String::from("{");

    for (idx, (k, v, al)) in chosen.iter().enumerate() {
        steps.push(format!("Step {}: verify {} {k} is {v}{}", idx + 1, possessive(ent_name), end_dot(v)));
        expected_map.insert(k.clone(), v.clone());
        if !al.is_empty() {
            alias_map.insert(k.clone(), al.clone());
        }
        kv_pairs.push(format!("{k}={v}"));
    }
    steps.push(format!(
        "State: confirmed {} verified attributes for {ent_name}{}",
        chosen.len(),
        end_dot(ent_name)
    ));

    for (idx, (k, v)) in expected_map.iter().enumerate() {
        if idx > 0 {
            json_obj.push(',');
        }
        write_json_str(&mut json_obj, k);
        json_obj.push(':');
        write_json_str(&mut json_obj, v);
    }
    json_obj.push('}');

    let joined_kv = kv_pairs.join(", ");
    let (tail, final_ans) = match answer_style {
        AnswerStyle::Natural => (
            format!("Based on verified records, {ent_name} has {joined_kv}{}", end_dot(&joined_kv)),
            joined_kv,
        ),
        AnswerStyle::Labeled => (
            format!("Final answer: {joined_kv}"),
            joined_kv,
        ),
        AnswerStyle::StrictStructured => (format!("Final answer: {json_obj}"), json_obj),
    };

    let mut response = steps.join("\n");
    response.push('\n');
    response.push_str(&tail);

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::World,
        domain: Domain::World,
        family: FamilyId::WorldCleanSummary,
        difficulty_tier: tier,
        style: TraceStyle::BridgeTrace,
        template_id: (ent.qid_num % 100) as u16,
        answer_style,
        approx_tokens: 0,
        rule_tags: vec!["world_clean_summary", "wikidata_grounded"],
        prompt,
        response,
        steps,
        final_answer: final_ans,
        verifier_spec: VerifierSpec::KeyValueMap {
            expected: expected_map,
            aliases: alias_map,
            require_all_keys: true,
        },
        verified: false,
    };
    sample.recompute_approx_tokens();
    Some(sample)
}

fn gen_world_temporal_math(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    answer_style: AnswerStyle,
    pack: &KnowledgePack,
    index: &PackGenIndex,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let facts = &index.date_facts;
    if facts.len() < 2 {
        return None;
    }

    let i1 = rng.gen_range_usize(facts.len());
    let mut f1 = facts[i1];
    let mut f2 = facts[(i1 + 1 + rng.gen_range_usize(facts.len() - 1)) % facts.len()];
    if (f1.year, f1.month, f1.day) > (f2.year, f2.month, f2.day) {
        core::mem::swap(&mut f1, &mut f2);
    }

    let ents = pack.entities();
    let e1_name = pack.str_at(ents[f1.ent_idx as usize].label);
    let e2_name = pack.str_at(ents[f2.ent_idx as usize].label);
    let p1_label = prop_label(pack, f1.pid);
    let p2_label = prop_label(pack, f2.pid);
    let d1_str = format_hist_date(f1.year, f1.month, f1.day, f1.flags);
    let d2_str = format_hist_date(f2.year, f2.month, f2.day, f2.flags);

    let full_day_both = (f1.flags & DATE_FLAG_HAS_DAY) != 0
        && (f1.flags & DATE_FLAG_HAS_MONTH) != 0
        && (f2.flags & DATE_FLAG_HAS_DAY) != 0
        && (f2.flags & DATE_FLAG_HAS_MONTH) != 0;

    let use_completed_years = full_day_both && rng.gen_bool();
    let use_days = full_day_both && !use_completed_years && tier >= DifficultyTier::Tier4 && rng.gen_bool();

    let (question, expected_val, steps, unit_tag) = if use_days {
        let j1 = days_from_civil(f1.year, f1.month, f1.day).ok()?;
        let j2 = days_from_civil(f2.year, f2.month, f2.day).ok()?;
        let delta = j2 - j1;
        let q = format!(
            "How many exact calendar days elapsed from {} {p1_label} ({d1_str}) to {} {p2_label} ({d2_str})?",
            possessive(e1_name),
            possessive(e2_name)
        );
        let day_unit = if delta.abs() == 1 { "day" } else { "days" };
        let st = vec![
            format!("Date delta: start is {d1_str}; end is {d2_str}."),
            format!("Date delta: proleptic Gregorian day span equals {delta} {day_unit}."),
        ];
        (q, delta, st, "days")
    } else if use_completed_years {
        let age = completed_years((f1.year, f1.month, f1.day), (f2.year, f2.month, f2.day)).ok()?;
        let q = format!(
            "How many completed years passed between {} {p1_label} ({d1_str}) and {} {p2_label} ({d2_str})?",
            possessive(e1_name),
            possessive(e2_name)
        );
        let st = vec![
            format!("Date delta: anchor start {d1_str} and target {d2_str}."),
            format!("Date delta: completed full years = {age}."),
        ];
        (q, age, st, "completed_years")
    } else {
        let a1 = hist_to_astro(f1.year).ok()?;
        let a2 = hist_to_astro(f2.year).ok()?;
        let diff = a2 - a1;
        let q = format!(
            "What is the calendar-year difference from {} {p1_label} ({d1_str}) to {} {p2_label} ({d2_str})?",
            possessive(e1_name),
            possessive(e2_name)
        );
        let yr_unit = if diff.abs() == 1 { "year" } else { "years" };
        let st = vec![
            format!("Date delta: convert historical years {d1_str} and {d2_str} to astronomical scale."),
            format!("Date delta: year span ({a2} - {a1}) = {diff} {yr_unit}."),
        ];
        (q, diff, st, "temporal_bce")
    };

    let mut prompt = question;
    if mode == GenMode::Rlvr {
        prompt.push_str(" End with a final line: Final answer: <integer>");
    }

    let eff_style = if answer_style == AnswerStyle::StrictStructured {
        AnswerStyle::Labeled
    } else {
        answer_style
    };
    let tail = match eff_style {
        AnswerStyle::Natural => format!("Therefore, the exact difference is {expected_val}."),
        _ => format!("Final answer: {expected_val}"),
    };

    let mut response = steps.join("\n");
    response.push('\n');
    response.push_str(&tail);

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::World,
        domain: Domain::World,
        family: FamilyId::WorldTemporalMath,
        difficulty_tier: tier,
        style: TraceStyle::BridgeTrace,
        template_id: ((i1 % 16) as u16),
        answer_style: eff_style,
        approx_tokens: 0,
        rule_tags: vec!["world_temporal_math", unit_tag],
        prompt,
        response,
        steps,
        final_answer: expected_val.to_string(),
        verifier_spec: VerifierSpec::ExactIntOrYear {
            expected: expected_val,
            allow_year_suffix: false,
            min_val: Some(0),
            max_val: Some(50_000_000),
        },
        verified: false,
    };
    sample.recompute_approx_tokens();
    Some(sample)
}

fn gen_world_two_hop_graph(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    answer_style: AnswerStyle,
    pack: &KnowledgePack,
    index: &PackGenIndex,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let ents = pack.entities();
    if index.two_hop_chains.is_empty() {
        return None;
    }

    let (a_idx, p1, b_idx, p2, c_idx) =
        index.two_hop_chains[rng.gen_range_usize(index.two_hop_chains.len())];
    let a_name = pack.str_at(ents[a_idx as usize].label);
    let b_name = pack.str_at(ents[b_idx as usize].label);
    let c_name = pack.str_at(ents[c_idx as usize].label);
    let p1_lbl = prop_label(pack, p1);
    let p2_lbl = prop_label(pack, p2);

    let a_poss = possessive(a_name);
    let b_poss = possessive(b_name);
    let question = match rng.gen_range_usize(4) {
        0 => format!("What is the {p2_lbl} of {a_poss} {p1_lbl}?"),
        1 => format!(
            "Identify the {p2_lbl} associated with the {p1_lbl} of {a_name}{}",
            end_dot(a_name)
        ),
        2 => format!("First determine {a_poss} {p1_lbl}, and then find its {p2_lbl}."),
        _ => format!("For {a_name}, find the {p1_lbl} and report that entity's {p2_lbl}."),
    };
    let mut prompt = match rng.gen_range_usize(4) {
        0 => format!("Answer the two-hop factual question using verified world relations:\n{question}"),
        1 => format!("Multi-Hop Knowledge Graph Query:\n{question}"),
        2 => format!("Bridge Reasoning Question:\n{question}"),
        _ => format!("Factual Relation Chain:\n{question}"),
    };
    if mode == GenMode::Rlvr {
        prompt.push_str(" State the intermediate bridge entity and end with: Final answer: <entity>");
    }

    let steps = vec![
        format!("Bridge: {a_poss} {p1_lbl} is {b_name}{}", end_dot(b_name)),
        format!("Step 2: {b_poss} {p2_lbl} is {c_name}{}", end_dot(c_name)),
    ];

    let eff_style = if answer_style == AnswerStyle::StrictStructured {
        AnswerStyle::Labeled
    } else {
        answer_style
    };
    let tail = match eff_style {
        AnswerStyle::Natural => format!(
            "Therefore, the {p2_lbl} of {a_poss} {p1_lbl} is {c_name}{}",
            end_dot(c_name)
        ),
        _ => format!("Final answer: {c_name}"),
    };

    let mut response = steps.join("\n");
    response.push('\n');
    response.push_str(&tail);

    let aliases: Vec<String> = pack
        .entity_aliases(&ents[c_idx as usize])
        .iter()
        .map(|a| pack.str_at(a.alias).to_owned())
        .collect();

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::World,
        domain: Domain::World,
        family: FamilyId::WorldTwoHopGraph,
        difficulty_tier: tier,
        style: TraceStyle::BridgeTrace,
        template_id: ((p1 ^ p2) % 64) as u16,
        answer_style: eff_style,
        approx_tokens: 0,
        rule_tags: vec!["world_two_hop_graph", "two_hop", "0kv_checkpoint"],
        prompt,
        response,
        steps,
        final_answer: c_name.to_owned(),
        verifier_spec: VerifierSpec::ExactEntityAlias {
            canonical: c_name.to_owned(),
            aliases,
            case_sensitive: false,
        },
        verified: false,
    };
    sample.recompute_approx_tokens();
    Some(sample)
}

fn gen_world_quant_compare(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    answer_style: AnswerStyle,
    pack: &KnowledgePack,
    index: &PackGenIndex,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let ents = pack.entities();
    let qfacts = &index.all_qty_facts;
    if qfacts.is_empty() {
        return None;
    }

    let eff_style = if answer_style == AnswerStyle::StrictStructured {
        AnswerStyle::Labeled
    } else {
        answer_style
    };

    if !index.qty_buckets.is_empty() && rng.gen_range_usize(3) != 0 {
        let bucket = &index.qty_buckets[rng.gen_range_usize(index.qty_buckets.len())];
        let mut chosen_pair = None;
        for _ in 0..32 {
            let i = rng.gen_range_usize(bucket.len());
            let mut j = rng.gen_range_usize(bucket.len());
            if i == j {
                j = (i + 1) % bucket.len();
            }
            let cand_a = &bucket[i];
            let cand_b = &bucket[j];
            if ents[cand_a.ent_idx as usize].qid_num == ents[cand_b.ent_idx as usize].qid_num {
                continue;
            }
            if let (Some(ua), Some(ub)) = (unit_by_id(cand_a.unit_id), unit_by_id(cand_b.unit_id))
                && let (Ok(sa), Ok(sb)) = (
                    to_si_rational(cand_a.num, cand_a.den, ua),
                    to_si_rational(cand_b.num, cand_b.den, ub),
                )
                && sa != sb
            {
                chosen_pair = Some((cand_a, cand_b, ua, ub, sa, sb));
                break;
            }
        }
        if chosen_pair.is_none() {
            for i in 0..bucket.len().min(32) {
                for j in (i + 1)..bucket.len().min(32) {
                    let cand_a = &bucket[i];
                    let cand_b = &bucket[j];
                    if ents[cand_a.ent_idx as usize].qid_num == ents[cand_b.ent_idx as usize].qid_num {
                        continue;
                    }
                    if let (Some(ua), Some(ub)) = (unit_by_id(cand_a.unit_id), unit_by_id(cand_b.unit_id))
                        && let (Ok(sa), Ok(sb)) = (
                            to_si_rational(cand_a.num, cand_a.den, ua),
                            to_si_rational(cand_b.num, cand_b.den, ub),
                        )
                        && sa != sb
                    {
                        chosen_pair = Some((cand_a, cand_b, ua, ub, sa, sb));
                        break;
                    }
                }
                if chosen_pair.is_some() {
                    break;
                }
            }
        }

        if let Some((a, b, ua, ub, sa, sb)) = chosen_pair {
            let a_ent = &ents[a.ent_idx as usize];
            let b_ent = &ents[b.ent_idx as usize];
            let a_name = pack.str_at(a_ent.label);
            let b_name = pack.str_at(b_ent.label);
            let pl = prop_label(pack, a.pid);

            if rng.gen_bool() || ua.is_affine() || ub.is_affine() {
                // Comparison question -> ExactEntityAlias (on Tier 3+, convert B into an alternate unit if available)
                let winner = if sb.le_same_dim(sa).unwrap_or(false) {
                    a_name
                } else {
                    b_name
                };
                let winner_aliases: Vec<String> = if winner == a_name {
                    pack.entity_aliases(a_ent)
                        .iter()
                        .map(|x| pack.str_at(x.alias).to_owned())
                        .collect()
                } else {
                    pack.entity_aliases(b_ent)
                        .iter()
                        .map(|x| pack.str_at(x.alias).to_owned())
                        .collect()
                };

            let (b_disp_val, b_disp_unit) = if tier >= DifficultyTier::Tier3 && !ub.is_affine() {
                let alt_u = UNIT_REGISTRY.iter().find(|u| {
                    u.dim == ub.dim
                        && u.id != ub.id
                        && !u.is_affine()
                        && matches!(u.canonical, "m" | "ha" | "hour" | "g")
                });
                if let Some(au) = alt_u
                    && let Ok(conv) = sb.mul_scalar_ratio(au.scale_den, au.scale_num.unsigned_abs())
                {
                    (format_clean_qty_number(conv.num, conv.den), au.canonical)
                } else {
                    (format_clean_qty_number(b.num, b.den), ub.canonical)
                }
            } else {
                (format_clean_qty_number(b.num, b.den), ub.canonical)
            };
            let a_disp_val = format_clean_qty_number(a.num, a.den);

            let mut prompt = match rng.gen_range_usize(4) {
                0 => format!(
                    "Comparing verified quantities for `{pl}`: {a_name} has {a_disp_val} {} and {b_name} has {b_disp_val} {b_disp_unit}. Which entity has the larger {pl}?",
                    ua.canonical,
                ),
                1 => format!(
                    "Unit Comparison (`{pl}`): {a_name} measures {a_disp_val} {}, whereas {b_name} measures {b_disp_val} {b_disp_unit}. Which one is greater?",
                    ua.canonical,
                ),
                2 => format!(
                    "Normalize units for `{pl}` and determine the larger value: {a_name} ({a_disp_val} {}) vs {b_name} ({b_disp_val} {b_disp_unit}).",
                    ua.canonical,
                ),
                _ => format!(
                    "Between {a_name} ({a_disp_val} {}) and {b_name} ({b_disp_val} {b_disp_unit}), which has the greater `{pl}`?",
                    ua.canonical,
                ),
            };
            if mode == GenMode::Rlvr {
                prompt.push_str(" End with a final line: Final answer: <entity>");
            }
            let steps = vec![
                format!(
                    "Unit: {} {a_disp_val} {} and {b_disp_val} {b_disp_unit} to SI base.",
                    if mode == GenMode::Pretrain { "scale ratio converts" } else { "convert" },
                    ua.canonical
                ),
                format!("Unit: {winner} holds the greater {pl}."),
            ];
            let tail = match eff_style {
                AnswerStyle::Natural => format!("Therefore, {winner} has the greater {pl}."),
                _ => format!("Final answer: {winner}"),
            };
            let mut response = steps.join("\n");
            response.push('\n');
            response.push_str(&tail);

            let mut sample = SyntheticSample {
                id,
                pillar: Pillar::World,
                domain: Domain::World,
                family: FamilyId::WorldQuantCompare,
                difficulty_tier: tier,
                style: TraceStyle::BridgeTrace,
                template_id: (a.pid % 64) as u16,
                answer_style: eff_style,
                approx_tokens: 0,
                rule_tags: vec!["world_quant_compare", "unit_convert"],
                prompt,
                response,
                steps,
                final_answer: winner.to_owned(),
                verifier_spec: VerifierSpec::ExactEntityAlias {
                    canonical: winner.to_owned(),
                    aliases: winner_aliases,
                    case_sensitive: false,
                },
                verified: false,
            };
            sample.recompute_approx_tokens();
            return Some(sample);
        }

        // Exact difference in SI base units -> ExactQty
        let diff_si = sa.checked_sub(sb).and_then(|q| q.abs()).ok()?;
        let base_unit = UNIT_REGISTRY
            .iter()
            .find(|u| u.dim == ua.dim && !u.is_affine() && u.scale_num == 1 && u.scale_den == 1)?;

        let diff_num = format_clean_qty_number(diff_si.num, diff_si.den);
        let exact_ans = if base_unit.canonical.is_empty() {
            diff_num
        } else {
            format!("{diff_num} {}", base_unit.canonical)
        };
        let a_disp = format_clean_qty_number(a.num, a.den);
        let b_disp = format_clean_qty_number(b.num, b.den);

        let mut prompt = match rng.gen_range_usize(3) {
            0 => format!(
                "Compute the absolute difference in `{pl}` between {a_name} ({a_disp} {}) and {b_name} ({b_disp} {}) expressed in {}.",
                ua.canonical, ub.canonical,
                if base_unit.canonical.is_empty() { "dimensionless count" } else { base_unit.canonical }
            ),
            1 => format!(
                "Unit Arithmetic (`{pl}`): Find |{a_name} - {b_name}| in {} given {a_name} = {a_disp} {} and {b_name} = {b_disp} {}.",
                if base_unit.canonical.is_empty() { "dimensionless count" } else { base_unit.canonical },
                ua.canonical, ub.canonical,
            ),
            _ => format!(
                "Convert both `{pl}` measurements ({a_name}: {a_disp} {}; {b_name}: {b_disp} {}) into {} and report their positive difference.",
                ua.canonical, ub.canonical,
                if base_unit.canonical.is_empty() { "dimensionless count" } else { base_unit.canonical }
            ),
        };
        if mode == GenMode::Rlvr {
            prompt.push_str(" End with a final line: Final answer: <number unit>");
        }
        let steps = vec![
            format!("Unit: normalize {a_disp} {} and {b_disp} {} to SI.", ua.canonical, ub.canonical),
            format!("Unit: exact absolute difference is {exact_ans}."),
        ];
        let tail = match eff_style {
            AnswerStyle::Natural => format!("Therefore, the difference is {exact_ans}."),
            _ => format!("Final answer: {exact_ans}"),
        };
        let mut response = steps.join("\n");
        response.push('\n');
        response.push_str(&tail);

        let mut sample = SyntheticSample {
            id,
            pillar: Pillar::World,
            domain: Domain::World,
            family: FamilyId::WorldQuantCompare,
            difficulty_tier: tier,
            style: TraceStyle::BridgeTrace,
            template_id: (a.pid % 64) as u16,
            answer_style: eff_style,
            approx_tokens: 0,
            rule_tags: vec!["world_quant_compare", "unit_convert"],
            prompt,
            response,
            steps,
            final_answer: exact_ans,
            verifier_spec: VerifierSpec::ExactQty {
                expected_num: diff_si.num,
                expected_den: diff_si.den,
                unit: base_unit.canonical.to_owned(),
                rel_tol_num: 1,
                rel_tol_den: 10_000,
                abs_tol_num: 0,
                abs_tol_den: 1,
                allow_equivalent_units: true,
            },
            verified: false,
        };
        sample.recompute_approx_tokens();
        return Some(sample);
        }
    }

    // Fallback: single-entity exact unit conversion into an alternate unit of same DimVec
    let qf = &qfacts[rng.gen_range_usize(qfacts.len())];
    let src_u = unit_by_id(qf.unit_id)?;
    let alts: Vec<_> = UNIT_REGISTRY
        .iter()
        .filter(|u| {
            u.dim == src_u.dim
                && u.id != src_u.id
                && !u.is_affine()
                && !src_u.is_affine()
                && !u.canonical.is_empty()
        })
        .collect();
    if alts.is_empty() {
        return None;
    }
    let dst_u = alts[rng.gen_range_usize(alts.len())];
    let si = to_si_rational(qf.num, qf.den, src_u).ok()?;
    let in_dst = si
        .mul_scalar_ratio(dst_u.scale_den, dst_u.scale_num.unsigned_abs())
        .ok()?;
    let ent_name = pack.str_at(ents[qf.ent_idx as usize].label);
    let pl = prop_label(pack, qf.pid);
    let qf_disp = format_clean_qty_number(qf.num, qf.den);
    let dst_disp = format_clean_qty_number(in_dst.num, in_dst.den);
    let exact_ans = format!("{dst_disp} {}", dst_u.canonical);

    let mut prompt = match rng.gen_range_usize(3) {
        0 => format!(
            "Convert {} {pl} from {qf_disp} {} into {}.",
            possessive(ent_name), src_u.canonical, dst_u.canonical
        ),
        1 => format!(
            "SI Unit Conversion: Express {} {pl} ({qf_disp} {}) in {}.",
            possessive(ent_name), src_u.canonical, dst_u.canonical
        ),
        _ => format!(
            "Given {} {pl} equals {qf_disp} {}, convert this measurement to {}.",
            possessive(ent_name), src_u.canonical, dst_u.canonical
        ),
    };
    if mode == GenMode::Rlvr {
        prompt.push_str(" End with a final line: Final answer: <value unit>");
    }
    let steps = vec![
        format!("Unit: source value is {qf_disp} {}.", src_u.canonical),
        format!("Unit: converting to {} gives {exact_ans}.", dst_u.canonical),
    ];
    let tail = match eff_style {
        AnswerStyle::Natural => format!("Therefore, {} {pl} is {exact_ans}.", possessive(ent_name)),
        _ => format!("Final answer: {exact_ans}"),
    };
    let mut response = steps.join("\n");
    response.push('\n');
    response.push_str(&tail);

    // Ensure parse_unit succeeds for ExactQty verification
    let _ = parse_unit(dst_u.canonical).ok()?;

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::World,
        domain: Domain::World,
        family: FamilyId::WorldQuantCompare,
        difficulty_tier: tier,
        style: TraceStyle::BridgeTrace,
        template_id: (qf.pid % 64) as u16,
        answer_style: eff_style,
        approx_tokens: 0,
        rule_tags: vec!["world_quant_compare", "unit_convert"],
        prompt,
        response,
        steps,
        final_answer: exact_ans,
        verifier_spec: VerifierSpec::ExactQty {
            expected_num: in_dst.num,
            expected_den: in_dst.den,
            unit: dst_u.canonical.to_owned(),
            rel_tol_num: 1,
            rel_tol_den: 10_000,
            abs_tol_num: 0,
            abs_tol_den: 1,
            allow_equivalent_units: false,
        },
        verified: false,
    };
    sample.recompute_approx_tokens();
    Some(sample)
}

/// Formats `num / den` into a clean decimal string (exact for terminating
/// decimals up to 8 fractional digits, otherwise rounded to at least 5
/// significant fractional digits with trailing zeros trimmed).
pub(crate) fn format_clean_qty_number(num: i128, den: u128) -> String {
    if den == 0 || num == 0 {
        return "0".to_owned();
    }
    let sign = if num < 0 { "-" } else { "" };
    let abs_n = num.unsigned_abs();
    let mut int_part = abs_n / den;
    let mut rem = abs_n % den;
    if rem == 0 {
        return format!("{sign}{int_part}");
    }

    let mut digits: Vec<u8> = Vec::with_capacity(12);
    let mut sig_seen = int_part > 0;
    let mut sig_count = 0usize;
    while rem != 0 && digits.len() < 12 {
        let next_d = if let Some(m) = rem.checked_mul(10) {
            rem = m % den;
            (m / den) as u8
        } else {
            let q = ((rem as f64) * 10.0 / (den as f64)).floor().clamp(0.0, 9.0) as u8;
            rem = rem.saturating_mul(10) % den;
            q
        };
        if next_d != 0 {
            sig_seen = true;
        }
        if sig_seen {
            sig_count += 1;
        }
        digits.push(next_d);
        if sig_seen && digits.len() >= 6 && sig_count >= 5 && rem != 0 {
            break;
        }
    }

    if rem != 0 {
        let next_d = if let Some(m) = rem.checked_mul(10) {
            (m / den) as u8
        } else {
            (((rem as f64) * 10.0) / (den as f64)).floor() as u8
        };
        if next_d >= 5 {
            let mut carry = 1u8;
            for d in digits.iter_mut().rev() {
                let s = *d + carry;
                if s >= 10 {
                    *d = s - 10;
                    carry = 1;
                } else {
                    *d = s;
                    carry = 0;
                    break;
                }
            }
            if carry > 0 {
                int_part += 1;
            }
        }
    }

    while digits.last() == Some(&0) {
        digits.pop();
    }
    if digits.is_empty() {
        return format!("{sign}{int_part}");
    }
    let frac_str: String = digits.iter().map(|d| (b'0' + *d) as char).collect();
    format!("{sign}{int_part}.{frac_str}")
}

#[allow(dead_code)]
fn format_ratio(n: i128, d: u128) -> String {
    if d == 1 {
        n.to_string()
    } else {
        format!("{}/{}", n, d)
    }
}

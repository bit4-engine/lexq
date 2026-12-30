use core::fmt::Write as _;
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

use rayon::prelude::*;

use lexq_core::pack::schema::{
    DATE_FLAG_HAS_DAY, DATE_FLAG_HAS_MONTH, WIKI_SENT_FLAG_PARA_START,
};
use lexq_core::units::{to_si_rational, unit_by_id};
use lexq_core::tr_morph::tr_genitive;
use lexq_core::{
    AnswerStyle, Compression, DifficultyTier, Domain, FamilyId, GenMode, KnowledgePack, Lang,
    PackError, PackSplit, Pillar, SplitMix64, TraceStyle, approx_tokens, completed_years,
    days_from_civil, has_forbidden_tag, hist_to_astro, is_valid_text, prompt_fingerprint,
};
use lexq_verify::{VerifierSpec, VerifyScratch, verify_with_steps_lang, write_json_str};

use crate::index::{PackGenIndex, pack_has_m3};
use crate::p1::generate_p1_sample_for_split;
use crate::p2::generate_p2_sample;
use crate::p3::{format_claim_value, format_clean_qty_number, format_hist_date, possessive};
use crate::p4::generate_p4_sample_for_split;
use crate::sample::SyntheticSample;

const BUF_WRITER_CAP: usize = 256 * 1024;
const ZSTD_LEVEL: i32 = 3;
const LESSON_SEED_SALT: u64 = 0x4C45_5353_4F4E_0001;
const CHUNK_LESSONS: usize = 256;
const MAX_EMPTY_BATCHES: u32 = 16;

#[derive(Debug, Clone)]
pub struct LessonConfig {
    pub seed: u64,
    pub shard_id: u32,
    pub split: PackSplit,
    pub lang: Lang,
    pub compress: Compression,
    pub out_dir: PathBuf,
    pub target_tokens: u64,
    pub shard_tokens: u64,
    pub core_first: bool,
    pub pack_path: Option<PathBuf>,
    pub bridge_pack_path: Option<PathBuf>,
}

impl Default for LessonConfig {
    fn default() -> Self {
        Self {
            seed: 2026,
            shard_id: 0,
            split: PackSplit::All,
            lang: Lang::En,
            compress: Compression::Zstd,
            out_dir: PathBuf::from("./data/lexq_lessons"),
            target_tokens: 10_000_000,
            shard_tokens: 10_000_000,
            core_first: true,
            pack_path: None,
            bridge_pack_path: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CrossTopicLesson {
    pub id: u64,
    pub anchor_title: String,
    pub anchor_qid: Option<u64>,
    pub sitelinks: u32,
    pub approx_tokens: u64,
    pub bridges: Vec<&'static str>,
    pub textbook: String,
    pub checks: Vec<SyntheticSample>,
}

impl CrossTopicLesson {
    pub fn to_jsonl_line(&self) -> String {
        let mut out = String::with_capacity(self.textbook.len() + self.checks.len() * 384 + 192);
        let _ = write!(out, "{{\"id\":{},\"anchor_title\":", self.id);
        write_json_str(&mut out, &self.anchor_title);
        out.push_str(",\"anchor_qid\":");
        match self.anchor_qid {
            Some(q) => {
                let _ = write!(out, "{q}");
            }
            None => out.push_str("null"),
        }
        let _ = write!(
            out,
            ",\"sitelinks\":{},\"approx_tokens\":{},\"bridges\":[",
            self.sitelinks, self.approx_tokens
        );
        for (i, b) in self.bridges.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_json_str(&mut out, b);
        }
        out.push_str("],\"textbook\":");
        write_json_str(&mut out, &self.textbook);
        let _ = write!(out, ",\"check_count\":{},\"checks\":[", self.checks.len());
        for (i, chk) in self.checks.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            chk.write_jsonl(&mut out);
        }
        out.push_str("]}");
        out
    }
}

#[derive(Debug, Clone, Default)]
pub struct LessonManifest {
    pub out_dir: String,
    pub total_lessons: u64,
    pub total_checks: u64,
    pub total_approx_tokens: u64,
    pub elapsed_secs: f64,
    pub tokens_per_sec: f64,
    pub split: &'static str,
    pub pack_version: Option<u32>,
    pub pack_payload_xxh3_64: Option<String>,
    pub shards: Vec<String>,
    pub verify_shards: Vec<String>,
    pub by_bridge: BTreeMap<String, u64>,
    pub by_family: BTreeMap<String, u64>,
}

impl LessonManifest {
    pub fn to_json_string(&self) -> String {
        let mut out = String::with_capacity(512);
        let _ = write!(out, "{{\n  \"out_dir\": ");
        write_json_str(&mut out, &self.out_dir);
        let _ = write!(
            out,
            ",\n  \"total_lessons\": {},\n  \"total_checks\": {},\n  \"total_approx_tokens\": {},\n  \"elapsed_secs\": {:.4},\n  \"tokens_per_sec\": {:.2},\n  \"split\": ",
            self.total_lessons,
            self.total_checks,
            self.total_approx_tokens,
            self.elapsed_secs,
            self.tokens_per_sec
        );
        write_json_str(&mut out, self.split);
        out.push_str(",\n  \"pack_version\": ");
        match self.pack_version {
            Some(v) => {
                let _ = write!(out, "{v}");
            }
            None => out.push_str("null"),
        }
        out.push_str(",\n  \"pack_payload_xxh3_64\": ");
        match &self.pack_payload_xxh3_64 {
            Some(h) => write_json_str(&mut out, h),
            None => out.push_str("null"),
        }
        out.push_str(",\n  \"shards\": [");
        for (i, s) in self.shards.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            write_json_str(&mut out, s);
        }
        out.push_str("],\n  \"verify_shards\": [");
        for (i, s) in self.verify_shards.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            write_json_str(&mut out, s);
        }
        out.push_str("],\n  \"by_bridge\": {");
        for (i, (k, v)) in self.by_bridge.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            write_json_str(&mut out, k);
            let _ = write!(out, ": {v}");
        }
        out.push_str("},\n  \"by_family\": {");
        for (i, (k, v)) in self.by_family.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            write_json_str(&mut out, k);
            let _ = write!(out, ": {v}");
        }
        out.push_str("}\n}\n");
        out
    }
}

enum LessonSink {
    Zstd(zstd::stream::write::Encoder<'static, BufWriter<File>>),
    Raw(BufWriter<File>),
}

impl LessonSink {
    fn open(path: &std::path::Path, compress: Compression) -> std::io::Result<Self> {
        let file = File::create(path)?;
        let bw = BufWriter::with_capacity(BUF_WRITER_CAP, file);
        match compress {
            Compression::Zstd => {
                let enc = zstd::stream::write::Encoder::new(bw, ZSTD_LEVEL)?;
                Ok(Self::Zstd(enc))
            }
            Compression::None => Ok(Self::Raw(bw)),
        }
    }

    fn write_record(&mut self, text: &str, is_jsonl: bool) -> std::io::Result<()> {
        let sep: &[u8] = if is_jsonl { b"\n" } else { b"\n\n" };
        match self {
            Self::Zstd(enc) => {
                enc.write_all(text.as_bytes())?;
                enc.write_all(sep)
            }
            Self::Raw(bw) => {
                bw.write_all(text.as_bytes())?;
                bw.write_all(sep)
            }
        }
    }

    fn finish(self) -> std::io::Result<()> {
        match self {
            Self::Zstd(enc) => {
                let mut bw = enc.finish()?;
                bw.flush()?;
                Ok(())
            }
            Self::Raw(mut bw) => bw.flush(),
        }
    }
}

#[inline]
fn end_dot(s: &str) -> &'static str {
    if s.ends_with('.') { "" } else { "." }
}

fn prop_label(pack: &KnowledgePack, pid: u32) -> String {
    pack.property_meta(pid)
        .map(|pm| pack.str_at(pm.label).to_owned())
        .unwrap_or_else(|| format!("P{pid}"))
}

fn reconstruct_wiki_prose(pack: &KnowledgePack, doc_idx: u32) -> Option<String> {
    let doc = pack.wiki_docs().get(doc_idx as usize)?;
    let mut out = String::new();
    for s in pack.doc_sents(doc) {
        let txt = pack.str_at(s.text).trim();
        if txt.is_empty() {
            continue;
        }
        if !out.is_empty() {
            if (s.flags & WIKI_SENT_FLAG_PARA_START) != 0 {
                out.push_str("\n\n");
            } else {
                out.push(' ');
            }
        }
        out.push_str(txt);
    }
    (!out.is_empty()).then_some(out)
}

fn textbook_passes_line_audit(textbook: &str, lang: Lang) -> bool {
    if textbook.trim().is_empty() {
        return false;
    }
    for line in textbook.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if has_forbidden_tag(t.as_bytes()) || !is_valid_text(t.as_bytes(), lang) {
            return false;
        }
    }
    true
}

fn check_sample_passes(sample: &SyntheticSample, lang: Lang, scratch: &mut VerifyScratch) -> bool {
    if has_forbidden_tag(sample.prompt.as_bytes())
        || has_forbidden_tag(sample.response.as_bytes())
        || sample.steps.iter().any(|s| has_forbidden_tag(s.as_bytes()))
    {
        return false;
    }
    if (!sample.prompt.is_empty() && !is_valid_text(sample.prompt.as_bytes(), lang))
        || (!sample.response.is_empty() && !is_valid_text(sample.response.as_bytes(), lang))
        || sample
            .steps
            .iter()
            .any(|s| !s.is_empty() && !is_valid_text(s.as_bytes(), lang))
    {
        return false;
    }
    let step_refs: Vec<&str> = sample.steps.iter().map(String::as_str).collect();
    let steps_opt = (!sample.steps.is_empty()).then_some(step_refs.as_slice());
    let vr = verify_with_steps_lang(
        sample.response.as_bytes(),
        steps_opt,
        &sample.verifier_spec,
        lang,
        scratch,
    );
    let prm_ok = if !sample.verifier_spec.is_direct_output() || !sample.steps.is_empty() {
        sample.steps.len() >= 2 && vr.prm_score >= 1.0 - 1e-9
    } else {
        true
    };
    vr.outcome_ok && vr.format_ok && prm_ok
}

fn build_qid_bridge_section(
    id: u64,
    slot: u64,
    anchor_title: &str,
    anchor_qid: u64,
    src_lang: Lang,
    bridge_pack: &KnowledgePack,
    scratch: &mut VerifyScratch,
) -> Option<(String, SyntheticSample)> {
    let bp_ents = bridge_pack.entities();
    let pos = bp_ents
        .binary_search_by_key(&anchor_qid, |e| e.qid_num)
        .ok()?;
    let b_ent = &bp_ents[pos];
    let b_label = bridge_pack.str_at(b_ent.label).trim();
    if b_label.is_empty() || !is_valid_text(b_label.as_bytes(), Lang::Tr) {
        return None;
    }
    let mut aliases: Vec<String> = bridge_pack
        .entity_aliases(b_ent)
        .iter()
        .map(|a| bridge_pack.str_at(a.alias).to_owned())
        .collect();
    aliases.sort();
    aliases.dedup();

    let (header, prompt, steps, tail) = if src_lang == Lang::Tr {
        let mut s = "## Diller Arası Bilgi Köprüsü (TR <-> EN)\n\n".to_owned();
        let _ = writeln!(
            s,
            "Türkçe kaynakta '{anchor_title}' olarak geçen Q{anchor_qid} varlığı, İngilizce bilgi paketinde '{b_label}' olarak eşlenir."
        );
        (
            s,
            format!(
                "Ders {slot} ({anchor_title}) — Diller arası köprü (Q{anchor_qid}): Türkçe '{anchor_title}' varlığının İngilizce karşılığı nedir? Son satır: Son cevap: <varlık>"
            ),
            vec![
                format!("Köprü: Q{anchor_qid} Türkçe adı '{anchor_title}'."),
                format!("Adım 2: Q{anchor_qid} İngilizce karşılığı -> {b_label}."),
            ],
            format!("Son cevap: {b_label}"),
        )
    } else {
        let mut s = "## Cross-Lingual Knowledge Bridge (EN <-> TR)\n\n".to_owned();
        let _ = writeln!(
            s,
            "Entity Q{anchor_qid} ('{anchor_title}') aligns in the paired knowledge pack to '{b_label}'."
        );
        (
            s,
            format!(
                "Lesson {slot} ({anchor_title}) — Cross-lingual QID alignment (Q{anchor_qid}): What is the paired label for '{anchor_title}'? End with: Final answer: <entity>"
            ),
            vec![
                format!("Bridge: Q{anchor_qid} source label is {anchor_title}."),
                format!("Step 2: Q{anchor_qid} paired label is {b_label}."),
            ],
            format!("Final answer: {b_label}"),
        )
    };

    let mut response = steps.join("\n");
    response.push('\n');
    response.push_str(&tail);

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::World,
        domain: Domain::World,
        family: FamilyId::WorldTwoHopGraph,
        difficulty_tier: DifficultyTier::Tier2,
        style: TraceStyle::BridgeTrace,
        template_id: (anchor_qid % 64) as u16,
        answer_style: AnswerStyle::Labeled,
        approx_tokens: 0,
        rule_tags: vec!["cross_lingual_qid_bridge", "world_two_hop_graph"],
        prompt,
        response,
        steps,
        final_answer: b_label.to_owned(),
        verifier_spec: VerifierSpec::ExactEntityAlias {
            canonical: b_label.to_owned(),
            aliases,
            case_sensitive: false,
        },
        verified: true,
    };
    sample.recompute_approx_tokens();
    let audit_lang = Lang::Tr;
    if !check_sample_passes(&sample, audit_lang, scratch) {
        return None;
    }
    let section = format!(
        "{header}\nWorked check:\n{}\n{}\n",
        sample.prompt, sample.response
    );
    Some((section, sample))
}

fn build_two_hop_check(
    id: u64,
    anchor_title: &str,
    slot: u64,
    ent_idx_opt: Option<u32>,
    pack: &KnowledgePack,
    index: &PackGenIndex,
    rng: &mut SplitMix64,
) -> Option<(String, SyntheticSample)> {
    let ents = pack.entities();
    if index.two_hop_chains.is_empty() {
        return None;
    }
    let th_idx = if let Some(ei) = ent_idx_opt
        && let Some(list) = index.entity_two_hops.get(&ei)
        && !list.is_empty()
    {
        list[rng.gen_range_usize(list.len())]
    } else {
        rng.gen_range_usize(index.two_hop_chains.len())
    };
    let (a_idx, p1, b_idx, p2, c_idx) = index.two_hop_chains[th_idx];
    let a_name = pack.str_at(ents[a_idx as usize].label);
    let b_name = pack.str_at(ents[b_idx as usize].label);
    let c_name = pack.str_at(ents[c_idx as usize].label);
    let p1_lbl = prop_label(pack, p1);
    let p2_lbl = prop_label(pack, p2);
    let a_poss = possessive(a_name);
    let b_poss = possessive(b_name);

    let narrative = format!(
        "Tracing a two-step relationship from {a_name}, its {p1_lbl} links directly to {b_name}, and {b_poss} {p2_lbl} connects onward to {c_name}{}",
        end_dot(c_name)
    );
    let prompt = format!(
        "Lesson {slot} ({anchor_title}) — Two-hop relation check: What is the {p2_lbl} of {a_poss} {p1_lbl}? State the bridge entity and conclude with: Final answer: <entity>"
    );
    let steps = vec![
        format!("Bridge: {a_poss} {p1_lbl} is {b_name}{}", end_dot(b_name)),
        format!("Step 2: {b_poss} {p2_lbl} is {c_name}{}", end_dot(c_name)),
    ];
    let mut response = steps.join("\n");
    response.push('\n');
    response.push_str(&format!("Final answer: {c_name}"));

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
        difficulty_tier: DifficultyTier::Tier3,
        style: TraceStyle::BridgeTrace,
        template_id: ((p1 ^ p2) % 64) as u16,
        answer_style: AnswerStyle::Labeled,
        approx_tokens: 0,
        rule_tags: vec!["world_two_hop_graph", "cross_topic_lesson", "0kv_checkpoint"],
        prompt,
        response,
        steps,
        final_answer: c_name.to_owned(),
        verifier_spec: VerifierSpec::ExactEntityAlias {
            canonical: c_name.to_owned(),
            aliases,
            case_sensitive: false,
        },
        verified: true,
    };
    sample.recompute_approx_tokens();
    Some((narrative, sample))
}

fn build_temporal_check(
    id: u64,
    anchor_title: &str,
    slot: u64,
    ent_idx_opt: Option<u32>,
    pack: &KnowledgePack,
    index: &PackGenIndex,
    rng: &mut SplitMix64,
) -> Option<(String, SyntheticSample)> {
    let facts = &index.date_facts;
    if facts.len() < 2 {
        return None;
    }
    let i1 = if let Some(ei) = ent_idx_opt
        && let Some(list) = index.entity_date_facts.get(&ei)
        && !list.is_empty()
    {
        list[rng.gen_range_usize(list.len())]
    } else {
        rng.gen_range_usize(facts.len())
    };
    let mut f1 = facts[i1];
    let mut f2 = facts[(i1 + 1 + rng.gen_range_usize(facts.len() - 1)) % facts.len()];
    if f1.ent_idx == f2.ent_idx && facts.len() > 2 {
        for off in 1..facts.len().min(16) {
            let cand = facts[(i1 + off) % facts.len()];
            if cand.ent_idx != f1.ent_idx {
                f2 = cand;
                break;
            }
        }
    }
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

    let (narrative, question, expected_val, steps, unit_tag) = if full_day_both && rng.gen_bool() {
        if rng.gen_bool() {
            let j1 = days_from_civil(f1.year, f1.month, f1.day).ok()?;
            let j2 = days_from_civil(f2.year, f2.month, f2.day).ok()?;
            let delta = j2 - j1;
            let day_unit = if delta.abs() == 1 { "day" } else { "days" };
            let nar = format!(
                "Placed on a common timeline, {} {p1_label} ({d1_str}) precedes {} {p2_label} ({d2_str}) by exactly {delta} {day_unit}.",
                possessive(e1_name),
                possessive(e2_name)
            );
            let q = format!(
                "How many exact calendar days elapsed from {} {p1_label} ({d1_str}) to {} {p2_label} ({d2_str})?",
                possessive(e1_name),
                possessive(e2_name)
            );
            let st = vec![
                format!("Date delta: start is {d1_str}; end is {d2_str}."),
                format!("Date delta: proleptic Gregorian day span equals {delta} {day_unit}."),
            ];
            (nar, q, delta, st, "days")
        } else {
            let age =
                completed_years((f1.year, f1.month, f1.day), (f2.year, f2.month, f2.day)).ok()?;
            let nar = format!(
                "Comparing exact calendar milestones, {} {p1_label} ({d1_str}) and {} {p2_label} ({d2_str}) are separated by {age} completed years.",
                possessive(e1_name),
                possessive(e2_name)
            );
            let q = format!(
                "How many completed years passed between {} {p1_label} ({d1_str}) and {} {p2_label} ({d2_str})?",
                possessive(e1_name),
                possessive(e2_name)
            );
            let st = vec![
                format!("Date delta: anchor start {d1_str} and target {d2_str}."),
                format!("Date delta: completed full years = {age}."),
            ];
            (nar, q, age, st, "completed_years")
        }
    } else {
        let a1 = hist_to_astro(f1.year).ok()?;
        let a2 = hist_to_astro(f2.year).ok()?;
        let diff = a2 - a1;
        let yr_unit = if diff.abs() == 1 { "year" } else { "years" };
        let nar = format!(
            "Using astronomical year numbering across eras, {} {p1_label} ({d1_str}) lies {diff} {yr_unit} before {} {p2_label} ({d2_str}).",
            possessive(e1_name),
            possessive(e2_name)
        );
        let q = format!(
            "What is the calendar-year difference from {} {p1_label} ({d1_str}) to {} {p2_label} ({d2_str})?",
            possessive(e1_name),
            possessive(e2_name)
        );
        let st = vec![
            format!(
                "Date delta: convert historical years {d1_str} and {d2_str} to astronomical scale."
            ),
            format!("Date delta: year span ({a2} - {a1}) = {diff} {yr_unit}."),
        ];
        (nar, q, diff, st, "temporal_bce")
    };

    let prompt = format!(
        "Lesson {slot} ({anchor_title}) — Temporal check: {question} End with a final line: Final answer: <integer>"
    );
    let mut response = steps.join("\n");
    response.push('\n');
    response.push_str(&format!("Final answer: {expected_val}"));

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::World,
        domain: Domain::World,
        family: FamilyId::WorldTemporalMath,
        difficulty_tier: DifficultyTier::Tier3,
        style: TraceStyle::BridgeTrace,
        template_id: (i1 % 16) as u16,
        answer_style: AnswerStyle::Labeled,
        approx_tokens: 0,
        rule_tags: vec!["world_temporal_math", "cross_topic_lesson", unit_tag],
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
        verified: true,
    };
    sample.recompute_approx_tokens();
    Some((narrative, sample))
}

fn build_quant_check(
    id: u64,
    anchor_title: &str,
    slot: u64,
    ent_idx_opt: Option<u32>,
    pack: &KnowledgePack,
    index: &PackGenIndex,
    rng: &mut SplitMix64,
) -> Option<(String, SyntheticSample)> {
    if index.qty_buckets.is_empty() {
        return None;
    }
    let ents = pack.entities();
    let b_idx = if let Some(ei) = ent_idx_opt
        && let Some(list) = index.entity_qty_buckets.get(&ei)
        && !list.is_empty()
    {
        list[rng.gen_range_usize(list.len())]
    } else {
        rng.gen_range_usize(index.qty_buckets.len())
    };
    let bucket = &index.qty_buckets[b_idx];
    if bucket.len() < 2 {
        return None;
    }

    let mut chosen = None;
    if let Some(ei) = ent_idx_opt
        && let Some(a) = bucket.iter().find(|qf| qf.ent_idx == ei)
        && let Some(ua) = unit_by_id(a.unit_id)
        && let Ok(sa) = to_si_rational(a.num, a.den, ua)
    {
        for cand_b in bucket.iter().take(64) {
            if ents[cand_b.ent_idx as usize].qid_num == ents[a.ent_idx as usize].qid_num {
                continue;
            }
            if let Some(ub) = unit_by_id(cand_b.unit_id)
                && let Ok(sb) = to_si_rational(cand_b.num, cand_b.den, ub)
                && sa != sb
            {
                chosen = Some((a, cand_b, ua, ub, sa, sb));
                break;
            }
        }
    }
    if chosen.is_none() {
        for i in 0..bucket.len().min(32) {
            for j in (i + 1)..bucket.len().min(32) {
                let a = &bucket[i];
                let b = &bucket[j];
                if ents[a.ent_idx as usize].qid_num == ents[b.ent_idx as usize].qid_num {
                    continue;
                }
                if let (Some(ua), Some(ub)) = (unit_by_id(a.unit_id), unit_by_id(b.unit_id))
                    && let (Ok(sa), Ok(sb)) = (
                        to_si_rational(a.num, a.den, ua),
                        to_si_rational(b.num, b.den, ub),
                    )
                    && sa != sb
                {
                    chosen = Some((a, b, ua, ub, sa, sb));
                    break;
                }
            }
            if chosen.is_some() {
                break;
            }
        }
    }
    let (a, b, ua, ub, sa, sb) = chosen?;
    let a_ent = &ents[a.ent_idx as usize];
    let b_ent = &ents[b.ent_idx as usize];
    let a_name = pack.str_at(a_ent.label);
    let b_name = pack.str_at(b_ent.label);
    let pl = prop_label(pack, a.pid);
    let a_val = format_clean_qty_number(a.num, a.den);
    let b_val = format_clean_qty_number(b.num, b.den);

    let (winner, winner_ent) = if sb.le_same_dim(sa).unwrap_or(false) {
        (a_name, a_ent)
    } else {
        (b_name, b_ent)
    };
    let winner_aliases: Vec<String> = pack
        .entity_aliases(winner_ent)
        .iter()
        .map(|x| pack.str_at(x.alias).to_owned())
        .collect();

    let narrative = format!(
        "Comparing verified `{pl}` measurements normalized to SI base units, {a_name} measures {a_val} {} while {b_name} measures {b_val} {}, so {winner} holds the larger value.",
        ua.canonical, ub.canonical
    );
    let prompt = format!(
        "Lesson {slot} ({anchor_title}) — Unit comparison (`{pl}`): {a_name} measures {a_val} {} and {b_name} measures {b_val} {}. Which entity has the larger {pl}? End with a final line: Final answer: <entity>",
        ua.canonical, ub.canonical
    );
    let steps = vec![
        format!(
            "Unit: scale ratio converts {a_val} {} and {b_val} {} to SI base.",
            ua.canonical, ub.canonical
        ),
        format!("Unit: {winner} holds the greater {pl}."),
    ];
    let mut response = steps.join("\n");
    response.push('\n');
    response.push_str(&format!("Final answer: {winner}"));

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::World,
        domain: Domain::World,
        family: FamilyId::WorldQuantCompare,
        difficulty_tier: DifficultyTier::Tier3,
        style: TraceStyle::BridgeTrace,
        template_id: (a.pid % 64) as u16,
        answer_style: AnswerStyle::Labeled,
        approx_tokens: 0,
        rule_tags: vec!["world_quant_compare", "cross_topic_lesson", "unit_convert"],
        prompt,
        response,
        steps,
        final_answer: winner.to_owned(),
        verifier_spec: VerifierSpec::ExactEntityAlias {
            canonical: winner.to_owned(),
            aliases: winner_aliases,
            case_sensitive: false,
        },
        verified: true,
    };
    sample.recompute_approx_tokens();
    Some((narrative, sample))
}

fn tag_check_with_lesson(
    mut sample: SyntheticSample,
    anchor_title: &str,
    slot: u64,
    label: &str,
) -> SyntheticSample {
    sample.prompt = format!(
        "Lesson {slot} ({anchor_title}) — {label}:\n{}",
        sample.prompt
    );
    sample.recompute_approx_tokens();
    sample.verified = true;
    sample
}

#[allow(clippy::too_many_arguments)]
fn compile_lesson_slot(
    slot: u64,
    seed: u64,
    shard_id: u32,
    split: PackSplit,
    lang: Lang,
    core_first: bool,
    pack: &KnowledgePack,
    index: &PackGenIndex,
    bridge_pack: Option<&KnowledgePack>,
    scratch: &mut VerifyScratch,
) -> Option<CrossTopicLesson> {
    let audit_lang = if bridge_pack.is_some() || lang == Lang::Tr {
        Lang::Tr
    } else {
        Lang::En
    };
    let mut rng = SplitMix64::from_coords(seed ^ LESSON_SEED_SALT, shard_id, slot, 0);
    let ents = pack.entities();

    let (ent_idx_opt, anchor_title, anchor_qid, sitelinks, wiki_doc_opt) =
        if !index.entities_by_sitelinks.is_empty() {
            let n = index.entities_by_sitelinks.len();
            let pos = if core_first {
                let pass = slot / (n as u64);
                if pass == 0 {
                    (slot as usize) % n
                } else {
                    let stride = (pass.wrapping_mul(2_654_435_761) as usize) % n;
                    ((slot as usize).wrapping_add(stride)) % n
                }
            } else {
                rng.gen_range_usize(n)
            };
            let ei = index.entities_by_sitelinks[pos];
            let ent = ents.get(ei as usize)?;
            let title = pack.str_at(ent.label).trim().to_owned();
            if title.is_empty() {
                return None;
            }
            let doc_opt = index.entity_to_doc.get(&ei).copied();
            (Some(ei), title, Some(ent.qid_num), ent.pop_score, doc_opt)
        } else if !index.wiki_lead_docs.is_empty() {
            let pos = if core_first {
                (slot as usize) % index.wiki_lead_docs.len()
            } else {
                rng.gen_range_usize(index.wiki_lead_docs.len())
            };
            let di = index.wiki_lead_docs[pos];
            let doc = pack.wiki_docs().get(di as usize)?;
            let title = pack.str_at(doc.title).trim().to_owned();
            if title.is_empty() {
                return None;
            }
            (None, title, None, 0, Some(di))
        } else {
            return None;
        };

    if has_forbidden_tag(anchor_title.as_bytes())
        || !is_valid_text(anchor_title.as_bytes(), audit_lang)
    {
        return None;
    }

    let mut textbook = String::with_capacity(4096);
    let mut bridges: Vec<&'static str> = Vec::with_capacity(7);
    let mut checks: Vec<SyntheticSample> = Vec::with_capacity(7);

    if lang == Lang::Tr {
        let _ = writeln!(textbook, "# Konu İncelemesi: {anchor_title}");
        if let Some(doc_idx) = wiki_doc_opt
            && let Some(prose) = reconstruct_wiki_prose(pack, doc_idx)
            && textbook_passes_line_audit(&prose, audit_lang)
        {
            textbook.push('\n');
            textbook.push_str(&prose);
            textbook.push('\n');
            bridges.push("encyclopedic_prose");
        }
        if let Some(ei) = ent_idx_opt
            && let Some(ent) = ents.get(ei as usize)
        {
            let mut attrs: Vec<String> = Vec::new();
            let mut seen_pids: Vec<u32> = Vec::new();
            for c in pack.entity_claims(ent) {
                if seen_pids.contains(&c.prop_pid) {
                    continue;
                }
                if let Some((val_s, _)) = format_claim_value(pack, c) {
                    let pl = prop_label(pack, c.prop_pid);
                    let phrase = format!("{pl}: {val_s}");
                    if is_valid_text(phrase.as_bytes(), audit_lang)
                        && !has_forbidden_tag(phrase.as_bytes())
                    {
                        seen_pids.push(c.prop_pid);
                        attrs.push(phrase);
                        if attrs.len() >= 6 {
                            break;
                        }
                    }
                }
            }
            if !attrs.is_empty() {
                let _ = writeln!(
                    textbook,
                    "\n{} doğrulanan bilgileri: {}.",
                    tr_genitive(&anchor_title, true),
                    attrs.join("; ")
                );
                bridges.push("wikidata_profile");
            }
        }
        for (idx_off, (fam, bname, hdr)) in [
            (FamilyId::WorldTwoHopGraph, "two_hop_graph", "## İlişkisel ve Graf Bağlantıları"),
            (FamilyId::WorldTemporalMath, "temporal_math", "## Kronolojik ve Nicel Karşılaştırmalar"),
            (FamilyId::NatlogMonotonicity, "linguistic_bridge", "## Kavramsal ve Dilsel İncelikler"),
            (FamilyId::RagClaimVerify, "rag_grounding", "## Kanıta Dayalı Doğrulama ve Mantık"),
            (FamilyId::DrtTransitiveOrder, "logic_verification", "## Yapılandırılmış Mantık Kontrolü"),
        ]
        .into_iter()
        .enumerate()
        {
            if let Some(mut s) = crate::tr::generate_tr_sample(
                slot.wrapping_mul(10) + (idx_off as u64),
                fam,
                DifficultyTier::Tier2,
                GenMode::Rlvr,
                split,
                Some(pack),
                Some(index),
                &mut rng,
            ) {
                s.prompt = format!("Ders {slot} ({anchor_title}) — {bname}:\n{}", s.prompt);
                s.recompute_approx_tokens();
                s.verified = true;
                if check_sample_passes(&s, audit_lang, scratch) {
                    let _ = writeln!(textbook, "\n{hdr}\n\n{}\n\n{}\n", s.prompt, s.response);
                    bridges.push(bname);
                    checks.push(s);
                }
            }
        }
        if let (Some(bp), Some(qid)) = (bridge_pack, anchor_qid)
            && let Some((sec, bchk)) = build_qid_bridge_section(
                slot.wrapping_mul(10) + 9,
                slot,
                &anchor_title,
                qid,
                Lang::Tr,
                bp,
                scratch,
            )
        {
            textbook.push('\n');
            textbook.push_str(&sec);
            bridges.push("cross_lingual_qid_bridge");
            checks.push(bchk);
        }
        if checks.len() < 2 {
            return None;
        }
        let trimmed_text = textbook.trim_end().to_owned();
        if !textbook_passes_line_audit(&trimmed_text, audit_lang) {
            return None;
        }
        return Some(CrossTopicLesson {
            id: slot,
            anchor_title,
            anchor_qid,
            sitelinks,
            approx_tokens: approx_tokens(&trimmed_text),
            bridges,
            textbook: trimmed_text,
            checks,
        });
    }

    // Section 1: Encyclopedic foundation (multi-paragraph Wiki prose + Wikidata profile)
    let _ = writeln!(textbook, "# Topic Study: {anchor_title}");
    if let Some(doc_idx) = wiki_doc_opt
        && let Some(prose) = reconstruct_wiki_prose(pack, doc_idx)
        && textbook_passes_line_audit(&prose, audit_lang)
    {
        textbook.push('\n');
        textbook.push_str(&prose);
        textbook.push('\n');
        bridges.push("encyclopedic_prose");
    }

    if let Some(ei) = ent_idx_opt
        && let Some(ent) = ents.get(ei as usize)
    {
        let mut attrs: Vec<String> = Vec::new();
        let mut seen_pids: Vec<u32> = Vec::new();
        for c in pack.entity_claims(ent) {
            if seen_pids.contains(&c.prop_pid) {
                continue;
            }
            if let Some((val_s, _)) = format_claim_value(pack, c) {
                let pl = prop_label(pack, c.prop_pid);
                let phrase = format!("{pl} is {val_s}");
                if is_valid_text(phrase.as_bytes(), audit_lang)
                    && !has_forbidden_tag(phrase.as_bytes())
                {
                    seen_pids.push(c.prop_pid);
                    attrs.push(phrase);
                    if attrs.len() >= 6 {
                        break;
                    }
                }
            }
        }
        if !attrs.is_empty() {
            let _ = writeln!(
                textbook,
                "\nVerified facts for {anchor_title}: {}.",
                attrs.join("; ")
            );
            bridges.push("wikidata_profile");
        }

        let coarse = ent.type_mask & lexq_core::pack::schema::COARSE_TYPE_MASK;
        let sub = ent.type_mask & lexq_core::pack::schema::SUBTYPE_MASK;
        if let Some(sibs) = index.siblings_by_type.get(&(coarse, sub))
            && sibs.len() > 1
        {
            let start = rng.gen_range_usize(sibs.len());
            let mut peer_names: Vec<&str> = Vec::new();
            for off in 0..sibs.len().min(8) {
                let s_idx = sibs[(start + off) % sibs.len()];
                if s_idx == ei {
                    continue;
                }
                let nm = pack.str_at(ents[s_idx as usize].label).trim();
                if !nm.is_empty()
                    && !peer_names.contains(&nm)
                    && is_valid_text(nm.as_bytes(), audit_lang)
                {
                    peer_names.push(nm);
                    if peer_names.len() >= 3 {
                        break;
                    }
                }
            }
            if !peer_names.is_empty() {
                let _ = writeln!(
                    textbook,
                    "\nRelated entities in the same category include {}.",
                    peer_names.join(", ")
                );
            }
        }
    }

    // Section 2: Relational & 2-hop graph bridge
    let mut rel_section_added = false;
    if let Some((nar, chk)) = build_two_hop_check(
        slot.wrapping_mul(10),
        &anchor_title,
        slot,
        ent_idx_opt,
        pack,
        index,
        &mut rng,
    ) && textbook_passes_line_audit(&nar, audit_lang)
        && check_sample_passes(&chk, audit_lang, scratch)
    {
        textbook.push_str("\n## Relational and Graph Connections\n\n");
        textbook.push_str(&nar);
        let _ = writeln!(
            textbook,
            "\n\nWorked check:\n{}\n{}\n",
            chk.prompt, chk.response
        );
        bridges.push("two_hop_graph");
        checks.push(chk);
        rel_section_added = true;
    }

    // Section 3: Chronological & SI quantitative comparisons
    let mut cq_header = false;
    if let Some((nar, chk)) = build_temporal_check(
        slot.wrapping_mul(10) + 1,
        &anchor_title,
        slot,
        ent_idx_opt,
        pack,
        index,
        &mut rng,
    ) && textbook_passes_line_audit(&nar, audit_lang)
        && check_sample_passes(&chk, audit_lang, scratch)
    {
        textbook.push_str("\n## Chronological and Quantitative Comparisons\n\n");
        cq_header = true;
        textbook.push_str(&nar);
        let _ = writeln!(
            textbook,
            "\n\nWorked check:\n{}\n{}\n",
            chk.prompt, chk.response
        );
        bridges.push("temporal_math");
        checks.push(chk);
    }

    if let Some((nar, chk)) = build_quant_check(
        slot.wrapping_mul(10) + 2,
        &anchor_title,
        slot,
        ent_idx_opt,
        pack,
        index,
        &mut rng,
    ) && textbook_passes_line_audit(&nar, audit_lang)
        && check_sample_passes(&chk, audit_lang, scratch)
    {
        if !cq_header {
            textbook.push_str("\n## Chronological and Quantitative Comparisons\n\n");
        } else {
            textbook.push('\n');
        }
        textbook.push_str(&nar);
        let _ = writeln!(
            textbook,
            "\n\nWorked check:\n{}\n{}\n",
            chk.prompt, chk.response
        );
        bridges.push("quant_compare");
        checks.push(chk);
    }

    // Section 4: Linguistic / semantic contrast bridge (when M3 linguistic pack is present)
    if pack_has_m3(pack) {
        let p2_fams = [
            FamilyId::NatlogMonotonicity,
            FamilyId::LexSenseContrast,
            FamilyId::CommonsenseConflict,
        ];
        let p2_fam = p2_fams[(slot as usize) % p2_fams.len()];
        if let Some(raw_p2) = generate_p2_sample(
            slot.wrapping_mul(10) + 3,
            p2_fam,
            DifficultyTier::Tier2,
            GenMode::Rlvr,
            pack,
            index,
            &mut rng,
        ) {
            let chk = tag_check_with_lesson(raw_p2, &anchor_title, slot, "Semantic contrast check");
            if check_sample_passes(&chk, audit_lang, scratch) {
                textbook.push_str("\n## Conceptual and Linguistic Nuance\n\n");
                let _ = writeln!(textbook, "{}\n\n{}\n", chk.prompt, chk.response);
                bridges.push("linguistic_bridge");
                checks.push(chk);
            }
        }
    }

    // Section 5: Grounded evidence verification (P4) + structured reasoning check (P1)
    let mut ev_header = false;
    let p4_fams = [
        FamilyId::RagClaimVerify,
        FamilyId::RagExtractiveQa,
        FamilyId::RagTwoDocConflict,
    ];
    for retry in 0..3usize {
        let p4_fam = p4_fams[((slot as usize) + retry) % p4_fams.len()];
        if let Some(raw_p4) = generate_p4_sample_for_split(
            slot.wrapping_mul(10) + 4,
            p4_fam,
            DifficultyTier::Tier2,
            GenMode::Rlvr,
            split,
            pack,
            index,
            &mut rng,
        ) {
            let chk = tag_check_with_lesson(raw_p4, &anchor_title, slot, "Evidence verification");
            if check_sample_passes(&chk, audit_lang, scratch) {
                textbook.push_str("\n## Grounded Evidence and Reasoning Verification\n\n");
                ev_header = true;
                let _ = writeln!(textbook, "{}\n\n{}\n", chk.prompt, chk.response);
                bridges.push("rag_grounding");
                checks.push(chk);
                break;
            }
        }
    }

    let p1_fams = [
        FamilyId::DrtTransitiveOrder,
        FamilyId::DrtEntityState,
        FamilyId::ConstraintMultiRule,
    ];
    let p1_fam = p1_fams[(slot as usize) % p1_fams.len()];
    let raw_p1 = generate_p1_sample_for_split(
        slot.wrapping_mul(10) + 5,
        p1_fam,
        DifficultyTier::Tier2,
        GenMode::Rlvr,
        split,
        Some(pack),
        Some(index),
        &mut rng,
    );
    let p1_chk = tag_check_with_lesson(raw_p1, &anchor_title, slot, "Structured reasoning check");
    if check_sample_passes(&p1_chk, audit_lang, scratch) {
        if !ev_header {
            textbook.push_str("\n## Grounded Evidence and Reasoning Verification\n\n");
        } else {
            textbook.push('\n');
        }
        let _ = writeln!(textbook, "{}\n\n{}\n", p1_chk.prompt, p1_chk.response);
        bridges.push("logic_verification");
        checks.push(p1_chk);
    }

    if let (Some(bp), Some(qid)) = (bridge_pack, anchor_qid)
        && let Some((sec, bchk)) = build_qid_bridge_section(
            slot.wrapping_mul(10) + 9,
            slot,
            &anchor_title,
            qid,
            Lang::En,
            bp,
            scratch,
        )
    {
        textbook.push('\n');
        textbook.push_str(&sec);
        bridges.push("cross_lingual_qid_bridge");
        checks.push(bchk);
    }

    if !rel_section_added && checks.len() < 2 {
        return None;
    }
    if checks.len() < 2 {
        return None;
    }
    let trimmed_text = textbook.trim_end().to_owned();
    if !textbook_passes_line_audit(&trimmed_text, audit_lang) {
        return None;
    }
    let tok = approx_tokens(&trimmed_text);
    Some(CrossTopicLesson {
        id: slot,
        anchor_title,
        anchor_qid,
        sitelinks,
        approx_tokens: tok,
        bridges,
        textbook: trimmed_text,
        checks,
    })
}

pub fn generate_lesson_batch_with_pack_and_index(
    cfg: &LessonConfig,
    count: usize,
    pack: &KnowledgePack,
    pack_index: Option<&PackGenIndex>,
) -> Result<Vec<CrossTopicLesson>, PackError> {
    let loaded_bridge = match &cfg.bridge_pack_path {
        Some(p) => Some(KnowledgePack::open(p)?),
        None => None,
    };
    generate_lesson_batch_with_packs(cfg, count, pack, pack_index, loaded_bridge.as_ref())
}

pub fn generate_lesson_batch_with_packs(
    cfg: &LessonConfig,
    count: usize,
    pack: &KnowledgePack,
    pack_index: Option<&PackGenIndex>,
    bridge_pack: Option<&KnowledgePack>,
) -> Result<Vec<CrossTopicLesson>, PackError> {
    if count == 0 {
        return Ok(Vec::new());
    }
    if pack.entities().is_empty() && pack.wiki_docs().is_empty() {
        return Err(PackError::MissingSection);
    }
    let owned_index = if pack_index.is_none() {
        Some(PackGenIndex::build_with_split(pack, cfg.split))
    } else {
        None
    };
    let effective_index = pack_index.or(owned_index.as_ref()).expect("index built");
    if effective_index.entities_by_sitelinks.is_empty() && effective_index.wiki_lead_docs.is_empty()
    {
        return Err(PackError::MissingSection);
    }

    let mut out = Vec::with_capacity(count);
    let mut seen_check_fps: HashSet<u64> = HashSet::new();
    let mut slot: u64 = 0;
    let mut empty_batches: u32 = 0;
    let mut global_check_id: u64 = 0;

    while out.len() < count && empty_batches < MAX_EMPTY_BATCHES {
        let need = (count - out.len()).min(CHUNK_LESSONS);
        let batch_slots = (need * 2).max(16) as u64;
        let base_slot = slot;
        slot += batch_slots;

        let candidates: Vec<Option<CrossTopicLesson>> = (0..batch_slots)
            .into_par_iter()
            .map_init(VerifyScratch::new, |scratch, off| {
                compile_lesson_slot(
                    base_slot + off,
                    cfg.seed,
                    cfg.shard_id,
                    cfg.split,
                    cfg.lang,
                    cfg.core_first,
                    pack,
                    effective_index,
                    bridge_pack,
                    scratch,
                )
            })
            .collect();

        let prev_len = out.len();
        for cand in candidates.into_iter().flatten() {
            let mut lesson = cand;
            let mut unique_checks = Vec::with_capacity(lesson.checks.len());
            for mut chk in lesson.checks {
                let fp = prompt_fingerprint(&chk.prompt);
                if seen_check_fps.insert(fp) {
                    chk.id = global_check_id;
                    global_check_id += 1;
                    unique_checks.push(chk);
                }
            }
            if unique_checks.is_empty() {
                continue;
            }
            lesson.checks = unique_checks;
            lesson.id = out.len() as u64;
            out.push(lesson);
            if out.len() >= count {
                break;
            }
        }
        if out.len() == prev_len {
            empty_batches += 1;
        } else {
            empty_batches = 0;
        }
    }

    Ok(out)
}

pub fn generate_lesson_stream_with_pack_and_index(
    cfg: &LessonConfig,
    pack: &KnowledgePack,
    pack_index: Option<&PackGenIndex>,
) -> Result<LessonManifest, PackError> {
    let loaded_bridge = match &cfg.bridge_pack_path {
        Some(p) => Some(KnowledgePack::open(p)?),
        None => None,
    };
    generate_lesson_stream_with_packs(cfg, pack, pack_index, loaded_bridge.as_ref())
}

pub fn generate_lesson_stream_with_packs(
    cfg: &LessonConfig,
    pack: &KnowledgePack,
    pack_index: Option<&PackGenIndex>,
    bridge_pack: Option<&KnowledgePack>,
) -> Result<LessonManifest, PackError> {
    if pack.entities().is_empty() && pack.wiki_docs().is_empty() {
        return Err(PackError::MissingSection);
    }
    let owned_index = if pack_index.is_none() {
        Some(PackGenIndex::build_with_split(pack, cfg.split))
    } else {
        None
    };
    let effective_index = pack_index.or(owned_index.as_ref()).expect("index built");
    if effective_index.entities_by_sitelinks.is_empty() && effective_index.wiki_lead_docs.is_empty()
    {
        return Err(PackError::MissingSection);
    }

    fs::create_dir_all(&cfg.out_dir)?;
    let start = Instant::now();

    let zext = if cfg.compress == Compression::Zstd {
        ".zst"
    } else {
        ""
    };

    struct OpenLessonShard {
        fname: String,
        sink: LessonSink,
        vfname: String,
        vsink: LessonSink,
    }

    let open_shard = |sid: u32| -> Result<OpenLessonShard, PackError> {
        let fname = format!("lesson_shard_{sid:05}.txt{zext}");
        let vfname = format!("lesson_shard_{sid:05}.verify.jsonl{zext}");
        let sink = LessonSink::open(&cfg.out_dir.join(&fname), cfg.compress)?;
        let vsink = LessonSink::open(&cfg.out_dir.join(&vfname), cfg.compress)?;
        Ok(OpenLessonShard {
            fname,
            sink,
            vfname,
            vsink,
        })
    };

    let mut cur_sid = cfg.shard_id;
    let mut open = open_shard(cur_sid)?;
    let mut shards: Vec<String> = Vec::new();
    let mut verify_shards: Vec<String> = Vec::new();
    let mut by_bridge: BTreeMap<String, u64> = BTreeMap::new();
    let mut by_family: BTreeMap<String, u64> = BTreeMap::new();
    let mut seen_check_fps: HashSet<u64> = HashSet::new();

    let mut total_lessons: u64 = 0;
    let mut total_checks: u64 = 0;
    let mut total_tokens: u64 = 0;
    let mut shard_tokens_acc: u64 = 0;
    let mut slot_cursor: u64 = 0;
    let mut empty_batches: u32 = 0;

    while total_tokens < cfg.target_tokens && empty_batches < MAX_EMPTY_BATCHES {
        let base_slot = slot_cursor;
        slot_cursor += CHUNK_LESSONS as u64;

        let candidates: Vec<Option<CrossTopicLesson>> = (0..CHUNK_LESSONS as u64)
            .into_par_iter()
            .map_init(VerifyScratch::new, |scratch, off| {
                compile_lesson_slot(
                    base_slot + off,
                    cfg.seed,
                    cfg.shard_id,
                    cfg.split,
                    cfg.lang,
                    cfg.core_first,
                    pack,
                    effective_index,
                    bridge_pack,
                    scratch,
                )
            })
            .collect();

        let prev_lessons = total_lessons;
        for cand in candidates.into_iter().flatten() {
            let mut lesson = cand;
            let mut unique_checks = Vec::with_capacity(lesson.checks.len());
            for mut chk in lesson.checks {
                let fp = prompt_fingerprint(&chk.prompt);
                if seen_check_fps.insert(fp) {
                    chk.id = total_checks + (unique_checks.len() as u64);
                    unique_checks.push(chk);
                }
            }
            if unique_checks.is_empty() {
                continue;
            }
            lesson.checks = unique_checks;
            lesson.id = total_lessons;

            open.sink.write_record(&lesson.textbook, false)?;
            for chk in &lesson.checks {
                open.vsink.write_record(&chk.to_jsonl_line(), true)?;
                *by_family.entry(chk.family.as_str().to_owned()).or_insert(0) += 1;
            }
            for b in &lesson.bridges {
                *by_bridge.entry((*b).to_owned()).or_insert(0) += 1;
            }

            total_lessons += 1;
            total_checks += lesson.checks.len() as u64;
            total_tokens += lesson.approx_tokens;
            shard_tokens_acc += lesson.approx_tokens;

            if total_tokens >= cfg.target_tokens {
                break;
            }
            if cfg.shard_tokens > 0 && shard_tokens_acc >= cfg.shard_tokens {
                open.sink.finish()?;
                open.vsink.finish()?;
                shards.push(open.fname);
                verify_shards.push(open.vfname);
                cur_sid += 1;
                shard_tokens_acc = 0;
                open = open_shard(cur_sid)?;
            }
        }

        if total_lessons == prev_lessons {
            empty_batches += 1;
        } else {
            empty_batches = 0;
        }
    }

    open.sink.finish()?;
    open.vsink.finish()?;
    if shard_tokens_acc > 0 || shards.is_empty() {
        shards.push(open.fname);
        verify_shards.push(open.vfname);
    }

    let elapsed = start.elapsed().as_secs_f64().max(1e-6);
    let split_name = match cfg.split {
        PackSplit::All => "all",
        PackSplit::Train => "train",
        PackSplit::Eval => "eval",
    };

    let manifest = LessonManifest {
        out_dir: cfg.out_dir.display().to_string(),
        total_lessons,
        total_checks,
        total_approx_tokens: total_tokens,
        elapsed_secs: elapsed,
        tokens_per_sec: (total_tokens as f64) / elapsed,
        split: split_name,
        pack_version: Some(pack.header().format_version),
        pack_payload_xxh3_64: Some(format!("{:016x}", pack.header().payload_xxh3_64)),
        shards,
        verify_shards,
        by_bridge,
        by_family,
    };

    fs::write(cfg.out_dir.join("lesson_manifest.json"), manifest.to_json_string())?;
    Ok(manifest)
}

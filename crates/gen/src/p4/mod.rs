use lexq_core::pack::schema::{
    COARSE_TYPE_MASK, ClaimRec, EntityRec, SUBTYPE_MASK, VAL_KIND_DATE_ISO, VAL_KIND_ENTITY_IDX,
    VAL_KIND_QTY,
};
use lexq_core::{
    AnswerStyle, DifficultyTier, Domain, FamilyId, GenMode, KnowledgePack, PackSplit, Pillar,
    SplitMix64, TraceStyle, count_sentences_bytes, count_words_bytes, indefinite_article,
    related_country_demonyms,
};
use lexq_verify::{NliLabel, VerifierSpec, write_json_str};

use crate::index::PackGenIndex;

fn pick_passage_label(rng: &mut SplitMix64) -> &'static str {
    match rng.gen_range_usize(5) {
        0 => "Passage",
        1 => "Context",
        2 => "Excerpt",
        3 => "Document",
        _ => "Source Text",
    }
}

fn format_nli_pair(
    fmt_kind: usize,
    verdict: &str,
    span_val: &str,
    quote_span: bool,
) -> String {
    match fmt_kind {
        1 => {
            if quote_span {
                format!("{verdict} | Span: \"{span_val}\"")
            } else {
                format!("{verdict} | Span: {span_val}")
            }
        }
        2 => {
            let mut obj = String::from("{\"verdict\":");
            write_json_str(&mut obj, verdict);
            obj.push_str(",\"span\":");
            write_json_str(&mut obj, span_val);
            obj.push('}');
            obj
        }
        _ => {
            if quote_span {
                format!("Verdict: {verdict}\nSpan: \"{span_val}\"")
            } else {
                format!("Verdict: {verdict}\nSpan: {span_val}")
            }
        }
    }
}

fn nli_rlvr_suffix(fmt_kind: usize) -> &'static str {
    match fmt_kind {
        1 => "\nEnd with a single line: <Supported|Refuted|Not Mentioned> | Span: \"<minimal verbatim span or NONE>\"",
        2 => "\nEnd with a raw JSON object: {\"verdict\":\"<Supported|Refuted|Not Mentioned>\",\"span\":\"<minimal verbatim span or NONE>\"}",
        _ => "\nEnd with:\nVerdict: <Supported|Refuted|Not Mentioned>\nSpan: \"<minimal verbatim span or NONE>\"",
    }
}

fn pick_abstention_variant(rng: &mut SplitMix64) -> (&'static str, &'static str) {
    match rng.gen_range_usize(4) {
        0 => (
            "Not stated in the provided text.",
            "Check: attribute absent from passage; abstain without guessing.",
        ),
        1 => (
            "Not mentioned in the passage.",
            "Check: requested detail is omitted from the text; abstain cleanly.",
        ),
        2 => (
            "Cannot be determined from the provided text.",
            "Check: insufficient evidence in source text; abstain rather than guess.",
        ),
        _ => (
            "Insufficient information in the passage.",
            "Check: passage lacks this fact; state abstention directly.",
        ),
    }
}
use crate::p1::choose_answer_style;
use crate::p3::{format_claim_value, possessive};
use crate::sample::SyntheticSample;

pub fn generate_p4_sample(
    id: u64,
    family: FamilyId,
    tier: DifficultyTier,
    mode: GenMode,
    pack: &KnowledgePack,
    index: &PackGenIndex,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    generate_p4_sample_for_split(id, family, tier, mode, PackSplit::All, pack, index, rng)
}

#[allow(clippy::too_many_arguments)]
pub fn generate_p4_sample_for_split(
    id: u64,
    family: FamilyId,
    tier: DifficultyTier,
    mode: GenMode,
    split: PackSplit,
    pack: &KnowledgePack,
    index: &PackGenIndex,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let answer_style = choose_answer_style(family, mode, rng.next_u64());
    match family {
        FamilyId::RagClaimVerify => {
            gen_rag_claim_verify(id, tier, mode, split, answer_style, pack, index, rng)
        }
        FamilyId::RagExtractiveQa => {
            gen_rag_extractive_qa(id, tier, mode, split, answer_style, pack, index, rng)
        }
        FamilyId::RagTwoDocConflict => {
            gen_rag_two_doc_conflict(id, tier, mode, split, answer_style, pack, index, rng)
        }
        _ => None,
    }
}

#[inline]
fn split_allows_doc(
    pack: &KnowledgePack,
    doc: &lexq_core::pack::schema::WikiDocRec,
    split: PackSplit,
) -> bool {
    let ents = pack.entities();
    if (doc.entity_idx as usize) < ents.len() {
        split.allows_entity_qid(ents[doc.entity_idx as usize].qid_num, ents.len())
    } else {
        split.allows_doc_id(doc.page_id, pack.wiki_docs().len())
    }
}

/// Checks if a single-point mutation span `span` occurs EXACTLY ONCE in `doc` with Unicode non-alphanumeric boundaries.
pub fn is_word_bounded_unique(doc: &str, span: &str) -> Option<usize> {
    lexq_core::find_word_bounded_unique(doc, span)
}

pub fn has_age_or_duration_cue(doc: &str) -> bool {
    let low = doc.to_ascii_lowercase();
    for cue in [
        "aged ",
        "age ",
        "years old",
        "year-old",
        "anniversary",
        "decade",
        "century",
    ] {
        if low.contains(cue) {
            return true;
        }
    }
    // Check "for <number> years"
    let words: Vec<&str> = low.split_whitespace().collect();
    for win in words.windows(3) {
        if win[0] == "for"
            && win[1].bytes().all(|b| b.is_ascii_digit())
            && win[2].starts_with("year")
        {
            return true;
        }
    }
    false
}

/// Mutates a unique word-bounded span `span` -> `replacement` in `doc`, updating
/// immediately preceding `"a "`/`"an "` (case-matched) via `lexq-core::text::indefinite_article`.
pub fn mutate_unique_span(doc: &str, span: &str, replacement: &str) -> Option<String> {
    if span == replacement {
        return None;
    }
    let idx = is_word_bounded_unique(doc, span)?;
    let prefix = &doc[..idx];
    let suffix = &doc[idx + span.len()..];

    let span_had_the = matches!(
        span,
        "United States" | "United Kingdom" | "Netherlands" | "Philippines"
    );
    let repl_needs_the = matches!(
        replacement,
        "United States" | "United Kingdom" | "Netherlands" | "Philippines"
    );
    let needs_the = repl_needs_the
        && !prefix.to_ascii_lowercase().ends_with("the ")
        && ["of ", "in ", "from ", "to "]
            .iter()
            .any(|prep| prefix.to_ascii_lowercase().ends_with(prep));

    let art = indefinite_article(replacement, None);
    let adjusted_prefix = if prefix.ends_with(" a ") {
        format!("{}{} ", &prefix[..prefix.len() - 2], art)
    } else if prefix.ends_with(" A ") {
        let cap = if art == "an" { "An" } else { "A" };
        format!("{}{} ", &prefix[..prefix.len() - 2], cap)
    } else if prefix.ends_with(" an ") {
        format!("{}{} ", &prefix[..prefix.len() - 3], art)
    } else if prefix.ends_with(" An ") {
        let cap = if art == "an" { "An" } else { "A" };
        format!("{}{} ", &prefix[..prefix.len() - 3], cap)
    } else if span_had_the && !repl_needs_the {
        let low = prefix.to_ascii_lowercase();
        if low.ends_with(" the ") {
            prefix[..prefix.len() - 4].to_owned()
        } else if prefix == "The " {
            String::new()
        } else {
            prefix.to_owned()
        }
    } else if needs_the {
        format!("{prefix}the ")
    } else {
        prefix.to_owned()
    };

    let adjusted_suffix = if replacement.ends_with('.') && suffix.starts_with('.') {
        &suffix[1..]
    } else {
        suffix
    };
    Some(format!("{adjusted_prefix}{replacement}{adjusted_suffix}"))
}

#[inline]
fn lowercase_first(s: &str) -> String {
    let mut chs = s.chars();
    match chs.next() {
        None => String::new(),
        Some('\u{0130}') => String::from("i") + chs.as_str(),
        Some(c) => c.to_lowercase().collect::<String>() + chs.as_str(),
    }
}

#[inline]
fn end_dot(s: &str) -> &'static str {
    if s.ends_with('.') { "" } else { "." }
}

fn contains_word_bounded_ci(haystack_lower: &str, needle_lower: &str) -> bool {
    if lexq_core::contains_word_bounded_str(haystack_lower, needle_lower) {
        return true;
    }
    (!haystack_lower.is_ascii() || !needle_lower.is_ascii())
        && lexq_core::contains_word_bounded_folded(haystack_lower, needle_lower)
}

/// Comprehensive `Not Mentioned` / Abstention leak guard (§4.3):
/// Checks EVERY sentence of `passage` for:
/// 1. Normalized year/date tokens matching claim
/// 2. Numbers/units within 5% of target numeric claim
/// 3. ~180 country-demonym equivalences
/// 4. PropertyMetaRec.trigger_keywords
pub fn has_not_mentioned_leak(
    pack: &KnowledgePack,
    passage: &str,
    claim: &ClaimRec,
    val_str: &str,
    aliases: &[String],
) -> (bool, Vec<String>) {
    let low_passage = passage.to_ascii_lowercase();
    let mut forbidden_terms = Vec::new();

    // 1. Direct value & aliases
    let val_low = val_str.trim().to_ascii_lowercase();
    if !val_low.is_empty() {
        forbidden_terms.push(val_str.trim().to_owned());
        if contains_word_bounded_ci(&low_passage, &val_low) {
            return (true, forbidden_terms);
        }
    }
    for al in aliases {
        let al_low = al.trim().to_ascii_lowercase();
        if !al_low.is_empty() {
            forbidden_terms.push(al.trim().to_owned());
            if contains_word_bounded_ci(&low_passage, &al_low) {
                return (true, forbidden_terms);
            }
        }
    }

    // 2. Date / Year token leak check
    if claim.val_kind == VAL_KIND_DATE_ISO {
        let (year, _, _) = ClaimRec::unpack_date_iso(claim.val_a);
        let y_abs = year.unsigned_abs().to_string();
        forbidden_terms.push(y_abs.clone());
        if contains_word_bounded_ci(&low_passage, &y_abs) {
            return (true, forbidden_terms);
        }
    }

    // 3. 5%-tolerant numeric scan on passage numbers
    let target_num: Option<f64> = if claim.val_kind == VAL_KIND_QTY && claim.val_b >= 1 {
        Some((claim.val_a as f64) / (claim.val_b as f64))
    } else if claim.val_kind == lexq_core::pack::schema::VAL_KIND_INT {
        Some(claim.val_a as f64)
    } else {
        None
    };
    if let Some(tnum) = target_num
        && tnum.abs() > 0.0 {
            for raw_tok in passage.split(|c: char| !c.is_ascii_digit() && c != '.' && c != ',') {
                let cleaned: String = raw_tok.chars().filter(|&c| c != ',').collect();
                if let Ok(pnum) = cleaned.parse::<f64>() {
                    let rel = (pnum - tnum).abs() / tnum.abs();
                    if rel <= 0.05 {
                        return (true, forbidden_terms);
                    }
                }
            }
        }

    // 4. ~180 Country-Demonym table check
    for term in core::iter::once(val_str).chain(aliases.iter().map(String::as_str)) {
        for dem in related_country_demonyms(term) {
            forbidden_terms.push(dem.to_owned());
            if contains_word_bounded_ci(&low_passage, dem) {
                return (true, forbidden_terms);
            }
        }
    }

    // 5. PropertyMetaRec.trigger_keywords check (gate NotMentioned only; do not poison queried attribute name as leak term)
    if let Some(pm) = pack.property_meta(claim.prop_pid) {
        let kws = pack.str_at(pm.trigger_keywords);
        for kw in kws.split('|').map(str::trim).filter(|s| !s.is_empty()) {
            let kw_low = kw.to_ascii_lowercase();
            if contains_word_bounded_ci(&low_passage, &kw_low) {
                return (true, forbidden_terms);
            }
        }
    }

    (false, forbidden_terms)
}

fn has_any_forbidden_word(text: &str, forbidden_terms: &[String]) -> bool {
    let low = text.to_ascii_lowercase();
    forbidden_terms.iter().any(|term| {
        let tl = term.trim().to_ascii_lowercase();
        !tl.is_empty() && contains_word_bounded_ci(&low, &tl)
    })
}

fn reconstruct_passage(sents: &[&str]) -> String {
    sents.join(" ")
}

fn is_valid_minimal_span(s: &str, max_allowed: usize, passage_len: usize) -> bool {
    if s.len() < 3 || s.len() > max_allowed {
        return false;
    }
    if !s.bytes().any(|b| b.is_ascii_alphanumeric()) {
        return false;
    }
    // Keep PRM line `Span: "{s}"` safely below the 28-word cap.
    if count_words_bytes(s.as_bytes()) > 24 {
        return false;
    }
    if passage_len < 160 && count_sentences_bytes(s.as_bytes()) > 1 {
        return false;
    }
    true
}

fn minimal_span_from_sentence(sent: &str, passage_len: usize) -> Option<String> {
    let max_allowed = if passage_len < 160 {
        220.min(passage_len)
    } else {
        220.min(((passage_len as f64) * 0.44).floor() as usize)
    };
    if is_valid_minimal_span(sent, max_allowed, passage_len) {
        return Some(sent.to_owned());
    }
    if max_allowed < 12 {
        return None;
    }
    let mut cut = max_allowed.min(sent.len());
    while cut > 0 && !sent.is_char_boundary(cut) {
        cut -= 1;
    }
    let prefix = &sent[..cut];
    if let Some(comma) = prefix.rfind(',')
        && comma >= 24
    {
        let cand = prefix[..comma].trim();
        if is_valid_minimal_span(cand, max_allowed, passage_len) {
            return Some(cand.to_owned());
        }
    }
    let mut bound = cut;
    while let Some(sp) = sent[..bound].rfind(' ') {
        let cand = sent[..sp].trim();
        if is_valid_minimal_span(cand, max_allowed, passage_len) {
            return Some(cand.to_owned());
        }
        bound = sp;
        if bound < 3 {
            break;
        }
    }
    None
}

fn find_same_type_sibling<'a>(
    pack: &'a KnowledgePack,
    index: &PackGenIndex,
    target_idx: usize,
    rng: &mut SplitMix64,
) -> Option<&'a EntityRec> {
    let ents = pack.entities();
    let target = ents.get(target_idx)?;
    let key = (
        target.type_mask & COARSE_TYPE_MASK,
        target.type_mask & SUBTYPE_MASK,
    );
    let bucket = index.siblings_by_type.get(&key)?;
    if bucket.len() < 2 {
        return None;
    }
    let tgt_u32 = target_idx as u32;
    for _ in 0..16 {
        let pick = bucket[rng.gen_range_usize(bucket.len())];
        if pick != tgt_u32 {
            return ents.get(pick as usize);
        }
    }
    bucket
        .iter()
        .find(|&&id| id != tgt_u32)
        .and_then(|&id| ents.get(id as usize))
}

fn natural_prop_phrase(pid: u32, fallback: &str) -> &str {
    match pid {
        569 => "birth date",
        570 => "death date",
        571 => "founding or construction date",
        576 => "dissolution date",
        577 => "publication date",
        19 => "birthplace",
        20 => "place of death",
        27 => "citizenship",
        17 => "country",
        36 => "capital",
        131 => "city or administrative location",
        30 => "continent",
        495 => "country of origin",
        159 => "headquarters",
        1082 => "population",
        2046 => "area",
        2044 => "elevation",
        2043 => "length",
        2048 => "height",
        2067 => "mass",
        2120 => "radius",
        2146 => "orbital period",
        2233 => "semi-major axis",
        _ => fallback,
    }
}

fn natural_qa_question(ent_name: &str, pid: u32, fallback_label: &str) -> String {
    let ent_poss = possessive(ent_name);
    match pid {
        569 => format!("When was {ent_name} born?"),
        570 => format!("When did {ent_name} die?"),
        571 => format!("When was {ent_name} founded or constructed?"),
        576 => format!("When was {ent_name} dissolved?"),
        577 => format!("When was {ent_name} released or published?"),
        19 => format!("Where was {ent_name} born?"),
        20 => format!("Where did {ent_name} die?"),
        27 => format!("What country held {ent_poss} citizenship?"),
        17 => format!("In which country is {ent_name} located?"),
        36 => format!("What is the capital of {ent_name}?"),
        131 => format!("In which city or administrative region is {ent_name} located?"),
        30 => format!("On which continent is {ent_name} located?"),
        495 => format!("What is {ent_poss} country of origin?"),
        159 => format!("Where is {ent_name} headquartered?"),
        _ => {
            let ph = natural_prop_phrase(pid, fallback_label);
            format!("What is {ent_poss} {ph}?")
        }
    }
}

fn natural_claim_statement(doc_title: &str, pid: u32, fallback_label: &str, val_s: &str) -> String {
    let dot = end_dot(val_s);
    match pid {
        569 => format!("{doc_title} was born on {val_s}{dot}"),
        570 => format!("{doc_title} died on {val_s}{dot}"),
        19 => format!("{doc_title} was born in {val_s}{dot}"),
        20 => format!("{doc_title} died in {val_s}{dot}"),
        27 => format!("{doc_title} held citizenship of {val_s}{dot}"),
        17 => format!("{doc_title} is located in {val_s}{dot}"),
        131 => format!("{doc_title} is situated in {val_s}{dot}"),
        36 => format!("The capital of {doc_title} is {val_s}{dot}"),
        30 => format!("{doc_title} is located on the continent of {val_s}{dot}"),
        571 => format!("{doc_title} was founded in {val_s}{dot}"),
        576 => format!("{doc_title} was dissolved in {val_s}{dot}"),
        577 => format!("{doc_title} was published on {val_s}{dot}"),
        1082 => format!("{doc_title} has a population of {val_s}{dot}"),
        2046 => format!("{doc_title} covers an area of {val_s}{dot}"),
        2048 => format!("{doc_title} has a height of {val_s}{dot}"),
        159 => format!("{doc_title} is headquartered in {val_s}{dot}"),
        50 => format!("{doc_title} was written by {val_s}{dot}"),
        57 => format!("{doc_title} was directed by {val_s}{dot}"),
        112 => format!("{doc_title} was founded by {val_s}{dot}"),
        _ => {
            let ph = natural_prop_phrase(pid, fallback_label);
            format!("The {ph} of {doc_title} is {val_s}{dot}")
        }
    }
}

struct MutableSpanMatch {
    orig: String,
    repl: String,
    attr: String,
    aliases_a: Vec<String>,
    aliases_b: Vec<String>,
}

fn find_mutable_span_in_sentence(
    pack: &KnowledgePack,
    index: &PackGenIndex,
    passage: &str,
    sent: &str,
    linked_ent_idx: u32,
    rng: &mut SplitMix64,
) -> Option<MutableSpanMatch> {
    let ents = pack.entities();

    // 1. Try mutating a linked EntityIdx claim value appearing uniquely in both passage & sent
    if (linked_ent_idx as usize) < ents.len() {
        let main_ent = &ents[linked_ent_idx as usize];
        for c in pack.entity_claims(main_ent) {
            if c.val_kind == VAL_KIND_ENTITY_IDX {
                let target_idx = c.val_a as usize;
                let target_label = pack.str_at(ents[target_idx].label);
                if target_label.len() >= 3
                    && is_word_bounded_unique(passage, target_label).is_some()
                    && sent.contains(target_label)
                    && let Some(sib) = find_same_type_sibling(pack, index, target_idx, rng) {
                        let sib_label = pack.str_at(sib.label);
                        if sib_label != target_label && !passage.contains(sib_label) {
                            let attr = pack
                                .property_meta(c.prop_pid)
                                .map(|m| pack.str_at(m.label))
                                .unwrap_or("attribute")
                                .to_owned();
                            let aliases_a = pack
                                .entity_aliases(&ents[target_idx])
                                .iter()
                                .map(|a| pack.str_at(a.alias).to_owned())
                                .collect();
                            let aliases_b = pack
                                .entity_aliases(sib)
                                .iter()
                                .map(|a| pack.str_at(a.alias).to_owned())
                                .collect();
                            return Some(MutableSpanMatch {
                                orig: target_label.to_owned(),
                                repl: sib_label.to_owned(),
                                attr,
                                aliases_a,
                                aliases_b,
                            });
                        }
                    }
            }
        }
    }

    // 2. Try mutating a unique 4-digit year in `sent` (only if passage has zero age/duration cues!)
    if !has_age_or_duration_cue(passage) {
        for raw_tok in sent.split(|c: char| !c.is_ascii_digit()) {
            if raw_tok.len() == 4
                && let Ok(yr) = raw_tok.parse::<i32>()
                    && (1000..=2030).contains(&yr)
                        && is_word_bounded_unique(passage, raw_tok).is_some()
                    {
                        let shift = (rng.gen_range_u64(18) as i32) + 3;
                        let new_yr = if yr > 1995 { yr - shift } else { yr + shift };
                        let new_s = new_yr.to_string();
                        if !passage.contains(&new_s) {
                            return Some(MutableSpanMatch {
                                orig: raw_tok.to_owned(),
                                repl: new_s,
                                attr: "year".to_owned(),
                                aliases_a: Vec::new(),
                                aliases_b: Vec::new(),
                            });
                        }
                    }
        }
    }

    None
}

fn maybe_with_distractor_context(
    pack: &KnowledgePack,
    doc: &lexq_core::pack::schema::WikiDocRec,
    sents: &[&str],
    tier: DifficultyTier,
    rng: &mut SplitMix64,
) -> String {
    let mut passage = reconstruct_passage(sents);
    let docs = pack.wiki_docs();
    if tier >= DifficultyTier::Tier3 && docs.len() >= 8 && passage.len() < 1000 && rng.gen_bool() {
        let title_low = pack.str_at(doc.title).to_ascii_lowercase();
        let d_idx = rng.gen_range_usize(docs.len());
        let other = &docs[d_idx];
        if other.page_id != doc.page_id {
            let other_title_low = pack.str_at(other.title).to_ascii_lowercase();
            let o_sents = pack.doc_sents(other);
            if let Some(first_o) = o_sents.first() {
                let extra = pack.str_at(first_o.text).trim();
                let extra_low = extra.to_ascii_lowercase();
                if !extra.is_empty()
                    && extra.len() <= 320
                    && (title_low.is_empty() || !extra_low.contains(&title_low))
                    && (other_title_low.is_empty() || !passage.to_ascii_lowercase().contains(&other_title_low))
                {
                    passage.push(' ');
                    passage.push_str(extra);
                }
            }
        }
    }
    passage
}

struct SupportedClaimArgs<'a> {
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    template_id: u16,
    sent: &'a str,
    passage: String,
    gold_span: String,
}

fn try_build_supported_claim(
    args: SupportedClaimArgs<'_>,
    rng: &mut SplitMix64,
) -> SyntheticSample {
    let SupportedClaimArgs {
        id,
        tier,
        mode,
        template_id,
        sent,
        passage,
        gold_span,
    } = args;
    let p_lbl = pick_passage_label(rng);
    let out_fmt = rng.gen_range_usize(3);
    let mut prompt = match rng.gen_range_usize(3) {
        0 => format!(
            "{p_lbl}:\n{passage}\n\nClaim: {sent}\nClassify the claim as Supported, Refuted, or Not Mentioned and quote the minimal verbatim evidence span."
        ),
        1 => format!(
            "Evidence Grounding:\n{p_lbl}:\n{passage}\n\nStatement: {sent}\nDetermine Supported, Refuted, or Not Mentioned and cite the shortest exact span."
        ),
        _ => format!(
            "{p_lbl}:\n{passage}\n\nHypothesis: {sent}\nVerify using only the text above and quote the minimal verbatim evidence span."
        ),
    };
    if mode == GenMode::Rlvr {
        prompt.push_str(nli_rlvr_suffix(out_fmt));
    }
    let step0 = match rng.gen_range_usize(4) {
        0 => "Check: locate direct supporting statement in passage.".to_owned(),
        1 => "Check: find verbatim supporting evidence inside the passage.".to_owned(),
        2 => "Check: match claim wording directly against passage sentences.".to_owned(),
        _ => "Check: verify passage contains explicit supporting details.".to_owned(),
    };
    let steps = vec![step0, format!("Span: \"{gold_span}\"")];
    let tail = format_nli_pair(out_fmt, "Supported", &gold_span, true);
    let response = format!("{}\n{tail}", steps.join("\n"));
    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::Rag,
        domain: Domain::Rag,
        family: FamilyId::RagClaimVerify,
        difficulty_tier: tier,
        style: TraceStyle::VerifyAndCite,
        template_id,
        answer_style: AnswerStyle::Labeled,
        approx_tokens: 0,
        rule_tags: vec!["rag_claim_verify", "nli_span", "supported"],
        prompt,
        response,
        steps,
        final_answer: "Supported".to_owned(),
        verifier_spec: VerifierSpec::NliWithSpan {
            label: NliLabel::Supported,
            passage,
            gold_spans: vec![gold_span],
            max_span_chars: 220,
            max_passage_ratio: 0.45,
            forbidden_leak_terms: Vec::new(),
        },
        verified: false,
    };
    sample.recompute_approx_tokens();
    sample
}

#[allow(clippy::too_many_arguments)]
fn gen_rag_claim_verify(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    split: PackSplit,
    _answer_style: AnswerStyle,
    pack: &KnowledgePack,
    index: &PackGenIndex,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let docs = pack.wiki_docs();
    if docs.is_empty() {
        return None;
    }

    let target_mode = rng.gen_range_usize(3); // 0=Supported, 1=Refuted, 2=NotMentioned
    let use_linked = target_mode == 2 && !index.docs_with_entity.is_empty();
    let pool_len = if use_linked {
        index.docs_with_entity.len()
    } else {
        docs.len()
    };
    let probes = pool_len.min(128);
    let random_probe = pool_len > 128;
    let start = rng.gen_range_usize(pool_len);
    let mut supported_fallback: Option<SyntheticSample> = None;

    for off in 0..probes {
        let doc = if use_linked {
            let idx = if random_probe {
                index.docs_with_entity[rng.gen_range_usize(pool_len)]
            } else {
                index.docs_with_entity[(start + off) % pool_len]
            };
            &docs[idx as usize]
        } else {
            let idx = if random_probe {
                rng.gen_range_usize(pool_len)
            } else {
                (start + off) % pool_len
            };
            &docs[idx]
        };
        if !split_allows_doc(pack, doc, split) {
            continue;
        }
        let sents: Vec<&str> = pack
            .doc_sents(doc)
            .iter()
            .map(|s| pack.str_at(s.text))
            .collect();
        if sents.is_empty() {
            continue;
        }
        let passage = maybe_with_distractor_context(pack, doc, &sents, tier, rng);
        let doc_title = pack.str_at(doc.title);

        if target_mode == 2 && (doc.entity_idx as usize) < pack.entities().len() {
            // Try NotMentioned across entity claims before considering any other doc/fallback
            let ent = &pack.entities()[doc.entity_idx as usize];
            for c in pack.entity_claims(ent) {
                let Some((val_s, aliases)) = format_claim_value(pack, c) else {
                    continue;
                };
                let (leaked, forbidden) = has_not_mentioned_leak(pack, &passage, c, &val_s, &aliases);
                if leaked {
                    continue;
                }
                let pl = pack
                    .property_meta(c.prop_pid)
                    .map(|m| pack.str_at(m.label))
                    .unwrap_or("attribute");
                let claim_text = natural_claim_statement(doc_title, c.prop_pid, pl, &val_s);
                let p_lbl = pick_passage_label(rng);
                let out_fmt = rng.gen_range_usize(3);
                let mut prompt = match rng.gen_range_usize(3) {
                    0 => format!(
                        "{p_lbl}:\n{passage}\n\nClaim: {claim_text}\nClassify the claim as Supported, Refuted, or Not Mentioned based strictly on the passage."
                    ),
                    1 => format!(
                        "Grounded NLI Audit:\n{p_lbl}:\n{passage}\n\nStatement: {claim_text}\nEvaluate using only the {p_lbl} above: Supported, Refuted, or Not Mentioned."
                    ),
                    _ => format!(
                        "{p_lbl}:\n{passage}\n\nHypothesis: {claim_text}\nDetermine whether the hypothesis is Supported, Refuted, or Not Mentioned."
                    ),
                };
                if mode == GenMode::Rlvr {
                    prompt.push_str(nli_rlvr_suffix(out_fmt));
                }
                let pl_nat = natural_prop_phrase(c.prop_pid, pl);
                let step0 = match rng.gen_range_usize(3) {
                    0 => format!("Check: scan passage for any mention of {} {pl_nat}.", possessive(doc_title)),
                    1 => format!("Check: inspect the text for evidence on {} {pl_nat}.", possessive(doc_title)),
                    _ => format!("Check: verify whether the passage states {} {pl_nat}.", possessive(doc_title)),
                };
                if count_words_bytes(step0.as_bytes()) > 26 || has_any_forbidden_word(&step0, &forbidden) {
                    continue;
                }
                let step1 = "Span: NONE".to_owned();
                let steps = vec![step0, step1];
                let tail = format_nli_pair(out_fmt, "Not Mentioned", "NONE", false);
                let response = format!("{}\n{tail}", steps.join("\n"));
                let mut sample = SyntheticSample {
                    id,
                    pillar: Pillar::Rag,
                    domain: Domain::Rag,
                    family: FamilyId::RagClaimVerify,
                    difficulty_tier: tier,
                    style: TraceStyle::VerifyAndCite,
                    template_id: (doc.page_id % 100) as u16,
                    answer_style: AnswerStyle::Labeled,
                    approx_tokens: 0,
                    rule_tags: vec!["rag_claim_verify", "nli_span", "abstention"],
                    prompt,
                    response,
                    steps,
                    final_answer: "Not Mentioned".to_owned(),
                    verifier_spec: VerifierSpec::NliWithSpan {
                        label: NliLabel::NotMentioned,
                        passage,
                        gold_spans: Vec::new(),
                        max_span_chars: 220,
                        max_passage_ratio: 0.45,
                        forbidden_leak_terms: forbidden,
                    },
                    verified: false,
                };
                sample.recompute_approx_tokens();
                return Some(sample);
            }
        }

        let s_start = rng.gen_range_usize(sents.len());
        if target_mode == 1 {
            // Try all sentences in this doc for a clean Refuted mutation before moving to next doc
            for s_off in 0..sents.len() {
                let sent = sents[(s_start + s_off) % sents.len()];
                let Some(gold_span) = minimal_span_from_sentence(sent, passage.len()) else {
                    continue;
                };
                if let Some(m) =
                    find_mutable_span_in_sentence(pack, index, &passage, sent, doc.entity_idx, rng)
                    && let Some(refuted_claim) = mutate_unique_span(sent, &m.orig, &m.repl)
                {
                    let step0 = format!(
                        "Check: passage specifies {}, contradicting {}{}",
                        m.orig,
                        m.repl,
                        end_dot(&m.repl)
                    );
                    let step1 = format!("Span: \"{gold_span}\"");
                    if count_words_bytes(step0.as_bytes()) <= 26 && count_words_bytes(step1.as_bytes()) <= 26 {
                        let p_lbl = pick_passage_label(rng);
                        let out_fmt = rng.gen_range_usize(3);
                        let mut prompt = match rng.gen_range_usize(3) {
                            0 => format!(
                                "{p_lbl}:\n{passage}\n\nClaim: {refuted_claim}\nClassify the claim as Supported, Refuted, or Not Mentioned and quote the minimal verbatim evidence span."
                            ),
                            1 => format!(
                                "Fact-Check Verification:\n{p_lbl}:\n{passage}\n\nClaim: {refuted_claim}\nJudge Supported, Refuted, or Not Mentioned with minimal verbatim evidence."
                            ),
                            _ => format!(
                                "{p_lbl}:\n{passage}\n\nStatement: {refuted_claim}\nCompare strictly against the {p_lbl} and report verdict plus minimal quote."
                            ),
                        };
                        if mode == GenMode::Rlvr {
                            prompt.push_str(nli_rlvr_suffix(out_fmt));
                        }
                        let steps = vec![step0, step1];
                        let tail = format_nli_pair(out_fmt, "Refuted", &gold_span, true);
                        let response = format!("{}\n{tail}", steps.join("\n"));
                        let mut sample = SyntheticSample {
                            id,
                            pillar: Pillar::Rag,
                            domain: Domain::Rag,
                            family: FamilyId::RagClaimVerify,
                            difficulty_tier: tier,
                            style: TraceStyle::VerifyAndCite,
                            template_id: (doc.page_id % 100) as u16,
                            answer_style: AnswerStyle::Labeled,
                            approx_tokens: 0,
                            rule_tags: vec!["rag_claim_verify", "nli_span", "refuted"],
                            prompt,
                            response,
                            steps,
                            final_answer: "Refuted".to_owned(),
                            verifier_spec: VerifierSpec::NliWithSpan {
                                label: NliLabel::Refuted,
                                passage,
                                gold_spans: vec![gold_span],
                                max_span_chars: 220,
                                max_passage_ratio: 0.45,
                                forbidden_leak_terms: Vec::new(),
                            },
                            verified: false,
                        };
                        sample.recompute_approx_tokens();
                        return Some(sample);
                    }
                } else if supported_fallback.is_none() {
                    supported_fallback = Some(try_build_supported_claim(
                        SupportedClaimArgs {
                            id,
                            tier,
                            mode,
                            template_id: (doc.page_id % 100) as u16,
                            sent,
                            passage: passage.clone(),
                            gold_span,
                        },
                        rng,
                    ));
                }
            }
            continue;
        }

        let sent = sents[s_start];
        let Some(gold_span) = minimal_span_from_sentence(sent, passage.len()) else {
            continue;
        };
        if target_mode == 0 {
            return Some(try_build_supported_claim(
                SupportedClaimArgs {
                    id,
                    tier,
                    mode,
                    template_id: (doc.page_id % 100) as u16,
                    sent,
                    passage,
                    gold_span,
                },
                rng,
            ));
        } else if supported_fallback.is_none() {
            supported_fallback = Some(try_build_supported_claim(
                SupportedClaimArgs {
                    id,
                    tier,
                    mode,
                    template_id: (doc.page_id % 100) as u16,
                    sent,
                    passage,
                    gold_span,
                },
                rng,
            ));
        }
    }

    supported_fallback
}

fn find_contextual_wiki_year(
    sents: &[&str],
    passage: &str,
    title: &str,
) -> Option<(String, String)> {
    if has_age_or_duration_cue(passage) {
        return None;
    }
    let passage_low = passage.to_ascii_lowercase();
    let title_poss = possessive(title);
    const CUES: &[(&str, &str)] = &[
        ("born in ", "in what year was {T} born?"),
        ("died in ", "in what year did {T} die?"),
        ("founded in ", "in what year was {T} founded?"),
        ("established in ", "in what year was {T} established?"),
        ("formed in ", "in what year was {T} formed?"),
        ("created in ", "in what year was {T} created?"),
        ("built in ", "in what year was {T} built?"),
        ("opened in ", "in what year was {T} opened?"),
        ("completed in ", "in what year was {T} completed?"),
        ("published in ", "in what year was {T} published?"),
        ("released in ", "in what year was {T} released?"),
        ("premiered in ", "in what year did {T} premiere?"),
        ("dissolved in ", "in what year was {T} dissolved?"),
        ("launched in ", "in what year was {T} launched?"),
        ("discovered in ", "in what year was {T} discovered?"),
        ("invented in ", "in what year was {T} invented?"),
    ];

    for sent in sents {
        let s_low = sent.to_ascii_lowercase();
        for &(cue, q_tmpl) in CUES {
            if let Some(pos) = s_low.find(cue) {
                let after = sent[pos + cue.len()..].trim_start();
                let yr_tok: String = after
                    .chars()
                    .take_while(|c| c.is_ascii_digit())
                    .collect();
                if yr_tok.len() == 4
                    && let Ok(yr) = yr_tok.parse::<i32>()
                    && (1000..=2030).contains(&yr)
                    && is_word_bounded_unique(&passage_low, &yr_tok).is_some()
                {
                    let q = q_tmpl.replace("{T}", title);
                    return Some((yr_tok, q));
                }
            }
        }
    }

    let mut found_year: Option<String> = None;
    for raw_tok in passage.split(|c: char| !c.is_ascii_digit()) {
        if raw_tok.len() == 4
            && let Ok(yr) = raw_tok.parse::<i32>()
            && (1000..=2030).contains(&yr)
        {
            if found_year.as_deref() == Some(raw_tok) {
                continue;
            }
            if found_year.is_some() {
                return None;
            }
            found_year = Some(raw_tok.to_owned());
        }
    }
    found_year.map(|yr| {
        let q = format!("what year is recorded in the passage for {title_poss} timeline?");
        (yr, q)
    })
}

#[allow(clippy::too_many_arguments)]
fn gen_rag_extractive_qa_from_wiki_docs(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    split: PackSplit,
    eff_style: AnswerStyle,
    want_abstain: bool,
    pack: &KnowledgePack,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let docs = pack.wiki_docs();
    if docs.is_empty() {
        return None;
    }

    let pool_len = docs.len();
    let probes = pool_len.min(64);
    let random_probe = pool_len > 64;
    let start = rng.gen_range_usize(pool_len);

    if !want_abstain {
        for off in 0..probes {
            let d_idx = if random_probe {
                rng.gen_range_usize(pool_len)
            } else {
                (start + off) % pool_len
            };
            let doc = &docs[d_idx];
            if !split_allows_doc(pack, doc, split) {
                continue;
            }
            let title = pack.str_at(doc.title).trim();
            if title.is_empty() || count_words_bytes(title.as_bytes()) > 10 {
                continue;
            }
            let sents: Vec<&str> = pack
                .doc_sents(doc)
                .iter()
                .map(|s| pack.str_at(s.text))
                .collect();
            if sents.is_empty() {
                continue;
            }
            let passage = reconstruct_passage(&sents);
            let Some((yr_ans, qa_q)) = find_contextual_wiki_year(&sents, &passage, title) else {
                continue;
            };
            let title_poss = possessive(title);
            let step0 = format!("Check: locate {title_poss} year directly in the passage.");
            let step1 = format!("Span: exact match found ({yr_ans}).");
            if count_words_bytes(step0.as_bytes()) > 26 || count_words_bytes(step1.as_bytes()) > 26 {
                continue;
            }
            let p_lbl = pick_passage_label(rng);
            let mut prompt = match rng.gen_range_usize(3) {
                0 => format!("{p_lbl}:\n{passage}\n\nQuestion: Based strictly on the passage, {qa_q}"),
                1 => format!("Extractive QA:\n{p_lbl}:\n{passage}\n\nQuery: Using only the text above, {qa_q}"),
                _ => format!("{p_lbl}:\n{passage}\n\nAnswer cleanly from the {p_lbl}: {qa_q}"),
            };
            if mode == GenMode::Rlvr {
                prompt.push_str("\nEnd with a final line: Final answer: <exact answer>");
            }
            let steps = vec![step0, step1];
            let tail = match eff_style {
                AnswerStyle::Natural => format!("Based on the passage, the year is {yr_ans}."),
                _ => format!("Final answer: {yr_ans}"),
            };
            let mut response = steps.join("\n");
            response.push('\n');
            response.push_str(&tail);

            let mut sample = SyntheticSample {
                id,
                pillar: Pillar::Rag,
                domain: Domain::Rag,
                family: FamilyId::RagExtractiveQa,
                difficulty_tier: tier,
                style: TraceStyle::VerifyAndCite,
                template_id: (doc.page_id % 100) as u16,
                answer_style: eff_style,
                approx_tokens: 0,
                rule_tags: vec!["rag_extractive_qa", "grounded_qa", "wiki_year_qa"],
                prompt,
                response,
                steps,
                final_answer: yr_ans.clone(),
                verifier_spec: VerifierSpec::AbstentionCheck {
                    should_abstain: false,
                    expected_answer: Some(yr_ans),
                    aliases: Vec::new(),
                    abstention_phrases: Vec::new(),
                    passage,
                    forbidden_leak_terms: Vec::new(),
                },
                verified: false,
            };
            sample.recompute_approx_tokens();
            return Some(sample);
        }
    }

    const ABS_PROBES: &[(&str, &[&str])] = &[
        ("wingspan", &["wingspan", "span", "wing"]),
        ("atomic number", &["atomic number", "proton", "protons"]),
        ("orbital period", &["orbital period", "orbit", "orbits", "orbital"]),
        ("headquarters location", &["headquarters", "headquartered", "based in"]),
        ("exact population figure", &["population", "inhabitants", "residents"]),
        ("capital city", &["capital", "seat of government"]),
        ("elevation above sea level", &["elevation", "altitude", "above sea level"]),
        ("official postal code", &["postal", "zip code", "postcode"]),
    ];

    for off in 0..probes {
        let d_idx = if random_probe {
            rng.gen_range_usize(pool_len)
        } else {
            (start + off) % pool_len
        };
        let doc = &docs[d_idx];
        if !split_allows_doc(pack, doc, split) {
            continue;
        }
        let title = pack.str_at(doc.title).trim();
        if title.is_empty() || count_words_bytes(title.as_bytes()) > 10 {
            continue;
        }
        let sents: Vec<&str> = pack
            .doc_sents(doc)
            .iter()
            .map(|s| pack.str_at(s.text))
            .collect();
        if sents.is_empty() {
            continue;
        }
        let passage = reconstruct_passage(&sents);
        let pass_low = passage.to_ascii_lowercase();
        let probe_start = rng.gen_range_usize(ABS_PROBES.len());
        for p_off in 0..ABS_PROBES.len() {
            let (attr_phrase, keywords) = ABS_PROBES[(probe_start + p_off) % ABS_PROBES.len()];
            if keywords.iter().any(|kw| contains_word_bounded_ci(&pass_low, kw)) {
                continue;
            }
            let title_poss = possessive(title);
            let (ans, step1) = pick_abstention_variant(rng);
            let step0 = format!("Check: search passage for {title_poss} {attr_phrase}.");
            if count_words_bytes(step0.as_bytes()) > 26 {
                continue;
            }
            let step0_low = step0.to_ascii_lowercase();
            let safe_forbidden: Vec<String> = keywords
                .iter()
                .filter(|kw| {
                    kw.len() >= 4
                        && !contains_word_bounded_ci(&step0_low, kw)
                        && !contains_word_bounded_ci(&pass_low, kw)
                })
                .map(|kw| (*kw).to_owned())
                .collect();
            let p_lbl = pick_passage_label(rng);
            let mut prompt = format!(
                "{p_lbl}:\n{passage}\n\nQuestion: Based strictly on the passage, what is {title_poss} {attr_phrase}? If absent, abstain concisely."
            );
            if mode == GenMode::Rlvr {
                prompt.push_str("\nEnd with a final line: Final answer: <answer or Not stated in the provided text.>");
            }
            let steps = vec![step0, step1.to_owned()];
            let tail = match eff_style {
                AnswerStyle::Natural => format!("Based on the passage, the conclusion is: {ans}"),
                _ => format!("Final answer: {ans}"),
            };
            let mut response = steps.join("\n");
            response.push('\n');
            response.push_str(&tail);

            let mut sample = SyntheticSample {
                id,
                pillar: Pillar::Rag,
                domain: Domain::Rag,
                family: FamilyId::RagExtractiveQa,
                difficulty_tier: tier,
                style: TraceStyle::VerifyAndCite,
                template_id: (doc.page_id % 100) as u16,
                answer_style: eff_style,
                approx_tokens: 0,
                rule_tags: vec!["rag_extractive_qa", "abstention", "wiki_abstain"],
                prompt,
                response,
                steps,
                final_answer: ans.to_owned(),
                verifier_spec: VerifierSpec::AbstentionCheck {
                    should_abstain: true,
                    expected_answer: None,
                    aliases: Vec::new(),
                    abstention_phrases: vec![
                        "not stated in the provided text".to_owned(),
                        "not mentioned".to_owned(),
                        "cannot be determined".to_owned(),
                        "insufficient information".to_owned(),
                        "not stated".to_owned(),
                    ],
                    passage,
                    forbidden_leak_terms: safe_forbidden,
                },
                verified: false,
            };
            sample.recompute_approx_tokens();
            return Some(sample);
        }
    }

    None
}

#[allow(clippy::too_many_arguments)]
fn gen_rag_extractive_qa(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    split: PackSplit,
    answer_style: AnswerStyle,
    pack: &KnowledgePack,
    index: &PackGenIndex,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let docs = pack.wiki_docs();
    if docs.is_empty() {
        return None;
    }

    let want_abstain = rng.gen_range_usize(4) == 0; // ~25% abstention
    let eff_style = if answer_style == AnswerStyle::StrictStructured {
        AnswerStyle::Labeled
    } else {
        answer_style
    };

    if !index.docs_with_entity.is_empty() {
        let pool_len = index.docs_with_entity.len();
        let probes = pool_len.min(64);
        let random_probe = pool_len > 64;
        let start = rng.gen_range_usize(pool_len);

        for off in 0..probes {
            let d_idx = if random_probe {
                index.docs_with_entity[rng.gen_range_usize(pool_len)]
            } else {
                index.docs_with_entity[(start + off) % pool_len]
            };
            let doc = &docs[d_idx as usize];
            let ent = &pack.entities()[doc.entity_idx as usize];
            let sents: Vec<&str> = pack
                .doc_sents(doc)
                .iter()
                .map(|s| pack.str_at(s.text))
                .collect();
            if sents.is_empty() {
                continue;
            }
            let passage = reconstruct_passage(&sents);
            let ent_name = pack.str_at(ent.label);

            let claims = pack.entity_claims(ent);
            if claims.is_empty() {
                continue;
            }
            let c_start = rng.gen_range_usize(claims.len());
            for c_off in 0..claims.len() {
                let c = &claims[(c_start + c_off) % claims.len()];
                let Some((val_s, aliases)) = format_claim_value(pack, c) else {
                    continue;
                };
                let raw_pl = pack
                    .property_meta(c.prop_pid)
                    .map(|m| pack.str_at(m.label))
                    .unwrap_or("attribute");
                let pl = natural_prop_phrase(c.prop_pid, raw_pl);
                let qa_q = lowercase_first(&natural_qa_question(ent_name, c.prop_pid, raw_pl));

                if want_abstain {
                    let (leaked, forbidden) = has_not_mentioned_leak(pack, &passage, c, &val_s, &aliases);
                    if leaked {
                        continue;
                    }
                    let step0 = format!("Check: search passage for {} {pl}.", possessive(ent_name));
                    if count_words_bytes(step0.as_bytes()) > 26 || has_any_forbidden_word(&step0, &forbidden) {
                        continue;
                    }
                    let p_lbl = pick_passage_label(rng);
                    let (ans, step1) = pick_abstention_variant(rng);
                    let mut prompt = format!(
                        "{p_lbl}:\n{passage}\n\nQuestion: Based strictly on the passage, {qa_q} If omitted from the text, abstain cleanly."
                    );
                    if mode == GenMode::Rlvr {
                        prompt.push_str("\nEnd with a final line: Final answer: <answer or Not stated in the provided text.>");
                    }
                    let steps = vec![step0, step1.to_owned()];
                    let tail = match eff_style {
                        AnswerStyle::Natural => format!("Based on the passage, the conclusion is: {ans}"),
                        _ => format!("Final answer: {ans}"),
                    };
                    let mut response = steps.join("\n");
                    response.push('\n');
                    response.push_str(&tail);

                    let mut sample = SyntheticSample {
                        id,
                        pillar: Pillar::Rag,
                        domain: Domain::Rag,
                        family: FamilyId::RagExtractiveQa,
                        difficulty_tier: tier,
                        style: TraceStyle::VerifyAndCite,
                        template_id: (doc.page_id % 100) as u16,
                        answer_style: eff_style,
                        approx_tokens: 0,
                        rule_tags: vec!["rag_extractive_qa", "abstention"],
                        prompt,
                        response,
                        steps,
                        final_answer: ans.to_owned(),
                        verifier_spec: VerifierSpec::AbstentionCheck {
                            should_abstain: true,
                            expected_answer: None,
                            aliases: Vec::new(),
                            abstention_phrases: vec![
                                "not stated in the provided text".to_owned(),
                                "not mentioned".to_owned(),
                                "cannot be determined".to_owned(),
                                "insufficient information".to_owned(),
                                "not stated".to_owned(),
                            ],
                            passage,
                            forbidden_leak_terms: forbidden,
                        },
                        verified: false,
                    };
                    sample.recompute_approx_tokens();
                    return Some(sample);
                } else {
                    let verbatim = if c.val_kind == VAL_KIND_DATE_ISO {
                        let (yr, _, _) = ClaimRec::unpack_date_iso(c.val_a);
                        let y_str = if yr < 0 {
                            format!("{} BCE", -yr)
                        } else {
                            yr.to_string()
                        };
                        if contains_word_bounded_ci(&passage.to_ascii_lowercase(), &y_str.to_ascii_lowercase()) {
                            Some(y_str)
                        } else {
                            None
                        }
                    } else if contains_word_bounded_ci(
                        &passage.to_ascii_lowercase(),
                        &val_s.to_ascii_lowercase(),
                    ) {
                        Some(val_s.clone())
                    } else {
                        None
                    };

                    let Some(ans) = verbatim else {
                        continue;
                    };
                    let ans_low = ans.to_ascii_lowercase();
                    if ans_low.contains(" or ") || ans_low.contains(" / ") {
                        continue;
                    }
                    let ent_poss = possessive(ent_name);
                    let step0 = format!("Check: locate {ent_poss} {pl} directly in the passage.");
                    let step1 = format!("Span: exact match found ({ans}).");
                    if count_words_bytes(step0.as_bytes()) > 26 || count_words_bytes(step1.as_bytes()) > 26 {
                        continue;
                    }
                    let safe_style = if eff_style == AnswerStyle::Natural && ans_low.contains(" is ") {
                        AnswerStyle::Labeled
                    } else {
                        eff_style
                    };
                    let p_lbl = pick_passage_label(rng);
                    let mut prompt = match rng.gen_range_usize(3) {
                        0 => format!("{p_lbl}:\n{passage}\n\nQuestion: Based strictly on the passage, {qa_q}"),
                        1 => format!("Grounded QA:\n{p_lbl}:\n{passage}\n\nQuery: Using only the text above, {qa_q}"),
                        _ => format!("{p_lbl}:\n{passage}\n\nExtract strictly from the text: {qa_q}"),
                    };
                    if mode == GenMode::Rlvr {
                        prompt.push_str("\nEnd with a final line: Final answer: <exact answer>");
                    }
                    let steps = vec![step0, step1];
                    let tail = match safe_style {
                        AnswerStyle::Natural => {
                            format!("Based on the passage, {ent_poss} {pl} is {ans}{}", end_dot(&ans))
                        }
                        _ => format!("Final answer: {ans}"),
                    };
                    let mut response = steps.join("\n");
                    response.push('\n');
                    response.push_str(&tail);

                    let mut sample = SyntheticSample {
                        id,
                        pillar: Pillar::Rag,
                        domain: Domain::Rag,
                        family: FamilyId::RagExtractiveQa,
                        difficulty_tier: tier,
                        style: TraceStyle::VerifyAndCite,
                        template_id: (doc.page_id % 100) as u16,
                        answer_style: safe_style,
                        approx_tokens: 0,
                        rule_tags: vec!["rag_extractive_qa", "grounded_qa"],
                        prompt,
                        response,
                        steps,
                        final_answer: ans.clone(),
                        verifier_spec: VerifierSpec::AbstentionCheck {
                            should_abstain: false,
                            expected_answer: Some(ans),
                            aliases,
                            abstention_phrases: Vec::new(),
                            passage,
                            forbidden_leak_terms: Vec::new(),
                        },
                        verified: false,
                    };
                    sample.recompute_approx_tokens();
                    return Some(sample);
                }
            }
        }
    }

    gen_rag_extractive_qa_from_wiki_docs(id, tier, mode, split, eff_style, want_abstain, pack, rng)
}

#[allow(clippy::too_many_arguments)]
fn gen_rag_two_doc_conflict(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    split: PackSplit,
    _answer_style: AnswerStyle,
    pack: &KnowledgePack,
    index: &PackGenIndex,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let docs = pack.wiki_docs();
    if docs.is_empty() {
        return None;
    }

    let pool_len = docs.len();
    let probes = pool_len.min(64);
    let random_probe = pool_len > 64;
    let start = rng.gen_range_usize(pool_len);
    for off in 0..probes {
        let d_idx = if random_probe {
            rng.gen_range_usize(pool_len)
        } else {
            (start + off) % pool_len
        };
        let doc = &docs[d_idx];
        if !split_allows_doc(pack, doc, split) {
            continue;
        }
        let sents: Vec<&str> = pack
            .doc_sents(doc)
            .iter()
            .map(|s| pack.str_at(s.text))
            .collect();
        if sents.is_empty() {
            continue;
        }
        let doc_a = reconstruct_passage(&sents);
        for sent in &sents {
            if let Some(m) =
                find_mutable_span_in_sentence(pack, index, &doc_a, sent, doc.entity_idx, rng)
            {
                let MutableSpanMatch {
                    orig,
                    repl,
                    attr,
                    aliases_a,
                    aliases_b,
                } = m;
                let Some(doc_b) = mutate_unique_span(&doc_a, &orig, &repl) else {
                    continue;
                };
                let (lbl_a, lbl_b) = match rng.gen_range_usize(4) {
                    0 => ("Source A", "Source B"),
                    1 => ("Document A", "Document B"),
                    2 => ("Report A", "Report B"),
                    _ => ("Record A", "Record B"),
                };
                let use_json = rng.gen_bool();
                let mut prompt = match rng.gen_range_usize(3) {
                    0 => format!(
                        "{lbl_a}:\n{doc_a}\n\n{lbl_b}:\n{doc_b}\n\nIdentify the single conflicting attribute and the distinct values stated by {lbl_a} and {lbl_b}."
                    ),
                    1 => format!(
                        "Cross-Document Discrepancy Check:\n{lbl_a}:\n{doc_a}\n\n{lbl_b}:\n{doc_b}\n\nCompare {lbl_a} against {lbl_b} and report the conflicting attribute alongside both disagreeing values."
                    ),
                    _ => format!(
                        "{lbl_a}:\n{doc_a}\n\n{lbl_b}:\n{doc_b}\n\nThese two texts disagree on one factual field. State the conflicting attribute and what each document asserts."
                    ),
                };
                if mode == GenMode::Rlvr {
                    if use_json {
                        prompt.push_str("\nEnd with raw JSON: {\"conflict_attr\":\"<attribute>\",\"claim_a\":\"<value A>\",\"claim_b\":\"<value B>\"}");
                    } else {
                        prompt.push_str("\nEnd with lines:\nAttribute: <attribute>\nDoc A: <value>\nDoc B: <value>");
                    }
                }
                let step0 = match rng.gen_range_usize(4) {
                    0 => format!("Check: compare {lbl_a} and {lbl_b} on {attr}."),
                    1 => format!("Check: inspect `{attr}` differences between {lbl_a} and {lbl_b}."),
                    2 => format!("Check: contrast {lbl_a} vs {lbl_b} values for {attr}."),
                    _ => format!("Check: cross-check {attr} statements across {lbl_a} and {lbl_b}."),
                };
                let step1 = match rng.gen_range_usize(3) {
                    0 => format!("Check: {lbl_a} states {orig}; {lbl_b} states {repl}{}", end_dot(&repl)),
                    1 => format!("Check: {lbl_a} reports \"{orig}\", whereas {lbl_b} writes \"{repl}\"{}", end_dot(&repl)),
                    _ => format!("Check: mismatch found ({orig} in {lbl_a} vs {repl} in {lbl_b})."),
                };
                let steps = vec![step0, step1];
                let tail = if use_json {
                    let mut obj = String::from("{\"conflict_attr\":");
                    write_json_str(&mut obj, &attr);
                    obj.push_str(",\"claim_a\":");
                    write_json_str(&mut obj, &orig);
                    obj.push_str(",\"claim_b\":");
                    write_json_str(&mut obj, &repl);
                    obj.push('}');
                    obj
                } else {
                    format!("Attribute: {attr}\nDoc A: {orig}\nDoc B: {repl}")
                };
                let response = format!("{}\n{tail}", steps.join("\n"));

                let mut sample = SyntheticSample {
                    id,
                    pillar: Pillar::Rag,
                    domain: Domain::Rag,
                    family: FamilyId::RagTwoDocConflict,
                    difficulty_tier: tier,
                    style: TraceStyle::VerifyAndCite,
                    template_id: (doc.page_id % 100) as u16,
                    answer_style: AnswerStyle::Labeled,
                    approx_tokens: 0,
                    rule_tags: vec!["rag_two_doc_conflict", "two_doc_conflict"],
                    prompt,
                    response,
                    steps,
                    final_answer: format!("{attr}: {orig} vs {repl}"),
                    verifier_spec: VerifierSpec::ConflictPairCheck {
                        claim_a: orig,
                        claim_b: repl,
                        conflict_attr: attr.to_owned(),
                        doc_a,
                        doc_b,
                        allow_aliases_a: aliases_a,
                        allow_aliases_b: aliases_b,
                    },
                    verified: false,
                };
                sample.recompute_approx_tokens();
                return Some(sample);
            }
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::minimal_span_from_sentence;

    #[test]
    fn test_minimal_span_utf8_multibyte_boundary_zero_panic() {
        for pad in 216..=224 {
            let mut s = "x".repeat(pad);
            s.push('×');
            s.push_str(" additional suffix words after boundary.");
            let _ = minimal_span_from_sentence(&s, 600);
        }
    }
}

use std::collections::HashSet;

use lexq_core::units::{parse_decimal_rational, parse_unit, to_si_rational};
use lexq_core::{
    Lang, RationalQty, contains_word_bounded_folded, contains_word_bounded_str,
    count_words_bytes, fold_latin_to_ascii_lower, has_forbidden_tag, is_valid_en_text,
    is_valid_text,
};

use crate::extract::starts_with_ci_tr;
use crate::spec::{LexqErrorKind, NliLabel, PrmResult, StepScore, VerifierSpec, VerifyResult};

/// Maps Turkish checkpoint step prefixes to canonical EN checkpoint prefixes so the exact
/// same strict default-deny PRM grounding rules govern both EN and TR traces.
fn normalize_tr_step_prefix(step: &str) -> String {
    let trimmed = step.trim();
    for (tr_p, en_p) in [
        ("adım 1:", "Step 1:"),
        ("adım 2:", "Step 2:"),
        ("adım 3:", "Step 3:"),
        ("adım 4:", "Step 4:"),
        ("adım 5:", "Step 5:"),
        ("adım 6:", "Step 6:"),
        ("durum:", "State:"),
        ("kısıt:", "Constraint:"),
        ("kural:", "Rule:"),
        ("köprü:", "Bridge:"),
        ("tarih farkı:", "Date delta:"),
        ("birim:", "Unit:"),
        ("kanıt:", "Span:"),
        ("kontrol:", "Check:"),
        ("eleme:", "Eliminate:"),
        ("sıra:", "Order:"),
        ("atama:", "Assign:"),
    ] {
        if let Some(after) = starts_with_ci_tr(trimmed, tr_p) {
            return format!("{en_p}{after}");
        }
    }
    trimmed.to_owned()
}

/// Language-aware 3-Axis Process Reward Model (`Lang::En` | `Lang::Tr`).
pub fn score_lexq_steps_lang(
    steps: &[&str],
    spec: Option<&VerifierSpec>,
    lang: Lang,
) -> PrmResult {
    if lang == Lang::En {
        return score_lexq_steps(steps, spec);
    }
    for (i, s) in steps.iter().enumerate() {
        if has_forbidden_tag(s.as_bytes()) {
            return PrmResult {
                first_error_step: Some(i),
                overall_score: 0.0,
                steps: vec![soundness_fail(i, LexqErrorKind::ForbiddenTag)],
            };
        }
        if !is_valid_text(s.as_bytes(), Lang::Tr) {
            return PrmResult {
                first_error_step: Some(i),
                overall_score: 0.0,
                steps: vec![soundness_fail(i, LexqErrorKind::NonEnglishText)],
            };
        }
    }
    let normalized: Vec<String> = steps.iter().map(|s| normalize_tr_step_prefix(s)).collect();
    let refs: Vec<&str> = normalized.iter().map(String::as_str).collect();
    score_lexq_steps_inner(&refs, spec, Lang::Tr)
}

/// 3-Axis Process Reward Model (`score_lexq_steps`) (§5.5, default-deny hardened).
/// - If `steps.len() < 2`, returns `overall_score = 0.0` (never `1.0`).
/// - Rejects `<think>`, `\boxed{}`, non-EN text, empty checkpoints, and `> 28 words` lines.
/// - Repeated identical normalized checkpoints score `0.0` with `LexqErrorKind::NoProgress`.
/// - Enforces strict **default-deny** grounding against `spec`: off-pillar templates (such as
///   forged `"Check: compare Source A and Source B..."` spam on logic/math problems) fail immediately
///   with `soundness = 0.0` (`StateViolation`).
/// - First transition with `soundness < 0.5` yields strict prefix credit `idx / num_transitions`.
pub fn score_lexq_steps(steps: &[&str], spec: Option<&VerifierSpec>) -> PrmResult {
    score_lexq_steps_inner(steps, spec, Lang::En)
}

fn score_lexq_steps_inner(steps: &[&str], spec: Option<&VerifierSpec>, lang: Lang) -> PrmResult {
    if steps.len() < 2 {
        if let Some(first) = steps.first() {
            if has_forbidden_tag(first.as_bytes()) {
                return PrmResult {
                    first_error_step: Some(0),
                    overall_score: 0.0,
                    steps: vec![soundness_fail(0, LexqErrorKind::ForbiddenTag)],
                };
            }
            if !is_valid_text(first.as_bytes(), lang) {
                return PrmResult {
                    first_error_step: Some(0),
                    overall_score: 0.0,
                    steps: vec![soundness_fail(0, LexqErrorKind::NonEnglishText)],
                };
            }
        }
        return PrmResult {
            first_error_step: None,
            overall_score: 0.0,
            steps: Vec::new(),
        };
    }
    if steps.len() > 24 {
        return PrmResult {
            first_error_step: Some(0),
            overall_score: 0.0,
            steps: vec![soundness_fail(0, LexqErrorKind::FormatViolation)],
        };
    }

    let num_transitions = steps.len() - 1;
    let mut step_scores = Vec::with_capacity(num_transitions);
    let mut first_error_step: Option<usize> = None;
    let mut seen_steps: HashSet<String> = HashSet::with_capacity(steps.len());
    seen_steps.insert(normalize_ws_lower(steps[0].trim()));

    for i in 0..num_transitions {
        let prev = steps[i].trim();
        let curr = steps[i + 1].trim();
        let mut score = score_transition(i, prev, curr, spec, lang);
        let curr_norm = normalize_ws_lower(curr);
        if score.soundness >= 0.5
            && score.error_kind == LexqErrorKind::None
            && !seen_steps.insert(curr_norm)
        {
            score.progress = 0.0;
            score.error_kind = LexqErrorKind::NoProgress;
        }
        if score.soundness < 0.5 && first_error_step.is_none() {
            first_error_step = Some(i);
        }
        step_scores.push(score);
    }

    if first_error_step.is_none()
        && let Some(sp) = spec
        && !check_trace_grounded(steps, sp)
    {
        first_error_step = Some(0);
        if let Some(first) = step_scores.first_mut() {
            first.soundness = 0.0;
            first.progress = 0.0;
            first.bridgeability = 0.0;
            first.error_kind = LexqErrorKind::StateViolation;
        }
    }

    let overall_score = if let Some(err_idx) = first_error_step {
        (err_idx as f64) / (num_transitions as f64)
    } else {
        let mut sum = 0.0f64;
        for s in &step_scores {
            if s.error_kind == LexqErrorKind::NoProgress {
                sum += 0.0;
            } else {
                sum += 0.7 * s.soundness + 0.2 * s.progress + 0.1 * s.bridgeability;
            }
        }
        sum / (num_transitions as f64)
    };

    PrmResult {
        first_error_step,
        overall_score,
        steps: step_scores,
    }
}

fn soundness_fail(idx: usize, kind: LexqErrorKind) -> StepScore {
    StepScore {
        step_index: idx,
        soundness: 0.0,
        progress: 0.0,
        bridgeability: 0.0,
        error_kind: kind,
    }
}

fn score_transition(
    idx: usize,
    prev: &str,
    curr: &str,
    spec: Option<&VerifierSpec>,
    lang: Lang,
) -> StepScore {
    let _ = is_valid_en_text;
    let check_pair = if idx == 0 { [prev, curr] } else { [curr, curr] };
    for s in check_pair {
        if has_forbidden_tag(s.as_bytes()) {
            return soundness_fail(idx, LexqErrorKind::ForbiddenTag);
        }
        if !is_valid_text(s.as_bytes(), lang) {
            return soundness_fail(idx, LexqErrorKind::NonEnglishText);
        }
        if s.is_empty() {
            return soundness_fail(idx, LexqErrorKind::ParseFailure);
        }
        let wc = count_words_bytes(s.as_bytes());
        if wc > 28 {
            return soundness_fail(idx, LexqErrorKind::FormatViolation);
        }
        let s_low = s.to_ascii_lowercase();
        if starts_with_any(&s_low, &["rule:", "check:", "constraint:", "eliminate:"]) && wc < 4 {
            return soundness_fail(idx, LexqErrorKind::FormatViolation);
        }
        match spec {
            Some(sp) => {
                if let Some(err_k) = check_step_semantic_soundness(s, sp) {
                    return soundness_fail(idx, err_k);
                }
            }
            None => {
                if !has_checkpoint_prefix(s) {
                    return soundness_fail(idx, LexqErrorKind::FormatViolation);
                }
            }
        }
    }

    if normalize_ws_lower(prev) == normalize_ws_lower(curr) {
        return StepScore {
            step_index: idx,
            soundness: 1.0,
            progress: 0.0,
            bridgeability: 1.0,
            error_kind: LexqErrorKind::NoProgress,
        };
    }

    let has_known_prefix = has_checkpoint_prefix(curr);
    let curr_low = curr.to_ascii_lowercase();
    let is_atomic_summary = curr_low.starts_with("state: final")
        || curr_low.starts_with("check: witness")
        || curr_low.starts_with("state: witness");
    let (progress, bridgeability) = if has_known_prefix {
        let br = if is_atomic_summary {
            1.0
        } else {
            let delta = estimate_delta_items(prev, curr);
            if delta <= 3 {
                1.0
            } else if delta <= 5 {
                0.7
            } else {
                0.4
            }
        };
        (1.0, br)
    } else {
        (0.5, 0.5)
    };

    StepScore {
        step_index: idx,
        soundness: 1.0,
        progress,
        bridgeability,
        error_kind: LexqErrorKind::None,
    }
}

#[inline]
fn has_conflict_boilerplate(low: &str) -> bool {
    low.contains("source a")
        || low.contains("source b")
        || low.contains("doc a")
        || low.contains("doc b")
        || low.contains("kaynak a")
        || low.contains("kaynak b")
}

#[inline]
fn starts_with_any(low: &str, prefixes: &[&str]) -> bool {
    prefixes.iter().any(|p| low.starts_with(p))
}

const COMMON_STOPWORDS: &[&str] = &[
    "the", "and", "for", "that", "this", "with", "from", "were", "have", "been", "into", "over",
    "also", "than", "then", "when", "what", "where", "which", "while", "about", "after", "before",
    "their", "there", "these", "those", "would", "could", "should", "being", "under", "other",
    "passage", "supporting", "claim", "source", "sources", "states", "compare", "document",
    "between", "provided", "text", "stated", "abstain", "exact", "match", "none", "fact", "only",
    "using", "check", "scan", "search", "verify", "confirm", "read", "carefully", "locate",
    "direct", "statement", "inside", "details", "explicit", "rather", "guess", "directly",
    "mentioned", "conclusion", "evidence", "against", "wording", "sentences",
];

fn extract_meaningful_tokens(reference: &str, exclude_stop_words: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    for raw in reference.split(|c: char| !c.is_alphanumeric()) {
        if raw.is_empty() {
            continue;
        }
        let tok_low = fold_latin_to_ascii_lower(raw);
        let is_proper = raw.chars().next().is_some_and(|c| c.is_uppercase()) && tok_low.len() >= 2;
        if (tok_low.len() < 4 && !is_proper)
            || COMMON_STOPWORDS.contains(&tok_low.as_str())
            || exclude_stop_words.contains(&tok_low.as_str())
        {
            continue;
        }
        out.push(tok_low);
    }
    out
}

fn shares_content_word(step_low: &str, reference: &str, exclude_stop_words: &[&str]) -> bool {
    if reference.is_empty() {
        return false;
    }
    for tok_low in extract_meaningful_tokens(reference, exclude_stop_words) {
        if contains_word_bounded_ci(step_low, &tok_low) {
            return true;
        }
    }
    false
}

fn check_step_semantic_soundness(step: &str, spec: &VerifierSpec) -> Option<LexqErrorKind> {
    match spec {
        VerifierSpec::OrderedList {
            expected,
            allow_alias_per_slot,
            require_strict_order,
        } => check_ordered_step(step, expected, allow_alias_per_slot, *require_strict_order),
        VerifierSpec::KeyValueMap {
            expected, aliases, ..
        } => check_kv_step(step, expected, aliases),
        VerifierSpec::ExactIntOrYear { expected, .. } => check_int_delta_step(step, *expected),
        VerifierSpec::ExactQty { unit, .. } => check_unit_step(step, unit),
        VerifierSpec::ExactLabel {
            expected,
            allowed_labels,
            ..
        } => check_exact_label_step(step, expected, allowed_labels),
        VerifierSpec::ExactEntityAlias {
            canonical, aliases, ..
        } => check_entity_alias_step(step, canonical, aliases),
        VerifierSpec::StrictJsonSchema {
            required_keys,
            exact_values,
            ..
        } => check_strict_json_step(step, required_keys, exact_values.is_some()),
        VerifierSpec::ConstraintBundle {
            must_include,
            must_exclude,
            ..
        } => check_constraint_step(step, must_include, must_exclude),
        VerifierSpec::NliWithSpan {
            label,
            passage,
            forbidden_leak_terms,
            ..
        } => check_nli_step(step, *label, passage, forbidden_leak_terms),
        VerifierSpec::AbstentionCheck {
            expected_answer,
            passage,
            forbidden_leak_terms,
            should_abstain,
            ..
        } => check_abstention_step(
            step,
            *should_abstain,
            expected_answer.as_deref(),
            passage,
            forbidden_leak_terms,
        ),
        VerifierSpec::ConflictPairCheck {
            claim_a,
            claim_b,
            conflict_attr,
            doc_a,
            doc_b,
            allow_aliases_a,
            allow_aliases_b,
        } => check_conflict_step(
            step,
            claim_a,
            claim_b,
            conflict_attr,
            doc_a,
            doc_b,
            allow_aliases_a,
            allow_aliases_b,
        ),
    }
}

fn check_ordered_step(
    step: &str,
    expected: &[String],
    allow_alias_per_slot: &[Vec<String>],
    require_strict_order: bool,
) -> Option<LexqErrorKind> {
    let low = step.to_ascii_lowercase();
    if has_conflict_boilerplate(&low)
        || !starts_with_any(&low, &["constraint:", "state:", "order:", "eliminate:", "step "])
    {
        return Some(LexqErrorKind::StateViolation);
    }

    // Look for "order:" or "->" / "<" chain assertions (with or without explicit `order:` / `(...)`)
    if let Some((is_strict_chain, cs)) = extract_order_chain(step, &low) {
        let clean = cs.trim().trim_end_matches('.');
        let sep = if clean.contains("->") {
            "->"
        } else if clean.contains('<') {
            "<"
        } else {
            return Some(LexqErrorKind::StateViolation);
        };

        let items: Vec<&str> = clean
            .split(sep)
            .map(|s| s.trim().trim_matches(|c: char| matches!(c, '[' | ']' | '(' | ')')))
            .filter(|s| !s.is_empty())
            .collect();
        if items.len() < 2 {
            return Some(LexqErrorKind::StateViolation);
        }

        if order_chain_valid(&items, expected, allow_alias_per_slot, require_strict_order, !is_strict_chain) {
            return None;
        }
        return Some(LexqErrorKind::StateViolation);
    }

    // Distractor / constraint setup line must reference at least one expected entity AND a relational cue
    let mentions_expected = expected.iter().enumerate().any(|(idx, e)| {
        let e_low = fold_latin_to_ascii_lower(e);
        (!e_low.is_empty() && contains_word_bounded_ci(&low, &e_low))
            || allow_alias_per_slot.get(idx).is_some_and(|als| {
                als.iter()
                    .any(|a| contains_word_bounded_ci(&low, &fold_latin_to_ascii_lower(a)))
            })
    });
    let has_order_cue = low.contains("before")
        || low.contains("after")
        || low.contains("precede")
        || low.contains("earlier")
        || low.contains("later")
        || low.contains('<')
        || low.contains("->")
        || low.contains("order")
        || low.contains("position");
    if mentions_expected && has_order_cue {
        None
    } else {
        Some(LexqErrorKind::StateViolation)
    }
}

fn check_kv_step(
    step: &str,
    expected: &std::collections::BTreeMap<String, String>,
    aliases: &std::collections::BTreeMap<String, Vec<String>>,
) -> Option<LexqErrorKind> {
    let trimmed = step.trim().trim_end_matches('.');
    let low = trimmed.to_ascii_lowercase();
    if has_conflict_boilerplate(&low) {
        return Some(LexqErrorKind::StateViolation);
    }

    // 1. `Assign: <entity> -> <slot> (<role>)`
    if let Some(rest) = low.strip_prefix("assign:") {
        let orig_rest = trimmed[trimmed.len() - rest.len()..].trim();
        if let Some((ent_raw, rhs)) = orig_rest.split_once("->") {
            let ent = ent_raw.trim();
            if let (Some(l_par), Some(r_par)) = (rhs.find('('), rhs.rfind(')'))
                && l_par < r_par
            {
                let slot = rhs[..l_par].trim();
                let role = rhs[l_par + 1..r_par].trim();
                let combined = format!("{slot}|{role}");
                if let Some(exp) = expected.get(ent) {
                    if matches_kv_val(&combined, exp, aliases.get(ent)) {
                        return None;
                    }
                    return Some(LexqErrorKind::StateViolation);
                }
            }
        }
        return Some(LexqErrorKind::StateViolation);
    }

    if !starts_with_any(&low, &["state:", "step ", "rule:", "eliminate:", "constraint:"]) {
        // Explicit invalid assignments such as hallucinated keys stay StateViolation
        return Some(LexqErrorKind::StateViolation);
    }

    // 2. Final `State: final ...` or `State: ... k=v`
    let is_final_state = low.starts_with("state: final");
    let mut kv_hits = 0usize;
    for seg in trimmed.split([',', ';']) {
        if let Some((k_raw, v_raw)) = seg.split_once('=') {
            let key = k_raw
                .split_whitespace()
                .last()
                .unwrap_or("")
                .trim_matches(|c: char| c == ':');
            let val = v_raw.trim().trim_end_matches('.');
            if key.is_empty() || val.is_empty() {
                continue;
            }
            if let Some(exp) = expected.get(key) {
                if is_final_state && !matches_kv_val(val, exp, aliases.get(key)) {
                    return Some(LexqErrorKind::StateViolation);
                }
                if !is_final_state && !matches_any_kv_val(val, expected, aliases) {
                    return Some(LexqErrorKind::StateViolation);
                }
                kv_hits += 1;
            } else {
                // Unknown entity/key hallucinated in state trace
                return Some(LexqErrorKind::StateViolation);
            }
        }
    }
    if kv_hits > 0 {
        return None;
    }

    // 3. Domain-grounded non-`=` checkpoints in P1/P2/P3 KV tasks:
    if low.starts_with("eliminate:")
        && (low.contains("prune")
            || low.contains("pair")
            || low.contains("clue")
            || (low.contains("domain") && low.contains("sequentially")))
    {
        return None;
    }
    if low.starts_with("state: confirmed") && low.contains("verified attribute") {
        return None;
    }
    if low.starts_with("rule:")
        && (low.contains("syntactic voice") || low.contains("voice transformation"))
        && (expected.contains_key("Agent")
            || expected.contains_key("Patient")
            || expected.contains_key("Action"))
    {
        return None;
    }

    let mentions_kv_pair = expected.iter().any(|(k, v)| {
        let kl = fold_latin_to_ascii_lower(k);
        let vl = fold_latin_to_ascii_lower(v);
        let has_k = !kl.is_empty() && contains_word_bounded_ci(&low, &kl);
        let has_v = (!vl.is_empty() && contains_word_bounded_ci(&low, &vl))
            || aliases.get(k).is_some_and(|als| {
                als.iter()
                    .any(|a| contains_word_bounded_ci(&low, &fold_latin_to_ascii_lower(a)))
            });
        has_k && has_v
    });
    if mentions_kv_pair {
        None
    } else {
        Some(LexqErrorKind::StateViolation)
    }
}

fn matches_folded_ci(a: &str, b: &str) -> bool {
    if a.eq_ignore_ascii_case(b) {
        return true;
    }
    (!a.is_ascii() || !b.is_ascii())
        && fold_latin_to_ascii_lower(a) == fold_latin_to_ascii_lower(b)
}

fn matches_kv_val(got: &str, exp: &str, al_opt: Option<&Vec<String>>) -> bool {
    if matches_folded_ci(got, exp) {
        return true;
    }
    if let Some(als) = al_opt {
        return als.iter().any(|a| matches_folded_ci(got, a));
    }
    false
}

fn matches_any_kv_val(
    got: &str,
    expected: &std::collections::BTreeMap<String, String>,
    aliases: &std::collections::BTreeMap<String, Vec<String>>,
) -> bool {
    expected
        .iter()
        .any(|(k, exp)| matches_kv_val(got, exp, aliases.get(k)))
}

fn parse_binary_int_expr(expr: &str) -> Option<i64> {
    if let Some((a_s, b_s)) = expr.split_once('-') {
        let a_trim = a_s.trim();
        let b_trim = b_s.trim();
        if !a_trim.is_empty()
            && !b_trim.is_empty()
            && let (Ok(a), Ok(b)) = (a_trim.parse::<i64>(), b_trim.parse::<i64>())
        {
            return a.checked_sub(b);
        }
    }
    if let Some((a_s, b_s)) = expr.split_once('+') {
        let a_trim = a_s.trim();
        let b_trim = b_s.trim();
        if !a_trim.is_empty()
            && !b_trim.is_empty()
            && let (Ok(a), Ok(b)) = (a_trim.parse::<i64>(), b_trim.parse::<i64>())
        {
            return a.checked_add(b);
        }
    }
    None
}

fn check_int_delta_step(step: &str, expected: i64) -> Option<LexqErrorKind> {
    let low = step.to_ascii_lowercase();
    if has_conflict_boilerplate(&low)
        || !starts_with_any(&low, &["date delta:", "start:", "step ", "state:"])
    {
        return Some(LexqErrorKind::StateViolation);
    }
    if !step.bytes().any(|b| b.is_ascii_digit()) {
        return Some(LexqErrorKind::StateViolation);
    }
    if low.starts_with("date delta:") {
        // Check explicit `(A - B) = C` or `(A-B)=C` / `(A+B)=C` equation when `=` is present
        if let Some(eq_pos) = step.find('=') {
            let lhs = &step[..eq_pos];
            let rhs = step[eq_pos + 1..].trim();
            let rhs_num = rhs
                .split_whitespace()
                .next()
                .and_then(|s| s.trim_end_matches('.').parse::<i64>().ok());
            if let (Some(l_par), Some(r_par), Some(c_val)) = (lhs.rfind('('), lhs.rfind(')'), rhs_num)
                && l_par < r_par
            {
                let expr = &lhs[l_par + 1..r_par];
                if let Some(calc) = parse_binary_int_expr(expr)
                    && calc != c_val
                {
                    return Some(LexqErrorKind::StateViolation);
                }
            }
            if let Some(c_val) = rhs_num {
                if c_val != expected {
                    return Some(LexqErrorKind::ExactMismatch);
                }
                return None;
            }
            return Some(LexqErrorKind::StateViolation);
        }
        // Without `=`, allow anchor-date steps (start/end/anchor/historical) or `equals <expected>`
        let exp_str = expected.to_string();
        let is_anchor = low.contains("start")
            || low.contains("target")
            || low.contains("anchor")
            || low.contains("historical")
            || low.contains("bce")
            || low.contains("ce")
            || low.contains("başlangıç")
            || low.contains("bitiş")
            || low.contains("hedef")
            || low.contains("astronomik");
        let is_equals = low.contains("equals") && contains_word_bounded_ci(&low, &exp_str);
        if is_anchor || is_equals {
            return None;
        }
        return Some(LexqErrorKind::StateViolation);
    }
    if low.contains("year") || low.contains("date") || low.contains("span") || low.contains("age") {
        None
    } else {
        Some(LexqErrorKind::StateViolation)
    }
}

fn check_unit_step(step: &str, spec_unit: &str) -> Option<LexqErrorKind> {
    let low = step.to_ascii_lowercase();
    if has_conflict_boilerplate(&low)
        || !starts_with_any(&low, &["unit:", "start:", "step ", "state:"])
    {
        return Some(LexqErrorKind::StateViolation);
    }
    let Ok(exp_u) = parse_unit(spec_unit) else {
        return Some(LexqErrorKind::StateViolation);
    };
    if exp_u.canonical.is_empty() {
        return Some(LexqErrorKind::StateViolation);
    }

    if low.starts_with("unit:") {
        // Scan `<number> <unit>` pairs and ensure any recognized physical unit shares DimVec
        let tokens: Vec<&str> = step.split_whitespace().collect();
        let mut saw_compatible_unit = false;
        for win in tokens.windows(2) {
            let num_clean = win[0].trim_matches(|c: char| matches!(c, '(' | ')' | ','));
            if num_clean.bytes().any(|b| b.is_ascii_digit())
                && num_clean
                    .bytes()
                    .all(|b| b.is_ascii_digit() || matches!(b, b'.' | b'-' | b'/'))
            {
                let u_tok = win[1].trim_matches(|c: char| matches!(c, ')' | ',' | '.' | ';'));
                if let Ok(parsed_u) = parse_unit(u_tok)
                    && !parsed_u.canonical.is_empty()
                {
                    if parsed_u.dim != exp_u.dim {
                        return Some(LexqErrorKind::UnitMismatch);
                    }
                    saw_compatible_unit = true;
                }
            }
        }
        let spec_u_low = spec_unit.trim().to_ascii_lowercase();
        let has_unit_hint = saw_compatible_unit
            || contains_word_bounded_ci(&low, &spec_u_low)
            || contains_word_bounded_ci(&low, &exp_u.canonical.to_ascii_lowercase())
            || contains_word_bounded_ci(&low, "si")
            || low.contains("converting to")
            || low.contains("difference");
        return if has_unit_hint {
            None
        } else {
            Some(LexqErrorKind::StateViolation)
        };
    }

    if low.contains("convert")
        || low.contains("unit")
        || contains_word_bounded_ci(&low, &spec_unit.to_ascii_lowercase())
        || contains_word_bounded_ci(&low, &exp_u.canonical.to_ascii_lowercase())
        || low.contains("meter")
        || low.contains("kilogram")
        || low.contains("second")
    {
        None
    } else {
        Some(LexqErrorKind::StateViolation)
    }
}

fn check_exact_label_step(
    step: &str,
    expected: &str,
    allowed_labels: &[String],
) -> Option<LexqErrorKind> {
    let low = lexq_core::tr_to_lowercase(step);
    if has_conflict_boilerplate(&low)
        || !starts_with_any(&low, &["rule:", "state:", "constraint:", "step ", "check:"])
    {
        return Some(LexqErrorKind::StateViolation);
    }

    let exp_l = lexq_core::tr_to_lowercase(expected);
    let mentions_label = contains_word_bounded_ci(&low, &exp_l)
        || allowed_labels
            .iter()
            .any(|l| !l.is_empty() && contains_word_bounded_ci(&low, &lexq_core::tr_to_lowercase(l)));

    let has_any_allowed = |targets: &[&str]| -> bool {
        allowed_labels.iter().any(|l| {
            let ll = lexq_core::tr_to_lowercase(l.trim());
            targets.iter().any(|t| ll == *t)
        })
    };

    let cues: &[&str] = if has_any_allowed(&[
        "contradiction",
        "cannot be determined",
        "çelişki",
        "yetersiz bilgi",
    ]) {
        &[
            "clue",
            "cycle",
            "witness",
            "assignment",
            "chain",
            "before",
            "after",
            "relative to",
            "precede",
            "contradiction",
            "cannot be determined",
            "ipucu",
            "döngü",
            "tanık",
            "atama",
            "zincir",
            "önce",
            "sonra",
            "sıra",
            "çelişki",
            "yetersiz bilgi",
        ]
    } else if has_any_allowed(&[
        "entails",
        "contradicts",
        "neutral",
        "destekleniyor",
        "çürütülüyor",
        "belirtilmemiş",
    ]) {
        &[
            "taxonomy",
            "hyponym",
            "monotone",
            "subset",
            "excludes",
            "entails",
            "contradicts",
            "neutral",
            "taksonomi",
            "alt kavram",
            "üst kavram",
            "monoton",
            "alt küme",
            "dışlar",
            "destekleniyor",
            "çürütülüyor",
            "belirtilmemiş",
        ]
    } else if has_any_allowed(&["plausible", "implausible", "mantıklı", "mantıksız"]) {
        &[
            "conceptnet",
            "supersense",
            "consumption",
            "manipulation",
            "classified as",
            "plausible",
            "implausible",
            "sağduyu",
            "fiziksel",
            "özellik",
            "kullanım",
            "sınıflandırıldı",
            "mantıklı",
            "mantıksız",
        ]
    } else {
        &[
            "voice", "agent", "patient", "gloss", "definition", "syntactic", "semantic", "çatı",
            "etken", "edilgen", "özne", "nesne", "tanım", "anlam", "sözdizim", "anlamsal",
        ]
    };

    let has_domain_cue = cues.iter().any(|kw| {
        let is_bare_label = has_any_allowed(&[kw]);
        !is_bare_label && low.contains(kw)
    });
    if has_domain_cue {
        return None;
    }
    if mentions_label
        && (low.starts_with("state:")
            || low.contains("classified as")
            || low.contains("sınıflandırıldı")
            || low.contains("witness")
            || low.contains("->")
            || low.contains("exists")
            || low.contains("proven")
            || low.contains("kanıtlandı"))
    {
        None
    } else {
        Some(LexqErrorKind::StateViolation)
    }
}

fn check_trace_grounded(steps: &[&str], spec: &VerifierSpec) -> bool {
    match spec {
        VerifierSpec::OrderedList {
            expected,
            allow_alias_per_slot,
            require_strict_order,
        } => {
            if expected.len() < 2 {
                return true;
            }
            steps.iter().any(|s| {
                let low = s.to_ascii_lowercase();
                let mut matched = 0usize;
                for (idx, exp) in expected.iter().enumerate() {
                    let exp_l = fold_latin_to_ascii_lower(exp);
                    let hit = (!exp_l.is_empty() && contains_word_bounded_ci(&low, &exp_l))
                        || allow_alias_per_slot.get(idx).is_some_and(|als| {
                            als.iter()
                                .any(|a| contains_word_bounded_ci(&low, &fold_latin_to_ascii_lower(a)))
                        });
                    if hit {
                        matched += 1;
                    }
                }
                if matched < 2 {
                    return false;
                }
                if let Some((is_strict_chain, body)) = extract_order_chain(s, &low)
                    && let Some(sep) = if body.contains("->") {
                        Some("->")
                    } else if body.contains('<') {
                        Some("<")
                    } else {
                        None
                    }
                {
                    let items: Vec<&str> = body
                        .split(sep)
                        .map(|t| {
                            t.trim()
                                .trim_matches(|c: char| matches!(c, '[' | ']' | '(' | ')' | '.'))
                        })
                        .filter(|t| !t.is_empty())
                        .collect();
                    return items.len() >= 2
                        && order_chain_valid(
                            &items,
                            expected,
                            allow_alias_per_slot,
                            *require_strict_order,
                            !is_strict_chain,
                        );
                }
                low.contains("precede")
                    || low.contains("before")
                    || low.contains("after")
                    || low.contains("önce")
                    || low.contains("sonra")
            })
        }
        VerifierSpec::KeyValueMap {
            expected, aliases, ..
        } => steps.iter().any(|s| {
            let low = s.to_ascii_lowercase();
            if low.starts_with("assign:") || s.contains('=') {
                return expected.iter().any(|(k, _)| {
                    let kl = fold_latin_to_ascii_lower(k);
                    !kl.is_empty() && contains_word_bounded_ci(&low, &kl)
                });
            }
            expected.iter().any(|(k, v)| {
                let kl = fold_latin_to_ascii_lower(k);
                let vl = fold_latin_to_ascii_lower(v);
                let has_k = !kl.is_empty() && contains_word_bounded_ci(&low, &kl);
                let has_v = (!vl.is_empty() && contains_word_bounded_ci(&low, &vl))
                    || aliases.get(k).is_some_and(|als| {
                        als.iter()
                            .any(|a| contains_word_bounded_ci(&low, &fold_latin_to_ascii_lower(a)))
                    });
                has_k && has_v
            })
        }),
        VerifierSpec::ExactQty {
            expected_num,
            expected_den,
            unit,
            rel_tol_num,
            rel_tol_den,
            abs_tol_num,
            abs_tol_den,
            ..
        } => {
            let Ok(exp_u) = parse_unit(unit) else {
                return false;
            };
            let Ok(exp_si) = to_si_rational(*expected_num, *expected_den, exp_u) else {
                return false;
            };
            steps.iter().any(|s| {
                let low = s.to_ascii_lowercase();
                if !low.starts_with("unit:") {
                    return false;
                }
                let tokens: Vec<&str> = s.split_whitespace().collect();
                tokens.windows(2).any(|win| {
                    let num_clean = win[0].trim_matches(|c: char| matches!(c, '(' | ')' | ','));
                    let Ok((rn, rd)) = parse_decimal_rational(num_clean) else {
                        return false;
                    };
                    let u_tok = win[1].trim_matches(|c: char| matches!(c, ')' | ',' | '.' | ';'));
                    let Ok(pu) = parse_unit(u_tok) else {
                        return false;
                    };
                    if pu.canonical.is_empty() || pu.dim != exp_u.dim {
                        return false;
                    }
                    let Ok(step_si) = to_si_rational(rn, rd, pu) else {
                        return false;
                    };
                    let Ok(diff) = step_si.checked_sub(exp_si).and_then(RationalQty::abs) else {
                        return false;
                    };
                    if diff.num == 0 {
                        return true;
                    }
                    let abs_b = lexq_core::units::scale_only_to_si_rational(
                        *abs_tol_num as i128,
                        (*abs_tol_den).max(1) as u128,
                        exp_u,
                    )
                    .unwrap_or(RationalQty {
                        num: 0,
                        den: 1,
                        dim: exp_u.dim,
                    });
                    let rel_b = exp_si
                        .abs()
                        .and_then(|q| q.mul_scalar_ratio(*rel_tol_num as u128, (*rel_tol_den).max(1) as u128))
                        .unwrap_or(abs_b);
                    diff.le_same_dim(abs_b).unwrap_or(false)
                        || diff.le_same_dim(rel_b).unwrap_or(false)
                })
            })
        }
        VerifierSpec::ExactIntOrYear { expected, .. } => {
            let exp_str = expected.to_string();
            steps.iter().any(|s| {
                let low = s.to_ascii_lowercase();
                low.starts_with("date delta:")
                    && contains_word_bounded_ci(&low, &exp_str)
                    && (low.contains('=') || low.contains("equals"))
            })
        }
        VerifierSpec::ExactLabel { expected, .. } => {
            let exp_l = fold_latin_to_ascii_lower(expected);
            steps
                .iter()
                .any(|s| !exp_l.is_empty() && contains_word_bounded_ci(&s.to_ascii_lowercase(), &exp_l))
        }
        VerifierSpec::NliWithSpan { label, passage, .. } => {
            let p_norm = normalize_ws_lower(passage);
            if *label == NliLabel::NotMentioned {
                let has_span_none = steps.iter().any(|s| {
                    let low = s.to_ascii_lowercase();
                    low.starts_with("span:")
                        && (low.contains("none")
                            || low.trim_start_matches("span:").trim() == "yok")
                });
                if !has_span_none {
                    return false;
                }
                let has_passage_words = !extract_meaningful_tokens(passage, &[]).is_empty();
                if has_passage_words {
                    return steps
                        .iter()
                        .any(|s| shares_content_word(&s.to_ascii_lowercase(), passage, &[]));
                }
                return true;
            }
            steps.iter().any(|s| {
                let low = s.to_ascii_lowercase();
                if low.starts_with("span:")
                    && let Some(q) = extract_quoted_span(s)
                {
                    let qn = normalize_ws_lower(q);
                    return is_meaningful_span_for_passage(&qn, &p_norm) && p_norm.contains(&qn);
                }
                false
            })
        }
        VerifierSpec::AbstentionCheck {
            should_abstain,
            expected_answer,
            passage,
            ..
        } => {
            let has_passage_words = !extract_meaningful_tokens(passage, &[]).is_empty();
            let has_content = !has_passage_words
                || steps
                    .iter()
                    .any(|s| shares_content_word(&s.to_ascii_lowercase(), passage, &[]));
            if *should_abstain {
                let has_abs_cue = steps.iter().any(|s| {
                    let low = s.to_ascii_lowercase();
                    low.contains("abstain")
                        || low.contains("absent")
                        || low.contains("omits")
                        || low.contains("çekin")
                        || low.contains("belirtilmemiş")
                        || low.contains("içermiyor")
                        || low.contains("not stated")
                        || low.contains("not mentioned")
                        || low.contains("insufficient")
                        || low.contains("cannot be determined")
                });
                has_content && has_abs_cue
            } else {
                let has_ans = expected_answer.as_ref().is_some_and(|ans| {
                    let al = fold_latin_to_ascii_lower(ans);
                    steps
                        .iter()
                        .any(|s| !al.is_empty() && contains_word_bounded_ci(&s.to_ascii_lowercase(), &al))
                });
                has_content || has_ans
            }
        }
        VerifierSpec::ConstraintBundle { must_include, .. } => {
            if must_include.is_empty() {
                return true;
            }
            steps.iter().any(|s| {
                let low = s.to_ascii_lowercase();
                must_include.iter().any(|inc| {
                    !inc.is_empty()
                        && contains_word_bounded_ci(&low, &fold_latin_to_ascii_lower(inc))
                })
            })
        }
        VerifierSpec::ExactEntityAlias {
            canonical, aliases, ..
        } => steps.iter().any(|s| {
            let low = s.to_ascii_lowercase();
            (!canonical.is_empty()
                && contains_word_bounded_ci(&low, &fold_latin_to_ascii_lower(canonical)))
                || aliases.iter().any(|a| {
                    !a.is_empty() && contains_word_bounded_ci(&low, &fold_latin_to_ascii_lower(a))
                })
        }),
        VerifierSpec::StrictJsonSchema { required_keys, .. } => {
            if required_keys.is_empty() {
                return true;
            }
            steps.iter().any(|s| {
                let low = s.to_ascii_lowercase();
                required_keys.iter().any(|f| {
                    !f.name.is_empty()
                        && contains_word_bounded_ci(&low, &fold_latin_to_ascii_lower(&f.name))
                })
            })
        }
        VerifierSpec::ConflictPairCheck {
            claim_a,
            claim_b,
            allow_aliases_a,
            allow_aliases_b,
            ..
        } => {
            let ca = fold_latin_to_ascii_lower(claim_a);
            let cb = fold_latin_to_ascii_lower(claim_b);
            steps.iter().any(|s| {
                let low = s.to_ascii_lowercase();
                (!ca.is_empty() && contains_word_bounded_ci(&low, &ca))
                    || (!cb.is_empty() && contains_word_bounded_ci(&low, &cb))
                    || allow_aliases_a.iter().chain(allow_aliases_b.iter()).any(|a| {
                        !a.is_empty()
                            && contains_word_bounded_ci(&low, &fold_latin_to_ascii_lower(a))
                    })
            })
        }
    }
}

fn check_entity_alias_step(
    step: &str,
    canonical: &str,
    aliases: &[String],
) -> Option<LexqErrorKind> {
    let low = step.to_ascii_lowercase();
    if has_conflict_boilerplate(&low)
        || !starts_with_any(&low, &["bridge:", "step ", "unit:", "state:", "rule:"])
    {
        return Some(LexqErrorKind::StateViolation);
    }

    let mentions_ent = contains_word_bounded_ci(&low, &canonical.to_ascii_lowercase())
        || aliases
            .iter()
            .any(|a| !a.is_empty() && contains_word_bounded_ci(&low, &a.to_ascii_lowercase()));
    if mentions_ent {
        return None;
    }

    let has_bridge_or_lex_cue = low.contains("common si")
        || low.contains("holds the greater")
        || low.contains("definition semantics")
        || low.contains("matches the gloss")
        || low.contains("voice transformation")
        || low.contains("syntactic voice")
        || low.contains("action verb")
        || low.contains("ortak si")
        || low.contains("daha büyüktür")
        || low.contains("tanım anlamı")
        || low.contains("çatı dönüşümü")
        || ((low.starts_with("bridge:") || low.starts_with("step "))
            && (low.contains(" is ") || low.contains("->")));
    if has_bridge_or_lex_cue {
        None
    } else {
        Some(LexqErrorKind::StateViolation)
    }
}

fn check_strict_json_step(
    step: &str,
    required_keys: &[crate::spec::JsonFieldSpec],
    has_exact_values: bool,
) -> Option<LexqErrorKind> {
    let low = step.to_ascii_lowercase();
    if has_conflict_boilerplate(&low)
        || !starts_with_any(&low, &["constraint:", "rule:", "state:", "step "])
    {
        return Some(LexqErrorKind::StateViolation);
    }
    let mentions_key = required_keys
        .iter()
        .any(|f| !f.name.is_empty() && contains_word_bounded_ci(&low, &f.name.to_ascii_lowercase()));
    if mentions_key || (has_exact_values && low.contains("json")) {
        None
    } else {
        Some(LexqErrorKind::StateViolation)
    }
}

fn check_constraint_step(
    step: &str,
    must_include: &[String],
    must_exclude: &[String],
) -> Option<LexqErrorKind> {
    let low = step.to_ascii_lowercase();
    for ex in must_exclude {
        let ex_l = ex.trim().to_ascii_lowercase();
        if !ex_l.is_empty() && contains_word_bounded_ci(&low, &ex_l) {
            return Some(LexqErrorKind::ConstraintViolation);
        }
    }
    if has_conflict_boilerplate(&low) || !starts_with_any(&low, &["constraint:", "rule:", "step "]) {
        return Some(LexqErrorKind::ConstraintViolation);
    }
    let grounded = must_include
        .iter()
        .any(|inc| !inc.is_empty() && contains_word_bounded_ci(&low, &inc.to_ascii_lowercase()))
        || [
            "word", "sentence", "acrostic", "sorted", "item", "list", "punct", "include", "exclude",
        ]
        .iter()
        .any(|kw| low.contains(kw));
    if grounded {
        None
    } else {
        Some(LexqErrorKind::ConstraintViolation)
    }
}

fn check_nli_step(
    step: &str,
    label: NliLabel,
    passage: &str,
    forbidden_leak_terms: &[String],
) -> Option<LexqErrorKind> {
    let low = step.to_ascii_lowercase();
    for term in forbidden_leak_terms {
        let t = term.trim().to_ascii_lowercase();
        if !t.is_empty() && contains_word_bounded_ci(&low, &t) {
            return Some(LexqErrorKind::ParametricLeak);
        }
    }
    if has_conflict_boilerplate(&low) || !starts_with_any(&low, &["check:", "span:"]) {
        return Some(LexqErrorKind::StateViolation);
    }

    if let Some(quoted) = extract_quoted_span(step) {
        let p_norm = normalize_ws_lower(passage);
        let q_norm = normalize_ws_lower(quoted);
        if !is_meaningful_span_for_passage(&q_norm, &p_norm) || !p_norm.contains(&q_norm) {
            return Some(LexqErrorKind::SpanNotGrounded);
        }
        return None;
    }

    if low.starts_with("span:") {
        if low.contains("none") || low.trim_start_matches("span:").trim().eq_ignore_ascii_case("yok") {
            return if label == NliLabel::NotMentioned {
                None
            } else {
                Some(LexqErrorKind::SpanNotGrounded)
            };
        }
        let body = normalize_ws_lower(step["span:".len()..].trim());
        let p_norm = normalize_ws_lower(passage);
        if is_meaningful_span_for_passage(&body, &p_norm) && p_norm.contains(&body) {
            return None;
        }
        return Some(LexqErrorKind::SpanNotGrounded);
    }

    // `check:` step must reference the passage or share content tokens with it
    if low.contains("passage")
        || low.contains("supporting")
        || low.contains("contradict")
        || low.contains("metin")
        || low.contains("pasaj")
        || low.contains("destekli")
        || low.contains("çürütü")
        || low.contains("çeliş")
        || shares_content_word(&low, passage, &[])
    {
        None
    } else {
        Some(LexqErrorKind::StateViolation)
    }
}

fn check_abstention_step(
    step: &str,
    should_abstain: bool,
    expected_answer: Option<&str>,
    passage: &str,
    forbidden_leak_terms: &[String],
) -> Option<LexqErrorKind> {
    let low = step.to_ascii_lowercase();
    if should_abstain && !forbidden_leak_terms.is_empty() {
        for term in forbidden_leak_terms {
            let t = term.trim().to_ascii_lowercase();
            if !t.is_empty() && contains_word_bounded_ci(&low, &t) {
                return Some(LexqErrorKind::ParametricLeak);
            }
        }
    }
    if has_conflict_boilerplate(&low) || !starts_with_any(&low, &["check:", "span:"]) {
        return Some(LexqErrorKind::StateViolation);
    }
    if let Some(quoted) = extract_quoted_span(step) {
        let p_norm = normalize_ws_lower(passage);
        let q_norm = normalize_ws_lower(quoted);
        if q_norm.is_empty() || !p_norm.contains(&q_norm) {
            return Some(LexqErrorKind::SpanNotGrounded);
        }
        return None;
    }

    let grounded = low.contains("passage")
        || low.contains("abstain")
        || low.contains("exact match")
        || low.contains("metin")
        || low.contains("pasaj")
        || low.contains("çekin")
        || low.contains("tam eşleşme")
        || shares_content_word(&low, passage, &[])
        || expected_answer.is_some_and(|ans| contains_word_bounded_ci(&low, &ans.to_ascii_lowercase()));
    if grounded {
        None
    } else {
        Some(LexqErrorKind::StateViolation)
    }
}

#[allow(clippy::too_many_arguments)]
fn check_conflict_step(
    step: &str,
    claim_a: &str,
    claim_b: &str,
    conflict_attr: &str,
    doc_a: &str,
    doc_b: &str,
    allow_aliases_a: &[String],
    allow_aliases_b: &[String],
) -> Option<LexqErrorKind> {
    let low = step.to_ascii_lowercase();
    if !starts_with_any(&low, &["check:", "span:"]) {
        return Some(LexqErrorKind::StateViolation);
    }
    const STOP: &[&str] = &[
        "source", "sources", "states", "compare", "between", "about", "there", "their", "which",
        "where", "document", "passage",
    ];
    let attr_l = fold_latin_to_ascii_lower(conflict_attr.trim());
    let ca_l = fold_latin_to_ascii_lower(claim_a.trim());
    let cb_l = fold_latin_to_ascii_lower(claim_b.trim());

    let grounded = (!attr_l.is_empty() && contains_word_bounded_ci(&low, &attr_l))
        || (!ca_l.is_empty() && contains_word_bounded_ci(&low, &ca_l))
        || (!cb_l.is_empty() && contains_word_bounded_ci(&low, &cb_l))
        || allow_aliases_a
            .iter()
            .chain(allow_aliases_b.iter())
            .any(|a| !a.is_empty() && contains_word_bounded_ci(&low, &fold_latin_to_ascii_lower(a)))
        || shares_content_word(&low, doc_a, STOP)
        || shares_content_word(&low, doc_b, STOP);

    if grounded {
        None
    } else {
        Some(LexqErrorKind::StateViolation)
    }
}

fn extract_order_chain<'a>(step: &'a str, low: &str) -> Option<(bool, &'a str)> {
    if let Some(pos) = low.find("order:") {
        Some((true, &step[pos + "order:".len()..]))
    } else if low.starts_with("order ") {
        Some((true, &step["order ".len()..]))
    } else if let (Some(l), Some(r)) = (step.find('('), step.rfind(')'))
        && l < r
        && step[l..r].contains("->")
    {
        Some((true, &step[l + 1..r]))
    } else if step.contains("->") || step.contains('<') {
        let rhs = step.split_once(':').map_or(step, |(_, r)| r);
        Some((false, rhs))
    } else {
        None
    }
}

fn order_chain_valid(
    items: &[&str],
    expected: &[String],
    allow_alias_per_slot: &[Vec<String>],
    require_strict_order: bool,
    allow_substring_seg: bool,
) -> bool {
    let mut prev_pos: Option<usize> = None;
    let mut matched_expected = 0usize;
    for &item in items {
        let item_low = fold_latin_to_ascii_lower(item);
        let pos_opt = expected.iter().enumerate().position(|(idx, e)| {
            matches_folded_ci(item, e)
                || allow_alias_per_slot
                    .get(idx)
                    .is_some_and(|als| als.iter().any(|a| matches_folded_ci(item, a)))
                || (allow_substring_seg
                    && ({
                        let el = fold_latin_to_ascii_lower(e);
                        !el.is_empty() && contains_word_bounded_ci(&item_low, &el)
                    } || allow_alias_per_slot.get(idx).is_some_and(|als| {
                        als.iter()
                            .any(|a| contains_word_bounded_ci(&item_low, &fold_latin_to_ascii_lower(a)))
                    })))
        });
        if let Some(pos) = pos_opt {
            matched_expected += 1;
            if require_strict_order
                && let Some(pp) = prev_pos
                && pos <= pp
            {
                return false;
            }
            prev_pos = Some(pos);
        }
    }
    matched_expected >= 2
}

fn contains_word_bounded_ci(haystack_lower: &str, needle_lower: &str) -> bool {
    if contains_word_bounded_str(haystack_lower, needle_lower) {
        return true;
    }
    (!haystack_lower.is_ascii() || !needle_lower.is_ascii())
        && contains_word_bounded_folded(haystack_lower, needle_lower)
}

fn has_checkpoint_prefix(line: &str) -> bool {
    let low = line.to_ascii_lowercase();
    low.starts_with("step ")
        || low.starts_with("state:")
        || low.starts_with("constraint:")
        || low.starts_with("rule:")
        || low.starts_with("bridge:")
        || low.starts_with("date delta:")
        || low.starts_with("unit:")
        || low.starts_with("span:")
        || low.starts_with("check:")
        || low.starts_with("order:")
        || low.starts_with("eliminate:")
        || low.starts_with("assign:")
}

fn count_step_items(s: &str) -> usize {
    let eq = s.bytes().filter(|&b| b == b'=').count();
    if eq > 0 {
        eq
    } else {
        s.bytes().filter(|&b| b == b',').count()
    }
}

fn estimate_delta_items(prev: &str, curr: &str) -> usize {
    let p_items = count_step_items(prev);
    let c_items = count_step_items(curr);
    c_items.saturating_sub(p_items).max(1)
}

#[inline]
fn is_meaningful_span_for_passage(span_norm: &str, passage_norm: &str) -> bool {
    if span_norm.is_empty() {
        return false;
    }
    if passage_norm.len() >= 3 {
        span_norm.len() >= 3
            && span_norm.chars().any(char::is_alphanumeric)
            && (shares_content_word(span_norm, span_norm, &[])
                || span_norm.bytes().any(|b| b.is_ascii_digit()))
    } else {
        true
    }
}

fn extract_quoted_span(line: &str) -> Option<&str> {
    let start = line.find('"')?;
    let rest = &line[start + 1..];
    let end = rest.rfind('"')?;
    Some(&rest[..end])
}

fn normalize_ws_lower(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_ws = false;
    for ch in s.trim().chars() {
        if ch.is_ascii_whitespace() {
            if !in_ws {
                in_ws = true;
                out.push(' ');
            }
        } else {
            in_ws = false;
            out.push(ch.to_ascii_lowercase());
        }
    }
    out
}

/// GRPO Composite Reward (§5.5, hardened):
/// - `!verify.format_ok` -> `0.0`
/// - `has_real_progress = steps.len() >= 2 && step_scores.iter().any(|s| s.soundness >= 0.5 && s.progress > 0.2 && s.error_kind != NoProgress)`
/// - `outcome_ok == true` -> `0.70 + 0.30 * effective_prm`
/// - `outcome_ok == false` -> `(0.02 * effective_prm).min(0.02)`
pub fn compute_grpo_reward(
    verify: &VerifyResult,
    steps: &[&str],
    step_scores: &[StepScore],
    prm_overall_score: f64,
) -> f64 {
    if !verify.format_ok {
        return 0.0;
    }

    let has_real_progress = steps.len() >= 2
        && step_scores.iter().any(|s| {
            s.soundness >= 0.5 && s.progress > 0.2 && s.error_kind != LexqErrorKind::NoProgress
        });

    let effective_prm = if has_real_progress {
        prm_overall_score
    } else {
        0.0
    };

    if verify.outcome_ok {
        0.70 + 0.30 * effective_prm
    } else {
        (0.02 * effective_prm).min(0.02)
    }
}

/// Spec-aware GRPO reward wrapper: direct-output constraint/JSON specs
/// (`StrictJsonSchema`, `ConstraintBundle`) have no separate CoT steps (`steps.is_empty()`)
/// and earn full `1.0` when `format_ok && outcome_ok`.
pub fn compute_grpo_reward_for_spec(
    verify: &VerifyResult,
    spec: &VerifierSpec,
    steps: &[&str],
    step_scores: &[StepScore],
    prm_overall_score: f64,
) -> f64 {
    if !verify.format_ok {
        return 0.0;
    }
    if spec.is_direct_output() && verify.outcome_ok && steps.is_empty() {
        return 1.0;
    }
    compute_grpo_reward(verify, steps, step_scores, prm_overall_score)
}

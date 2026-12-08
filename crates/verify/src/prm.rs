use std::collections::HashSet;

use lexq_core::units::parse_unit;
use lexq_core::{count_words_bytes, has_forbidden_tag, is_valid_en_text};

use crate::spec::{LexqErrorKind, NliLabel, PrmResult, StepScore, VerifierSpec, VerifyResult};

/// 3-Axis Process Reward Model (`score_lexq_steps`) (§5.5, default-deny hardened).
/// - If `steps.len() < 2`, returns `overall_score = 0.0` (never `1.0`).
/// - Rejects `<think>`, `\boxed{}`, non-EN text, empty checkpoints, and `> 28 words` lines.
/// - Repeated identical normalized checkpoints score `0.0` with `LexqErrorKind::NoProgress`.
/// - Enforces strict **default-deny** grounding against `spec`: off-pillar templates (such as
///   forged `"Check: compare Source A and Source B..."` spam on logic/math problems) fail immediately
///   with `soundness = 0.0` (`StateViolation`).
/// - First transition with `soundness < 0.5` yields strict prefix credit `idx / num_transitions`.
pub fn score_lexq_steps(steps: &[&str], spec: Option<&VerifierSpec>) -> PrmResult {
    if steps.len() < 2 {
        if let Some(first) = steps.first() {
            if has_forbidden_tag(first.as_bytes()) {
                return PrmResult {
                    first_error_step: Some(0),
                    overall_score: 0.0,
                    steps: vec![soundness_fail(0, LexqErrorKind::ForbiddenTag)],
                };
            }
            if !is_valid_en_text(first.as_bytes()) {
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
        let mut score = score_transition(i, prev, curr, spec);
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
) -> StepScore {
    let check_pair = if idx == 0 { [prev, curr] } else { [curr, curr] };
    for s in check_pair {
        if has_forbidden_tag(s.as_bytes()) {
            return soundness_fail(idx, LexqErrorKind::ForbiddenTag);
        }
        if !is_valid_en_text(s.as_bytes()) {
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
}

#[inline]
fn starts_with_any(low: &str, prefixes: &[&str]) -> bool {
    prefixes.iter().any(|p| low.starts_with(p))
}

fn shares_content_word(step_low: &str, reference: &str, exclude_stop_words: &[&str]) -> bool {
    if reference.is_empty() {
        return false;
    }
    let ref_low = reference.to_ascii_lowercase();
    for raw in ref_low.split(|c: char| !c.is_ascii_alphanumeric()) {
        if raw.len() < 4 || exclude_stop_words.contains(&raw) {
            continue;
        }
        if contains_word_bounded_ci(step_low, raw) {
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

    // Look for "order:" or "->" / "<" chain assertions
    let chain_str = if let Some(pos) = low.find("order:") {
        Some(&step[pos + "order:".len()..])
    } else if low.starts_with("order ") {
        Some(&step["order ".len()..])
    } else if let (Some(l), Some(r)) = (step.find('('), step.rfind(')'))
        && l < r
        && step[l..r].contains("->")
    {
        Some(&step[l + 1..r])
    } else {
        None
    };

    if let Some(cs) = chain_str {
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

        let mut prev_pos: Option<usize> = None;
        let mut matched_expected = 0usize;
        for item in items {
            let pos_opt = expected.iter().enumerate().position(|(idx, e)| {
                e.eq_ignore_ascii_case(item)
                    || allow_alias_per_slot
                        .get(idx)
                        .is_some_and(|als| als.iter().any(|a| a.eq_ignore_ascii_case(item)))
            });
            if let Some(pos) = pos_opt {
                matched_expected += 1;
                if require_strict_order
                    && let Some(pp) = prev_pos
                    && pos <= pp
                {
                    return Some(LexqErrorKind::StateViolation);
                }
                prev_pos = Some(pos);
            }
        }
        return if matched_expected >= 2 {
            None
        } else {
            Some(LexqErrorKind::StateViolation)
        };
    }

    // Distractor / constraint setup line must reference at least one expected entity
    let mentions_expected = expected.iter().enumerate().any(|(idx, e)| {
        let e_low = e.to_ascii_lowercase();
        (!e_low.is_empty() && contains_word_bounded_ci(&low, &e_low))
            || allow_alias_per_slot.get(idx).is_some_and(|als| {
                als.iter()
                    .any(|a| contains_word_bounded_ci(&low, &a.to_ascii_lowercase()))
            })
    });
    if mentions_expected {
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
        && (low.contains("prune") || low.contains("pair") || low.contains("clue"))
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

    let mentions_kv = expected.iter().any(|(k, v)| {
        let kl = k.to_ascii_lowercase();
        let vl = v.to_ascii_lowercase();
        (!kl.is_empty() && contains_word_bounded_ci(&low, &kl))
            || (!vl.is_empty() && contains_word_bounded_ci(&low, &vl))
            || aliases.get(k).is_some_and(|als| {
                als.iter()
                    .any(|a| contains_word_bounded_ci(&low, &a.to_ascii_lowercase()))
            })
    });
    if mentions_kv {
        None
    } else {
        Some(LexqErrorKind::StateViolation)
    }
}

fn matches_kv_val(got: &str, exp: &str, al_opt: Option<&Vec<String>>) -> bool {
    if got.eq_ignore_ascii_case(exp) {
        return true;
    }
    if let Some(als) = al_opt {
        return als.iter().any(|a| got.eq_ignore_ascii_case(a));
    }
    false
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
    if let Some(rest) = low.strip_prefix("date delta:") {
        let _ = rest;
        // Check explicit `(A - B) = C` equation when present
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
                if let Some((a_s, b_s)) = expr.split_once(" - ")
                    && let (Ok(a), Ok(b)) = (a_s.trim().parse::<i64>(), b_s.trim().parse::<i64>())
                    && a - b != c_val
                {
                    return Some(LexqErrorKind::StateViolation);
                }
            }
            if let Some(c_val) = rhs_num
                && c_val != expected
            {
                return Some(LexqErrorKind::ExactMismatch);
            }
        }
        return None;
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
    let low = step.to_ascii_lowercase();
    if has_conflict_boilerplate(&low)
        || !starts_with_any(&low, &["rule:", "state:", "constraint:", "step ", "check:"])
    {
        return Some(LexqErrorKind::StateViolation);
    }

    let mentions_label = contains_word_bounded_ci(&low, &expected.to_ascii_lowercase())
        || allowed_labels
            .iter()
            .any(|l| !l.is_empty() && contains_word_bounded_ci(&low, &l.to_ascii_lowercase()));
    if mentions_label {
        return None;
    }

    let has_any_allowed = |targets: &[&str]| -> bool {
        allowed_labels.iter().any(|l| {
            let ll = l.trim().to_ascii_lowercase();
            targets.iter().any(|t| ll == *t)
        })
    };

    let cues: &[&str] = if has_any_allowed(&["contradiction", "cannot be determined"]) {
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
        ]
    } else if has_any_allowed(&["entails", "contradicts", "neutral"]) {
        &[
            "taxonomy",
            "hyponym",
            "monotone",
            "subset",
            "excludes",
            "entails",
            "contradicts",
            "neutral",
        ]
    } else if has_any_allowed(&["plausible", "implausible"]) {
        &[
            "conceptnet",
            "supersense",
            "consumption",
            "manipulation",
            "classified as",
            "plausible",
            "implausible",
        ]
    } else {
        &["voice", "agent", "patient", "gloss", "definition", "syntactic", "semantic"]
    };

    if cues.iter().any(|kw| low.contains(kw)) {
        None
    } else {
        Some(LexqErrorKind::StateViolation)
    }
}

fn check_trace_grounded(steps: &[&str], spec: &VerifierSpec) -> bool {
    match spec {
        VerifierSpec::KeyValueMap {
            expected, aliases, ..
        } => steps.iter().any(|s| {
            let low = s.to_ascii_lowercase();
            expected.iter().any(|(k, v)| {
                let kl = k.to_ascii_lowercase();
                let vl = v.to_ascii_lowercase();
                (!kl.is_empty() && contains_word_bounded_ci(&low, &kl))
                    || (!vl.is_empty() && contains_word_bounded_ci(&low, &vl))
                    || aliases.get(k).is_some_and(|als| {
                        als.iter()
                            .any(|a| contains_word_bounded_ci(&low, &a.to_ascii_lowercase()))
                    })
            })
        }),
        VerifierSpec::ExactQty { unit, .. } => {
            let Ok(exp_u) = parse_unit(unit) else {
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
                    let is_num = num_clean.bytes().any(|b| b.is_ascii_digit())
                        && num_clean
                            .bytes()
                            .all(|b| b.is_ascii_digit() || matches!(b, b'.' | b'-' | b'/'));
                    if !is_num {
                        return false;
                    }
                    let u_tok = win[1].trim_matches(|c: char| matches!(c, ')' | ',' | '.' | ';'));
                    parse_unit(u_tok).is_ok_and(|pu| !pu.canonical.is_empty() && pu.dim == exp_u.dim)
                })
            })
        }
        VerifierSpec::ExactIntOrYear { expected, .. } => {
            let exp_str = expected.to_string();
            steps.iter().any(|s| {
                let low = s.to_ascii_lowercase();
                low.starts_with("date delta:") && contains_word_bounded_ci(&low, &exp_str)
            })
        }
        VerifierSpec::NliWithSpan { label, passage, .. } => {
            let p_norm = normalize_ws_lower(passage);
            steps.iter().any(|s| {
                let low = s.to_ascii_lowercase();
                if low.starts_with("span:") {
                    if *label == NliLabel::NotMentioned {
                        return low.contains("none");
                    }
                    if let Some(q) = extract_quoted_span(s) {
                        let qn = normalize_ws_lower(q);
                        return is_meaningful_span_for_passage(&qn, &p_norm) && p_norm.contains(&qn);
                    }
                }
                shares_content_word(&low, passage, &[])
            })
        }
        VerifierSpec::AbstentionCheck {
            should_abstain,
            expected_answer,
            passage,
            ..
        } => steps.iter().any(|s| {
            let low = s.to_ascii_lowercase();
            if *should_abstain
                && (low.contains("abstain") || low.contains("absent") || low.contains("omits"))
            {
                return true;
            }
            if !*should_abstain
                && let Some(ans) = expected_answer
                && contains_word_bounded_ci(&low, &ans.to_ascii_lowercase())
            {
                return true;
            }
            shares_content_word(&low, passage, &[])
        }),
        VerifierSpec::ConstraintBundle { must_include, .. } => {
            if must_include.is_empty() {
                return true;
            }
            steps.iter().any(|s| {
                let low = s.to_ascii_lowercase();
                must_include
                    .iter()
                    .any(|inc| !inc.is_empty() && contains_word_bounded_ci(&low, &inc.to_ascii_lowercase()))
            })
        }
        VerifierSpec::ExactEntityAlias {
            canonical, aliases, ..
        } => steps.iter().any(|s| {
            let low = s.to_ascii_lowercase();
            (!canonical.is_empty() && contains_word_bounded_ci(&low, &canonical.to_ascii_lowercase()))
                || aliases
                    .iter()
                    .any(|a| !a.is_empty() && contains_word_bounded_ci(&low, &a.to_ascii_lowercase()))
        }),
        VerifierSpec::StrictJsonSchema { required_keys, .. } => {
            if required_keys.is_empty() {
                return true;
            }
            steps.iter().any(|s| {
                let low = s.to_ascii_lowercase();
                required_keys.iter().any(|f| {
                    !f.name.is_empty() && contains_word_bounded_ci(&low, &f.name.to_ascii_lowercase())
                })
            })
        }
        _ => true,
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
        || ((low.starts_with("bridge:") || low.starts_with("step ")) && low.contains(" is "));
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
        if low.contains("none") {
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
    let attr_l = conflict_attr.trim().to_ascii_lowercase();
    let ca_l = claim_a.trim().to_ascii_lowercase();
    let cb_l = claim_b.trim().to_ascii_lowercase();

    let grounded = (!attr_l.is_empty() && low.contains(&attr_l))
        || (!ca_l.is_empty() && contains_word_bounded_ci(&low, &ca_l))
        || (!cb_l.is_empty() && contains_word_bounded_ci(&low, &cb_l))
        || allow_aliases_a
            .iter()
            .chain(allow_aliases_b.iter())
            .any(|a| !a.is_empty() && contains_word_bounded_ci(&low, &a.to_ascii_lowercase()))
        || shares_content_word(&low, doc_a, STOP)
        || shares_content_word(&low, doc_b, STOP);

    if grounded {
        None
    } else {
        Some(LexqErrorKind::StateViolation)
    }
}

fn contains_word_bounded_ci(haystack_lower: &str, needle_lower: &str) -> bool {
    let h = haystack_lower.as_bytes();
    let n = needle_lower.as_bytes();
    if n.is_empty() || h.len() < n.len() {
        return false;
    }
    for i in 0..=h.len() - n.len() {
        if &h[i..i + n.len()] == n {
            let left_ok = i == 0 || !h[i - 1].is_ascii_alphanumeric();
            let right_ok = i + n.len() == h.len() || !h[i + n.len()].is_ascii_alphanumeric();
            if left_ok && right_ok {
                return true;
            }
        }
    }
    false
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
        span_norm.len() >= 3 && span_norm.bytes().any(|b| b.is_ascii_alphanumeric())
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

use lexq_core::units::parse_unit;
use lexq_core::{count_words_bytes, has_forbidden_tag, is_valid_en_text};

use crate::spec::{LexqErrorKind, PrmResult, StepScore, VerifierSpec, VerifyResult};

/// 3-Axis Process Reward Model (`score_lexq_steps`) (§5.5).
/// - If `steps.len() < 2`, returns `overall_score = 0.0` (never `1.0`).
/// - Rejects `<think>`, `\boxed{}`, non-EN text, empty checkpoints, and `> 28 words` lines.
/// - Repeated identical normalized checkpoints score `0.0` with `LexqErrorKind::NoProgress`.
/// - Verifies pillar-specific semantic soundness across P1 (`Order:`/`Assign:`/`State:`),
///   P3 (`Date delta:`/`Unit:`), and P4 (`Span:`/`Check:`/`ParametricLeak`).
/// - First transition with `soundness < 0.5` yields strict prefix credit `idx / num_transitions`.
pub fn score_lexq_steps(steps: &[&str], spec: Option<&VerifierSpec>) -> PrmResult {
    if steps.len() < 2 {
        return PrmResult {
            first_error_step: None,
            overall_score: 0.0,
            steps: Vec::new(),
        };
    }

    let num_transitions = steps.len() - 1;
    let mut step_scores = Vec::with_capacity(num_transitions);
    let mut first_error_step: Option<usize> = None;

    for i in 0..num_transitions {
        let prev = steps[i].trim();
        let curr = steps[i + 1].trim();
        let score = score_transition(i, prev, curr, spec);
        if score.soundness < 0.5 && first_error_step.is_none() {
            first_error_step = Some(i);
        }
        step_scores.push(score);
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
        if count_words_bytes(s.as_bytes()) > 28 {
            return soundness_fail(idx, LexqErrorKind::FormatViolation);
        }
        if let Some(sp) = spec
            && let Some(err_k) = check_step_semantic_soundness(s, sp)
        {
            return soundness_fail(idx, err_k);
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
        (0.8, 0.8)
    };

    StepScore {
        step_index: idx,
        soundness: 1.0,
        progress,
        bridgeability,
        error_kind: LexqErrorKind::None,
    }
}

fn check_step_semantic_soundness(step: &str, spec: &VerifierSpec) -> Option<LexqErrorKind> {
    match spec {
        VerifierSpec::OrderedList {
            expected,
            require_strict_order: true,
            ..
        } => check_ordered_step(step, expected),
        VerifierSpec::KeyValueMap {
            expected, aliases, ..
        } => check_kv_step(step, expected, aliases),
        VerifierSpec::ExactIntOrYear { expected, .. } => check_int_delta_step(step, *expected),
        VerifierSpec::ExactQty { unit, .. } => check_unit_step(step, unit),
        VerifierSpec::NliWithSpan {
            passage,
            forbidden_leak_terms,
            ..
        } => check_nli_or_abstention_step(step, passage, forbidden_leak_terms, true),
        VerifierSpec::AbstentionCheck {
            should_abstain,
            passage,
            forbidden_leak_terms,
            ..
        } => check_nli_or_abstention_step(step, passage, forbidden_leak_terms, *should_abstain),
        _ => None,
    }
}

fn check_ordered_step(step: &str, expected: &[String]) -> Option<LexqErrorKind> {
    let low = step.to_ascii_lowercase();
    // Look for "order:" or "->" chain assertions
    let chain_str = if let Some(pos) = low.find("order:") {
        &step[pos + "order:".len()..]
    } else if low.starts_with("order ") {
        &step["order ".len()..]
    } else if let (Some(l), Some(r)) = (step.find('('), step.rfind(')'))
        && l < r
        && step[l..r].contains("->")
    {
        &step[l + 1..r]
    } else {
        return None;
    };

    let clean = chain_str.trim().trim_end_matches('.');
    let sep = if clean.contains("->") {
        "->"
    } else if clean.contains('<') {
        "<"
    } else {
        return None;
    };

    let items: Vec<&str> = clean
        .split(sep)
        .map(|s| s.trim().trim_matches(|c: char| matches!(c, '[' | ']' | '(' | ')')))
        .filter(|s| !s.is_empty())
        .collect();
    if items.len() < 2 {
        return None;
    }

    let mut prev_pos: Option<usize> = None;
    for item in items {
        if let Some(pos) = expected.iter().position(|e| e.eq_ignore_ascii_case(item)) {
            if let Some(pp) = prev_pos
                && pos <= pp
            {
                return Some(LexqErrorKind::StateViolation);
            }
            prev_pos = Some(pos);
        }
    }
    None
}

fn check_kv_step(
    step: &str,
    expected: &std::collections::BTreeMap<String, String>,
    aliases: &std::collections::BTreeMap<String, Vec<String>>,
) -> Option<LexqErrorKind> {
    let trimmed = step.trim().trim_end_matches('.');
    let low = trimmed.to_ascii_lowercase();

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
                    if !matches_kv_val(&combined, exp, aliases.get(ent)) {
                        return Some(LexqErrorKind::StateViolation);
                    }
                } else {
                    return Some(LexqErrorKind::StateViolation);
                }
            }
        }
        return None;
    }

    // 2. Final `State: final ...` or `State: ... k=v`
    let is_final_state = low.starts_with("state: final");
    for seg in trimmed.split([',', ';']) {
        if let Some((k_raw, v_raw)) = seg.split_once('=') {
            // Take last whitespace-delimited token before '=' as key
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
            } else {
                // Unknown entity/key hallucinated in state trace
                return Some(LexqErrorKind::StateViolation);
            }
        }
    }
    None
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
    if !low.starts_with("date delta:") {
        return None;
    }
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
    None
}

fn check_unit_step(step: &str, spec_unit: &str) -> Option<LexqErrorKind> {
    let low = step.to_ascii_lowercase();
    if !low.starts_with("unit:") {
        return None;
    }
    let Ok(exp_u) = parse_unit(spec_unit) else {
        return None;
    };
    if exp_u.canonical.is_empty() {
        return None;
    }
    // Scan `<number> <unit>` pairs and ensure any recognized physical unit shares DimVec
    let tokens: Vec<&str> = step.split_whitespace().collect();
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
                && parsed_u.dim != exp_u.dim
            {
                return Some(LexqErrorKind::UnitMismatch);
            }
        }
    }
    None
}

fn check_nli_or_abstention_step(
    step: &str,
    passage: &str,
    forbidden_leak_terms: &[String],
    check_leaks: bool,
) -> Option<LexqErrorKind> {
    if check_leaks && !forbidden_leak_terms.is_empty() {
        let low = step.to_ascii_lowercase();
        for term in forbidden_leak_terms {
            let t = term.trim().to_ascii_lowercase();
            if !t.is_empty() && contains_word_bounded_ci(&low, &t) {
                return Some(LexqErrorKind::ParametricLeak);
            }
        }
    }
    if !passage.is_empty()
        && let Some(quoted) = extract_quoted_span(step)
    {
        let p_norm = normalize_ws_lower(passage);
        let q_norm = normalize_ws_lower(quoted);
        if !q_norm.is_empty() && !p_norm.contains(&q_norm) {
            return Some(LexqErrorKind::SpanNotGrounded);
        }
    }
    None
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

fn extract_quoted_span(line: &str) -> Option<&str> {
    let start = line.find('"')?;
    let rest = &line[start + 1..];
    let end = rest.find('"')?;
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

/// GRPO Composite Reward (§5.5):
/// - `!verify.format_ok` -> `0.0`
/// - `has_real_progress = steps.len() >= 2 && step_scores.iter().any(|s| s.soundness >= 0.5 && s.progress > 0.2 && s.error_kind != NoProgress)`
/// - `outcome_ok == true` -> `0.70 + 0.30 * effective_prm`
/// - `outcome_ok == false` -> `(0.20 * effective_prm).min(0.15)`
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
        (0.20 * effective_prm).min(0.15)
    }
}

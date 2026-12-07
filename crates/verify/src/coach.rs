use core::fmt::Write as _;

use lexq_core::{count_words_bytes, has_forbidden_tag, is_valid_en_text};

use crate::json::write_json_str;
use crate::prm::score_lexq_steps;
use crate::spec::{JsonExpectedVal, LexqErrorKind, VerifierSpec};
use crate::verify::{VerifyScratch, verify_with_steps};

pub const MAX_COACH_WORDS: usize = 35;

#[derive(Debug, Clone, PartialEq)]
pub struct CoachHint {
    pub needs_coaching: bool,
    pub error_kind: LexqErrorKind,
    pub first_error_step: Option<usize>,
    pub diagnosis: String,
    pub rule_tip: String,
    pub coach_prompt: String,
    pub answer_leaked: bool,
}

impl CoachHint {
    pub fn to_json_string(&self) -> String {
        let mut out = String::with_capacity(256);
        out.push_str("{\"needs_coaching\":");
        let _ = write!(out, "{}", self.needs_coaching);
        out.push_str(",\"error_kind\":");
        write_json_str(&mut out, self.error_kind.as_str());
        out.push_str(",\"first_error_step\":");
        match self.first_error_step {
            Some(idx) => {
                let _ = write!(out, "{idx}");
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"diagnosis\":");
        write_json_str(&mut out, &self.diagnosis);
        out.push_str(",\"rule_tip\":");
        write_json_str(&mut out, &self.rule_tip);
        out.push_str(",\"coach_prompt\":");
        write_json_str(&mut out, &self.coach_prompt);
        let _ = write!(out, ",\"answer_leaked\":{}}}", self.answer_leaked);
        out
    }
}

/// Shared RLVR "Remediation + Mastery Exam (Etut Sinavi)" reward contract.
/// Guarantee: clean first-try solve (`+1.00`) strictly dominates any tutor-assisted episode (`<= +0.85`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TutorRewardConfig {
    pub clean_first_try_reward: f64,
    pub first_try_fail_penalty: f64,
    pub tutor_fix_round1_reward: f64,
    pub tutor_fix_round2_reward: f64,
    pub tutor_fix_fail_penalty: f64,
    pub drill_pass_reward: f64,
    pub drill_fail_penalty: f64,
    pub drill_bonus_cap: f64,
    pub max_remediation_rounds: u8,
}

impl Default for TutorRewardConfig {
    fn default() -> Self {
        Self {
            clean_first_try_reward: 1.00,
            first_try_fail_penalty: -0.25,
            tutor_fix_round1_reward: 0.75,
            tutor_fix_round2_reward: 0.50,
            tutor_fix_fail_penalty: -0.50,
            drill_pass_reward: 0.05,
            drill_fail_penalty: -0.10,
            drill_bonus_cap: 0.35,
            max_remediation_rounds: 2,
        }
    }
}

#[inline]
pub fn per_drill_pass_bonus(cfg: &TutorRewardConfig, drill_count: usize) -> f64 {
    let denom = drill_count.max(1) as f64;
    cfg.drill_pass_reward.min(cfg.drill_bonus_cap / denom)
}

#[inline]
pub fn compute_drill_step_reward(cfg: &TutorRewardConfig, passed: bool, drill_count: usize) -> f64 {
    if passed {
        per_drill_pass_bonus(cfg, drill_count)
    } else {
        cfg.drill_fail_penalty
    }
}

#[inline]
pub fn tutor_fix_reward_for_round(cfg: &TutorRewardConfig, round: u8) -> f64 {
    if round <= 1 {
        cfg.tutor_fix_round1_reward
    } else {
        cfg.tutor_fix_round2_reward
    }
}

#[inline]
pub fn compute_episode_reward(
    cfg: &TutorRewardConfig,
    clean_first_try: bool,
    raw_sum: f64,
) -> f64 {
    if clean_first_try {
        return cfg.clean_first_try_reward;
    }
    let tutor_ceiling = (cfg.clean_first_try_reward - 0.05)
        .min(cfg.first_try_fail_penalty + cfg.tutor_fix_round1_reward + cfg.drill_bonus_cap);
    raw_sum.min(tutor_ceiling)
}

/// Zero-LLM-teacher deterministic Diagnostic Tutor (`diagnose_and_coach`):
/// - Runs verifier + 3-axis PRM to isolate exact `(error_kind, first_error_step)`.
/// - Emits a concise (`<= 35 words`, `0-KV` DeltaNet friendly) diagnosis + rule hint.
/// - Enforces strict zero-answer-leak scrubbing (`answer_leaked == false`).
pub fn diagnose_and_coach(
    response: &str,
    steps: Option<&[&str]>,
    spec: &VerifierSpec,
) -> CoachHint {
    let mut scratch = VerifyScratch::new();
    let vr = verify_with_steps(response.as_bytes(), steps, spec, &mut scratch);
    let prm_opt = steps
        .filter(|st| st.len() >= 2)
        .map(|st| score_lexq_steps(st, Some(spec)));

    let first_error_step = vr
        .first_error_step
        .or_else(|| prm_opt.as_ref().and_then(|p| p.first_error_step));
    let prm_ok = prm_opt
        .as_ref()
        .is_none_or(|p| p.first_error_step.is_none() && p.overall_score >= 0.5);

    if vr.outcome_ok && vr.format_ok && prm_ok {
        return CoachHint {
            needs_coaching: false,
            error_kind: LexqErrorKind::None,
            first_error_step: None,
            diagnosis: String::new(),
            rule_tip: String::new(),
            coach_prompt: String::new(),
            answer_leaked: false,
        };
    }

    let step_err_kind = prm_opt.as_ref().and_then(|p| {
        p.first_error_step
            .and_then(|idx| p.steps.get(idx).map(|s| s.error_kind))
            .filter(|&k| k != LexqErrorKind::None)
    });

    let err_kind = if has_forbidden_tag(response.as_bytes()) {
        LexqErrorKind::ForbiddenTag
    } else if !is_valid_en_text(response.as_bytes()) {
        LexqErrorKind::NonEnglishText
    } else if let Some(sk) = step_err_kind
        && (vr.outcome_ok || matches!(vr.error_kind, LexqErrorKind::None))
    {
        sk
    } else if vr.error_kind != LexqErrorKind::None {
        vr.error_kind
    } else {
        step_err_kind.unwrap_or(LexqErrorKind::FormatViolation)
    };

    let (mut diagnosis, mut rule_tip) = build_raw_guidance(err_kind, first_error_step, spec);
    let sensitive = collect_sensitive_answers(spec);

    if contains_any_sensitive(&diagnosis, &sensitive)
        || contains_any_sensitive(&rule_tip, &sensitive)
    {
        let (safe_d, safe_t) = safe_fallback_guidance(err_kind);
        diagnosis = safe_d.to_owned();
        rule_tip = safe_t.to_owned();
    }

    let mut coach_prompt = clamp_words(&format!("{diagnosis} {rule_tip}"), MAX_COACH_WORDS);
    if contains_any_sensitive(&coach_prompt, &sensitive) {
        let (safe_d, safe_t) = safe_fallback_guidance(err_kind);
        diagnosis = safe_d.to_owned();
        rule_tip = safe_t.to_owned();
        coach_prompt = clamp_words(&format!("{diagnosis} {rule_tip}"), MAX_COACH_WORDS);
    }

    // Never emit <think> or \boxed{} in coaching output
    if has_forbidden_tag(coach_prompt.as_bytes()) {
        coach_prompt = "Revise the failed step using plain English checkpoints and check the requested format.".to_owned();
    }

    let answer_leaked = contains_any_sensitive(&diagnosis, &sensitive)
        || contains_any_sensitive(&rule_tip, &sensitive)
        || contains_any_sensitive(&coach_prompt, &sensitive);

    CoachHint {
        needs_coaching: true,
        error_kind: err_kind,
        first_error_step,
        diagnosis,
        rule_tip,
        coach_prompt,
        answer_leaked,
    }
}

fn step_prefix(first_error_step: Option<usize>) -> String {
    match first_error_step {
        Some(idx) => format!("At step {}:", idx + 1),
        None => "Reasoning check:".to_owned(),
    }
}

fn build_raw_guidance(
    err_kind: LexqErrorKind,
    first_error_step: Option<usize>,
    spec: &VerifierSpec,
) -> (String, String) {
    let sp = step_prefix(first_error_step);
    match err_kind {
        LexqErrorKind::ForbiddenTag => (
            "Forbidden markup tag detected.".to_owned(),
            "Remove think tags and boxed formatting; reply directly with concise checkpoints and final answer.".to_owned(),
        ),
        LexqErrorKind::NonEnglishText => (
            "Invalid or non-English characters detected.".to_owned(),
            "Write strictly in clean English ASCII text without special symbols or corruption.".to_owned(),
        ),
        LexqErrorKind::ParseFailure => (
            "Final answer could not be parsed cleanly.".to_owned(),
            match spec {
                VerifierSpec::StrictJsonSchema { .. } => {
                    "Emit a single raw JSON object with no code fences or prose.".to_owned()
                }
                VerifierSpec::KeyValueMap { .. } => {
                    "End cleanly with 'Final answer: key=value, ...' matching requested keys.".to_owned()
                }
                _ => "End cleanly with 'Final answer: <answer>' using exact unambiguous phrasing.".to_owned(),
            },
        ),
        LexqErrorKind::FormatViolation => (
            "Output formatting rule violated.".to_owned(),
            match spec {
                VerifierSpec::StrictJsonSchema { .. } => {
                    "Output plain JSON without markdown backticks, keeping each reasoning line brief.".to_owned()
                }
                _ => "Keep checkpoints under 28 words and follow the exact requested ending format.".to_owned(),
            },
        ),
        LexqErrorKind::ExactMismatch | LexqErrorKind::AliasMismatch => (
            format!("{sp} final value or label mismatches the problem constraints."),
            match spec {
                VerifierSpec::ExactIntOrYear { .. } => {
                    "Recompute the integer difference step by step, verifying signs and dates carefully.".to_owned()
                }
                VerifierSpec::ExactLabel { allowed_labels, .. } if !allowed_labels.is_empty() => {
                    format!(
                        "Re-check quantifier direction or evidence rules, then select one valid label ({}).",
                        allowed_labels.join(" / ")
                    )
                }
                _ => "Re-verify each clue or relation against the source text before giving the final answer.".to_owned(),
            },
        ),
        LexqErrorKind::OrderMismatch => (
            format!("{sp} sequence violates at least one ordering constraint."),
            "Check each transitive relation pair and rebuild the linear Order chain from position 1.".to_owned(),
        ),
        LexqErrorKind::SchemaViolation => {
            if let VerifierSpec::StrictJsonSchema { required_keys, .. } = spec {
                let key_names: Vec<&str> = required_keys.iter().map(|k| k.name.as_str()).collect();
                (
                    format!("JSON schema mismatch for keys ({}).", key_names.join(", ")),
                    "Include every required key with its exact value type, bounds, and no extra keys.".to_owned(),
                )
            } else {
                (
                    "Structured mapping or schema rule failed.".to_owned(),
                    "Ensure all required keys and value types match the specification.".to_owned(),
                )
            }
        }
        LexqErrorKind::ConstraintViolation => {
            if let VerifierSpec::ConstraintBundle {
                min_words,
                max_words,
                exact_sentences,
                exact_items,
                require_acrostic,
                require_sorted,
                ending_punct,
                ..
            } = spec
            {
                let mut parts = Vec::new();
                if let Some(n) = exact_items {
                    parts.push(format!("exact {n} numbered items"));
                }
                if let (Some(mn), Some(mx)) = (min_words, max_words) {
                    if mn == mx {
                        parts.push(format!("exactly {mn} words"));
                    } else {
                        parts.push(format!("{mn} to {mx} words"));
                    }
                }
                if let Some(es) = exact_sentences {
                    parts.push(format!("{es} sentences"));
                }
                if require_acrostic.is_some() {
                    parts.push("acrostic initial letters".to_owned());
                }
                if *require_sorted {
                    parts.push("alphabetical order".to_owned());
                }
                if let Some(ep) = ending_punct {
                    parts.push(format!("ending '{ep}'"));
                }
                let detail = if parts.is_empty() {
                    "word, count, and inclusion rules".to_owned()
                } else {
                    parts.join(", ")
                };
                (
                    format!("Constraint violated ({detail})."),
                    "Audit item/word counts, required terms, banned terms, and ordering strictly before submitting.".to_owned(),
                )
            } else {
                (
                    "Formatting constraint violated.".to_owned(),
                    "Check word count, sentence count, required terms, and forbidden terms.".to_owned(),
                )
            }
        }
        LexqErrorKind::UnitMismatch => {
            if let VerifierSpec::ExactQty { unit, .. } = spec
                && !unit.is_empty()
            {
                return (
                    format!("{sp} physical unit or quantity does not match '{unit}'."),
                    format!("Convert operands to a compatible SI dimension targeting '{unit}' and verify arithmetic."),
                );
            }
            (
                format!("{sp} unit dimension mismatch."),
                "Normalize quantities to compatible physical units before subtracting or comparing.".to_owned(),
            )
        }
        LexqErrorKind::SpanNotGrounded => (
            "Cited Span is not a verbatim substring of the passage.".to_owned(),
            "Copy a contiguous exact quote directly from the passage, or 'NONE' if absent.".to_owned(),
        ),
        LexqErrorKind::SpanTooLong => (
            "Cited Span is too long.".to_owned(),
            "Quote only the minimal supporting clause directly from the passage.".to_owned(),
        ),
        LexqErrorKind::ParametricLeak => (
            format!("{sp} external knowledge leaked beyond the given passage."),
            "Ignore outside memory; rely strictly on facts explicitly stated in the passage or abstain.".to_owned(),
        ),
        LexqErrorKind::ConflictPairMismatch => (
            "Conflicting attribute or source values do not match Doc A vs Doc B.".to_owned(),
            "Identify the single mutated attribute and report Source A and Source B verbatim.".to_owned(),
        ),
        LexqErrorKind::NoProgress => (
            format!("{sp} checkpoint repeated without advancing state."),
            "Advance at least one new assignment, ordering step, or derivation per line.".to_owned(),
        ),
        LexqErrorKind::StateViolation => (
            format!("{sp} intermediate state transition or arithmetic contradicts the rules."),
            "Replay updates sequentially from that step and verify every assigned key, order, or delta.".to_owned(),
        ),
        LexqErrorKind::None => (String::new(), String::new()),
    }
}

fn safe_fallback_guidance(err_kind: LexqErrorKind) -> (&'static str, &'static str) {
    match err_kind {
        LexqErrorKind::UnitMismatch => (
            "Unit mismatch detected in derivation.",
            "Convert values into compatible SI units before comparing or subtracting.",
        ),
        LexqErrorKind::ParametricLeak => (
            "Outside memory leaked beyond passage.",
            "Rely strictly on stated text facts and abstain when missing.",
        ),
        LexqErrorKind::StateViolation | LexqErrorKind::OrderMismatch => (
            "State or order update contradicted clues.",
            "Re-trace clues sequentially one transition at a time.",
        ),
        LexqErrorKind::SchemaViolation => (
            "JSON schema violation.",
            "Match exact required keys, types, and bounds with no fences.",
        ),
        LexqErrorKind::ConstraintViolation => (
            "Rule constraint violated.",
            "Check counts, required words, banned words, and order.",
        ),
        LexqErrorKind::SpanNotGrounded | LexqErrorKind::SpanTooLong => (
            "Evidence span error.",
            "Quote a short verbatim substring directly from the passage.",
        ),
        LexqErrorKind::ConflictPairMismatch => (
            "Source comparison mismatch.",
            "Report the single differing attribute and both source values verbatim.",
        ),
        _ => (
            "Verification failed on rule check.",
            "Re-verify each logical constraint sequentially and fix your final output.",
        ),
    }
}

fn collect_sensitive_answers(spec: &VerifierSpec) -> Vec<String> {
    let mut out = Vec::new();
    let mut push_tok = |s: &str| {
        let t = s.trim();
        if !t.is_empty() {
            out.push(t.to_owned());
        }
    };

    match spec {
        VerifierSpec::ExactLabel { expected, .. } => {
            push_tok(expected);
        }
        VerifierSpec::ExactIntOrYear { expected, .. } => {
            push_tok(&expected.to_string());
        }
        VerifierSpec::ExactEntityAlias {
            canonical, aliases, ..
        } => {
            push_tok(canonical);
            for a in aliases {
                push_tok(a);
            }
        }
        VerifierSpec::OrderedList {
            expected,
            allow_alias_per_slot,
            ..
        } => {
            if expected.len() >= 2 {
                push_tok(&expected.join(", "));
                push_tok(&expected.join(" -> "));
                push_tok(&expected.join(" < "));
            }
            for item in expected {
                push_tok(item);
            }
            for al_list in allow_alias_per_slot {
                for a in al_list {
                    push_tok(a);
                }
            }
        }
        VerifierSpec::KeyValueMap {
            expected, aliases, ..
        } => {
            for v in expected.values() {
                push_tok(v);
            }
            for al_list in aliases.values() {
                for a in al_list {
                    push_tok(a);
                }
            }
        }
        VerifierSpec::NliWithSpan {
            label,
            gold_spans,
            forbidden_leak_terms,
            ..
        } => {
            push_tok(label.as_wire());
            for gs in gold_spans {
                push_tok(gs);
            }
            for lt in forbidden_leak_terms {
                push_tok(lt);
            }
        }
        VerifierSpec::AbstentionCheck {
            should_abstain,
            expected_answer,
            aliases,
            abstention_phrases,
            forbidden_leak_terms,
            ..
        } => {
            if *should_abstain {
                for p in abstention_phrases {
                    push_tok(p);
                }
            }
            if let Some(exp) = expected_answer {
                push_tok(exp);
            }
            for a in aliases {
                push_tok(a);
            }
            for lt in forbidden_leak_terms {
                push_tok(lt);
            }
        }
        VerifierSpec::StrictJsonSchema { exact_values, .. } => {
            if let Some(map) = exact_values {
                for val in map.values() {
                    match val {
                        JsonExpectedVal::Str(s) => push_tok(s),
                        JsonExpectedVal::Int(i) => push_tok(&i.to_string()),
                        JsonExpectedVal::Bool(_) => {}
                        JsonExpectedVal::ArrayStr(arr) => {
                            for s in arr {
                                push_tok(s);
                            }
                        }
                        JsonExpectedVal::ArrayInt(arr) => {
                            for i in arr {
                                push_tok(&i.to_string());
                            }
                        }
                    }
                }
            }
        }
        VerifierSpec::ConstraintBundle {
            must_include,
            must_exclude,
            require_acrostic,
            ..
        } => {
            for s in must_include {
                push_tok(s);
            }
            for s in must_exclude {
                push_tok(s);
            }
            if let Some(acro) = require_acrostic {
                push_tok(acro);
            }
        }
        VerifierSpec::ExactQty {
            expected_num,
            expected_den,
            ..
        } => {
            push_tok(&expected_num.to_string());
            if *expected_den > 1 {
                push_tok(&format!("{expected_num}/{expected_den}"));
                let val = (*expected_num as f64) / (*expected_den as f64);
                push_tok(&format!("{val:.2}"));
            }
        }
        VerifierSpec::ConflictPairCheck {
            claim_a,
            claim_b,
            allow_aliases_a,
            allow_aliases_b,
            ..
        } => {
            push_tok(claim_a);
            push_tok(claim_b);
            for a in allow_aliases_a {
                push_tok(a);
            }
            for b in allow_aliases_b {
                push_tok(b);
            }
        }
    }

    out
}

fn contains_any_sensitive(text: &str, sensitive: &[String]) -> bool {
    let low = text.to_ascii_lowercase();
    let lb = low.as_bytes();
    for tok in sensitive {
        let t = tok.to_ascii_lowercase();
        let tb = t.as_bytes();
        if tb.is_empty() || lb.len() < tb.len() {
            continue;
        }
        for i in 0..=lb.len() - tb.len() {
            if &lb[i..i + tb.len()] == tb {
                let left_ok = i == 0 || !lb[i - 1].is_ascii_alphanumeric();
                let right_ok = i + tb.len() == lb.len() || !lb[i + tb.len()].is_ascii_alphanumeric();
                if left_ok && right_ok {
                    return true;
                }
            }
        }
    }
    false
}

fn clamp_words(text: &str, max_words: usize) -> String {
    if count_words_bytes(text.as_bytes()) <= max_words {
        return text.to_owned();
    }
    let words: Vec<&str> = text.split_whitespace().take(max_words).collect();
    words.join(" ")
}

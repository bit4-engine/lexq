use core::fmt::Write as _;
use std::collections::{BTreeMap, HashSet};

use lexq_core::{
    Lang, contains_word_bounded_folded, contains_word_bounded_str, count_sentences_bytes,
    count_words_bytes, has_forbidden_tag, is_valid_text, tr_to_lowercase,
};

use crate::json::{parse_json_bytes, write_json_str};
use crate::prm::score_lexq_steps_lang;
use crate::spec::{JsonExpectedVal, JsonFieldSpec, JsonFieldType, LexqErrorKind, VerifierSpec};
use crate::verify::{
    VerifyScratch, contains_word_bounded, parse_kv_map, parse_ordered_items, strip_list_marker,
    strip_punct_edges, verify_with_steps_lang,
};

pub const MAX_COACH_WORDS: usize = 30;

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

/// Shared RLVR "Remediation + Mastery Exam" reward contract.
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
pub fn per_drill_fail_penalty(cfg: &TutorRewardConfig, drill_count: usize) -> f64 {
    let scaled = -2.0 * per_drill_pass_bonus(cfg, drill_count);
    cfg.drill_fail_penalty.max(scaled)
}

#[inline]
pub fn compute_drill_step_reward(cfg: &TutorRewardConfig, passed: bool, drill_count: usize) -> f64 {
    if passed {
        per_drill_pass_bonus(cfg, drill_count)
    } else {
        per_drill_fail_penalty(cfg, drill_count)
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
/// - Emits a concise (`<= 30 words`, `0-KV` DeltaNet friendly) diagnosis + rule hint.
/// - Enforces strict zero-answer-leak scrubbing (`answer_leaked == false`).
pub fn diagnose_and_coach(
    response: &str,
    steps: Option<&[&str]>,
    spec: &VerifierSpec,
) -> CoachHint {
    diagnose_and_coach_lang(response, steps, spec, Lang::En)
}

fn tr_guidance(err_kind: LexqErrorKind, step_idx: Option<usize>) -> (&'static str, &'static str) {
    let diag = match err_kind {
        LexqErrorKind::ForbiddenTag => "ForbiddenTag: yasak düşünce veya kutu etiketi kullanıldı.",
        LexqErrorKind::NonEnglishText => "NonEnglishText: desteklenmeyen karakter veya ham işaretleme var.",
        LexqErrorKind::FormatViolation => "FormatViolation: çıktıyı tek 'Son cevap: ...' satırıyla bitir.",
        LexqErrorKind::SchemaViolation => "SchemaViolation: JSON anahtarları veya türleri şemayla uyuşmuyor.",
        LexqErrorKind::ConstraintViolation => "ConstraintViolation: istenen kelime, cümle veya madde kısıtı bozuldu.",
        LexqErrorKind::OrderMismatch => "OrderMismatch: sıralama veya öğe sayısı kısıtlarla uyuşmuyor.",
        LexqErrorKind::AliasMismatch => "AliasMismatch: varlık adı veya takma adı eşleşmedi.",
        LexqErrorKind::SpanNotGrounded => "SpanNotGrounded: kanıt alıntısı metinde birebir geçmiyor.",
        LexqErrorKind::SpanTooLong => "SpanTooLong: kanıt alıntısı izin verilen sınırı aşıyor.",
        LexqErrorKind::ParametricLeak => "ParametricLeak: metin dışından bilgi sızdırıldı.",
        LexqErrorKind::StateViolation => "StateViolation: ara adım doğrulama kuralıyla uyuşmuyor.",
        LexqErrorKind::NoProgress => "NoProgress: tekrarlanan adım ilerleme sağlamıyor.",
        LexqErrorKind::UnitMismatch => "UnitMismatch: birim dönüşümü veya SI karşılaştırması hatalı.",
        LexqErrorKind::ParseFailure => "ParseFailure: yanıt biçimi ayrıştırılamadı.",
        _ => "ExactMismatch: sonuç verilen kısıtlarla uyuşmuyor.",
    };
    let tip = if step_idx.is_some() {
        "İlk hatalı adımı baştan kontrol et ve sonucu yeniden doğrula."
    } else {
        "Kuralları adım adım uygula ve net son satır yaz."
    };
    (diag, tip)
}

pub fn diagnose_and_coach_lang(
    response: &str,
    steps: Option<&[&str]>,
    spec: &VerifierSpec,
    lang: Lang,
) -> CoachHint {
    let mut scratch = VerifyScratch::new();
    let vr = verify_with_steps_lang(response.as_bytes(), steps, spec, lang, &mut scratch);
    let prm_opt = steps
        .filter(|st| st.len() >= 2)
        .map(|st| score_lexq_steps_lang(st, Some(spec), lang));

    let no_progress_idx = prm_opt.as_ref().and_then(|p| {
        p.steps
            .iter()
            .find(|s| s.error_kind == LexqErrorKind::NoProgress)
            .map(|s| s.step_index)
    });
    let first_error_step = vr
        .first_error_step
        .or_else(|| prm_opt.as_ref().and_then(|p| p.first_error_step))
        .or(no_progress_idx);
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

    let step_err_kind = prm_opt
        .as_ref()
        .and_then(|p| {
            p.first_error_step
                .and_then(|idx| p.steps.get(idx).map(|s| s.error_kind))
                .filter(|&k| k != LexqErrorKind::None)
        })
        .or_else(|| {
            if !prm_ok && no_progress_idx.is_some() {
                Some(LexqErrorKind::NoProgress)
            } else {
                None
            }
        });

    let err_kind = if has_forbidden_tag(response.as_bytes()) {
        LexqErrorKind::ForbiddenTag
    } else if !is_valid_text(response.as_bytes(), lang) {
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

    let (mut diagnosis, mut rule_tip) = if lang == Lang::Tr {
        let (d, t) = tr_guidance(err_kind, first_error_step);
        (d.to_owned(), t.to_owned())
    } else {
        build_raw_guidance(response, steps, err_kind, first_error_step, spec)
    };
    let sensitive = collect_sensitive_answers(spec);

    if contains_any_sensitive(&diagnosis, &sensitive)
        || contains_any_sensitive(&rule_tip, &sensitive)
    {
        let (safe_d, safe_t) = safe_fallback_guidance_lang(err_kind, lang);
        diagnosis = safe_d.to_owned();
        rule_tip = safe_t.to_owned();
    }

    let combined = if rule_tip.is_empty() {
        diagnosis.clone()
    } else {
        format!("{diagnosis} {rule_tip}")
    };
    let mut coach_prompt = clamp_words(&combined, MAX_COACH_WORDS);
    if contains_any_sensitive(&coach_prompt, &sensitive) {
        let (safe_d, safe_t) = safe_fallback_guidance_lang(err_kind, lang);
        diagnosis = safe_d.to_owned();
        rule_tip = safe_t.to_owned();
        coach_prompt = clamp_words(&format!("{diagnosis} {rule_tip}"), MAX_COACH_WORDS);
    }

    // Never emit <think> or \boxed{} in coaching output
    if has_forbidden_tag(coach_prompt.as_bytes()) {
        coach_prompt = match lang {
            Lang::Tr => {
                "Hatalı adımı sade Türkçe kontrol noktalarıyla yeniden yaz ve istenen biçimi kontrol et."
                    .to_owned()
            }
            Lang::En => {
                "Revise the failed step using plain English checkpoints and check the requested format."
                    .to_owned()
            }
        };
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
    response: &str,
    steps: Option<&[&str]>,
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
                    "Emit a single raw JSON object with sorted keys and no code fences.".to_owned()
                }
                VerifierSpec::KeyValueMap { .. } => {
                    "End cleanly with 'Final answer: key=value, ...' matching requested keys.".to_owned()
                }
                VerifierSpec::NliWithSpan { .. } => {
                    "Format response with 'Verdict: <label>' and 'Span: \"<quote>\"' (or 'Span: NONE').".to_owned()
                }
                VerifierSpec::ConflictPairCheck { .. } => {
                    "Emit 'Attribute: <attr>', 'Source A: <claim>', and 'Source B: <claim>' lines.".to_owned()
                }
                _ => "End cleanly with 'Final answer: <answer>' using exact unambiguous phrasing.".to_owned(),
            },
        ),
        LexqErrorKind::FormatViolation => {
            diagnose_format_violation(response, steps, first_error_step, spec)
        }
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
        LexqErrorKind::OrderMismatch => {
            if let VerifierSpec::OrderedList {
                expected,
                allow_alias_per_slot,
                ..
            } = spec
            {
                diagnose_order_mismatch(response, expected, allow_alias_per_slot)
            } else {
                (
                    format!("{sp} sequence violates at least one ordering constraint."),
                    "Rebuild the linear order from position 1 checking each pair.".to_owned(),
                )
            }
        }
        LexqErrorKind::SchemaViolation => diagnose_schema_violation(response, spec),
        LexqErrorKind::ConstraintViolation => diagnose_constraint_violation(response, spec),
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

fn fmt_word_range(min_words: Option<usize>, max_words: Option<usize>) -> String {
    match (min_words, max_words) {
        (Some(mn), Some(mx)) if mn == mx => format!("exactly {mn} words"),
        (Some(mn), Some(mx)) => format!("{mn}..{mx} words"),
        (Some(mn), None) => format!("at least {mn} words"),
        (None, Some(mx)) => format!("at most {mx} words"),
        (None, None) => "valid word count".to_owned(),
    }
}

fn collapse_lower(s: &str) -> String {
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

fn diagnose_constraint_violation(response: &str, spec: &VerifierSpec) -> (String, String) {
    let VerifierSpec::ConstraintBundle {
        min_words,
        max_words,
        exact_sentences,
        min_sentences,
        max_sentences,
        exact_items,
        must_include,
        must_exclude,
        require_acrostic,
        require_sorted,
        ending_punct,
        forbid_markdown_bullets,
    } = spec
    else {
        return (
            "ConstraintViolation: formatting constraint failed.".to_owned(),
            "Verify word count, sentence count, and required/banned terms.".to_owned(),
        );
    };

    let trimmed = response.trim();
    if trimmed.is_empty() {
        return (
            "ConstraintViolation: output is empty.".to_owned(),
            "Emit the requested constrained output directly with no intro.".to_owned(),
        );
    }
    if *forbid_markdown_bullets
        && (trimmed.contains("```")
            || trimmed.contains("**")
            || trimmed.contains("__")
            || trimmed.contains('`')
            || trimmed.lines().any(|l| {
                let t = l.trim_start();
                t.starts_with("- ") || t.starts_with("* ") || t.starts_with("• ") || t.starts_with("# ")
            }))
    {
        return (
            "ConstraintViolation: markdown formatting or bullet points are forbidden.".to_owned(),
            "Rewrite as plain text with no markdown symbols or bullets.".to_owned(),
        );
    }

    if let Some(target_items) = *exact_items {
        let lines: Vec<&str> = trimmed
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        if lines.len() != target_items {
            return (
                format!(
                    "ConstraintViolation: expected exactly {target_items} numbered items '1.'..'{target_items}.', got {}.",
                    lines.len()
                ),
                "Remove any intro or outro lines.".to_owned(),
            );
        }

        let mut stripped_items = Vec::with_capacity(target_items);
        for (idx, line) in lines.iter().enumerate() {
            let line_no = idx + 1;
            let Some((marker_num, item_text)) = strip_list_marker(line) else {
                return (
                    format!("ConstraintViolation: line {line_no} is missing numbered prefix '{line_no}. '."),
                    "Start every line with its exact number and period.".to_owned(),
                );
            };
            if let Some(n) = marker_num
                && n != line_no
            {
                return (
                    format!("ConstraintViolation: line {line_no} starts with '{n}.' instead of '{line_no}.'."),
                    "Number items sequentially from 1.".to_owned(),
                );
            }
            let item = item_text.trim();
            if item.is_empty() {
                return (
                    format!("ConstraintViolation: item {line_no} is empty after '{line_no}.'."),
                    "Provide non-empty text for each item.".to_owned(),
                );
            }
            let wc = count_words_bytes(item.as_bytes());
            if min_words.is_some_and(|mn| wc < mn) || max_words.is_some_and(|mx| wc > mx) {
                return (
                    format!(
                        "ConstraintViolation: item {line_no} has {wc} words; expected {}.",
                        fmt_word_range(*min_words, *max_words)
                    ),
                    "Adjust that item's word count.".to_owned(),
                );
            }
            stripped_items.push(item);
        }

        let joined_low = stripped_items.join("\n").to_ascii_lowercase();
        for inc in must_include {
            let inc_l = inc.trim().to_ascii_lowercase();
            if !inc_l.is_empty() && !contains_word_bounded(&joined_low, &inc_l) {
                return (
                    format!("ConstraintViolation: missing required word '{inc}' in list."),
                    "Include that exact word in at least one item.".to_owned(),
                );
            }
        }
        for exc in must_exclude {
            let exc_l = exc.trim().to_ascii_lowercase();
            if !exc_l.is_empty() && contains_word_bounded(&joined_low, &exc_l) {
                return (
                    format!("ConstraintViolation: forbidden word '{exc}' appeared in list."),
                    "Remove that word completely.".to_owned(),
                );
            }
        }
        if *require_sorted {
            for (i, win) in stripped_items.windows(2).enumerate() {
                if win[0].to_ascii_lowercase() >= win[1].to_ascii_lowercase() {
                    return (
                        format!(
                            "ConstraintViolation: items {} and {} are not in strict alphabetical order.",
                            i + 1,
                            i + 2
                        ),
                        "Sort items A-Z with no duplicates.".to_owned(),
                    );
                }
            }
        }
        if let Some(acro) = require_acrostic {
            let mut got = String::with_capacity(stripped_items.len());
            for item in &stripped_items {
                if let Some(c) = item.chars().find(|c| c.is_ascii_alphabetic()) {
                    got.push(c.to_ascii_uppercase());
                } else {
                    got.push('?');
                }
            }
            let target_acro = acro.to_ascii_uppercase();
            if got != target_acro {
                return (
                    format!("ConstraintViolation: item initials spell '{got}', expected acrostic '{target_acro}'."),
                    "Match each item's starting letter.".to_owned(),
                );
            }
        }
        if let Some(ep) = ending_punct
            && !trimmed.ends_with(*ep)
        {
            return (
                format!("ConstraintViolation: output must end with '{ep}'."),
                "Fix the final punctuation character.".to_owned(),
            );
        }
    } else {
        let wc = count_words_bytes(trimmed.as_bytes());
        if min_words.is_some_and(|mn| wc < mn) || max_words.is_some_and(|mx| wc > mx) {
            return (
                format!(
                    "ConstraintViolation: got {wc} words; expected {}.",
                    fmt_word_range(*min_words, *max_words)
                ),
                "Rewrite cleanly within the word count bounds.".to_owned(),
            );
        }
        let sc = count_sentences_bytes(trimmed.as_bytes());
        if let Some(es) = exact_sentences
            && sc != *es
        {
            return (
                format!("ConstraintViolation: got {sc} sentences; expected exactly {es} sentences."),
                "Adjust sentence boundaries to match exactly.".to_owned(),
            );
        }
        if let Some(mns) = min_sentences
            && sc < *mns
        {
            return (
                format!("ConstraintViolation: got {sc} sentences; minimum is {mns}."),
                "Add sentences to meet the minimum.".to_owned(),
            );
        }
        if let Some(mxs) = max_sentences
            && sc > *mxs
        {
            return (
                format!("ConstraintViolation: got {sc} sentences; maximum is {mxs}."),
                "Combine sentences to stay within limit.".to_owned(),
            );
        }
        let norm_low = collapse_lower(trimmed);
        for inc in must_include {
            let inc_l = inc.trim().to_ascii_lowercase();
            if !inc_l.is_empty() && !contains_word_bounded(&norm_low, &inc_l) {
                return (
                    format!("ConstraintViolation: missing required word '{inc}' in paragraph."),
                    "Include that exact word naturally.".to_owned(),
                );
            }
        }
        for exc in must_exclude {
            let exc_l = exc.trim().to_ascii_lowercase();
            if !exc_l.is_empty() && contains_word_bounded(&norm_low, &exc_l) {
                return (
                    format!("ConstraintViolation: forbidden word '{exc}' appeared in paragraph."),
                    "Remove that word completely.".to_owned(),
                );
            }
        }
        if let Some(ep) = ending_punct
            && !trimmed.ends_with(*ep)
        {
            return (
                format!("ConstraintViolation: paragraph must end with '{ep}'."),
                "Fix the final punctuation character.".to_owned(),
            );
        }
    }

    (
        "ConstraintViolation: output violates a formatting constraint.".to_owned(),
        "Check counts, required words, banned words, and punctuation.".to_owned(),
    )
}

fn json_type_label(ty: JsonFieldType) -> &'static str {
    match ty {
        JsonFieldType::Str => "string",
        JsonFieldType::Int => "integer",
        JsonFieldType::Bool => "boolean",
        JsonFieldType::ArrayStr => "array of strings",
        JsonFieldType::ArrayInt => "array of integers",
    }
}

fn diagnose_strict_json_schema(
    response: &str,
    required_keys: &[JsonFieldSpec],
    allow_extra_keys: bool,
    exact_values: Option<&BTreeMap<String, JsonExpectedVal>>,
    require_sorted_keys: bool,
) -> (String, String) {
    let trimmed = response.trim();
    let Ok(val) = parse_json_bytes(trimmed.as_bytes()) else {
        return (
            "SchemaViolation: response is not a valid raw JSON object.".to_owned(),
            "Emit only a single valid JSON object with double-quoted keys.".to_owned(),
        );
    };
    let Some(obj) = val.as_object() else {
        return (
            "SchemaViolation: top-level JSON value must be an object '{...}'.".to_owned(),
            "Wrap all required keys in one JSON object.".to_owned(),
        );
    };

    for i in 0..obj.len() {
        for j in (i + 1)..obj.len() {
            if obj[i].0 == obj[j].0 {
                return (
                    format!("SchemaViolation: duplicate JSON key '{}'.", obj[i].0),
                    "Emit each key exactly once.".to_owned(),
                );
            }
        }
    }

    if !allow_extra_keys {
        for (k, _) in obj {
            if !required_keys.iter().any(|req| &req.name == k) {
                return (
                    format!("SchemaViolation: unexpected extra JSON key '{k}'."),
                    "Remove extra keys and keep only requested keys.".to_owned(),
                );
            }
        }
    }

    for field in required_keys {
        let Some((_, v)) = obj.iter().find(|(k, _)| k == &field.name) else {
            return (
                format!("SchemaViolation: missing required JSON key '{}'.", field.name),
                "Include every requested key in the JSON object.".to_owned(),
            );
        };
        let type_ok = match field.ty {
            JsonFieldType::Str => v.as_str().is_some(),
            JsonFieldType::Int => v.as_i64().is_some(),
            JsonFieldType::Bool => v.as_bool().is_some(),
            JsonFieldType::ArrayStr => v
                .as_array()
                .is_some_and(|a| a.iter().all(|x| x.as_str().is_some())),
            JsonFieldType::ArrayInt => v
                .as_array()
                .is_some_and(|a| a.iter().all(|x| x.as_i64().is_some())),
        };
        if !type_ok {
            return (
                format!(
                    "SchemaViolation: JSON key '{}' must be {}.",
                    field.name,
                    json_type_label(field.ty)
                ),
                "Fix the value type for that key.".to_owned(),
            );
        }
        match field.ty {
            JsonFieldType::Str => {
                if let (Some(s), Some(ev)) = (v.as_str(), &field.enum_vals)
                    && !ev.iter().any(|allowed| allowed == s)
                {
                    return (
                        format!("SchemaViolation: JSON key '{}' value is not an allowed option.", field.name),
                        "Use the exact value requested in the prompt.".to_owned(),
                    );
                }
            }
            JsonFieldType::Int => {
                if let Some(n) = v.as_i64()
                    && (field.min.is_some_and(|mn| n < mn) || field.max.is_some_and(|mx| n > mx))
                {
                    return (
                        format!("SchemaViolation: JSON key '{}' integer is out of allowed range.", field.name),
                        "Check the numeric bounds in the prompt.".to_owned(),
                    );
                }
            }
            JsonFieldType::ArrayStr | JsonFieldType::ArrayInt => {
                if let Some(arr) = v.as_array() {
                    let len = arr.len() as i64;
                    if field.min.is_some_and(|mn| len < mn) || field.max.is_some_and(|mx| len > mx) {
                        return (
                            format!(
                                "SchemaViolation: JSON array '{}' has {len} elements, outside required length.",
                                field.name
                            ),
                            "Match the exact array length from the prompt.".to_owned(),
                        );
                    }
                }
            }
            JsonFieldType::Bool => {}
        }
    }

    if let Some(exact_map) = exact_values {
        for (k, exp) in exact_map {
            let ok = val.get(k).is_some_and(|v| match exp {
                JsonExpectedVal::Str(s) => v.as_str() == Some(s.as_str()),
                JsonExpectedVal::Int(n) => v.as_i64() == Some(*n),
                JsonExpectedVal::Bool(b) => v.as_bool() == Some(*b),
                JsonExpectedVal::ArrayStr(vec) => v.as_array().is_some_and(|arr| {
                    arr.len() == vec.len()
                        && arr.iter().zip(vec.iter()).all(|(a, b)| a.as_str() == Some(b.as_str()))
                }),
                JsonExpectedVal::ArrayInt(vec) => v.as_array().is_some_and(|arr| {
                    arr.len() == vec.len()
                        && arr.iter().zip(vec.iter()).all(|(a, b)| a.as_i64() == Some(*b))
                }),
            });
            if !ok {
                return (
                    format!("SchemaViolation: value for JSON key '{k}' mismatches prompt."),
                    "Copy the exact value for that key from the prompt.".to_owned(),
                );
            }
        }
    }

    if require_sorted_keys && !obj.windows(2).all(|w| w[0].0 < w[1].0) {
        return (
            "SchemaViolation: JSON keys must be sorted alphabetically.".to_owned(),
            "Reorder object keys alphabetically A-Z.".to_owned(),
        );
    }

    let key_names: Vec<&str> = required_keys.iter().map(|k| k.name.as_str()).collect();
    (
        format!("SchemaViolation: JSON schema mismatch for keys ({}).", key_names.join(", ")),
        "Match all required keys, types, and values with no extra keys.".to_owned(),
    )
}

fn diagnose_schema_violation(response: &str, spec: &VerifierSpec) -> (String, String) {
    match spec {
        VerifierSpec::StrictJsonSchema {
            required_keys,
            allow_extra_keys,
            exact_values,
            require_sorted_keys,
        } => diagnose_strict_json_schema(
            response,
            required_keys,
            *allow_extra_keys,
            exact_values.as_ref(),
            *require_sorted_keys,
        ),
        VerifierSpec::KeyValueMap {
            expected,
            require_all_keys,
            ..
        } => {
            if let Ok(parsed) = parse_kv_map(response) {
                for k in parsed.keys() {
                    if !expected.contains_key(k) {
                        return (
                            format!("SchemaViolation: unexpected entity key '{k}' in final mapping."),
                            "Use only the exact entity names from the prompt.".to_owned(),
                        );
                    }
                }
                if *require_all_keys {
                    for k in expected.keys() {
                        if !parsed.contains_key(k) {
                            return (
                                format!("SchemaViolation: missing required entity key '{k}' in final mapping."),
                                "Report every entity in 'Final answer: key=value, ...'.".to_owned(),
                            );
                        }
                    }
                }
            }
            (
                "SchemaViolation: invalid or duplicate keys in final key=value mapping.".to_owned(),
                "End with 'Final answer: key=value, ...' listing each entity once.".to_owned(),
            )
        }
        _ => (
            "SchemaViolation: structured output schema mismatch.".to_owned(),
            "Match all required keys, types, and array elements.".to_owned(),
        ),
    }
}

fn diagnose_format_violation(
    response: &str,
    steps: Option<&[&str]>,
    first_error_step: Option<usize>,
    spec: &VerifierSpec,
) -> (String, String) {
    let trimmed = response.trim();
    if matches!(spec, VerifierSpec::StrictJsonSchema { .. }) {
        if trimmed.contains("```") {
            return (
                "FormatViolation: markdown code fences detected around JSON.".to_owned(),
                "Remove backticks and output only a single raw JSON object.".to_owned(),
            );
        }
        if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
            return (
                "FormatViolation: extra text outside JSON object.".to_owned(),
                "Output only a raw JSON object starting with '{' and ending with '}'.".to_owned(),
            );
        }
    }

    if let Some(st) = steps {
        if st.len() > 24 {
            return (
                format!("FormatViolation: {} reasoning steps exceed maximum of 24.", st.len()),
                "Condense checkpoints into concise transitions.".to_owned(),
            );
        }
        if let Some(idx) = first_error_step
            && let Some(step_txt) = st.get(idx).or_else(|| st.get(idx + 1))
        {
            let wc = count_words_bytes(step_txt.as_bytes());
            if wc > 28 {
                return (
                    format!("FormatViolation: step {} has {wc} words (max 28).", idx + 1),
                    "Shorten each checkpoint line to 4..28 words.".to_owned(),
                );
            }
            if wc < 4 {
                return (
                    format!("FormatViolation: step {} is too short ({wc} words).", idx + 1),
                    "Write complete 4..28 word checkpoints.".to_owned(),
                );
            }
        }
    }

    let final_anchor_lines = trimmed
        .lines()
        .filter(|l| {
            let low = l.trim().to_ascii_lowercase();
            low.starts_with("final answer:") || low.starts_with("final verdict:")
        })
        .count();
    if final_anchor_lines > 1 {
        return (
            format!("FormatViolation: found {final_anchor_lines} 'Final answer:' lines."),
            "End with a single 'Final answer: ...' line.".to_owned(),
        );
    }

    match spec {
        VerifierSpec::NliWithSpan { .. } => (
            "FormatViolation: invalid or duplicate 'Verdict:'/'Span:' lines.".to_owned(),
            "End with one 'Verdict:' line and one 'Span:' line.".to_owned(),
        ),
        VerifierSpec::ConflictPairCheck { .. } => (
            "FormatViolation: invalid or duplicate 'Attribute:'/'Doc A:'/'Doc B:' lines.".to_owned(),
            "End with one 'Attribute:', one 'Doc A:', and one 'Doc B:' line.".to_owned(),
        ),
        _ => (
            "FormatViolation: end with a single 'Final answer: ...' line.".to_owned(),
            "Keep checkpoints concise (4..28 words) with no conflicting answers.".to_owned(),
        ),
    }
}

fn diagnose_order_mismatch(
    response: &str,
    expected: &[String],
    allow_alias_per_slot: &[Vec<String>],
) -> (String, String) {
    let exp_len = expected.len();
    let Ok(parsed) = parse_ordered_items(response) else {
        return (
            format!("OrderMismatch: could not extract {exp_len} ordered items."),
            "End with 'Final answer: item1, item2, ...' listing every entity.".to_owned(),
        );
    };

    if parsed.len() != exp_len {
        return (
            format!("OrderMismatch: expected exactly {exp_len} ordered items, got {}.", parsed.len()),
            "Include every entity from the prompt exactly once.".to_owned(),
        );
    }

    let mut allowed_norm: HashSet<String> = HashSet::with_capacity(exp_len * 2);
    for (idx, exp) in expected.iter().enumerate() {
        allowed_norm.insert(collapse_lower(strip_punct_edges(exp)));
        if let Some(als) = allow_alias_per_slot.get(idx) {
            for a in als {
                allowed_norm.insert(collapse_lower(strip_punct_edges(a)));
            }
        }
    }

    let mut seen: HashSet<String> = HashSet::with_capacity(exp_len);
    for (idx, item) in parsed.iter().enumerate() {
        let norm = collapse_lower(strip_punct_edges(item));
        if !allowed_norm.contains(&norm) {
            return (
                format!("OrderMismatch: unrecognized item at position {}.", idx + 1),
                "Use only exact entity names from the prompt.".to_owned(),
            );
        }
        if !seen.insert(norm) {
            return (
                format!("OrderMismatch: duplicate item at position {}.", idx + 1),
                format!("List each of the {exp_len} entities exactly once."),
            );
        }
    }

    (
        format!("OrderMismatch: all {exp_len} items present, but relative order violates a clue."),
        "Re-check every before/after clue from position 1.".to_owned(),
    )
}

pub fn safe_fallback_guidance_lang(
    err_kind: LexqErrorKind,
    lang: Lang,
) -> (&'static str, &'static str) {
    match lang {
        Lang::En => safe_fallback_guidance(err_kind),
        Lang::Tr => match err_kind {
            LexqErrorKind::None => ("", ""),
            LexqErrorKind::ForbiddenTag => (
                "Yasak biçim etiketi algılandı.",
                "Gizli düşünce veya kutu işareti olmadan sade yanıt ver.",
            ),
            LexqErrorKind::NonEnglishText => (
                "Desteklenmeyen karakter veya ham işaretleme algılandı.",
                "Yalnızca temiz Türkçe metin kullan.",
            ),
            LexqErrorKind::ParseFailure => (
                "Yanıt biçimi ayrıştırılamadı.",
                "İstenen açık satır düzeniyle net yanıt ver.",
            ),
            LexqErrorKind::FormatViolation => (
                "Biçim kuralı ihlal edildi.",
                "Ara adımları kısa tut ve tek nihai satırla bitir.",
            ),
            LexqErrorKind::ExactMismatch => (
                "Doğrulama kuralında değer uyuşmazlığı saptandı.",
                "Her mantıksal adımı baştan denetle ve çıktıyı düzelt.",
            ),
            LexqErrorKind::AliasMismatch => (
                "Adlandırma eşleşmesi sağlanamadı.",
                "İstenen tam adı veya geçerli eş anlamlıyı kullan.",
            ),
            LexqErrorKind::OrderMismatch => (
                "Sıralama güncellemesi ipuçlarıyla çelişti.",
                "İpuçlarını baştan tek tek izleyerek dizilimi kur.",
            ),
            LexqErrorKind::SchemaViolation => (
                "JSON şeması kuralı bozuldu.",
                "Gerekli anahtarları, türleri ve sınırları kod bloğu olmadan eşleştir.",
            ),
            LexqErrorKind::ConstraintViolation => (
                "Biçimsel kural ihlal edildi.",
                "Sayıları, zorunlu sözcükleri, yasak sözcükleri ve düzeni denetle.",
            ),
            LexqErrorKind::UnitMismatch => (
                "Çıkarımda birim uyuşmazlığı saptandı.",
                "Karşılaştırma veya çıkarma öncesi değerleri uyumlu SI birimlerine çevir.",
            ),
            LexqErrorKind::SpanNotGrounded | LexqErrorKind::SpanTooLong => (
                "Kanıt alıntısı hatası.",
                "Metinden doğrudan kısa ve birebir bir alıntı seç.",
            ),
            LexqErrorKind::ParametricLeak => (
                "Metin dışından bilgi sızdırıldı.",
                "Yalnızca verilen metindeki bilgilere dayan ve eksikse çekin.",
            ),
            LexqErrorKind::ConflictPairMismatch => (
                "Kaynak karşılaştırması uyuşmadı.",
                "Farklılaşan tek özelliği ve her iki kaynak değerini birebir bildir.",
            ),
            LexqErrorKind::NoProgress => (
                "Ara adımda ilerleme sağlanmadı.",
                "Her satırda yeni bir çıkarım veya güncelleme ekle.",
            ),
            LexqErrorKind::StateViolation => (
                "Durum güncellemesi kurallarla çelişti.",
                "İpuçlarını baştan tek tek izleyerek adımları yeniden kur.",
            ),
        },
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
        VerifierSpec::ConstraintBundle { .. } => {
            // Constraint rules (must_include, must_exclude, acrostic) are stated in the prompt,
            // not secret gold answers; keep empty so concrete structural diagnostics are never scrubbed.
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
    let low = tr_to_lowercase(text);
    for tok in sensitive {
        let t = tr_to_lowercase(tok);
        if t.is_empty() {
            continue;
        }
        if contains_word_bounded_str(&low, &t)
            || ((!text.is_ascii() || !tok.is_ascii()) && contains_word_bounded_folded(text, tok))
        {
            return true;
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

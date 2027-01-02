use std::collections::{BTreeMap, HashSet};

use lexq_core::units::{parse_decimal_rational, parse_unit, scale_only_to_si_rational, to_si_rational};
use lexq_core::tr_morph::tr_strip_proper_suffix;
use lexq_core::{
    Lang, RationalQty, contains_word_bounded_folded, contains_word_bounded_str,
    count_sentences_bytes, count_words_bytes, fold_latin_char, fold_latin_to_ascii_lower,
    fold_latin_to_ascii_lower_into, has_forbidden_tag, is_valid_en_text, is_valid_text,
    tr_to_lowercase,
};

use crate::extract::{extract_rlvr_answer, extract_rlvr_answer_lang, starts_with_ci_tr};
use crate::json::{JsonVal, parse_json_bytes};
use crate::spec::{
    JsonExpectedVal, JsonFieldType, LexqErrorKind, NliLabel, VerifierSpec, VerifyResult,
};

/// Reusable scratch buffers for zero-allocation hot-loop verification.
#[derive(Default)]
pub struct VerifyScratch {
    pub norm_a: String,
    pub norm_b: String,
    pub tokens_a: Vec<String>,
    pub tokens_b: Vec<String>,
}

impl VerifyScratch {
    pub fn new() -> Self {
        Self {
            norm_a: String::with_capacity(512),
            norm_b: String::with_capacity(512),
            tokens_a: Vec::with_capacity(32),
            tokens_b: Vec::with_capacity(32),
        }
    }
}

pub fn verify_response(response: &str, spec: &VerifierSpec) -> VerifyResult {
    verify_response_lang(response, spec, Lang::En)
}

pub fn verify_response_lang(response: &str, spec: &VerifierSpec, lang: Lang) -> VerifyResult {
    let mut scratch = VerifyScratch::new();
    verify_bytes_lang(response.as_bytes(), spec, lang, &mut scratch)
}

pub fn verify_with_steps(
    response: &[u8],
    steps: Option<&[&str]>,
    spec: &VerifierSpec,
    scratch: &mut VerifyScratch,
) -> VerifyResult {
    verify_with_steps_lang(response, steps, spec, Lang::En, scratch)
}

pub fn verify_with_steps_lang(
    response: &[u8],
    steps: Option<&[&str]>,
    spec: &VerifierSpec,
    lang: Lang,
    scratch: &mut VerifyScratch,
) -> VerifyResult {
    let mut res = verify_bytes_lang(response, spec, lang, scratch);
    if !res.format_ok {
        return res;
    }
    if let Some(st) = steps {
        for (i, s) in st.iter().enumerate() {
            if has_forbidden_tag(s.as_bytes()) {
                res.format_ok = false;
                res.outcome_ok = false;
                res.error_kind = LexqErrorKind::ForbiddenTag;
                res.first_error_step = Some(i);
                res.prm_score = 0.0;
                return res;
            }
            if !is_valid_text(s.as_bytes(), lang) {
                res.format_ok = false;
                res.outcome_ok = false;
                res.error_kind = LexqErrorKind::NonEnglishText;
                res.first_error_step = Some(i);
                res.prm_score = 0.0;
                return res;
            }
        }
        if st.len() >= 2 {
            let prm = crate::prm::score_lexq_steps_lang(st, Some(spec), lang);
            res.prm_score = prm.overall_score;
            res.first_error_step = prm.first_error_step;
            if let Some(err_idx) = prm.first_error_step
                && let Some(sc) = prm.steps.get(err_idx)
                    && (sc.error_kind == LexqErrorKind::ForbiddenTag
                        || sc.error_kind == LexqErrorKind::NonEnglishText)
                    {
                        res.format_ok = false;
                        res.outcome_ok = false;
                        res.error_kind = sc.error_kind;
                    }
        } else if !spec.is_direct_output() {
            res.prm_score = 0.0;
        }
    } else if !spec.is_direct_output() {
        res.prm_score = 0.0;
    }
    res
}

fn json_val_has_forbidden_tag(val: &JsonVal) -> bool {
    match val {
        JsonVal::Str(s) => has_forbidden_tag(s.as_bytes()),
        JsonVal::Array(arr) => arr.iter().any(json_val_has_forbidden_tag),
        JsonVal::Object(entries) => entries
            .iter()
            .any(|(k, v)| has_forbidden_tag(k.as_bytes()) || json_val_has_forbidden_tag(v)),
        _ => false,
    }
}

fn map_tr_nli_label(raw: &str) -> Option<NliLabel> {
    let low = tr_to_lowercase(raw.trim());
    match low.as_str() {
        "destekleniyor" | "destekli" | "doğru" | "dogru" => Some(NliLabel::Supported),
        "çürütülüyor" | "curutuluyor" | "çelişiyor" | "celisiyor" | "yanlış" | "yanlis" => {
            Some(NliLabel::Refuted)
        }
        "belirtilmemiş" | "belirtilmemis" | "bilinmiyor" | "yetersiz bilgi" | "bahsedilmiyor" => {
            Some(NliLabel::NotMentioned)
        }
        _ => NliLabel::parse_wire(raw),
    }
}

fn find_ci_tr_after_local<'a>(haystack: &'a str, needle_lower: &str) -> Option<&'a str> {
    if needle_lower.is_empty() {
        return Some(haystack);
    }
    let needle_chars: Vec<char> = needle_lower.chars().collect();
    let hay_chars: Vec<(usize, char)> = haystack.char_indices().collect();
    let mut i = 0usize;
    while i < hay_chars.len() {
        let mut h_idx = i;
        let mut n_idx = 0usize;
        while n_idx < needle_chars.len() && h_idx < hay_chars.len() {
            let hc = tr_char_lower_local(hay_chars[h_idx].1);
            if hc != needle_chars[n_idx] {
                break;
            }
            h_idx += 1;
            n_idx += 1;
        }
        if n_idx == needle_chars.len() {
            let end_byte = hay_chars
                .get(h_idx)
                .map(|&(b, _)| b)
                .unwrap_or(haystack.len());
            return Some(&haystack[end_byte..]);
        }
        i += 1;
    }
    None
}

fn rewrite_tr_response_lines(resp: &str, spec: &VerifierSpec) -> String {
    let mut lines = Vec::new();
    for line in resp.lines() {
        let l = line.trim();
        if matches!(spec, VerifierSpec::NliWithSpan { .. })
            && let Some((left_raw, right_raw)) = l.split_once('|')
        {
            let mut left_t = left_raw.trim();
            for p in ["son karar:", "karar:", "final verdict:", "verdict:"] {
                if let Some(after) = starts_with_ci_tr(left_t, p) {
                    left_t = after.trim();
                    break;
                }
            }
            let left_out = if let Some(lbl) = map_tr_nli_label(left_t) {
                lbl.as_wire().to_owned()
            } else {
                left_t.to_owned()
            };

            let right_t = right_raw.trim();
            let mut right_out = right_t.to_owned();
            for sp_p in ["kanıt:", "kanit:", "span:", "evidence:"] {
                if let Some(after_raw) = starts_with_ci_tr(right_t, sp_p) {
                    let after = after_raw.trim();
                    let up = tr_to_lowercase(strip_outer_span_quotes(after));
                    if up == "yok" || up == "none" {
                        right_out = "Span: NONE".to_owned();
                    } else {
                        right_out = format!("Span: {after}");
                    }
                    break;
                }
            }
            lines.push(format!("{left_out} | {right_out}"));
            continue;
        }

        let mut replaced: Option<String> = None;
        for (tr_p, en_p) in [
            ("son cevap:", "Final answer:"),
            ("nihai cevap:", "Final answer:"),
            ("son yanıt:", "Final answer:"),
            ("nihai sonuç:", "Final answer:"),
            ("son karar:", "Final verdict:"),
            ("cevap:", "Answer:"),
            ("yanıt:", "Answer:"),
            ("sonuç:", "Result:"),
            ("karar:", "Verdict:"),
            ("kanıt:", "Span:"),
            ("kanit:", "Span:"),
            ("özellik:", "Attribute:"),
            ("çelişen özellik:", "Attribute:"),
            ("kaynak a:", "Doc A:"),
            ("belge a:", "Doc A:"),
            ("kaynak b:", "Doc B:"),
            ("belge b:", "Doc B:"),
            ("durum:", "State:"),
            ("kısıt:", "Constraint:"),
            ("eleme:", "Eliminate:"),
            ("atama:", "Assign:"),
            ("adım ", "Step "),
        ] {
            if let Some(after_raw) = starts_with_ci_tr(l, tr_p) {
                let after = after_raw.trim();
                if (en_p == "Verdict:" || en_p == "Final verdict:")
                    && matches!(spec, VerifierSpec::NliWithSpan { .. })
                {
                    if let Some(lbl) = map_tr_nli_label(after) {
                        replaced = Some(format!("{en_p} {}", lbl.as_wire()));
                    } else {
                        replaced = Some(format!("{en_p} {after}"));
                    }
                } else if en_p == "Span:" && matches!(spec, VerifierSpec::NliWithSpan { .. }) {
                    let up = tr_to_lowercase(strip_outer_span_quotes(after));
                    if up == "yok" || up == "none" {
                        replaced = Some("Span: NONE".to_owned());
                    } else {
                        replaced = Some(format!("Span: {after}"));
                    }
                } else {
                    replaced = Some(format!("{en_p} {after}"));
                }
                break;
            }
        }
        if replaced.is_none() {
            for tr_sa in ["son cevap:", "nihai cevap:", "son yanıt:", "nihai sonuç:"] {
                if let Some(after_raw) = find_ci_tr_after_local(l, tr_sa) {
                    let after = after_raw.trim();
                    if !after.is_empty() {
                        replaced = Some(format!("Final answer: {after}"));
                    }
                    break;
                }
            }
        }
        if let Some(r) = replaced {
            lines.push(r);
        } else {
            lines.push(line.to_owned());
        }
    }
    lines.join("\n")
}

pub fn verify_bytes(
    response: &[u8],
    spec: &VerifierSpec,
    scratch: &mut VerifyScratch,
) -> VerifyResult {
    verify_bytes_lang(response, spec, Lang::En, scratch)
}

pub fn verify_bytes_lang(
    response: &[u8],
    spec: &VerifierSpec,
    lang: Lang,
    scratch: &mut VerifyScratch,
) -> VerifyResult {
    let Ok(resp_str) = core::str::from_utf8(response) else {
        return fail_format(LexqErrorKind::ParseFailure);
    };

    if has_forbidden_tag(response) {
        return fail_format(LexqErrorKind::ForbiddenTag);
    }

    if !is_valid_text(response, lang) {
        return fail_format(LexqErrorKind::NonEnglishText);
    }

    if lang == Lang::Tr {
        return verify_tr_str(resp_str, spec, scratch);
    }

    let _ = is_valid_en_text; // retained import usage check
    verify_bytes_inner(resp_str, spec, scratch)
}

fn verify_tr_str(
    resp_str: &str,
    spec: &VerifierSpec,
    scratch: &mut VerifyScratch,
) -> VerifyResult {
    let rewritten = rewrite_tr_response_lines(resp_str, spec);
    let res = match spec {
        VerifierSpec::ExactEntityAlias {
            canonical,
            aliases,
            case_sensitive,
        } => {
            let extracted = match extract_rlvr_answer_lang(resp_str, false, Lang::Tr) {
                Ok(v) => v,
                Err(k) => return finish_grade_res(Err((true, k))),
            };
            let cleaned = strip_punct_edges(&extracted);
            let stripped = tr_strip_proper_suffix(cleaned);
            let direct = matches_norm_or_folded(cleaned, strip_punct_edges(canonical), *case_sensitive, scratch)
                || aliases
                    .iter()
                    .any(|a| matches_norm_or_folded(cleaned, strip_punct_edges(a), *case_sensitive, scratch));
            let via_strip = stripped != cleaned
                && (matches_norm_or_folded(stripped, strip_punct_edges(canonical), *case_sensitive, scratch)
                    || aliases.iter().any(|a| {
                        matches_norm_or_folded(stripped, strip_punct_edges(a), *case_sensitive, scratch)
                    }));
            if direct || via_strip {
                Ok(())
            } else {
                Err((true, LexqErrorKind::AliasMismatch))
            }
        }
        VerifierSpec::ExactIntOrYear {
            expected,
            allow_year_suffix,
            min_val,
            max_val,
        } => {
            let extracted = match extract_rlvr_answer_lang(resp_str, false, Lang::Tr) {
                Ok(v) => v,
                Err(k) => return finish_grade_res(Err((true, k))),
            };
            let cleaned = strip_punct_edges(&extracted);
            let stripped = tr_strip_proper_suffix(cleaned);
            let direct = grade_exact_int_or_year(
                &format!("Final answer: {cleaned}"),
                *expected,
                *allow_year_suffix,
                *min_val,
                *max_val,
            );
            if direct.is_ok() || stripped == cleaned {
                direct
            } else {
                grade_exact_int_or_year(
                    &format!("Final answer: {stripped}"),
                    *expected,
                    *allow_year_suffix,
                    *min_val,
                    *max_val,
                )
            }
        }
        VerifierSpec::ExactLabel {
            expected,
            allowed_labels,
            case_sensitive,
        } => {
            let extracted = match extract_rlvr_answer_lang(resp_str, false, Lang::Tr) {
                Ok(v) => v,
                Err(k) => return finish_grade_res(Err((true, k))),
            };
            grade_exact_label(
                &format!("Final answer: {extracted}"),
                expected,
                allowed_labels,
                *case_sensitive,
                scratch,
            )
        }
        VerifierSpec::AbstentionCheck {
            should_abstain: true,
            forbidden_leak_terms,
            abstention_phrases,
            ..
        } => {
            if has_leak_term(resp_str, forbidden_leak_terms) {
                Err((true, LexqErrorKind::ParametricLeak))
            } else {
                let extracted = match extract_rlvr_answer_lang(resp_str, false, Lang::Tr) {
                    Ok(v) => v,
                    Err(k) => return finish_grade_res(Err((true, k))),
                };
                let norm = collapse_ws_tr(strip_punct_edges(&extracted));
                if count_words_bytes(norm.as_bytes()) > 16 {
                    Err((true, LexqErrorKind::ExactMismatch))
                } else {
                    let default_tr = [
                        "metinde belirtilmemiştir",
                        "metinde belirtilmemiş",
                        "verilen metinde belirtilmemiştir",
                        "verilen metinde yer almamaktadır",
                        "pasajda geçmemektedir",
                        "metinden belirlenemez",
                        "yeterli bilgi yoktur",
                        "metinde geçmiyor",
                        "not stated in the provided text",
                        "not mentioned",
                        "cannot be determined",
                        "insufficient information",
                        "not stated",
                    ];
                    let ok = if abstention_phrases.is_empty() {
                        default_tr
                            .iter()
                            .any(|p| is_clean_abstention_match_lang(&extracted, &norm, p, Lang::Tr))
                    } else {
                        abstention_phrases.iter().any(|p| {
                            let p_norm = collapse_ws_tr(strip_punct_edges(p));
                            !p_norm.is_empty()
                                && is_clean_abstention_match_lang(&extracted, &norm, &p_norm, Lang::Tr)
                        }) || default_tr
                            .iter()
                            .any(|p| is_clean_abstention_match_lang(&extracted, &norm, p, Lang::Tr))
                    };
                    if ok {
                        Ok(())
                    } else {
                        Err((true, LexqErrorKind::ExactMismatch))
                    }
                }
            }
        }
        VerifierSpec::AbstentionCheck {
            should_abstain: false,
            expected_answer,
            aliases,
            ..
        } => {
            let exp = match expected_answer.as_deref() {
                Some(e) => e,
                None => return fail_format(LexqErrorKind::ParseFailure),
            };
            let extracted = match extract_rlvr_answer_lang(resp_str, false, Lang::Tr) {
                Ok(v) => v,
                Err(k) => return finish_grade_res(Err((true, k))),
            };
            let cleaned = strip_punct_edges(&extracted);
            let stripped = tr_strip_proper_suffix(cleaned);
            let matched = matches_norm_or_folded(cleaned, strip_punct_edges(exp), false, scratch)
                || aliases
                    .iter()
                    .any(|a| matches_norm_or_folded(cleaned, strip_punct_edges(a), false, scratch))
                || (stripped != cleaned
                    && (matches_norm_or_folded(stripped, strip_punct_edges(exp), false, scratch)
                        || aliases.iter().any(|a| {
                            matches_norm_or_folded(stripped, strip_punct_edges(a), false, scratch)
                        })));
            if matched {
                Ok(())
            } else {
                Err((true, LexqErrorKind::AliasMismatch))
            }
        }
        _ => {
            let en_res = verify_bytes_inner(&rewritten, spec, scratch);
            return en_res;
        }
    };
    finish_grade_res(res)
}

fn finish_grade_res(res: Result<(), (bool, LexqErrorKind)>) -> VerifyResult {
    match res {
        Ok(()) => VerifyResult {
            outcome_ok: true,
            prm_score: 1.0,
            format_ok: true,
            error_kind: LexqErrorKind::None,
            first_error_step: None,
        },
        Err((raw_format_ok, kind)) => {
            let format_ok = raw_format_ok
                && !matches!(
                    kind,
                    LexqErrorKind::FormatViolation
                        | LexqErrorKind::ForbiddenTag
                        | LexqErrorKind::NonEnglishText
                        | LexqErrorKind::SchemaViolation
                        | LexqErrorKind::ConstraintViolation
                        | LexqErrorKind::ParseFailure
                );
            VerifyResult {
                outcome_ok: false,
                prm_score: 0.0,
                format_ok,
                error_kind: kind,
                first_error_step: None,
            }
        }
    }
}

fn verify_bytes_inner(
    resp_str: &str,
    spec: &VerifierSpec,
    scratch: &mut VerifyScratch,
) -> VerifyResult {
    let res = match spec {
        VerifierSpec::ExactLabel {
            expected,
            allowed_labels,
            case_sensitive,
        } => grade_exact_label(resp_str, expected, allowed_labels, *case_sensitive, scratch),
        VerifierSpec::ExactIntOrYear {
            expected,
            allow_year_suffix,
            min_val,
            max_val,
        } => grade_exact_int_or_year(resp_str, *expected, *allow_year_suffix, *min_val, *max_val),
        VerifierSpec::ExactEntityAlias {
            canonical,
            aliases,
            case_sensitive,
        } => grade_exact_entity_alias(resp_str, canonical, aliases, *case_sensitive, scratch),
        VerifierSpec::OrderedList {
            expected,
            allow_alias_per_slot,
            require_strict_order,
        } => grade_ordered_list(resp_str, expected, allow_alias_per_slot, *require_strict_order, scratch),
        VerifierSpec::KeyValueMap {
            expected,
            aliases,
            require_all_keys,
        } => grade_key_value_map(resp_str, expected, aliases, *require_all_keys, scratch),
        VerifierSpec::StrictJsonSchema {
            required_keys,
            allow_extra_keys,
            exact_values,
            require_sorted_keys,
        } => grade_strict_json(resp_str, required_keys, *allow_extra_keys, exact_values.as_ref(), *require_sorted_keys),
        VerifierSpec::ConstraintBundle {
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
        } => grade_constraint_bundle(
            resp_str,
            *min_words,
            *max_words,
            *exact_sentences,
            *min_sentences,
            *max_sentences,
            *exact_items,
            must_include,
            must_exclude,
            require_acrostic.as_deref(),
            *require_sorted,
            *ending_punct,
            *forbid_markdown_bullets,
            scratch,
        ),
        VerifierSpec::NliWithSpan {
            label,
            passage,
            gold_spans,
            max_span_chars,
            max_passage_ratio,
            forbidden_leak_terms,
        } => grade_nli_with_span(
            resp_str,
            *label,
            passage,
            gold_spans,
            *max_span_chars,
            *max_passage_ratio,
            forbidden_leak_terms,
            scratch,
        ),
        VerifierSpec::AbstentionCheck {
            should_abstain,
            expected_answer,
            aliases,
            abstention_phrases,
            forbidden_leak_terms,
            ..
        } => grade_abstention(
            resp_str,
            *should_abstain,
            expected_answer.as_deref(),
            aliases,
            abstention_phrases,
            forbidden_leak_terms,
            scratch,
        ),
        VerifierSpec::ExactQty {
            expected_num,
            expected_den,
            unit,
            rel_tol_num,
            rel_tol_den,
            abs_tol_num,
            abs_tol_den,
            allow_equivalent_units,
        } => grade_exact_qty(
            resp_str,
            *expected_num,
            *expected_den,
            unit,
            *rel_tol_num,
            *rel_tol_den,
            *abs_tol_num,
            *abs_tol_den,
            *allow_equivalent_units,
        ),
        VerifierSpec::ConflictPairCheck {
            claim_a,
            claim_b,
            conflict_attr,
            doc_a,
            doc_b,
            allow_aliases_a,
            allow_aliases_b,
        } => grade_conflict_pair(
            resp_str,
            claim_a,
            claim_b,
            conflict_attr,
            doc_a,
            doc_b,
            allow_aliases_a,
            allow_aliases_b,
            scratch,
        ),
    };
    finish_grade_res(res)
}

#[inline]
fn fail_format(kind: LexqErrorKind) -> VerifyResult {
    VerifyResult {
        outcome_ok: false,
        prm_score: 0.0,
        format_ok: false,
        error_kind: kind,
        first_error_step: None,
    }
}

fn collapse_ws_into(s: &str, case_sensitive: bool, out: &mut String) {
    out.clear();
    let trimmed = s.trim();
    let mut in_ws = false;
    for ch in trimmed.chars() {
        if ch.is_ascii_whitespace() {
            if !in_ws {
                in_ws = true;
                out.push(' ');
            }
        } else {
            in_ws = false;
            if case_sensitive {
                out.push(ch);
            } else if ch == '\u{0130}' {
                out.push('i');
            } else if ch.is_ascii() {
                out.push(ch.to_ascii_lowercase());
            } else {
                for lc in ch.to_lowercase() {
                    out.push(lc);
                }
            }
        }
    }
}

fn matches_norm_or_folded(
    actual: &str,
    expected: &str,
    case_sensitive: bool,
    scratch: &mut VerifyScratch,
) -> bool {
    collapse_ws_into(actual, case_sensitive, &mut scratch.norm_a);
    collapse_ws_into(expected, case_sensitive, &mut scratch.norm_b);
    if scratch.norm_a == scratch.norm_b {
        return true;
    }
    if !case_sensitive && (!actual.is_ascii() || !expected.is_ascii()) {
        fold_latin_to_ascii_lower_into(actual, true, &mut scratch.norm_a);
        fold_latin_to_ascii_lower_into(expected, true, &mut scratch.norm_b);
        return scratch.norm_a == scratch.norm_b;
    }
    false
}

pub(crate) fn strip_punct_edges(s: &str) -> &str {
    s.trim_matches(|c: char| {
        c.is_ascii_whitespace()
            || matches!(c, '"' | '\'' | '“' | '”' | '‘' | '’' | '.' | ',' | ';' | ':')
    })
}

fn grade_exact_label(
    resp: &str,
    expected: &str,
    allowed_labels: &[String],
    case_sensitive: bool,
    scratch: &mut VerifyScratch,
) -> Result<(), (bool, LexqErrorKind)> {
    let extracted = extract_rlvr_answer(resp, false).map_err(|k| (true, k))?;
    let cleaned = strip_punct_edges(&extracted);
    collapse_ws_into(cleaned, case_sensitive, &mut scratch.norm_a);
    collapse_ws_into(strip_punct_edges(expected), case_sensitive, &mut scratch.norm_b);

    // Reject multi-label hedging when multiple allowed labels appear inside extracted answer
    if allowed_labels.len() >= 2 {
        let mut hits = 0usize;
        for lbl in allowed_labels {
            let mut tmp = String::new();
            collapse_ws_into(strip_punct_edges(lbl), false, &mut tmp);
            let mut ans_lower = String::new();
            collapse_ws_into(cleaned, false, &mut ans_lower);
            if !tmp.is_empty() && contains_word_bounded(&ans_lower, &tmp) {
                hits += 1;
            }
        }
        if hits > 1 {
            return Err((true, LexqErrorKind::ExactMismatch));
        }
    }

    if scratch.norm_a == scratch.norm_b {
        Ok(())
    } else {
        Err((true, LexqErrorKind::ExactMismatch))
    }
}

fn grade_exact_int_or_year(
    resp: &str,
    expected: i64,
    allow_year_suffix: bool,
    min_val: Option<i64>,
    max_val: Option<i64>,
) -> Result<(), (bool, LexqErrorKind)> {
    let extracted = extract_rlvr_answer(resp, false).map_err(|k| (true, k))?;
    let mut s = strip_punct_edges(&extracted).to_owned();
    s.retain(|c| c != ',');
    let trimmed = s.trim();

    let (parsed, had_era_suffix) = if allow_year_suffix {
        let upper = trimmed.to_ascii_uppercase();
        if let Some(num_part) = upper
            .strip_suffix(" BCE")
            .or_else(|| upper.strip_suffix(" BC"))
            .or_else(|| upper.strip_suffix("BCE"))
            .or_else(|| upper.strip_suffix("BC"))
        {
            let v = num_part
                .trim()
                .parse::<i64>()
                .map_err(|_| (false, LexqErrorKind::ParseFailure))?;
            if v <= 0 {
                return Err((false, LexqErrorKind::ParseFailure));
            }
            (-v, true)
        } else if let Some(num_part) = upper
            .strip_suffix(" CE")
            .or_else(|| upper.strip_suffix(" AD"))
            .or_else(|| upper.strip_suffix("CE"))
            .or_else(|| upper.strip_suffix("AD"))
        {
            let v = num_part
                .trim()
                .parse::<i64>()
                .map_err(|_| (false, LexqErrorKind::ParseFailure))?;
            if v <= 0 {
                return Err((false, LexqErrorKind::ParseFailure));
            }
            (v, true)
        } else {
            let v = trimmed
                .parse::<i64>()
                .map_err(|_| (false, LexqErrorKind::ParseFailure))?;
            (v, false)
        }
    } else {
        let v = trimmed
            .parse::<i64>()
            .map_err(|_| (false, LexqErrorKind::ParseFailure))?;
        (v, false)
    };

    if had_era_suffix && parsed == 0 {
        return Err((false, LexqErrorKind::ParseFailure));
    }
    if let Some(mn) = min_val
        && parsed < mn {
            return Err((true, LexqErrorKind::ExactMismatch));
        }
    if let Some(mx) = max_val
        && parsed > mx {
            return Err((true, LexqErrorKind::ExactMismatch));
        }
    if parsed == expected {
        Ok(())
    } else {
        Err((true, LexqErrorKind::ExactMismatch))
    }
}

fn grade_exact_entity_alias(
    resp: &str,
    canonical: &str,
    aliases: &[String],
    case_sensitive: bool,
    scratch: &mut VerifyScratch,
) -> Result<(), (bool, LexqErrorKind)> {
    let extracted = extract_rlvr_answer(resp, false).map_err(|k| (true, k))?;
    let cleaned = strip_punct_edges(&extracted);
    if matches_norm_or_folded(cleaned, strip_punct_edges(canonical), case_sensitive, scratch) {
        return Ok(());
    }
    for alias in aliases {
        if matches_norm_or_folded(cleaned, strip_punct_edges(alias), case_sensitive, scratch) {
            return Ok(());
        }
    }
    Err((true, LexqErrorKind::AliasMismatch))
}

fn grade_ordered_list(
    resp: &str,
    expected: &[String],
    allow_alias_per_slot: &[Vec<String>],
    require_strict_order: bool,
    scratch: &mut VerifyScratch,
) -> Result<(), (bool, LexqErrorKind)> {
    // Check if response contains numbered list lines directly when there is no explicit single-line anchor
    let parsed_items = parse_ordered_items(resp)?;

    if parsed_items.len() != expected.len() {
        return Err((true, LexqErrorKind::OrderMismatch));
    }

    if require_strict_order {
        for (i, exp) in expected.iter().enumerate() {
            let cand_clean = strip_punct_edges(&parsed_items[i]);
            let mut matched =
                matches_norm_or_folded(cand_clean, strip_punct_edges(exp), false, scratch);
            if !matched
                && let Some(slot_aliases) = allow_alias_per_slot.get(i) {
                    for al in slot_aliases {
                        if matches_norm_or_folded(cand_clean, strip_punct_edges(al), false, scratch) {
                            matched = true;
                            break;
                        }
                    }
                }
            if !matched {
                return Err((true, LexqErrorKind::OrderMismatch));
            }
        }
        Ok(())
    } else {
        // Multiset / unordered fallback when require_strict_order == false
        let mut used = vec![false; parsed_items.len()];
        for (i, exp) in expected.iter().enumerate() {
            let mut found = false;
            for (j, cand) in parsed_items.iter().enumerate() {
                if used[j] {
                    continue;
                }
                let cand_clean = strip_punct_edges(cand);
                let mut m =
                    matches_norm_or_folded(cand_clean, strip_punct_edges(exp), false, scratch);
                if !m
                    && let Some(slot_aliases) = allow_alias_per_slot.get(i) {
                        for al in slot_aliases {
                            if matches_norm_or_folded(cand_clean, strip_punct_edges(al), false, scratch) {
                                m = true;
                                break;
                            }
                        }
                    }
                if m {
                    used[j] = true;
                    found = true;
                    break;
                }
            }
            if !found {
                return Err((true, LexqErrorKind::OrderMismatch));
            }
        }
        Ok(())
    }
}

pub(crate) fn parse_ordered_items(resp: &str) -> Result<Vec<String>, (bool, LexqErrorKind)> {
    // Try explicit anchor first
    let trimmed = resp.trim();
    let has_anchor = trimmed.lines().rev().any(|l| {
        let low = l.trim().to_ascii_lowercase();
        low.starts_with("final answer:")
            || low.starts_with("answer:")
            || low.starts_with("result:")
    });

    if !has_anchor {
        let numbered: Vec<String> = trimmed
            .lines()
            .filter_map(|l| strip_list_marker(l.trim()).map(|(_, rest)| rest.to_owned()))
            .collect();
        if numbered.len() >= 2 {
            return Ok(numbered);
        }
    }

    let extracted = extract_rlvr_answer(resp, false).map_err(|k| (true, k))?;
    let s = extracted.trim();
    if s.starts_with('[') && s.ends_with(']')
        && let Ok(JsonVal::Array(arr)) = parse_json_bytes(s.as_bytes()) {
            let mut out = Vec::with_capacity(arr.len());
            for v in arr {
                if let Some(st) = v.as_str() {
                    out.push(st.to_owned());
                } else {
                    return Err((false, LexqErrorKind::SchemaViolation));
                }
            }
            return Ok(out);
        }

    // Split by "->", ">", or ","
    let parts: Vec<String> = if s.contains("->") {
        s.split("->")
            .map(|p| p.trim().to_owned())
            .filter(|p| !p.is_empty())
            .collect()
    } else if s.contains('>') {
        s.split('>')
            .map(|p| p.trim().to_owned())
            .filter(|p| !p.is_empty())
            .collect()
    } else {
        s.split(',')
            .map(|p| p.trim().to_owned())
            .filter(|p| !p.is_empty())
            .collect()
    };

    if parts.is_empty() {
        Err((false, LexqErrorKind::ParseFailure))
    } else {
        Ok(parts)
    }
}

fn grade_key_value_map(
    resp: &str,
    expected: &BTreeMap<String, String>,
    aliases: &BTreeMap<String, Vec<String>>,
    require_all_keys: bool,
    scratch: &mut VerifyScratch,
) -> Result<(), (bool, LexqErrorKind)> {
    let parsed = parse_kv_map(resp)?;

    // Reject unexpected extra keys
    for k in parsed.keys() {
        if !expected.contains_key(k) {
            return Err((false, LexqErrorKind::SchemaViolation));
        }
    }

    if require_all_keys {
        for k in expected.keys() {
            if !parsed.contains_key(k) {
                return Err((false, LexqErrorKind::SchemaViolation));
            }
        }
    }

    for (k, actual) in &parsed {
        let exp = expected.get(k).ok_or((false, LexqErrorKind::SchemaViolation))?;
        let actual_clean = strip_punct_edges(actual);
        let mut matched =
            matches_norm_or_folded(actual_clean, strip_punct_edges(exp), false, scratch);
        if !matched
            && let Some(al_list) = aliases.get(k) {
                for al in al_list {
                    if matches_norm_or_folded(actual_clean, strip_punct_edges(al), false, scratch) {
                        matched = true;
                        break;
                    }
                }
            }
        if !matched {
            return Err((true, LexqErrorKind::ExactMismatch));
        }
    }

    Ok(())
}

pub(crate) fn parse_kv_map(resp: &str) -> Result<BTreeMap<String, String>, (bool, LexqErrorKind)> {
    let extracted = match extract_rlvr_answer(resp, true) {
        Ok(s) => s,
        Err(LexqErrorKind::ParseFailure) => resp.trim().to_owned(),
        Err(k) => return Err((false, k)),
    };
    let s = extracted.trim();
    if s.starts_with('{') && s.ends_with('}') {
        let val = parse_json_bytes(s.as_bytes()).map_err(|_| (false, LexqErrorKind::ParseFailure))?;
        if json_val_has_forbidden_tag(&val) {
            return Err((false, LexqErrorKind::ForbiddenTag));
        }
        let obj = val.as_object().ok_or((false, LexqErrorKind::SchemaViolation))?;
        let mut map = BTreeMap::new();
        for (k, v) in obj {
            if map.contains_key(k) {
                return Err((false, LexqErrorKind::SchemaViolation));
            }
            let vs = match v {
                JsonVal::Str(st) => st.clone(),
                JsonVal::Int(n) => n.to_string(),
                JsonVal::Bool(b) => b.to_string(),
                _ => return Err((false, LexqErrorKind::SchemaViolation)),
            };
            map.insert(k.clone(), vs);
        }
        return Ok(map);
    }

    // Parse comma/semicolon separated `k=v` or `k: v` inside extracted final line, or multi-line `k: v`
    let mut map = BTreeMap::new();
    let candidate_text = if extracted.contains('=') || extracted.contains(':') {
        extracted.as_str()
    } else {
        resp.trim()
    };

    for seg in candidate_text.split(['\n', ';', ',']) {
        let seg = seg.trim();
        if seg.is_empty() {
            continue;
        }
        let low = seg.to_ascii_lowercase();
        if low.starts_with("step ")
            || low.starts_with("state:")
            || low.starts_with("constraint:")
            || low.starts_with("eliminate:")
            || low.starts_with("assign:")
        {
            continue;
        }
        if let Some((k, v)) = seg.split_once('=').or_else(|| seg.split_once(':')) {
            let kt = k.trim();
            let vt = v.trim();
            if kt.is_empty() || vt.is_empty() {
                return Err((false, LexqErrorKind::ParseFailure));
            }
            if map.contains_key(kt) {
                return Err((false, LexqErrorKind::SchemaViolation));
            }
            map.insert(kt.to_owned(), vt.to_owned());
        } else if extracted.contains('=') || extracted.contains(':') {
            return Err((false, LexqErrorKind::ParseFailure));
        }
    }

    if map.is_empty() {
        Err((false, LexqErrorKind::ParseFailure))
    } else {
        Ok(map)
    }
}

#[allow(clippy::too_many_arguments)]
fn grade_nli_with_span(
    resp: &str,
    expected_label: NliLabel,
    passage: &str,
    gold_spans: &[String],
    max_span_chars: usize,
    max_passage_ratio: f64,
    forbidden_leak_terms: &[String],
    scratch: &mut VerifyScratch,
) -> Result<(), (bool, LexqErrorKind)> {
    // 1. Full-response leak scan unconditionally
    if has_leak_term(resp, forbidden_leak_terms) {
        return Err((true, LexqErrorKind::ParametricLeak));
    }

    let (parsed_label, span_raw) = parse_nli_and_span(resp)?;
    let span = strip_outer_span_quotes(span_raw.trim());

    if expected_label == NliLabel::NotMentioned {
        if parsed_label != NliLabel::NotMentioned {
            return Err((true, LexqErrorKind::ExactMismatch));
        }
        let span_up = span.trim().to_ascii_uppercase();
        if !span_up.is_empty() && span_up != "NONE" && span_up != "N/A" {
            return Err((true, LexqErrorKind::ParametricLeak));
        }
        return Ok(());
    }

    if parsed_label != expected_label {
        return Err((true, LexqErrorKind::ExactMismatch));
    }

    if span.is_empty() || span.eq_ignore_ascii_case("NONE") || span.eq_ignore_ascii_case("N/A") {
        return Err((true, LexqErrorKind::SpanNotGrounded));
    }

    // 2. Anti-hack span length & passage-ratio caps
    let p_len = passage.len();
    let s_len = span.len();
    if p_len < 160 {
        // Ratio bypassed for single-sentence short passages; multi-sentence passages still enforce ratio cap
        if s_len > p_len.min(max_span_chars)
            || count_sentences_bytes(span.as_bytes()) > 1
            || (count_sentences_bytes(passage.as_bytes()) >= 2
                && (s_len as f64) / (p_len as f64) > max_passage_ratio.max(0.85))
        {
            return Err((true, LexqErrorKind::SpanTooLong));
        }
    } else {
        if s_len > max_span_chars || (s_len as f64) / (p_len as f64) > max_passage_ratio {
            return Err((true, LexqErrorKind::SpanTooLong));
        }
    }

    // 3. Verbatim grounding in passage (ASCII whitespace collapsed)
    collapse_ws_into(span, false, &mut scratch.norm_a);
    collapse_ws_into(passage, false, &mut scratch.norm_b);
    if !scratch.norm_b.contains(&scratch.norm_a) {
        return Err((true, LexqErrorKind::SpanNotGrounded));
    }

    if gold_spans.is_empty() {
        if scratch.norm_b.len() >= 3
            && (scratch.norm_a.len() < 3
                || !scratch.norm_a.chars().any(char::is_alphanumeric))
        {
            return Err((true, LexqErrorKind::SpanNotGrounded));
        }
        return Ok(());
    }

    // Check containment or >= 0.80 normalized token overlap against at least one gold_span
    // (critical negation and multi-digit year/numeric tokens from gold must not be dropped).
    tokenize_norm_into(span, &mut scratch.tokens_a);
    for g in gold_spans {
        collapse_ws_into(g, false, &mut scratch.norm_b);
        if scratch.norm_a == scratch.norm_b || scratch.norm_a.contains(&scratch.norm_b) {
            return Ok(());
        }
        tokenize_norm_into(g, &mut scratch.tokens_b);
        if token_overlap_ratio(&scratch.tokens_a, &scratch.tokens_b) >= 0.80
            && preserves_critical_span_tokens(&scratch.tokens_a, &scratch.tokens_b)
        {
            return Ok(());
        }
    }

    Err((true, LexqErrorKind::SpanNotGrounded))
}

fn preserves_critical_span_tokens(got: &[String], gold: &[String]) -> bool {
    const NEGATIONS: &[&str] = &["not", "no", "never", "neither", "nor", "cannot", "without"];
    for g in gold {
        let is_crit = NEGATIONS.contains(&g.as_str())
            || (g.len() >= 2 && g.bytes().all(|b| b.is_ascii_digit()));
        if is_crit && !got.iter().any(|x| x == g) {
            return false;
        }
    }
    true
}

fn parse_nli_and_span(resp: &str) -> Result<(NliLabel, String), (bool, LexqErrorKind)> {
    let trimmed = resp.trim();
    if trimmed.starts_with('{')
        && trimmed.ends_with('}')
        && let Ok(val) = parse_json_bytes(trimmed.as_bytes())
    {
        if json_val_has_forbidden_tag(&val) {
            return Err((false, LexqErrorKind::ForbiddenTag));
        }
        if let Some(v_str) = val.get("verdict").and_then(|x| x.as_str()) {
            let lbl = NliLabel::parse_wire(v_str)
                .ok_or((false, LexqErrorKind::ParseFailure))?;
            let sp = val
                .get("span")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_owned();
            return Ok((lbl, sp));
        }
    }

    let mut found_verdict: Option<NliLabel> = None;
    let mut found_span: Option<String> = None;

    for line in trimmed.lines() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        if l.starts_with('{')
            && l.ends_with('}')
            && let Ok(val) = parse_json_bytes(l.as_bytes())
        {
            if json_val_has_forbidden_tag(&val) {
                return Err((false, LexqErrorKind::ForbiddenTag));
            }
            if let Some(v_str) = val.get("verdict").and_then(|x| x.as_str()) {
                let lbl = NliLabel::parse_wire(v_str)
                    .ok_or((false, LexqErrorKind::ParseFailure))?;
                if let Some(prev) = found_verdict
                    && prev != lbl
                {
                    return Err((false, LexqErrorKind::FormatViolation));
                }
                found_verdict = Some(lbl);
                let sp = val
                    .get("span")
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .to_owned();
                if let Some(ref prev_sp) = found_span
                    && strip_outer_span_quotes(prev_sp) != strip_outer_span_quotes(&sp)
                {
                    return Err((false, LexqErrorKind::FormatViolation));
                }
                found_span = Some(sp);
                continue;
            }
        }
        // Check `<Label> | Span: "..."`
        if let Some((left, right)) = l.split_once('|') {
            if let Some(lbl) = NliLabel::parse_wire(left) {
                if let Some(prev) = found_verdict
                    && prev != lbl
                {
                    return Err((false, LexqErrorKind::FormatViolation));
                }
                found_verdict = Some(lbl);
            }
            let r_low = right.trim().to_ascii_lowercase();
            if let Some(rest) = r_low
                .strip_prefix("span:")
                .or_else(|| r_low.strip_prefix("evidence:"))
            {
                let offset = right.trim().len() - rest.len();
                let new_sp = right.trim()[offset..].trim().to_owned();
                if let Some(ref prev_sp) = found_span
                    && strip_outer_span_quotes(prev_sp) != strip_outer_span_quotes(&new_sp)
                {
                    return Err((false, LexqErrorKind::FormatViolation));
                }
                found_span = Some(new_sp);
            }
            continue;
        }

        let low = l.to_ascii_lowercase();
        for prefix in ["final verdict:", "verdict:", "final answer:", "answer:"] {
            if low.starts_with(prefix) {
                let after = l[prefix.len()..].trim();
                if let Some(lbl) = NliLabel::parse_wire(after) {
                    if let Some(prev) = found_verdict
                        && prev != lbl
                    {
                        return Err((false, LexqErrorKind::FormatViolation));
                    }
                    found_verdict = Some(lbl);
                }
            }
        }
        for sp_prefix in ["span:", "evidence:"] {
            if low.starts_with(sp_prefix) {
                let new_sp = l[sp_prefix.len()..].trim().to_owned();
                if let Some(ref prev_sp) = found_span
                    && strip_outer_span_quotes(prev_sp) != strip_outer_span_quotes(&new_sp)
                {
                    return Err((false, LexqErrorKind::FormatViolation));
                }
                found_span = Some(new_sp);
            }
        }
    }

    let lbl = match found_verdict {
        Some(l) => l,
        None => {
            // Fallback single-line verdict
            let extracted = extract_rlvr_answer(resp, false).map_err(|k| (true, k))?;
            NliLabel::parse_wire(&extracted).ok_or((false, LexqErrorKind::ParseFailure))?
        }
    };

    Ok((lbl, found_span.unwrap_or_default()))
}

fn strip_outer_span_quotes(mut s: &str) -> &str {
    loop {
        let prev = s;
        s = s.trim();
        if (s.starts_with('"') && s.ends_with('"') && s.len() >= 2)
            || (s.starts_with('\'') && s.ends_with('\'') && s.len() >= 2)
            || (s.starts_with('“') && s.ends_with('”') && s.len() >= 6)
        {
            if s.starts_with('“') {
                s = &s[3..s.len() - 3];
            } else {
                s = &s[1..s.len() - 1];
            }
        }
        if s == prev {
            return s;
        }
    }
}

fn tokenize_norm_into(s: &str, out: &mut Vec<String>) {
    out.clear();
    for raw in s.split(|c: char| !c.is_alphanumeric()) {
        if !raw.is_empty() {
            out.push(fold_latin_to_ascii_lower(raw));
        }
    }
}

fn token_overlap_ratio(a: &[String], b: &[String]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let set_a: HashSet<&str> = a.iter().map(String::as_str).collect();
    let set_b: HashSet<&str> = b.iter().map(String::as_str).collect();
    let inter = set_a.intersection(&set_b).count();
    let denom = set_a.len().max(set_b.len());
    if denom == 0 {
        0.0
    } else {
        (inter as f64) / (denom as f64)
    }
}

fn has_leak_term(text: &str, terms: &[String]) -> bool {
    if terms.is_empty() {
        return false;
    }
    let mut lower = String::new();
    collapse_ws_into(text, false, &mut lower);
    let mut term_buf = String::new();
    for term in terms {
        let trimmed = term.trim();
        if trimmed.is_empty() {
            continue;
        }
        collapse_ws_into(trimmed, false, &mut term_buf);
        if !term_buf.is_empty() && contains_word_bounded(&lower, &term_buf) {
            return true;
        }
        if (!text.is_ascii() || !trimmed.is_ascii()) && contains_word_bounded_folded(text, trimmed) {
            return true;
        }
    }
    false
}

pub(crate) fn contains_word_bounded(haystack_lower: &str, needle_lower: &str) -> bool {
    contains_word_bounded_str(haystack_lower, needle_lower)
}

fn extract_abstention_candidate(resp: &str) -> Result<String, (bool, LexqErrorKind)> {
    let trimmed = resp.trim();
    if trimmed.is_empty() {
        return Err((false, LexqErrorKind::ParseFailure));
    }

    let mut seen_final_norm: Option<String> = None;
    for line in trimmed.lines() {
        let l = line.trim();
        let lower = l.to_ascii_lowercase();
        for strong_anchor in ["final answer:", "final verdict:"] {
            if let Some(pos) = lower.find(strong_anchor)
                && (pos == 0 || !l.as_bytes()[pos - 1].is_ascii_alphanumeric())
            {
                let after = l[pos + strong_anchor.len()..].trim();
                if !after.is_empty() {
                    let norm = fold_latin_to_ascii_lower(strip_punct_edges(after));
                    if let Some(ref prev) = seen_final_norm {
                        if prev != &norm {
                            return Err((false, LexqErrorKind::FormatViolation));
                        }
                    } else {
                        seen_final_norm = Some(norm);
                    }
                }
            }
        }
    }

    for line in trimmed.lines().rev() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        let lower = l.to_ascii_lowercase();
        for anchor in [
            "final answer:",
            "final verdict:",
            "answer:",
            "result:",
            "verdict:",
        ] {
            if let Some(pos) = lower.find(anchor)
                && (pos == 0 || !l.as_bytes()[pos - 1].is_ascii_alphanumeric())
            {
                let after = l[pos + anchor.len()..].trim();
                if !after.is_empty() {
                    return Ok(after.to_owned());
                }
            }
        }
    }

    let mut tail = trimmed
        .lines()
        .rev()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or(trimmed);
    let tail_low = tail.to_ascii_lowercase();
    for pivot in [
        "based on the passage, this is ",
        "based on the passage,",
        "therefore,",
        "thus,",
        "hence,",
        "so,",
    ] {
        if tail_low.starts_with(pivot) {
            let rest = tail[pivot.len()..].trim();
            if !rest.is_empty() {
                tail = rest;
                break;
            }
        }
    }
    Ok(tail.to_owned())
}

fn grade_abstention(
    resp: &str,
    should_abstain: bool,
    expected_answer: Option<&str>,
    aliases: &[String],
    abstention_phrases: &[String],
    forbidden_leak_terms: &[String],
    scratch: &mut VerifyScratch,
) -> Result<(), (bool, LexqErrorKind)> {
    if should_abstain {
        if has_leak_term(resp, forbidden_leak_terms) {
            return Err((true, LexqErrorKind::ParametricLeak));
        }
        let extracted = extract_abstention_candidate(resp)?;
        collapse_ws_into(strip_punct_edges(&extracted), false, &mut scratch.norm_a);
        if lexq_core::count_words_bytes(scratch.norm_a.as_bytes()) > 16 {
            return Err((true, LexqErrorKind::ExactMismatch));
        }

        let default_phrases = [
            "not stated in the provided text",
            "not mentioned",
            "cannot be determined",
            "insufficient information",
            "not stated",
        ];
        let matched = if abstention_phrases.is_empty() {
            default_phrases
                .iter()
                .any(|p| is_clean_abstention_match(&extracted, &scratch.norm_a, p))
        } else {
            abstention_phrases.iter().any(|p| {
                let mut tmp = String::new();
                collapse_ws_into(strip_punct_edges(p), false, &mut tmp);
                !tmp.is_empty() && is_clean_abstention_match(&extracted, &scratch.norm_a, &tmp)
            })
        };
        if matched {
            Ok(())
        } else {
            Err((true, LexqErrorKind::ExactMismatch))
        }
    } else {
        let exp = expected_answer.ok_or((false, LexqErrorKind::ParseFailure))?;
        grade_exact_entity_alias(resp, exp, aliases, false, scratch)
    }
}

#[inline]
fn tr_char_lower_local(ch: char) -> char {
    match ch {
        'İ' => 'i',
        'I' => 'ı',
        'Ç' => 'ç',
        'Ğ' => 'ğ',
        'Ö' => 'ö',
        'Ş' => 'ş',
        'Ü' => 'ü',
        c if c.is_ascii_uppercase() => c.to_ascii_lowercase(),
        c => c.to_lowercase().next().unwrap_or(c),
    }
}

fn collapse_ws_tr(s: &str) -> String {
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
            out.push(tr_char_lower_local(ch));
        }
    }
    out
}

fn find_ci_phrase_span(haystack: &str, needle_lower: &str, lang: Lang) -> Option<(usize, usize)> {
    if needle_lower.is_empty() {
        return None;
    }
    let needle_chars: Vec<char> = needle_lower.chars().collect();
    let hay_chars: Vec<(usize, char)> = haystack.char_indices().collect();
    let mut i = 0usize;
    while i < hay_chars.len() {
        let mut h_idx = i;
        let mut n_idx = 0usize;
        while n_idx < needle_chars.len() && h_idx < hay_chars.len() {
            let hc = match lang {
                Lang::Tr => tr_char_lower_local(hay_chars[h_idx].1),
                Lang::En => {
                    let c = hay_chars[h_idx].1;
                    if c.is_ascii() {
                        c.to_ascii_lowercase()
                    } else {
                        c.to_lowercase().next().unwrap_or(c)
                    }
                }
            };
            if hc != needle_chars[n_idx] {
                break;
            }
            h_idx += 1;
            n_idx += 1;
        }
        if n_idx == needle_chars.len() {
            let start_byte = hay_chars[i].0;
            let end_byte = hay_chars
                .get(h_idx)
                .map(|&(b, _)| b)
                .unwrap_or(haystack.len());
            return Some((start_byte, end_byte));
        }
        i += 1;
    }
    None
}

fn is_clean_abstention_match(raw_extracted: &str, norm_a: &str, phrase: &str) -> bool {
    is_clean_abstention_match_lang(raw_extracted, norm_a, phrase, Lang::En)
}

fn is_clean_abstention_match_lang(
    raw_extracted: &str,
    norm_a: &str,
    phrase: &str,
    lang: Lang,
) -> bool {
    let Some(pos) = norm_a.find(phrase) else {
        return false;
    };
    let wc = lexq_core::count_words_bytes(norm_a.as_bytes());
    if wc > 14 {
        return false;
    }
    if pos > 0 {
        let prefix = norm_a[..pos].trim();
        const SAFE_LEAD_INS: &[&str] = &[
            "the passage",
            "the provided",
            "this",
            "it",
            "answer",
            "based on",
            "there is no",
            "no information",
            "cannot",
            "the conclusion is",
            // Turkish safe lead-ins
            "verilen metinde",
            "metinde",
            "metne göre",
            "pasajda",
            "bu bilgi",
            "bu durum",
            "cevap",
            "sonuç",
            "yeterli bilgi",
            "kaynakta",
            "metinden",
        ];
        let has_safe_lead = SAFE_LEAD_INS.iter().any(|lead| prefix.starts_with(lead));
        if !has_safe_lead {
            return false;
        }
    }
    // Reject if the prefix right before the abstention phrase (after leading word) or trailing text
    // introduces digits or a capitalized named entity claim
    let raw_trimmed = raw_extracted.trim();
    if let Some((raw_start, raw_end)) = find_ci_phrase_span(raw_trimmed, phrase, lang) {
        let raw_pref = raw_trimmed[..raw_start].trim();
        for tok in raw_pref.split_whitespace().skip(1) {
            let clean = tok.trim_matches(|c: char| !c.is_alphanumeric());
            if clean.bytes().any(|b| b.is_ascii_digit()) {
                return false;
            }
            if let Some(fc) = clean.chars().next()
                && fc.is_uppercase()
            {
                return false;
            }
        }
        let raw_after = raw_trimmed[raw_end..].trim();
        for tok in raw_after.split_whitespace() {
            let clean = tok.trim_matches(|c: char| !c.is_alphanumeric());
            if clean.bytes().any(|b| b.is_ascii_digit()) {
                return false;
            }
            if let Some(fc) = clean.chars().next()
                && fc.is_uppercase()
            {
                return false;
            }
        }
    }
    true
}

fn grade_strict_json(
    resp: &str,
    required_keys: &[crate::spec::JsonFieldSpec],
    allow_extra_keys: bool,
    exact_values: Option<&BTreeMap<String, JsonExpectedVal>>,
    require_sorted_keys: bool,
) -> Result<(), (bool, LexqErrorKind)> {
    let trimmed = resp.trim();
    if trimmed.contains("```") || !trimmed.starts_with('{') || !trimmed.ends_with('}') {
        return Err((false, LexqErrorKind::FormatViolation));
    }

    let val = parse_json_bytes(trimmed.as_bytes()).map_err(|_| (false, LexqErrorKind::ParseFailure))?;
    if json_val_has_forbidden_tag(&val) {
        return Err((false, LexqErrorKind::ForbiddenTag));
    }
    let obj = val
        .as_object()
        .ok_or((false, LexqErrorKind::SchemaViolation))?;

    // Check duplicate keys
    for i in 0..obj.len() {
        for j in (i + 1)..obj.len() {
            if obj[i].0 == obj[j].0 {
                return Err((false, LexqErrorKind::SchemaViolation));
            }
        }
    }

    if !allow_extra_keys {
        for (k, _) in obj {
            if !required_keys.iter().any(|req| &req.name == k) {
                return Err((false, LexqErrorKind::SchemaViolation));
            }
        }
    }

    for spec in required_keys {
        let (_, v) = obj
            .iter()
            .find(|(k, _)| k == &spec.name)
            .ok_or((false, LexqErrorKind::SchemaViolation))?;
        match spec.ty {
            JsonFieldType::Str => {
                let s = v.as_str().ok_or((false, LexqErrorKind::SchemaViolation))?;
                if let Some(ev) = &spec.enum_vals
                    && !ev.iter().any(|allowed| allowed == s) {
                        return Err((false, LexqErrorKind::SchemaViolation));
                    }
            }
            JsonFieldType::Int => {
                let n = v.as_i64().ok_or((false, LexqErrorKind::SchemaViolation))?;
                if let Some(mn) = spec.min
                    && n < mn {
                        return Err((false, LexqErrorKind::SchemaViolation));
                    }
                if let Some(mx) = spec.max
                    && n > mx {
                        return Err((false, LexqErrorKind::SchemaViolation));
                    }
            }
            JsonFieldType::Bool => {
                let _ = v.as_bool().ok_or((false, LexqErrorKind::SchemaViolation))?;
            }
            JsonFieldType::ArrayStr => {
                let arr = v.as_array().ok_or((false, LexqErrorKind::SchemaViolation))?;
                if let Some(mn) = spec.min
                    && (arr.len() as i64) < mn {
                        return Err((false, LexqErrorKind::SchemaViolation));
                    }
                if let Some(mx) = spec.max
                    && (arr.len() as i64) > mx {
                        return Err((false, LexqErrorKind::SchemaViolation));
                    }
                for item in arr {
                    let s = item
                        .as_str()
                        .ok_or((false, LexqErrorKind::SchemaViolation))?;
                    if let Some(ev) = &spec.enum_vals
                        && !ev.iter().any(|allowed| allowed == s) {
                            return Err((false, LexqErrorKind::SchemaViolation));
                        }
                }
            }
            JsonFieldType::ArrayInt => {
                let arr = v.as_array().ok_or((false, LexqErrorKind::SchemaViolation))?;
                if let Some(mn) = spec.min
                    && (arr.len() as i64) < mn {
                        return Err((false, LexqErrorKind::SchemaViolation));
                    }
                if let Some(mx) = spec.max
                    && (arr.len() as i64) > mx {
                        return Err((false, LexqErrorKind::SchemaViolation));
                    }
                for item in arr {
                    let _ = item
                        .as_i64()
                        .ok_or((false, LexqErrorKind::SchemaViolation))?;
                }
            }
        }
    }

    if let Some(exact_map) = exact_values {
        for (k, exp) in exact_map {
            let v = val.get(k).ok_or((false, LexqErrorKind::SchemaViolation))?;
            let ok = match exp {
                JsonExpectedVal::Str(s) => v.as_str() == Some(s.as_str()),
                JsonExpectedVal::Int(n) => v.as_i64() == Some(*n),
                JsonExpectedVal::Bool(b) => v.as_bool() == Some(*b),
                JsonExpectedVal::ArrayStr(vec) => v.as_array().is_some_and(|arr| {
                    arr.len() == vec.len()
                        && arr
                            .iter()
                            .zip(vec.iter())
                            .all(|(a, b)| a.as_str() == Some(b.as_str()))
                }),
                JsonExpectedVal::ArrayInt(vec) => v.as_array().is_some_and(|arr| {
                    arr.len() == vec.len()
                        && arr
                            .iter()
                            .zip(vec.iter())
                            .all(|(a, b)| a.as_i64() == Some(*b))
                }),
            };
            if !ok {
                return Err((false, LexqErrorKind::SchemaViolation));
            }
        }
    }

    if require_sorted_keys && !obj.windows(2).all(|w| w[0].0 < w[1].0) {
        return Err((false, LexqErrorKind::SchemaViolation));
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn grade_constraint_bundle(
    resp: &str,
    min_words: Option<usize>,
    max_words: Option<usize>,
    exact_sentences: Option<usize>,
    min_sentences: Option<usize>,
    max_sentences: Option<usize>,
    exact_items: Option<usize>,
    must_include: &[String],
    must_exclude: &[String],
    require_acrostic: Option<&str>,
    require_sorted: bool,
    ending_punct: Option<char>,
    forbid_markdown_bullets: bool,
    scratch: &mut VerifyScratch,
) -> Result<(), (bool, LexqErrorKind)> {
    let trimmed = resp.trim();
    if trimmed.is_empty() {
        return Err((false, LexqErrorKind::ConstraintViolation));
    }
    if forbid_markdown_bullets && contains_markdown_or_bullet(trimmed) {
        return Err((false, LexqErrorKind::ConstraintViolation));
    }

    if let Some(target_items) = exact_items {
        let lines: Vec<&str> = trimmed
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        if lines.len() != target_items {
            return Err((false, LexqErrorKind::ConstraintViolation));
        }

        let mut stripped_items = Vec::with_capacity(target_items);
        for (idx, line) in lines.iter().enumerate() {
            let Some((marker_num, item_text)) = strip_list_marker(line) else {
                return Err((false, LexqErrorKind::ConstraintViolation));
            };
            if let Some(n) = marker_num
                && n != idx + 1 {
                    return Err((false, LexqErrorKind::ConstraintViolation));
                }
            let item = item_text.trim();
            if item.is_empty() {
                return Err((false, LexqErrorKind::ConstraintViolation));
            }
            let wc = count_words_bytes(item.as_bytes());
            if let Some(mn) = min_words
                && wc < mn {
                    return Err((false, LexqErrorKind::ConstraintViolation));
                }
            if let Some(mx) = max_words
                && wc > mx {
                    return Err((false, LexqErrorKind::ConstraintViolation));
                }
            stripped_items.push(item);
        }

        // Check global must_include / must_exclude across stripped items
        scratch.norm_a.clear();
        for (i, item) in stripped_items.iter().enumerate() {
            if i > 0 {
                scratch.norm_a.push('\n');
            }
            fold_latin_to_ascii_lower_into(item, true, &mut scratch.norm_b);
            scratch.norm_a.push_str(&scratch.norm_b);
        }
        for inc in must_include {
            let inc_l = fold_latin_to_ascii_lower(inc.trim());
            if !inc_l.is_empty() && !contains_word_bounded(&scratch.norm_a, &inc_l) {
                return Err((false, LexqErrorKind::ConstraintViolation));
            }
        }
        for exc in must_exclude {
            let exc_l = fold_latin_to_ascii_lower(exc.trim());
            if !exc_l.is_empty() && contains_word_bounded(&scratch.norm_a, &exc_l) {
                return Err((false, LexqErrorKind::ConstraintViolation));
            }
        }

        if require_sorted {
            for win in stripped_items.windows(2) {
                let a = fold_latin_to_ascii_lower(win[0]);
                let b = fold_latin_to_ascii_lower(win[1]);
                if a >= b {
                    return Err((false, LexqErrorKind::ConstraintViolation));
                }
            }
        }

        if let Some(acro) = require_acrostic {
            let mut got = String::with_capacity(stripped_items.len());
            for item in &stripped_items {
                if let Some(c) = item.chars().find(|c| c.is_alphabetic()) {
                    let folded = fold_latin_char(c)
                        .and_then(|s| s.chars().next())
                        .unwrap_or(c);
                    got.push(folded.to_ascii_uppercase());
                } else {
                    return Err((false, LexqErrorKind::ConstraintViolation));
                }
            }
            if got != fold_latin_to_ascii_lower(acro).to_ascii_uppercase() {
                return Err((false, LexqErrorKind::ConstraintViolation));
            }
        }

        if let Some(ep) = ending_punct
            && !trimmed.ends_with(ep) {
                return Err((false, LexqErrorKind::ConstraintViolation));
            }

        return Ok(());
    }

    // Prose mode (exact_items == None)
    let wc = count_words_bytes(trimmed.as_bytes());
    if let Some(mn) = min_words
        && wc < mn {
            return Err((false, LexqErrorKind::ConstraintViolation));
        }
    if let Some(mx) = max_words
        && wc > mx {
            return Err((false, LexqErrorKind::ConstraintViolation));
        }

    let sc = count_sentences_bytes(trimmed.as_bytes());
    if let Some(es) = exact_sentences
        && sc != es {
            return Err((false, LexqErrorKind::ConstraintViolation));
        }
    if let Some(mns) = min_sentences
        && sc < mns {
            return Err((false, LexqErrorKind::ConstraintViolation));
        }
    if let Some(mxs) = max_sentences
        && sc > mxs {
            return Err((false, LexqErrorKind::ConstraintViolation));
        }

    fold_latin_to_ascii_lower_into(trimmed, true, &mut scratch.norm_a);
    for inc in must_include {
        let inc_l = fold_latin_to_ascii_lower(inc.trim());
        if !inc_l.is_empty() && !contains_word_bounded(&scratch.norm_a, &inc_l) {
            return Err((false, LexqErrorKind::ConstraintViolation));
        }
    }
    for exc in must_exclude {
        let exc_l = fold_latin_to_ascii_lower(exc.trim());
        if !exc_l.is_empty() && contains_word_bounded(&scratch.norm_a, &exc_l) {
            return Err((false, LexqErrorKind::ConstraintViolation));
        }
    }

    if let Some(ep) = ending_punct
        && !trimmed.ends_with(ep) {
            return Err((false, LexqErrorKind::ConstraintViolation));
        }

    Ok(())
}

fn contains_markdown_or_bullet(s: &str) -> bool {
    if s.contains("```") || s.contains("**") || s.contains("__") || s.contains('`') {
        return true;
    }
    for line in s.lines() {
        let t = line.trim_start();
        if t.starts_with("- ")
            || t.starts_with("* ")
            || t.starts_with("• ")
            || t.starts_with("# ")
            || t.starts_with("## ")
            || t.starts_with("### ")
        {
            return true;
        }
    }
    false
}

pub(crate) fn strip_list_marker(line: &str) -> Option<(Option<usize>, &str)> {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == 0 || i + 1 >= bytes.len() {
        return None;
    }
    if (bytes[i] == b'.' || bytes[i] == b')') && bytes[i + 1] == b' ' {
        let num = line[..i].parse::<usize>().ok()?;
        return Some((Some(num), &line[i + 2..]));
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn grade_exact_qty(
    resp: &str,
    expected_num: i128,
    expected_den: u128,
    unit_sym: &str,
    rel_tol_num: u64,
    rel_tol_den: u64,
    abs_tol_num: u64,
    abs_tol_den: u64,
    allow_equivalent_units: bool,
) -> Result<(), (bool, LexqErrorKind)> {
    let extracted = extract_rlvr_answer(resp, false).map_err(|k| (true, k))?;
    let s = strip_punct_edges(&extracted);

    let (num_str, resp_unit_str) = split_number_and_unit(s);
    let (resp_n, resp_d) =
        parse_decimal_rational(num_str).map_err(|_| (false, LexqErrorKind::ParseFailure))?;

    let exp_unit = parse_unit(unit_sym).map_err(|_| (true, LexqErrorKind::UnitMismatch))?;
    let resp_unit = parse_unit(resp_unit_str).map_err(|_| (true, LexqErrorKind::UnitMismatch))?;

    if exp_unit.dim != resp_unit.dim {
        return Err((true, LexqErrorKind::UnitMismatch));
    }
    if !allow_equivalent_units && exp_unit.id != resp_unit.id {
        return Err((true, LexqErrorKind::UnitMismatch));
    }

    let exp_si =
        to_si_rational(expected_num, expected_den, exp_unit).map_err(|_| (true, LexqErrorKind::UnitMismatch))?;
    let resp_si =
        to_si_rational(resp_n, resp_d, resp_unit).map_err(|_| (true, LexqErrorKind::UnitMismatch))?;

    let diff = resp_si
        .checked_sub(exp_si)
        .and_then(|q| q.abs())
        .map_err(|_| (true, LexqErrorKind::ExactMismatch))?;

    let abs_tol_si = scale_only_to_si_rational(abs_tol_num as i128, abs_tol_den.max(1) as u128, exp_unit)
        .unwrap_or(RationalQty {
            num: 0,
            den: 1,
            dim: exp_unit.dim,
        });

    let rel_bound = exp_si
        .abs()
        .and_then(|q| q.mul_scalar_ratio(rel_tol_num as u128, rel_tol_den.max(1) as u128))
        .map_err(|_| (true, LexqErrorKind::ExactMismatch))?;

    let tol = match abs_tol_si.le_same_dim(rel_bound) {
        Ok(true) => rel_bound,
        Ok(false) => abs_tol_si,
        Err(_) => return Err((true, LexqErrorKind::UnitMismatch)),
    };

    match diff.le_same_dim(tol) {
        Ok(true) => Ok(()),
        _ => Err((true, LexqErrorKind::ExactMismatch)),
    }
}

fn split_number_and_unit(s: &str) -> (&str, &str) {
    let b = s.as_bytes();
    let mut i = 0usize;
    if i < b.len() && (b[i] == b'-' || b[i] == b'+') {
        i += 1;
    }
    let mut saw_digit = false;
    let mut saw_exp = false;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_digit() {
            saw_digit = true;
            i += 1;
        } else if c == b'.' || c == b',' || c == b'/' {
            i += 1;
        } else if !saw_exp && saw_digit && (c == b'e' || c == b'E') {
            let next_is_exp = b.get(i + 1).is_some_and(|n| {
                n.is_ascii_digit()
                    || ((*n == b'-' || *n == b'+')
                        && b.get(i + 2).is_some_and(|d| d.is_ascii_digit()))
            });
            if next_is_exp {
                saw_exp = true;
                i += 1;
                if i < b.len() && (b[i] == b'-' || b[i] == b'+') {
                    i += 1;
                }
            } else {
                break;
            }
        } else {
            break;
        }
    }
    (&s[..i], s[i..].trim())
}

#[allow(clippy::too_many_arguments)]
fn grade_conflict_pair(
    resp: &str,
    claim_a: &str,
    claim_b: &str,
    conflict_attr: &str,
    doc_a: &str,
    doc_b: &str,
    allow_aliases_a: &[String],
    allow_aliases_b: &[String],
    scratch: &mut VerifyScratch,
) -> Result<(), (bool, LexqErrorKind)> {
    let mut got_attr: Option<String> = None;
    let mut got_a: Option<String> = None;
    let mut got_b: Option<String> = None;

    let trimmed = resp.trim();
    let json_candidate = if trimmed.starts_with('{') && trimmed.ends_with('}') {
        Some(trimmed)
    } else {
        trimmed
            .lines()
            .rev()
            .map(str::trim)
            .find(|l| l.starts_with('{') && l.ends_with('}'))
    };
    if let Some(jc) = json_candidate
        && let Ok(val) = parse_json_bytes(jc.as_bytes())
    {
        if json_val_has_forbidden_tag(&val) {
            return Err((false, LexqErrorKind::ForbiddenTag));
        }
        got_attr = val
            .get("conflict_attr")
            .or_else(|| val.get("attribute"))
            .and_then(|v| v.as_str())
            .map(str::to_owned);
        got_a = val
            .get("claim_a")
            .or_else(|| val.get("doc_a"))
            .and_then(|v| v.as_str())
            .map(str::to_owned);
        got_b = val
            .get("claim_b")
            .or_else(|| val.get("doc_b"))
            .and_then(|v| v.as_str())
            .map(str::to_owned);
    }

    if got_attr.is_none() || got_a.is_none() || got_b.is_none() {
        let set_if_unique = |slot: &mut Option<String>, val: String| -> Result<(), (bool, LexqErrorKind)> {
            if let Some(prev) = slot
                && !prev.eq_ignore_ascii_case(&val)
            {
                return Err((false, LexqErrorKind::FormatViolation));
            }
            *slot = Some(val);
            Ok(())
        };
        for line in trimmed.lines() {
            let l = line.trim();
            let low = l.to_ascii_lowercase();
            if low.starts_with("attribute:") {
                set_if_unique(&mut got_attr, l["attribute:".len()..].trim().to_owned())?;
            } else if low.starts_with("conflict_attr:") {
                set_if_unique(&mut got_attr, l["conflict_attr:".len()..].trim().to_owned())?;
            } else if low.starts_with("doc a:") {
                set_if_unique(&mut got_a, l["doc a:".len()..].trim().to_owned())?;
            } else if low.starts_with("source a:") {
                set_if_unique(&mut got_a, l["source a:".len()..].trim().to_owned())?;
            } else if low.starts_with("doc b:") {
                set_if_unique(&mut got_b, l["doc b:".len()..].trim().to_owned())?;
            } else if low.starts_with("source b:") {
                set_if_unique(&mut got_b, l["source b:".len()..].trim().to_owned())?;
            }
        }
    }

    let (Some(ga), Some(ca), Some(cb)) = (got_attr, got_a, got_b) else {
        return Err((false, LexqErrorKind::ParseFailure));
    };

    collapse_ws_into(strip_punct_edges(&ga), false, &mut scratch.norm_a);
    collapse_ws_into(strip_punct_edges(conflict_attr), false, &mut scratch.norm_b);
    if scratch.norm_a != scratch.norm_b {
        return Err((true, LexqErrorKind::ConflictPairMismatch));
    }

    if !matches_claim_and_doc(&ca, claim_a, allow_aliases_a, doc_a, scratch) {
        return Err((true, LexqErrorKind::ConflictPairMismatch));
    }
    if !matches_claim_and_doc(&cb, claim_b, allow_aliases_b, doc_b, scratch) {
        return Err((true, LexqErrorKind::ConflictPairMismatch));
    }

    Ok(())
}

fn matches_claim_and_doc(
    got: &str,
    expected: &str,
    aliases: &[String],
    doc: &str,
    scratch: &mut VerifyScratch,
) -> bool {
    let got_clean = strip_punct_edges(got);
    collapse_ws_into(got_clean, false, &mut scratch.norm_a);
    collapse_ws_into(doc, false, &mut scratch.norm_b);
    let in_doc = scratch.norm_b.contains(&scratch.norm_a)
        || ((!got_clean.is_ascii() || !doc.is_ascii()) && {
            fold_latin_to_ascii_lower_into(got_clean, true, &mut scratch.norm_a);
            fold_latin_to_ascii_lower_into(doc, true, &mut scratch.norm_b);
            scratch.norm_b.contains(&scratch.norm_a)
        });
    if !in_doc {
        return false;
    }

    if matches_norm_or_folded(got_clean, strip_punct_edges(expected), false, scratch) {
        return true;
    }
    for al in aliases {
        if matches_norm_or_folded(got_clean, strip_punct_edges(al), false, scratch) {
            return true;
        }
    }
    false
}

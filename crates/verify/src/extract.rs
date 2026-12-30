use lexq_core::{Lang, tr_to_lowercase};

use crate::spec::LexqErrorKind;

const EXPLICIT_ANCHORS: &[&str] = &[
    "final answer:",
    "final verdict:",
    "answer:",
    "result:",
    "verdict:",
];

/// Char-boundary-safe Turkish case-insensitive substring search returning the slice strictly
/// AFTER the FIRST occurrence of `needle_lower` (which must already be TR-lowercased).
/// Never indexes `haystack` with byte offsets derived from a lowercased copy, avoiding
/// `'İ'` (2B -> 1B) and `'I'` (1B -> 2B) offset panics.
pub(crate) fn find_ci_tr_after<'a>(haystack: &'a str, needle_lower: &str) -> Option<&'a str> {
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
            let hc = tr_char_lower(hay_chars[h_idx].1);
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

/// Returns `(prefix_before_first_match, suffix_after_last_match)` for TR case-insensitive search.
fn find_ci_tr_before<'a>(haystack: &'a str, needle_lower: &str) -> Option<&'a str> {
    let needle_chars: Vec<char> = needle_lower.chars().collect();
    let hay_chars: Vec<(usize, char)> = haystack.char_indices().collect();
    let mut i = 0usize;
    while i < hay_chars.len() {
        let mut h_idx = i;
        let mut n_idx = 0usize;
        while n_idx < needle_chars.len() && h_idx < hay_chars.len() {
            if tr_char_lower(hay_chars[h_idx].1) != needle_chars[n_idx] {
                break;
            }
            h_idx += 1;
            n_idx += 1;
        }
        if n_idx == needle_chars.len() {
            return Some(&haystack[..hay_chars[i].0]);
        }
        i += 1;
    }
    None
}

fn rfind_ci_tr_after<'a>(haystack: &'a str, needle_lower: &str) -> Option<&'a str> {
    let needle_chars: Vec<char> = needle_lower.chars().collect();
    let hay_chars: Vec<(usize, char)> = haystack.char_indices().collect();
    let mut last: Option<&'a str> = None;
    let mut i = 0usize;
    while i < hay_chars.len() {
        let mut h_idx = i;
        let mut n_idx = 0usize;
        while n_idx < needle_chars.len() && h_idx < hay_chars.len() {
            if tr_char_lower(hay_chars[h_idx].1) != needle_chars[n_idx] {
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
            last = Some(&haystack[end_byte..]);
        }
        i += 1;
    }
    last
}

#[inline]
fn tr_char_lower(ch: char) -> char {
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

pub(crate) fn starts_with_ci_tr<'a>(haystack: &'a str, prefix_lower: &str) -> Option<&'a str> {
    let mut h_iter = haystack.char_indices();
    for p_ch in prefix_lower.chars() {
        let (_, h_ch) = h_iter.next()?;
        if tr_char_lower(h_ch) != p_ch {
            return None;
        }
    }
    let next_byte = h_iter.next().map(|(b, _)| b).unwrap_or(haystack.len());
    Some(&haystack[next_byte..])
}

/// Language-aware negation-safe RLVR answer extractor (`Lang::En` | `Lang::Tr`).
pub fn extract_rlvr_answer_lang(
    response: &str,
    expect_json_or_kv: bool,
    lang: Lang,
) -> Result<String, LexqErrorKind> {
    if lang == Lang::En {
        return extract_rlvr_answer(response, expect_json_or_kv);
    }

    let trimmed = response.trim();
    if trimmed.is_empty() {
        return Err(LexqErrorKind::ParseFailure);
    }

    if expect_json_or_kv
        && let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}'))
        && start < end
    {
        let candidate = trimmed[start..=end].trim();
        if (!trimmed.contains("```") || start == 0)
            && crate::json::parse_json_bytes(candidate.as_bytes()).is_ok()
        {
            return Ok(candidate.to_owned());
        }
    }

    let strong_anchors = [
        "son cevap:",
        "son karar:",
        "nihai cevap:",
        "final answer:",
        "final verdict:",
    ];
    let weak_anchors = ["cevap:", "sonuç:", "karar:", "answer:", "result:", "verdict:"];

    let mut seen_final_norm: Option<(usize, String)> = None;
    for (line_idx, line) in trimmed.lines().enumerate() {
        let l = line.trim();
        for sa in strong_anchors {
            if let Some(after_raw) = find_ci_tr_after(l, sa) {
                let after = after_raw.trim();
                if !after.is_empty() {
                    let norm = tr_to_lowercase(&clean_extracted_clause_tr(after)?);
                    if let Some((_, ref prev)) = seen_final_norm {
                        if prev != &norm {
                            return Err(LexqErrorKind::FormatViolation);
                        }
                    } else {
                        seen_final_norm = Some((line_idx, norm));
                    }
                }
            }
        }
    }

    if let Some((strong_idx, ref strong_norm)) = seen_final_norm {
        for line in trimmed.lines().skip(strong_idx + 1) {
            let l = line.trim();
            if l.is_empty() {
                continue;
            }
            for wa in weak_anchors {
                if let Some(after_raw) = starts_with_ci_tr(l, wa) {
                    let after = after_raw.trim();
                    if !after.is_empty() {
                        let norm = tr_to_lowercase(&clean_extracted_clause_tr(after)?);
                        if &norm != strong_norm {
                            return Err(LexqErrorKind::FormatViolation);
                        }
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
        for sa in strong_anchors {
            if let Some(after_raw) = find_ci_tr_after(l, sa) {
                let after = after_raw.trim();
                if !after.is_empty() {
                    return clean_extracted_clause_tr(after);
                }
            }
        }
        for wa in weak_anchors {
            if let Some(after_raw) = starts_with_ci_tr(l, wa) {
                let after = after_raw.trim();
                if !after.is_empty() {
                    return clean_extracted_clause_tr(after);
                }
            }
        }
    }

    let tail_source = trimmed
        .lines()
        .rev()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or(trimmed);
    clean_extracted_clause_tr(tail_source)
}

fn clean_extracted_clause_tr(raw: &str) -> Result<String, LexqErrorKind> {
    let mut s = raw.trim();
    if s.is_empty() {
        return Err(LexqErrorKind::ParseFailure);
    }

    for pivot in [
        "dolayısıyla,",
        "bu nedenle,",
        "sonuç olarak,",
        "buna göre,",
        "metne göre,",
        "verilen kısıtlara göre,",
        "doğrulanan kayıtlara göre,",
        "therefore,",
        "based on verified records,",
    ] {
        if let Some(after) = rfind_ci_tr_after(s, pivot) {
            let a = after.trim();
            if !a.is_empty() {
                s = a;
                break;
            }
        }
    }

    // Contrastive Turkish negation pivots ("Ankara değil, İzmir")
    for cpivot in [
        " değil, ",
        " değil; ",
        ", bunun yerine ",
        "; bunun yerine ",
        ", aksine ",
        ", it is ",
        ", rather, ",
    ] {
        if let Some(after) = rfind_ci_tr_after(s, cpivot) {
            let a = after.trim();
            if !a.is_empty() {
                s = a;
                break;
            }
        }
    }

    // Strip trailing Turkish negated clause ("İzmir, Ankara değil")
    for neg_tail in [", not ", "; not "] {
        if let Some(before) = find_ci_tr_before(s, neg_tail) {
            s = before.trim();
        }
    }

    s = s.trim();
    if s.ends_with('.') && !ends_with_acronym_period(s) {
        s = s[..s.len() - 1].trim_end();
    }
    s = strip_outer_quotes(s);

    let low = tr_to_lowercase(s);
    if is_pure_tr_negated_clause(&low) {
        return Err(LexqErrorKind::ExactMismatch);
    }
    if low.contains(" veya ") || low.contains(" or ") || low.contains(" / ") {
        return Err(LexqErrorKind::ExactMismatch);
    }
    if s.is_empty() {
        return Err(LexqErrorKind::ExactMismatch);
    }
    Ok(s.to_owned())
}

fn is_pure_tr_negated_clause(low: &str) -> bool {
    low == "değil"
        || low == "değildir"
        || low.ends_with(" değil")
        || low.ends_with(" değildir")
        || low.starts_with("değil ")
        || low.starts_with("hiçbiri")
        || is_pure_negated_clause(low)
}

/// Negation-safe RLVR answer extractor (§4.4).
/// - Priority 1: Bottom-up explicit anchor line (`Final answer:`, `Answer:`, `Result:`, `Final verdict:`, `Verdict:`)
///   or outermost `{...}` JSON object when `expect_json_or_kv == true`.
/// - Priority 2: Negation-safe tail clause fallback:
///   - `"not Paris, it is Lyon"` -> `"Lyon"`
///   - `"Therefore, it is Lyon, not Paris."` -> `"Lyon"`
///   - `"Therefore, the answer is not Paris."` -> `Err(ExactMismatch)`
///   - `"Paris or Lyon"` -> `Err(ExactMismatch)`
pub fn extract_rlvr_answer(
    response: &str,
    expect_json_or_kv: bool,
) -> Result<String, LexqErrorKind> {
    let trimmed = response.trim();
    if trimmed.is_empty() {
        return Err(LexqErrorKind::ParseFailure);
    }

    // Priority 1a: For JSON/KV specs, try single valid JSON object first if present.
    if expect_json_or_kv
        && let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}'))
            && start < end {
                let candidate = trimmed[start..=end].trim();
                if (!trimmed.contains("```") || start == 0)
                    && crate::json::parse_json_bytes(candidate.as_bytes()).is_ok()
                {
                    return Ok(candidate.to_owned());
                }
            }

    // Priority 1b: Reject conflicting multiple "Final answer:" / "Final verdict:" anchor lines,
    // or a later contradictory weak anchor ("Answer:", "Result:", "Verdict:") overwriting a strong anchor.
    let mut seen_final_norm: Option<(usize, String)> = None;
    for (line_idx, line) in trimmed.lines().enumerate() {
        let l = line.trim();
        let lower = l.to_ascii_lowercase();
        for strong_anchor in ["final answer:", "final verdict:"] {
            if let Some(pos) = lower.find(strong_anchor)
                && (pos == 0 || !l.as_bytes()[pos - 1].is_ascii_alphanumeric())
            {
                let after = l[pos + strong_anchor.len()..].trim();
                if !after.is_empty() {
                    let norm = clean_extracted_clause(after)?.to_ascii_lowercase();
                    if let Some((_, ref prev)) = seen_final_norm {
                        if prev != &norm {
                            return Err(LexqErrorKind::FormatViolation);
                        }
                    } else {
                        seen_final_norm = Some((line_idx, norm));
                    }
                }
            }
        }
    }

    if let Some((strong_idx, ref strong_norm)) = seen_final_norm {
        for line in trimmed.lines().skip(strong_idx + 1) {
            let l = line.trim();
            if l.is_empty() {
                continue;
            }
            let lower = l.to_ascii_lowercase();
            for weak_anchor in ["answer:", "result:", "verdict:"] {
                if lower.starts_with(weak_anchor) {
                    let after = l[weak_anchor.len()..].trim();
                    if !after.is_empty() {
                        let norm = clean_extracted_clause(after)?.to_ascii_lowercase();
                        if &norm != strong_norm {
                            return Err(LexqErrorKind::FormatViolation);
                        }
                    }
                }
            }
        }
    }

    // Bottom-up explicit final anchor scan.
    for line in trimmed.lines().rev() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        let lower = l.to_ascii_lowercase();
        for anchor in EXPLICIT_ANCHORS {
            let is_strong = *anchor == "final answer:" || *anchor == "final verdict:";
            if is_strong {
                if let Some(pos) = lower.find(anchor) {
                    let ok_left = pos == 0 || !l.as_bytes()[pos - 1].is_ascii_alphanumeric();
                    if ok_left {
                        let after = l[pos + anchor.len()..].trim();
                        if !after.is_empty() {
                            return clean_extracted_clause(after);
                        }
                    }
                }
            } else if lower.starts_with(anchor) {
                let after = l[anchor.len()..].trim();
                if !after.is_empty() {
                    return clean_extracted_clause(after);
                }
            }
        }
    }

    // Priority 2: Negation-safe tail clause fallback on last non-empty line(s).
    let tail_source = trimmed
        .lines()
        .rev()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or(trimmed);

    clean_extracted_clause(tail_source)
}

pub fn clean_extracted_clause(raw: &str) -> Result<String, LexqErrorKind> {
    let mut s = raw.trim();
    if s.is_empty() {
        return Err(LexqErrorKind::ParseFailure);
    }

    // 1. Slice after the last discourse pivot (case-insensitive)
    for pivot in [
        "therefore,",
        "thus,",
        "hence,",
        "so,",
        "based on the passage,",
        "based on the constraints,",
        "based on verified records,",
        "from earliest to latest,",
    ] {
        if let Some(pos) = rfind_ascii_ci_bounded(s, pivot) {
            let after = s[pos + pivot.len()..].trim();
            if !after.is_empty() {
                s = after;
                break;
            }
        }
    }

    // 2. Discard any leading negated segment prior to a contrastive pivot
    for cpivot in [
        ", it is ",
        "; it is ",
        ", rather, ",
        "; rather, ",
        ", rather ",
        "; rather ",
        ", instead ",
        "; instead ",
        ", but it is ",
        ", but ",
    ] {
        if let Some(pos) = rfind_ascii_ci(s, cpivot) {
            let after = s[pos + cpivot.len()..].trim();
            if !after.is_empty() {
                s = after;
                break;
            }
        }
    }

    // 3. Strip trailing negated clauses (", not ...", "; not ...", " rather than ...", " instead of ...")
    for neg_tail in [", not ", "; not ", " rather than ", " instead of ", ", not\t"] {
        if let Some(pos) = find_ascii_ci(s, neg_tail) {
            s = s[..pos].trim();
        }
    }

    // Strip outer sentence period / quotes cleanly before natural-prose pattern checks
    s = s.trim();
    if s.ends_with('.') && !ends_with_acronym_period(s) {
        s = s[..s.len() - 1].trim_end();
    }
    s = strip_outer_quotes(s);

    // 4a. Guard against purely negated clauses BEFORE declarative copula extraction
    let pre_check = s.to_ascii_lowercase();
    if is_pure_negated_clause(&pre_check) {
        return Err(LexqErrorKind::ExactMismatch);
    }

    // 4b. Strip leading filler copula and declarative natural-prose wrappers (skip raw JSON objects)
    if !s.starts_with('{') {
        let s_lower = s.to_ascii_lowercase();
        let mut stripped_prefix = false;
        for prefix in [
            "the final answer is ",
            "the answer is ",
            "the result is ",
            "it is ",
        ] {
            if s_lower.starts_with(prefix) {
                s = s[prefix.len()..].trim();
                stripped_prefix = true;
                break;
            }
        }

        if !stripped_prefix {
            if s.ends_with(')')
                && let Some(l_par) = s.rfind('(')
                && l_par < s.len() - 1
            {
                let inner = s[l_par + 1..s.len() - 1].trim();
                if inner.contains('=') {
                    s = inner;
                }
            } else if let Some(pos) =
                find_ascii_ci(s, " has the greater ").or_else(|| find_ascii_ci(s, " has the larger "))
            {
                let lhs = s[..pos].trim();
                if !lhs.is_empty() {
                    s = lhs;
                }
            } else if let Some(pos) = find_ascii_ci(s, " has ") {
                let rhs = s[pos + " has ".len()..].trim();
                if rhs.contains('=') {
                    s = rhs;
                }
            } else if let Some(pos) = rfind_ascii_ci(s, " is ") {
                let rhs = s[pos + " is ".len()..].trim();
                if !rhs.is_empty() {
                    s = rhs;
                }
            }
        }
    }

    s = s.trim();
    if s.ends_with('.') && !ends_with_acronym_period(s) {
        s = s[..s.len() - 1].trim_end();
    }
    s = strip_outer_quotes(s);

    // 5. Reject purely negated tails lacking an affirmative candidate
    let check_lower = s.to_ascii_lowercase();
    if is_pure_negated_clause(&check_lower) {
        return Err(LexqErrorKind::ExactMismatch);
    }

    // 6. Reject ambiguous multi-candidate disjunctions ("Paris or Lyon")
    if contains_disjunction_or(&check_lower) {
        return Err(LexqErrorKind::ExactMismatch);
    }

    if s.is_empty() {
        return Err(LexqErrorKind::ExactMismatch);
    }
    Ok(s.to_owned())
}

fn is_pure_negated_clause(lower: &str) -> bool {
    lower.starts_with("not ")
        || lower.starts_with("neither ")
        || lower.starts_with("definitely not ")
        || lower.starts_with("certainly not ")
        || lower.starts_with("never ")
        || lower == "not"
        || lower.contains(" is not ")
        || lower.contains(" are not ")
        || lower.contains(" was not ")
        || lower.contains(" were not ")
}

fn contains_disjunction_or(lower: &str) -> bool {
    lower.contains(" or ") || lower.contains(" / ")
}

fn strip_outer_quotes(mut s: &str) -> &str {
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

fn ends_with_acronym_period(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() >= 4 && b[b.len() - 1] == b'.' && b[b.len() - 3] == b'.' && b[b.len() - 2].is_ascii_alphabetic()
}

fn find_ascii_ci(haystack: &str, needle_lower: &str) -> Option<usize> {
    let h = haystack.as_bytes();
    let n = needle_lower.as_bytes();
    if n.is_empty() || h.len() < n.len() {
        return None;
    }
    for i in 0..=h.len() - n.len() {
        if haystack.is_char_boundary(i) && h[i..i + n.len()].eq_ignore_ascii_case(n) {
            return Some(i);
        }
    }
    None
}

fn rfind_ascii_ci(haystack: &str, needle_lower: &str) -> Option<usize> {
    let h = haystack.as_bytes();
    let n = needle_lower.as_bytes();
    if n.is_empty() || h.len() < n.len() {
        return None;
    }
    for i in (0..=h.len() - n.len()).rev() {
        if haystack.is_char_boundary(i) && h[i..i + n.len()].eq_ignore_ascii_case(n) {
            return Some(i);
        }
    }
    None
}

fn rfind_ascii_ci_bounded(haystack: &str, needle_lower: &str) -> Option<usize> {
    let h = haystack.as_bytes();
    let n = needle_lower.as_bytes();
    if n.is_empty() || h.len() < n.len() {
        return None;
    }
    for i in (0..=h.len() - n.len()).rev() {
        if haystack.is_char_boundary(i)
            && haystack[..i]
                .chars()
                .next_back()
                .is_none_or(|c| !c.is_alphanumeric())
            && h[i..i + n.len()].eq_ignore_ascii_case(n)
        {
            return Some(i);
        }
    }
    None
}

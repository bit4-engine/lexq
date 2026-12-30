/// Maps Latin-1 Supplement letters (`0x00C0..=0x00FF`, excluding `×` and `÷`) and
/// Latin Extended-A letters (`0x0100..=0x017E`) to lowercase ASCII equivalents / digraphs.
#[inline]
pub const fn fold_latin_char(ch: char) -> Option<&'static str> {
    match ch {
        'À' | 'Á' | 'Â' | 'Ã' | 'Ä' | 'Å' | 'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'Ā' | 'ā'
        | 'Ă' | 'ă' | 'Ą' | 'ą' => Some("a"),
        'Æ' | 'æ' => Some("ae"),
        'Ç' | 'ç' | 'Ć' | 'ć' | 'Ĉ' | 'ĉ' | 'Ċ' | 'ċ' | 'Č' | 'č' => Some("c"),
        'Ð' | 'ð' | 'Ď' | 'ď' | 'Đ' | 'đ' => Some("d"),
        'È' | 'É' | 'Ê' | 'Ë' | 'è' | 'é' | 'ê' | 'ë' | 'Ē' | 'ē' | 'Ĕ' | 'ĕ' | 'Ė' | 'ė'
        | 'Ę' | 'ę' | 'Ě' | 'ě' => Some("e"),
        'Ĝ' | 'ĝ' | 'Ğ' | 'ğ' | 'Ġ' | 'ġ' | 'Ģ' | 'ģ' => Some("g"),
        'Ĥ' | 'ĥ' | 'Ħ' | 'ħ' => Some("h"),
        'Ì' | 'Í' | 'Î' | 'Ï' | 'ì' | 'í' | 'î' | 'ï' | 'Ĩ' | 'ĩ' | 'Ī' | 'ī' | 'Ĭ' | 'ĭ'
        | 'Į' | 'į' | 'İ' | 'ı' => Some("i"),
        'Ĳ' | 'ĳ' => Some("ij"),
        'Ĵ' | 'ĵ' => Some("j"),
        'Ķ' | 'ķ' | 'ĸ' => Some("k"),
        'Ĺ' | 'ĺ' | 'Ļ' | 'ļ' | 'Ľ' | 'ľ' | 'Ŀ' | 'ŀ' | 'Ł' | 'ł' => Some("l"),
        'Ñ' | 'ñ' | 'Ń' | 'ń' | 'Ņ' | 'ņ' | 'Ň' | 'ň' | 'ŉ' | 'Ŋ' | 'ŋ' => Some("n"),
        'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' | 'Ø' | 'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' | 'Ō' | 'ō'
        | 'Ŏ' | 'ŏ' | 'Ő' | 'ő' => Some("o"),
        'Œ' | 'œ' => Some("oe"),
        'Ŕ' | 'ŕ' | 'Ŗ' | 'ŗ' | 'Ř' | 'ř' => Some("r"),
        'Ś' | 'ś' | 'Ŝ' | 'ŝ' | 'Ş' | 'ş' | 'Š' | 'š' | 'ſ' => Some("s"),
        'ß' => Some("ss"),
        'Þ' | 'þ' => Some("th"),
        'Ţ' | 'ţ' | 'Ť' | 'ť' | 'Ŧ' | 'ŧ' => Some("t"),
        'Ù' | 'Ú' | 'Û' | 'Ü' | 'ù' | 'ú' | 'û' | 'ü' | 'Ũ' | 'ũ' | 'Ū' | 'ū' | 'Ŭ' | 'ŭ'
        | 'Ů' | 'ů' | 'Ű' | 'ű' | 'Ų' | 'ų' => Some("u"),
        'Ŵ' | 'ŵ' => Some("w"),
        'Ý' | 'ý' | 'ÿ' | 'Ŷ' | 'ŷ' | 'Ÿ' => Some("y"),
        'Ź' | 'ź' | 'Ż' | 'ż' | 'Ž' | 'ž' => Some("z"),
        _ => None,
    }
}

/// Folds Latin-1 and Latin Extended-A characters to lowercase ASCII into `out`,
/// optionally trimming outer whitespace and collapsing inner ASCII whitespace runs.
pub fn fold_latin_to_ascii_lower_into(s: &str, collapse_ws: bool, out: &mut String) {
    out.clear();
    let src = if collapse_ws { s.trim() } else { s };
    let mut in_ws = false;
    for ch in src.chars() {
        if collapse_ws && ch.is_ascii_whitespace() {
            if !in_ws {
                in_ws = true;
                out.push(' ');
            }
            continue;
        }
        in_ws = false;
        if let Some(rep) = fold_latin_char(ch) {
            out.push_str(rep);
        } else if ch.is_ascii() {
            out.push(ch.to_ascii_lowercase());
        } else {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
        }
    }
}

/// Allocates and returns the Latin-folded lowercase ASCII representation of `s`.
pub fn fold_latin_to_ascii_lower(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    fold_latin_to_ascii_lower_into(s, false, &mut out);
    out
}

/// Checks whether `needle` appears in `haystack` bounded on both sides by non-alphanumeric Unicode chars.
pub fn contains_word_bounded_str(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    for (idx, _) in haystack.match_indices(needle) {
        let left_ok = haystack[..idx]
            .chars()
            .next_back()
            .is_none_or(|c| !c.is_alphanumeric());
        let right_ok = haystack[idx + needle.len()..]
            .chars()
            .next()
            .is_none_or(|c| !c.is_alphanumeric());
        if left_ok && right_ok {
            return true;
        }
    }
    false
}

/// Diacritic- and case-insensitive word-bounded containment check.
pub fn contains_word_bounded_folded(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let h = fold_latin_to_ascii_lower(haystack);
    let n = fold_latin_to_ascii_lower(needle);
    contains_word_bounded_str(&h, &n)
}

/// Returns `Some(byte_idx)` iff `needle` appears in `haystack` with Unicode word boundaries exact once.
pub fn find_word_bounded_unique(haystack: &str, needle: &str) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    let mut found: Option<usize> = None;
    for (idx, _) in haystack.match_indices(needle) {
        let left_ok = haystack[..idx]
            .chars()
            .next_back()
            .is_none_or(|c| !c.is_alphanumeric());
        let right_ok = haystack[idx + needle.len()..]
            .chars()
            .next()
            .is_none_or(|c| !c.is_alphanumeric());
        if left_ok && right_ok {
            if found.is_some() {
                return None;
            }
            found = Some(idx);
        }
    }
    found
}

/// Turkish-aware lowercase conversion (`İ -> i`, `I -> ı`, `Ç -> ç`, `Ğ -> ğ`,
/// `Ö -> ö`, `Ş -> ş`, `Ü -> ü`).
pub fn tr_to_lowercase(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            'İ' => out.push('i'),
            'I' => out.push('ı'),
            'Ç' => out.push('ç'),
            'Ğ' => out.push('ğ'),
            'Ö' => out.push('ö'),
            'Ş' => out.push('ş'),
            'Ü' => out.push('ü'),
            c if c.is_ascii_uppercase() => out.push(c.to_ascii_lowercase()),
            c => {
                for lc in c.to_lowercase() {
                    out.push(lc);
                }
            }
        }
    }
    out
}

/// Language-aware Anti-Swamp text validator.
/// - `Lang::En`: identical to [`is_valid_en_text`].
/// - `Lang::Tr`: allows the same Latin-1 / Latin Extended-A / SI alphabet plus `'₺'`,
///   without rejecting dense Turkish paragraphs (`>16%` non-ASCII Latin letters), while
///   still rejecting CJK/Cyrillic/Arabic/emoji, raw HTML entities, and Wiki markup.
pub fn is_valid_text(bytes: &[u8], lang: crate::types::Lang) -> bool {
    match lang {
        crate::types::Lang::En => is_valid_en_text(bytes),
        crate::types::Lang::Tr => {
            let Ok(s) = core::str::from_utf8(bytes) else {
                return false;
            };
            for ch in s.chars() {
                let cp = ch as u32;
                let allowed = match cp {
                    0x000A => true,
                    0x0020..=0x007E => true,
                    0x00A3 => true,
                    0x00B0 | 0x00B1 => true,
                    0x00B2 | 0x00B3 => true,
                    0x00B5 | 0x03BC => true,
                    0x03A9 | 0x2126 => true,
                    0x00C0..=0x00FF => true,
                    0x0100..=0x017F => true,
                    0x2013 | 0x2014 => true,
                    0x2018 | 0x2019 => true,
                    0x201C | 0x201D => true,
                    0x2026 => true,
                    0x20AC | 0x20BA => true, // '€', '₺'
                    0x2248 | 0x2260 | 0x2264 | 0x2265 => true,
                    _ => false,
                };
                if !allowed {
                    return false;
                }
            }
            !has_raw_markup_or_entity(bytes)
        }
    }
}

#[inline]
fn has_raw_markup_or_entity(bytes: &[u8]) -> bool {
    contains_ascii_ci(bytes, b"&amp;")
        || contains_ascii_ci(bytes, b"&nbsp;")
        || contains_ascii_ci(bytes, b"&quot;")
        || contains_ascii_ci(bytes, b"&ndash;")
        || contains_ascii_ci(bytes, b"&mdash;")
        || contains_ascii_ci(bytes, b"&lt;")
        || contains_ascii_ci(bytes, b"&gt;")
        || contains_ascii_ci(bytes, b"&apos;")
        || contains_bytes(bytes, b"&#")
        || contains_bytes(bytes, b"[[")
        || contains_bytes(bytes, b"]]")
        || contains_bytes(bytes, b"{{")
        || contains_bytes(bytes, b"}}")
        || contains_bytes(bytes, b"{|")
        || contains_bytes(bytes, b"|}")
        || contains_bytes(bytes, b"'''")
        || contains_ascii_ci(bytes, b"<ref>")
        || contains_ascii_ci(bytes, b"<ref ")
        || contains_ascii_ci(bytes, b"</ref>")
}

/// Enforces `EN + Latin Extended-A proper-noun` Anti-Swamp allowlist in a zero-allocation UTF-8 pass.
pub fn is_valid_en_text(bytes: &[u8]) -> bool {
    let Ok(s) = core::str::from_utf8(bytes) else {
        return false;
    };

    let mut alpha_count = 0usize;
    let mut non_ascii_latin_count = 0usize;

    for ch in s.chars() {
        let cp = ch as u32;
        let allowed = match cp {
            0x000A => true,           // '\n'
            0x0020..=0x007E => true,  // ASCII printable
            0x00A3 => true,           // '£'
            0x00B0 | 0x00B1 => true,  // '°', '±'
            0x00B2 | 0x00B3 => true,  // '²', '³'
            0x00B5 | 0x03BC => true,  // 'µ', 'μ'
            0x03A9 | 0x2126 => true,  // 'Ω', Ohm sign 'Ω'
            0x00C0..=0x00FF => true,  // Latin-1 letters + '×' (0xD7) + '÷' (0xF7)
            0x0100..=0x017F => true,  // Latin Extended-A letters (incl. U+017F)
            0x2013 | 0x2014 => true,  // '–', '—'
            0x2018 | 0x2019 => true,  // '‘', '’'
            0x201C | 0x201D => true,  // '“', '”'
            0x2026 => true,           // '…'
            0x20AC => true,           // '€'
            0x2248 | 0x2260 | 0x2264 | 0x2265 => true, // '≈', '≠', '≤', '≥'
            _ => false,
        };
        if !allowed {
            return false;
        }
        if ch.is_ascii_alphabetic() {
            alpha_count += 1;
        } else if (matches!(cp, 0x00C0..=0x00FF) && !matches!(cp, 0x00D7 | 0x00F7))
            || matches!(cp, 0x0100..=0x017F)
        {
            alpha_count += 1;
            non_ascii_latin_count += 1;
        }
    }

    // Anti-Swamp density guard: accept short proper nouns and EN prose with multiple
    // accented names unconditionally, while rejecting dense non-English paragraphs
    // (>= 64 letters & > 16% non-ASCII Latin).
    if alpha_count >= 64 && non_ascii_latin_count * 100 > alpha_count * 16 {
        return false;
    }

    // Reject raw HTML/XML entities and Wiki markup fragments without allocating.
    !contains_ascii_ci(bytes, b"&amp;")
        && !contains_ascii_ci(bytes, b"&nbsp;")
        && !contains_ascii_ci(bytes, b"&quot;")
        && !contains_ascii_ci(bytes, b"&ndash;")
        && !contains_ascii_ci(bytes, b"&mdash;")
        && !contains_ascii_ci(bytes, b"&lt;")
        && !contains_ascii_ci(bytes, b"&gt;")
        && !contains_ascii_ci(bytes, b"&apos;")
        && !contains_bytes(bytes, b"&#")
        && !contains_bytes(bytes, b"[[")
        && !contains_bytes(bytes, b"]]")
        && !contains_bytes(bytes, b"{{")
        && !contains_bytes(bytes, b"}}")
        && !contains_bytes(bytes, b"{|")
        && !contains_bytes(bytes, b"|}")
        && !contains_bytes(bytes, b"'''")
        && !contains_ascii_ci(bytes, b"<ref>")
        && !contains_ascii_ci(bytes, b"<ref ")
        && !contains_ascii_ci(bytes, b"</ref>")
}

/// Checks for `<think>`, `</think>`, `<thinking>`, `</thinking>` (case-insensitive)
/// and `\boxed{` or `\boxed `.
pub fn has_forbidden_tag(bytes: &[u8]) -> bool {
    contains_ascii_ci(bytes, b"<think>")
        || contains_ascii_ci(bytes, b"</think>")
        || contains_ascii_ci(bytes, b"<thinking>")
        || contains_ascii_ci(bytes, b"</thinking>")
        || contains_bytes(bytes, b"\\boxed{")
        || contains_bytes(bytes, b"\\boxed ")
}

#[inline]
fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}

#[inline]
fn contains_ascii_ci(haystack: &[u8], needle_lower: &[u8]) -> bool {
    if needle_lower.is_empty() {
        return true;
    }
    if haystack.len() < needle_lower.len() {
        return false;
    }
    haystack.windows(needle_lower.len()).any(|w| {
        for i in 0..needle_lower.len() {
            if w[i].to_ascii_lowercase() != needle_lower[i] {
                return false;
            }
        }
        true
    })
}

/// Exact §5.4 deterministic word counter.
/// - Treats `–` (U+2013) and `—` (U+2014) as word-separating whitespace.
/// - Splits on ASCII whitespace (`0x20, 0x09, 0x0A, 0x0D`).
/// - Strips leading/trailing punctuation `.,!?;:'"()[]{}“”‘’`.
/// - Ignores empty / pure-punctuation tokens (`--`, `...`, `-`).
/// - Keeps internal hyphens (`well-known`), apostrophes (`don't`), decimals (`3.14`), and comma-numbers (`1,250`) as 1 word.
pub fn count_words_bytes(bytes: &[u8]) -> usize {
    let mut count = 0usize;
    let mut i = 0usize;
    let n = bytes.len();

    while i < n {
        // Skip delimiters (ASCII whitespace or en/em dash)
        while i < n {
            if is_word_sep(bytes, i) {
                i += sep_len(bytes, i);
            } else {
                break;
            }
        }
        if i >= n {
            break;
        }
        let start = i;
        while i < n && !is_word_sep(bytes, i) {
            i += 1;
        }
        let tok = trim_word_punct(&bytes[start..i]);
        if !tok.is_empty() && !is_pure_dash_or_punct(tok) {
            count += 1;
        }
    }

    count
}

#[inline]
fn is_word_sep(bytes: &[u8], i: usize) -> bool {
    let b = bytes[i];
    if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
        return true;
    }
    // U+2013 (\xE2\x80\x93) or U+2014 (\xE2\x80\x94)
    if b == 0xE2 && i + 2 < bytes.len() && bytes[i + 1] == 0x80 && matches!(bytes[i + 2], 0x93 | 0x94) {
        return true;
    }
    false
}

#[inline]
fn sep_len(bytes: &[u8], i: usize) -> usize {
    if bytes[i] == 0xE2 { 3 } else { 1 }
}

fn trim_word_punct(mut s: &[u8]) -> &[u8] {
    while let Some(&b) = s.first() {
        if is_ascii_outer_punct(b) {
            s = &s[1..];
        } else if s.len() >= 3 && s[0] == 0xE2 && s[1] == 0x80 && matches!(s[2], 0x98 | 0x99 | 0x9C | 0x9D) {
            s = &s[3..];
        } else {
            break;
        }
    }
    while let Some(&b) = s.last() {
        if is_ascii_outer_punct(b) {
            s = &s[..s.len() - 1];
        } else if s.len() >= 3 {
            let l = s.len();
            if s[l - 3] == 0xE2 && s[l - 2] == 0x80 && matches!(s[l - 1], 0x98 | 0x99 | 0x9C | 0x9D) {
                s = &s[..l - 3];
            } else {
                break;
            }
        } else {
            break;
        }
    }
    s
}

#[inline]
const fn is_ascii_outer_punct(b: u8) -> bool {
    matches!(
        b,
        b'.' | b',' | b'!' | b'?' | b';' | b':' | b'\'' | b'"' | b'(' | b')' | b'[' | b']' | b'{' | b'}'
    )
}

#[inline]
fn is_pure_dash_or_punct(tok: &[u8]) -> bool {
    tok.iter()
        .all(|&b| matches!(b, b'-' | b'.' | b',' | b'!' | b'?' | b';' | b':' | b'/' | b'\\'))
}

const CLOSED_ABBREVS: &[&[u8]] = &[
    b"mr", b"mrs", b"ms", b"dr", b"prof", b"sr", b"jr", b"st", b"vs", b"etc", b"fig", b"eq",
    b"no", b"inc", b"ltd", b"corp", b"jan", b"feb", b"mar", b"apr", b"aug", b"sep", b"sept",
    b"oct", b"nov", b"dec",
];

/// Exact §5.4 deterministic sentence counter.
pub fn count_sentences_bytes(bytes: &[u8]) -> usize {
    let mut sentences = 0usize;
    let mut last_boundary = 0usize;
    let mut i = 0usize;
    let n = bytes.len();

    while i < n {
        let b = bytes[i];
        if !matches!(b, b'.' | b'!' | b'?') {
            i += 1;
            continue;
        }

        // Collapse contiguous terminal punctuation run (e.g., "...", "?!", "!!")
        let run_start = i;
        while i + 1 < n && matches!(bytes[i + 1], b'.' | b'!' | b'?') {
            i += 1;
        }
        let run_end = i + 1;

        let suppress = if b == b'.' && run_end - run_start == 1 {
            should_suppress_period(bytes, run_start)
        } else {
            false
        };

        if !suppress {
            if count_words_bytes(&bytes[last_boundary..run_start]) > 0 {
                sentences += 1;
            }
            last_boundary = run_end;
        }
        i = run_end;
    }

    if last_boundary < n && count_words_bytes(&bytes[last_boundary..]) > 0 {
        sentences += 1;
    }

    sentences
}

fn should_suppress_period(bytes: &[u8], dot_idx: usize) -> bool {
    // 1. Digit before and digit immediately after (e.g., 3.14, v0.1)
    if dot_idx > 0
        && dot_idx + 1 < bytes.len()
        && bytes[dot_idx - 1].is_ascii_digit()
        && bytes[dot_idx + 1].is_ascii_digit()
    {
        return true;
    }

    // Extract full enclosing alphabetic/dot token around dot_idx (handles U.S., a.m., Ph.D., e.g.)
    let mut tok_start = dot_idx;
    while tok_start > 0 {
        let prev = bytes[tok_start - 1];
        if prev.is_ascii_alphabetic() || prev == b'.' {
            tok_start -= 1;
        } else {
            break;
        }
    }
    let mut tok_end = dot_idx + 1;
    while tok_end < bytes.len() {
        let next = bytes[tok_end];
        if next.is_ascii_alphabetic() || next == b'.' {
            tok_end += 1;
        } else {
            break;
        }
    }
    let seg = &bytes[tok_start..tok_end];

    // 2. Multi-period acronym `([A-Za-z]\.){2,}` (e.g., U.S., a.m., Ph.D., e.g., i.e.)
    if is_multi_period_acronym(seg) {
        return true;
    }

    // 3. Single alphabetic token before `.` matching closed abbreviation list
    let mut alpha_start = dot_idx;
    while alpha_start > 0 && bytes[alpha_start - 1].is_ascii_alphabetic() {
        alpha_start -= 1;
    }
    let alpha = &bytes[alpha_start..dot_idx];
    if !alpha.is_empty() {
        // Must not be part of a longer hyphenated/alnum run unless bounded cleanly
        let bounded_left = alpha_start == 0 || !bytes[alpha_start - 1].is_ascii_alphanumeric();
        if bounded_left && is_closed_abbrev(alpha) {
            return true;
        }
    }

    // 4. Single uppercase ASCII letter [A-Z] followed by `.` + space + uppercase ASCII letter [A-Z]
    if alpha.len() == 1 && alpha[0].is_ascii_uppercase() {
        let bounded_left = alpha_start == 0 || !bytes[alpha_start - 1].is_ascii_alphanumeric();
        if bounded_left {
            let mut j = dot_idx + 1;
            let mut saw_space = false;
            while j < bytes.len() && bytes[j] == b' ' {
                saw_space = true;
                j += 1;
            }
            if saw_space && j < bytes.len() && bytes[j].is_ascii_uppercase() {
                return true;
            }
        }
    }

    false
}

fn is_closed_abbrev(alpha: &[u8]) -> bool {
    if alpha.len() > 6 {
        return false;
    }
    let mut lower = [0u8; 6];
    for (idx, &b) in alpha.iter().enumerate() {
        lower[idx] = b.to_ascii_lowercase();
    }
    let slice = &lower[..alpha.len()];
    CLOSED_ABBREVS.contains(&slice)
}

fn is_multi_period_acronym(seg: &[u8]) -> bool {
    // Matches `([A-Za-z]{1,2}\.){2,}` or specifically handles `([A-Za-z]\.){2,}` plus `Ph.D.`
    if seg.len() < 4 {
        return false;
    }
    if seg.eq_ignore_ascii_case(b"ph.d.") {
        return true;
    }
    if !seg.len().is_multiple_of(2) {
        return false;
    }
    let mut i = 0usize;
    let mut pairs = 0usize;
    while i + 1 < seg.len() {
        if seg[i].is_ascii_alphabetic() && seg[i + 1] == b'.' {
            pairs += 1;
            i += 2;
        } else {
            return false;
        }
    }
    pairs >= 2
}

/// §2.7 `a` / `an` agreement helper.
pub fn indefinite_article(word: &str, starts_vowel_hint: Option<bool>) -> &'static str {
    if let Some(hint) = starts_vowel_hint {
        return if hint { "an" } else { "a" };
    }
    let trimmed = word.trim_start_matches(|c: char| !c.is_alphanumeric());
    if trimmed.is_empty() {
        return "a";
    }
    let folded = fold_latin_to_ascii_lower(trimmed);

    // Check single-letter or uppercase ASCII acronym spelled initials (e.g., FBI, MIT, SQL, HTML)
    let first_ascii = trimmed.chars().find(|c| c.is_ascii_alphabetic());
    if let Some(c) = first_ascii {
        let is_acronym = trimmed.len() >= 2
            && trimmed
                .bytes()
                .take(4)
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'-');
        let single_letter = trimmed.chars().count() == 1;
        if (is_acronym || single_letter)
            && matches!(c.to_ascii_uppercase(), 'F' | 'H' | 'L' | 'M' | 'N' | 'R' | 'S' | 'X')
            && !folded.starts_with("nato")
            && !folded.starts_with("nasa")
        {
            return "an";
        }
    }

    // "an" despite consonant letter
    for prefix in ["hour", "honest", "honor", "honour", "heir", "herb"] {
        if folded.starts_with(prefix) {
            return "an";
        }
    }

    // "a" despite vowel letter
    for prefix in [
        "uni", "use", "user", "usual", "eu", "one-", "once", "u-", "ukulele", "uranium", "utensil",
    ] {
        if folded.starts_with(prefix) {
            return "a";
        }
    }
    if folded == "one" {
        return "a";
    }

    match folded.chars().find(|c| c.is_ascii_alphabetic()) {
        Some('a' | 'e' | 'i' | 'o' | 'u') => "an",
        _ => "a",
    }
}

#[inline]
pub fn approx_tokens(text: &str) -> u64 {
    if text.is_empty() {
        0
    } else {
        (text.len() as u64).div_ceil(4)
    }
}

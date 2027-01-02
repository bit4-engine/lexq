use std::collections::HashMap;
use std::io::BufRead;
use std::path::Path;

use serde_json::Value;

use lexq_core::pack::schema::{WIKI_SENT_FLAG_PARA_START, WikiDocRec, WikiSentRec};
use lexq_core::{
    Lang, PackError, count_sentences_bytes, has_forbidden_tag, is_valid_text, norm_xxh3_64,
    tr_to_lowercase,
};

use crate::wikidata::{StagedEntity, open_compressed_reader, parse_qid_num};
use crate::writer::StringArenaBuilder;

pub fn clean_wiki_lead(raw: &str) -> Option<String> {
    clean_wiki_article_lang(raw, 1800, false, Lang::En)
}

pub fn clean_wiki_article(raw: &str, max_bytes: usize, include_sections: bool) -> Option<String> {
    clean_wiki_article_lang(raw, max_bytes, include_sections, Lang::En)
}

fn is_trailing_wiki_section(heading_lower: &str) -> bool {
    matches!(
        heading_lower,
        "see also"
            | "references"
            | "external links"
            | "external link"
            | "notes"
            | "further reading"
            | "bibliography"
            | "sources"
            | "citations"
            | "footnotes"
            | "gallery"
            | "works cited"
            | "explanatory notes"
            // Turkish Wikipedia trailing sections
            | "kaynakça"
            | "dış bağlantılar"
            | "ayrıca bakınız"
            | "notlar"
            | "ileri okuma"
            | "bibliyografya"
            | "galeri"
            | "dipnotlar"
            | "kaynaklar"
            | "ek okumalar"
    )
}

fn clean_wiki_inline(input: &str) -> String {
    // 1. Strip nested `{{...}}` templates
    let no_templates = strip_balanced(input, "{{", "}}");
    // 2. Strip `<ref>...</ref>` and `<ref .../>`
    let no_refs = strip_ref_tags(&no_templates);
    // 3. Strip `[[File:...]]` / `[[Image:...]]` and unwrap `[[target|display]]` -> `display`
    let unwrapped = unwrap_wikilinks(&no_refs);
    // 4. Strip remaining HTML tags `<...>` and IPA `/.../` blocks + bold/italic wiki ticks
    let no_html = strip_html_tags(&unwrapped);
    let no_ipa = strip_ipa_blocks(&no_html);
    let no_ticks = no_ipa.replace("'''", "").replace("''", "");

    // Collapse ASCII whitespace
    let mut cleaned = String::with_capacity(no_ticks.len());
    let mut in_ws = false;
    for ch in no_ticks.trim().chars() {
        if ch.is_ascii_whitespace() {
            if !in_ws {
                in_ws = true;
                cleaned.push(' ');
            }
        } else {
            in_ws = false;
            cleaned.push(ch);
        }
    }
    cleaned
}

pub fn clean_wiki_article_lang(
    raw: &str,
    max_bytes: usize,
    include_sections: bool,
    lang: Lang,
) -> Option<String> {
    let cap = max_bytes.clamp(400, 12_000);

    let cleaned = if !include_sections {
        let lead_raw = if let Some(pos) = raw.find("\n==") {
            &raw[..pos]
        } else {
            raw
        };
        clean_wiki_inline(lead_raw)
    } else {
        let no_tables = strip_balanced(raw, "{|", "|}");
        let mut raw_paras: Vec<String> = Vec::new();
        let mut cur_para = String::new();

        for line in no_tables.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("==") && trimmed.ends_with("==") && trimmed.len() >= 4 {
                if !cur_para.is_empty() {
                    raw_paras.push(core::mem::take(&mut cur_para));
                }
                let heading = if lang == Lang::Tr {
                    tr_to_lowercase(trimmed.trim_matches('=').trim())
                } else {
                    trimmed.trim_matches('=').trim().to_ascii_lowercase()
                };
                if is_trailing_wiki_section(&heading) {
                    break;
                }
                continue;
            }
            if trimmed.is_empty() {
                if !cur_para.is_empty() {
                    raw_paras.push(core::mem::take(&mut cur_para));
                }
                continue;
            }
            if trimmed.starts_with('*')
                || trimmed.starts_with('#')
                || trimmed.starts_with(';')
                || trimmed.starts_with(':')
                || trimmed.starts_with('|')
                || trimmed.starts_with('!')
                || trimmed.starts_with("----")
            {
                continue;
            }
            if !cur_para.is_empty() {
                cur_para.push(' ');
            }
            cur_para.push_str(trimmed);
        }
        if !cur_para.is_empty() {
            raw_paras.push(cur_para);
        }

        let mut kept_paras: Vec<String> = Vec::new();
        for rp in raw_paras {
            let p = clean_wiki_inline(&rp);
            if p.len() >= 45
                && count_sentences_bytes(p.as_bytes()) >= 1
                && !has_forbidden_tag(p.as_bytes())
                && is_valid_text(p.as_bytes(), lang)
            {
                kept_paras.push(p);
            }
        }
        kept_paras.join("\n\n")
    };

    // Truncate cleanly at a UTF-8 char and sentence boundary if > cap bytes
    let bounded = if cleaned.len() > cap {
        let mut cut = cap.min(cleaned.len());
        while cut > 0 && !cleaned.is_char_boundary(cut) {
            cut -= 1;
        }
        let slice = &cleaned[..cut];
        let dot_pos = if include_sections {
            match (slice.rfind(". "), slice.rfind(".\n")) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => slice.ends_with('.').then(|| slice.len() - 1),
            }?
        } else {
            slice.rfind(". ")?
        };
        slice[..=dot_pos].trim().to_owned()
    } else {
        cleaned
    };

    if bounded.len() < 200 || bounded.len() > cap {
        return None;
    }
    let low = if lang == Lang::Tr {
        tr_to_lowercase(&bounded)
    } else {
        bounded.to_ascii_lowercase()
    };
    if low.contains("may refer to:")
        || low.contains("is a disambiguation")
        || low.contains("şu anlamlara gelebilir")
        || low.contains("anlam ayrımı sayfasıdır")
    {
        return None;
    }
    if has_forbidden_tag(bounded.as_bytes()) {
        return None;
    }
    if !is_valid_text(bounded.as_bytes(), lang) {
        return None;
    }
    if count_sentences_bytes(bounded.as_bytes()) < 2 {
        return None;
    }

    Some(bounded)
}

fn strip_balanced(input: &str, open: &str, close: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    let mut depth = 0usize;
    let bytes = input.as_bytes();
    let ob = open.as_bytes();
    let cb = close.as_bytes();
    while i < bytes.len() {
        if bytes[i..].starts_with(ob) {
            depth += 1;
            i += ob.len();
        } else if depth > 0 && bytes[i..].starts_with(cb) {
            depth -= 1;
            i += cb.len();
        } else if depth == 0 {
            let ch = input[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        } else {
            let ch = input[i..].chars().next().unwrap();
            i += ch.len_utf8();
        }
    }
    out
}

fn strip_ref_tags(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    let lower = input.to_ascii_lowercase();
    while i < input.len() {
        if lower[i..].starts_with("<ref") {
            if let Some(close_self) = lower[i..].find("/>")
                && lower[i..i + close_self].find('>').is_none() {
                    i += close_self + 2;
                    continue;
                }
            if let Some(close_tag) = lower[i..].find("</ref>") {
                i += close_tag + 6;
                continue;
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn unwrap_wikilinks(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    let bytes = input.as_bytes();
    while i < bytes.len() {
        if bytes[i..].starts_with(b"[[") {
            let mut depth = 1usize;
            let mut j = i + 2;
            let mut close_pos: Option<usize> = None;
            while j + 1 < bytes.len() {
                if bytes[j] == b'[' && bytes[j + 1] == b'[' {
                    depth += 1;
                    j += 2;
                } else if bytes[j] == b']' && bytes[j + 1] == b']' {
                    depth -= 1;
                    if depth == 0 {
                        close_pos = Some(j);
                        break;
                    }
                    j += 2;
                } else {
                    j += 1;
                }
            }
            if let Some(end_abs) = close_pos {
                let inner = &input[i + 2..end_abs];
                let inner_low = inner.to_ascii_lowercase();
                if !inner_low.starts_with("file:")
                    && !inner_low.starts_with("image:")
                    && !inner_low.starts_with("category:")
                {
                    let cleaned_inner = if inner.contains("[[") {
                        unwrap_wikilinks(inner)
                    } else {
                        inner.to_owned()
                    };
                    let display = cleaned_inner.rsplit('|').next().unwrap_or(&cleaned_inner);
                    out.push_str(display);
                }
                i = end_abs + 2;
                continue;
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn strip_html_tags(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            // Only treat as an HTML/XML tag if a valid closing `>` appears soon on this line
            let next_b = bytes.get(i + 1).copied().unwrap_or(b' ');
            if next_b.is_ascii_alphabetic() || next_b == b'/' || next_b == b'!' || next_b == b'?' {
                let scan_lim = (i + 256).min(bytes.len());
                if let Some(rel_end) = bytes[i + 1..scan_lim].iter().position(|&b| b == b'>' || b == b'\n' || b == b'<')
                    && bytes[i + 1 + rel_end] == b'>'
                {
                    i = i + 1 + rel_end + 1;
                    continue;
                }
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn strip_ipa_blocks(input: &str) -> String {
    // Strip parenthesized or bracketed IPA hints like `(/.../)`
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < input.len() {
        if input[i..].starts_with("(/")
            && let Some(end) = input[i + 2..].find("/)") {
                i += 2 + end + 2;
                continue;
            }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn ends_with_known_abbrev(cand_lower: &str) -> bool {
    const ABBREVS: &[&str] = &[
        "dr.", "mr.", "mrs.", "ms.", "prof.", "st.", "sr.", "jr.", "no.", "etc.", "e.g.", "i.e.",
        "u.s.", "u.k.", "inc.", "ltd.", "vs.", "ca.", "approx.", "gen.", "col.", "lt.", "rev.",
        "vb.", "örn.", "yy.", "bkz.", "m.ö.", "m.s.", "s.",
    ];
    if ABBREVS.iter().any(|ab| {
        cand_lower.strip_suffix(ab).is_some_and(|prefix| {
            prefix
                .chars()
                .next_back()
                .is_none_or(|c| !c.is_alphanumeric())
        })
    }) {
        return true;
    }
    // Single-letter middle/first initial like "J.", "A.", "Ö.", "Ş."
    let trimmed = cand_lower.trim_end();
    if let Some(prefix) = trimmed.strip_suffix('.') {
        let mut chars = prefix.chars();
        if let Some(last_ch) = chars.next_back() {
            return last_ch.is_alphabetic()
                && chars
                    .next_back()
                    .is_none_or(|prev| !prev.is_alphanumeric());
        }
    }
    false
}

pub fn split_sentences_for_pack(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if matches!(bytes[i], b'.' | b'!' | b'?') {
            let next_ok = i + 1 == bytes.len() || bytes[i + 1].is_ascii_whitespace();
            let cand = text[start..=i].trim();
            if next_ok
                && cand.len() >= 15
                && count_sentences_bytes(cand.as_bytes()) >= 1
                && (bytes[i] != b'.'
                    || !(ends_with_known_abbrev(&cand.to_lowercase())
                        || ends_with_known_abbrev(&tr_to_lowercase(cand))))
            {
                out.push(cand);
                start = i + 1;
            }
        }
        i += 1;
    }
    let tail = text[start..].trim();
    if !tail.is_empty() && tail.len() >= 10 {
        out.push(tail);
    }
    if out.is_empty() && !text.trim().is_empty() {
        out.push(text.trim());
    }
    out
}

fn sentence_flags(sent: &str) -> u16 {
    let mut flags = 0u16;
    let has_year = sent
        .split(|c: char| !c.is_ascii_digit())
        .any(|tok| tok.len() == 4 && (tok.starts_with('1') || tok.starts_with('2')));
    let has_digit = sent.bytes().any(|b| b.is_ascii_digit());
    let has_proper = sent
        .split_whitespace()
        .skip(1)
        .any(|w| w.bytes().next().is_some_and(|b| b.is_ascii_uppercase()));
    if has_year {
        flags |= 1 << 0;
    }
    if has_digit {
        flags |= 1 << 1;
    }
    if has_proper {
        flags |= 1 << 2;
    }
    flags
}

pub fn ingest_wiki_leads_stream(
    path: &Path,
    staged_entities: &[StagedEntity],
    qid_to_idx: &HashMap<u64, u32>,
    arena: &mut StringArenaBuilder,
) -> Result<(Vec<WikiDocRec>, Vec<WikiSentRec>), PackError> {
    ingest_wiki_stream_with_options(path, staged_entities, qid_to_idx, arena, 1800, false)
}

pub fn ingest_wiki_stream_with_options(
    path: &Path,
    staged_entities: &[StagedEntity],
    qid_to_idx: &HashMap<u64, u32>,
    arena: &mut StringArenaBuilder,
    max_wiki_bytes: usize,
    include_sections: bool,
) -> Result<(Vec<WikiDocRec>, Vec<WikiSentRec>), PackError> {
    ingest_wiki_stream_with_options_lang(
        path,
        staged_entities,
        qid_to_idx,
        arena,
        max_wiki_bytes,
        include_sections,
        Lang::En,
    )
}

pub fn ingest_wiki_stream_with_options_lang(
    path: &Path,
    staged_entities: &[StagedEntity],
    qid_to_idx: &HashMap<u64, u32>,
    arena: &mut StringArenaBuilder,
    max_wiki_bytes: usize,
    include_sections: bool,
    lang: Lang,
) -> Result<(Vec<WikiDocRec>, Vec<WikiSentRec>), PackError> {
    let mut title_to_idx: HashMap<u64, (u32, u32)> = HashMap::with_capacity(staged_entities.len());
    for (idx, e) in staged_entities.iter().enumerate() {
        if let Some(ref t) = e.enwiki_title {
            title_to_idx.insert(norm_xxh3_64(t), (idx as u32, e.type_mask));
        }
        title_to_idx
            .entry(norm_xxh3_64(&e.label))
            .or_insert((idx as u32, e.type_mask));
    }

    let name_low = path.to_string_lossy().to_ascii_lowercase();
    let is_xml = name_low.ends_with(".xml")
        || name_low.ends_with(".xml.bz2")
        || name_low.ends_with(".xml.gz")
        || name_low.ends_with(".xml.zst");

    let mut reader = open_compressed_reader(path)?;
    let mut docs = Vec::new();
    let mut sents = Vec::new();

    if is_xml {
        ingest_wiki_xml_stream(
            &mut *reader,
            staged_entities,
            qid_to_idx,
            &title_to_idx,
            arena,
            &mut docs,
            &mut sents,
            max_wiki_bytes,
            include_sections,
            lang,
        )?;
        return Ok((docs, sents));
    }

    let mut line = String::with_capacity(4096);
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let s = line.trim();
        if s.is_empty() {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(s) else {
            continue;
        };

        let Some(title) = val.get("title").and_then(|v| v.as_str()).map(str::trim) else {
            continue;
        };
        let Some(raw_text) = val
            .get("text")
            .or_else(|| val.get("lead"))
            .or_else(|| val.get("extract"))
            .and_then(|v| v.as_str())
        else {
            continue;
        };
        let page_id = val
            .get("page_id")
            .or_else(|| val.get("id"))
            .and_then(|v| v.as_u64())
            .unwrap_or(docs.len() as u64 + 1);
        let qid_opt = val.get("qid").and_then(|v| v.as_str());

        push_wiki_doc(
            title,
            raw_text,
            page_id,
            qid_opt,
            staged_entities,
            qid_to_idx,
            &title_to_idx,
            arena,
            &mut docs,
            &mut sents,
            max_wiki_bytes,
            include_sections,
            lang,
        )?;
    }

    Ok((docs, sents))
}

#[allow(clippy::too_many_arguments)]
fn push_wiki_doc(
    title: &str,
    raw_text: &str,
    page_id: u64,
    qid_opt: Option<&str>,
    staged_entities: &[StagedEntity],
    qid_to_idx: &HashMap<u64, u32>,
    title_to_idx: &HashMap<u64, (u32, u32)>,
    arena: &mut StringArenaBuilder,
    docs: &mut Vec<WikiDocRec>,
    sents: &mut Vec<WikiSentRec>,
    max_wiki_bytes: usize,
    include_sections: bool,
    lang: Lang,
) -> Result<(), PackError> {
    if title.is_empty() || !is_valid_text(title.as_bytes(), lang) {
        return Ok(());
    }
    let title_low = if lang == Lang::Tr {
        tr_to_lowercase(title)
    } else {
        title.to_ascii_lowercase()
    };
    if title_low.starts_with("list of ")
        || title_low.starts_with("index of ")
        || title_low.contains("(disambiguation)")
        || title_low.starts_with("liste:")
        || title_low.contains("(anlam ayrımı)")
    {
        return Ok(());
    }

    let Some(clean) = clean_wiki_article_lang(raw_text, max_wiki_bytes, include_sections, lang)
    else {
        return Ok(());
    };

    let (entity_idx, cat_mask) = if let Some(qid_s) = qid_opt
        && let Some(qn) = parse_qid_num(qid_s)
        && let Some(&idx) = qid_to_idx.get(&qn)
    {
        (idx, staged_entities[idx as usize].type_mask)
    } else if let Some(&(idx, mask)) = title_to_idx.get(&norm_xxh3_64(title)) {
        (idx, mask)
    } else {
        (u32::MAX, 0)
    };

    let doc_idx = docs.len() as u32;
    let sent_start = sents.len() as u32;
    let mut ord = 0usize;
    for (p_idx, para) in clean.split("\n\n").enumerate() {
        let trimmed_para = para.trim();
        if trimmed_para.is_empty() {
            continue;
        }
        let sent_pieces = split_sentences_for_pack(trimmed_para);
        for (s_in_para, piece) in sent_pieces.iter().enumerate() {
            let ps = arena.intern(piece)?;
            let mut flags = sentence_flags(piece);
            if p_idx > 0 && s_in_para == 0 {
                flags |= WIKI_SENT_FLAG_PARA_START;
            }
            sents.push(WikiSentRec {
                text: ps,
                doc_idx,
                sent_ord: u16::try_from(ord).unwrap_or(u16::MAX),
                flags,
            });
            ord += 1;
        }
    }
    let sent_len = (sents.len() as u32) - sent_start;
    let title_ps = arena.intern(title)?;

    docs.push(WikiDocRec {
        page_id,
        title: title_ps,
        entity_idx,
        sent_start,
        sent_len,
        cat_mask,
    });
    Ok(())
}

fn decode_xml_entities(input: &str) -> String {
    if !input.contains('&') {
        return input.to_owned();
    }
    let pass1 = input
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&");
    pass1
        .replace("&ndash;", "–")
        .replace("&mdash;", "—")
        .replace("&nbsp;", " ")
        .replace("&minus;", "-")
        .replace("&times;", "×")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
}

fn extract_xml_tag_inline<'a>(line: &'a str, tag: &str) -> Option<&'a str> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let s = line.find(&open)? + open.len();
    let e = line[s..].find(&close)?;
    Some(line[s..s + e].trim())
}

#[allow(clippy::too_many_arguments)]
fn ingest_wiki_xml_stream(
    reader: &mut dyn BufRead,
    staged_entities: &[StagedEntity],
    qid_to_idx: &HashMap<u64, u32>,
    title_to_idx: &HashMap<u64, (u32, u32)>,
    arena: &mut StringArenaBuilder,
    docs: &mut Vec<WikiDocRec>,
    sents: &mut Vec<WikiSentRec>,
    max_wiki_bytes: usize,
    include_sections: bool,
    lang: Lang,
) -> Result<(), PackError> {
    let mut line = String::with_capacity(4096);
    let mut in_page = false;
    let mut in_text = false;
    let mut is_redirect = false;
    let mut ns_zero = true;
    let mut title = String::new();
    let mut page_id: Option<u64> = None;
    let mut text_buf = String::with_capacity(8192);

    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();

        if !in_page {
            if trimmed.contains("<page>") {
                in_page = true;
                in_text = false;
                is_redirect = false;
                ns_zero = true;
                title.clear();
                page_id = None;
                text_buf.clear();
            }
            continue;
        }

        if trimmed.contains("</page>") {
            if ns_zero && !is_redirect && !title.is_empty() && !text_buf.is_empty() {
                let decoded_title = decode_xml_entities(&title);
                let decoded_text = decode_xml_entities(&text_buf);
                push_wiki_doc(
                    decoded_title.trim(),
                    &decoded_text,
                    page_id.unwrap_or(docs.len() as u64 + 1),
                    None,
                    staged_entities,
                    qid_to_idx,
                    title_to_idx,
                    arena,
                    docs,
                    sents,
                    max_wiki_bytes,
                    include_sections,
                    lang,
                )?;
            }
            in_page = false;
            in_text = false;
            continue;
        }

        if in_text {
            if let Some(end_idx) = line.find("</text>") {
                text_buf.push_str(&line[..end_idx]);
                in_text = false;
            } else if text_buf.len() < 262_144 {
                text_buf.push_str(&line);
            }
            continue;
        }

        if let Some(t) = extract_xml_tag_inline(trimmed, "title") {
            title = t.to_owned();
        } else if let Some(ns) = extract_xml_tag_inline(trimmed, "ns") {
            ns_zero = ns == "0";
        } else if trimmed.starts_with("<redirect") {
            is_redirect = true;
        } else if page_id.is_none()
            && let Some(id_s) = extract_xml_tag_inline(trimmed, "id")
        {
            page_id = id_s.parse::<u64>().ok();
        } else if let Some(t_start) = line.find("<text")
            && let Some(gt_rel) = line[t_start..].find('>')
        {
            let after = &line[t_start + gt_rel + 1..];
            if line[t_start..t_start + gt_rel].ends_with('/') {
                continue;
            }
            if let Some(end_idx) = after.find("</text>") {
                text_buf.push_str(&after[..end_idx]);
            } else {
                text_buf.push_str(after);
                in_text = true;
            }
        }
    }

    Ok(())
}

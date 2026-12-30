use std::collections::HashMap;
use std::io::BufRead;
use std::path::Path;

use serde_json::Value;
use xxhash_rust::xxh3::xxh3_64;

use lexq_core::pack::schema::{
    CN_FLAG_DISJOINT_SUPERSENSE, CN_REL_ANTONYM, CN_REL_AT_LOCATION, CN_REL_CAPABLE_OF,
    CN_REL_CAUSES, CN_REL_DISTINCT_FROM, CN_REL_HAS_PROPERTY, CN_REL_IS_A, CN_REL_MADE_OF,
    CN_REL_NOT_CAPABLE_OF, CN_REL_NOT_HAS_PROPERTY, CN_REL_NOT_USED_FOR, CN_REL_PART_OF,
    CN_REL_USED_FOR, CnEdgeRec, WN_POS_ADJ, WN_POS_NOUN, WN_POS_VERB, WnSynsetRec,
};
use lexq_core::{Lang, PackError, is_valid_text, tr_to_lowercase};

use crate::wikidata::open_compressed_reader;
use crate::writer::StringArenaBuilder;

fn map_cn_relation(rel_raw: &str) -> Option<u8> {
    let tail = rel_raw.trim().rsplit('/').next().unwrap_or(rel_raw);
    match tail {
        "IsA" => Some(CN_REL_IS_A),
        "CapableOf" => Some(CN_REL_CAPABLE_OF),
        "UsedFor" => Some(CN_REL_USED_FOR),
        "AtLocation" => Some(CN_REL_AT_LOCATION),
        "HasProperty" => Some(CN_REL_HAS_PROPERTY),
        "PartOf" => Some(CN_REL_PART_OF),
        "Causes" => Some(CN_REL_CAUSES),
        "MadeOf" => Some(CN_REL_MADE_OF),
        "Antonym" => Some(CN_REL_ANTONYM),
        "DistinctFrom" => Some(CN_REL_DISTINCT_FROM),
        "NotCapableOf" => Some(CN_REL_NOT_CAPABLE_OF),
        "NotHasProperty" => Some(CN_REL_NOT_HAS_PROPERTY),
        "NotUsedFor" => Some(CN_REL_NOT_USED_FOR),
        _ => None,
    }
}

fn parse_concept(uri: &str, lang: Lang) -> Option<String> {
    let s = uri.trim();
    let prefix = if lang == Lang::Tr { "/c/tr/" } else { "/c/en/" };
    let rest = s.strip_prefix(prefix)?;
    let term_part = rest.split('/').next()?;
    let phrase = term_part.replace('_', " ");
    let trimmed = phrase.trim();
    if trimmed.is_empty() || trimmed.len() > 48 {
        return None;
    }
    if lang == Lang::En {
        if !trimmed
            .bytes()
            .all(|b| b.is_ascii_alphabetic() || b == b' ' || b == b'-')
        {
            return None;
        }
    } else if !trimmed
        .chars()
        .all(|c| c.is_alphabetic() || c == ' ' || c == '-')
    {
        return None;
    }
    if trimmed.split_whitespace().count() > 2 {
        return None;
    }
    if !is_valid_text(trimmed.as_bytes(), lang) {
        return None;
    }
    Some(trimmed.to_owned())
}

pub fn ingest_conceptnet_stream(
    path: &Path,
    wn_synsets: &[WnSynsetRec],
    wn_lookup: &HashMap<(String, u8), u32>,
    arena: &mut StringArenaBuilder,
) -> Result<Vec<CnEdgeRec>, PackError> {
    ingest_conceptnet_stream_lang(path, wn_synsets, wn_lookup, arena, Lang::En)
}

pub fn ingest_conceptnet_stream_lang(
    path: &Path,
    wn_synsets: &[WnSynsetRec],
    wn_lookup: &HashMap<(String, u8), u32>,
    arena: &mut StringArenaBuilder,
    lang: Lang,
) -> Result<Vec<CnEdgeRec>, PackError> {
    let mut reader = open_compressed_reader(path)?;
    let mut line = String::with_capacity(1024);
    let mut edges = Vec::new();
    let mut seen_hashes = std::collections::HashSet::new();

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

        let (rel_raw, subj_raw, obj_raw, weight) = if s.starts_with('{') {
            let Ok(val) = serde_json::from_str::<Value>(s) else {
                continue;
            };
            let Some(r) = val.get("rel").and_then(|v| v.as_str()) else {
                continue;
            };
            let Some(su) = val.get("subj").and_then(|v| v.as_str()) else {
                continue;
            };
            let Some(ob) = val.get("obj").and_then(|v| v.as_str()) else {
                continue;
            };
            let w = val.get("weight").and_then(|v| v.as_f64()).unwrap_or(1.0);
            (r.to_owned(), su.to_owned(), ob.to_owned(), w)
        } else {
            // ConceptNet assertions CSV (tab-separated): uri \t rel \t start \t end \t metadata_json
            let cols: Vec<&str> = s.split('\t').collect();
            if cols.len() < 5 {
                continue;
            }
            let weight = serde_json::from_str::<Value>(cols[4])
                .ok()
                .and_then(|v| v.get("weight").and_then(|w| w.as_f64()))
                .unwrap_or(0.0);
            (
                cols[1].to_owned(),
                cols[2].to_owned(),
                cols[3].to_owned(),
                weight,
            )
        };

        if weight < 1.0 {
            continue;
        }
        let Some(rel) = map_cn_relation(&rel_raw) else {
            continue;
        };
        let Some(subj) = parse_concept(&subj_raw, lang) else {
            continue;
        };
        let Some(obj) = parse_concept(&obj_raw, lang) else {
            continue;
        };
        let subj_low = if lang == Lang::Tr {
            tr_to_lowercase(&subj)
        } else {
            subj.to_ascii_lowercase()
        };
        let obj_low = if lang == Lang::Tr {
            tr_to_lowercase(&obj)
        } else {
            obj.to_ascii_lowercase()
        };
        if subj_low == obj_low {
            continue;
        }
        let key_str = format!("{rel}:{subj_low}:{obj_low}");
        let full_hash = xxh3_64(key_str.as_bytes());
        if !seen_hashes.insert(full_hash) {
            continue;
        }

        let lookup_any_pos = |w_low: String| -> u32 {
            wn_lookup
                .get(&(w_low.clone(), WN_POS_NOUN))
                .or_else(|| wn_lookup.get(&(w_low.clone(), WN_POS_VERB)))
                .or_else(|| wn_lookup.get(&(w_low, WN_POS_ADJ)))
                .copied()
                .unwrap_or(u32::MAX)
        };
        let subj_wn = lookup_any_pos(subj_low);
        let obj_wn = lookup_any_pos(obj_low);

        let mut flags = 0u8;
        if subj_wn != u32::MAX && obj_wn != u32::MAX
            && wn_synsets[subj_wn as usize].supersense != wn_synsets[obj_wn as usize].supersense {
                flags |= CN_FLAG_DISJOINT_SUPERSENSE;
            }

        let weight_q100 = ((weight * 100.0).round() as u32).clamp(100, u16::MAX as u32) as u16;
        let subj_ps = arena.intern(&subj)?;
        let obj_ps = arena.intern(&obj)?;

        edges.push(CnEdgeRec {
            subj: subj_ps,
            obj: obj_ps,
            subj_wn_synset: subj_wn,
            obj_wn_synset: obj_wn,
            rel,
            flags,
            weight_q100,
            edge_id_hash: full_hash as u32,
        });
    }

    Ok(edges)
}

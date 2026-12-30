use std::collections::{HashMap, HashSet};
use std::io::BufRead;
use std::path::Path;

use serde_json::Value;

use lexq_core::pack::schema::{
    KAIKKI_ACTION_TRANSITIVE, KAIKKI_COUNTABLE, KAIKKI_IRREGULAR_PLURAL, KAIKKI_PHRASAL,
    KAIKKI_STARTS_VOWEL, KAIKKI_STATIVE, KAIKKI_UNCOUNTABLE, KaikkiEntryRec, KaikkiSenseRec,
    WN_POS_ADJ, WN_POS_ADV, WN_POS_NOUN, WN_POS_VERB,
};
use lexq_core::{
    Lang, PackError, fold_latin_to_ascii_lower, indefinite_article, is_valid_text, tr_to_lowercase,
};

use crate::wikidata::open_compressed_reader;
use crate::writer::StringArenaBuilder;

/// Curated clean action-transitive verbs safe for active <-> passive syntactic isomorphism (§4.3).
/// Excludes stative verbs (`know`, `resemble`, `contain`, `owe`, `weigh`, `seem`, `belong`, `have`)
/// and phrasal/ergative passives (`break down`, `look up`, `run into`).
pub const ACTION_TRANSITIVE_VERBS: &[&str] = &[
    "adjust", "archive", "assemble", "assist", "audit", "bake", "balance", "boil", "build",
    "calibrate", "carry", "carve", "catalog", "check", "clean", "close", "collect", "combine",
    "compare", "compile", "compose", "construct", "copy", "count", "cover", "create", "cut",
    "deliver", "design", "detect", "divide", "draft", "draw", "drill", "drive", "dry", "edit",
    "escort", "examine", "excavate", "export", "fasten", "fetch", "file", "filter", "fix",
    "fold", "frame", "freeze", "grade", "guard", "guide", "handle", "harvest", "heat", "hoist",
    "identify", "import", "index", "inspect", "install", "invent", "label", "launch", "lift",
    "load", "locate", "lock", "log", "mail", "maintain", "map", "mark", "measure", "melt",
    "mend", "mix", "monitor", "mount", "move", "open", "operate", "organize", "pack", "paint",
    "photograph", "place", "plan", "plant", "polish", "pour", "prepare", "press", "print",
    "process", "protect", "prune", "publish", "pull", "push", "read", "record", "refine",
    "remove", "rename", "repair", "replace", "report", "rescue", "restore", "review", "rinse",
    "roast", "route", "scan", "schedule", "seal", "secure", "select", "send", "separate",
    "serve", "shape", "shield", "ship", "sign", "sketch", "slice", "solve", "sort", "stack",
    "stamp", "steer", "store", "study", "supply", "survey", "tag", "test", "tighten", "trace",
    "train", "translate", "transport", "treat", "trim", "tune", "unload", "unlock", "unpack",
    "update", "upload", "verify", "wash", "water", "weld", "wrap", "write",
];

const STATIVE_VERBS: &[&str] = &[
    "know", "resemble", "contain", "owe", "weigh", "seem", "belong", "have", "possess", "own",
    "cost", "equal", "mean", "lack", "need", "want", "like", "love", "hate", "fear", "believe",
    "understand", "remember", "forget", "exist", "appear",
];

pub const TR_ACTION_TRANSITIVE_VERBS: &[&str] = &[
    "kes", "hazırla", "onar", "incele", "temizle", "taşı", "ölç", "boya", "yaz", "çiz", "topla",
    "paketle", "düzenle", "kaydet", "pişir", "dik", "sür", "kur", "aç", "kapat", "gönder", "oku",
    "üret", "işle", "tasarla", "güncelle", "yıka", "sırala", "imzala", "kopyala", "işaretle",
    "arşivle", "filtrele", "etiketle", "mühürle", "doğrula", "kontrol et", "test et", "inşa et",
    "tamir et",
    // common infinitive citation forms in Kaikki TR
    "kesmek", "hazırlamak", "onarmak", "incelemek", "temizlemek", "taşımak", "ölçmek", "boyamak",
    "yazmak", "çizmek", "toplamak", "paketlemek", "düzenlemek", "kaydetmek", "pişirmek", "dikmek",
    "sürmek", "kurmak", "açmak", "kapatmak", "göndermek", "okumak", "üretmek", "işlemek",
    "tasarlamak", "güncellemek", "yıkamak", "sıralamak", "imzalamak", "kopyalamak", "doğrulamak",
];

pub fn ingest_kaikki_stream(
    path: &Path,
    wn_lookup: &HashMap<(String, u8), u32>,
    arena: &mut StringArenaBuilder,
) -> Result<(Vec<KaikkiEntryRec>, Vec<KaikkiSenseRec>), PackError> {
    ingest_kaikki_stream_with_telemetry_lang(path, wn_lookup, arena, Lang::En).map(|(e, s, _)| (e, s))
}

pub fn ingest_kaikki_stream_with_telemetry(
    path: &Path,
    wn_lookup: &HashMap<(String, u8), u32>,
    arena: &mut StringArenaBuilder,
) -> Result<(Vec<KaikkiEntryRec>, Vec<KaikkiSenseRec>, u64), PackError> {
    ingest_kaikki_stream_with_telemetry_lang(path, wn_lookup, arena, Lang::En)
}

pub fn ingest_kaikki_stream_with_telemetry_lang(
    path: &Path,
    wn_lookup: &HashMap<(String, u8), u32>,
    arena: &mut StringArenaBuilder,
    lang: Lang,
) -> Result<(Vec<KaikkiEntryRec>, Vec<KaikkiSenseRec>, u64), PackError> {
    let mut reader = open_compressed_reader(path)?;
    let mut line = String::with_capacity(4096);
    let mut entries = Vec::new();
    let mut senses = Vec::new();
    let mut seen_word_pos: HashSet<(String, u8)> = HashSet::new();
    let mut dropped_form_of = 0u64;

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

        let lang_code = val
            .get("lang_code")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let lang_name = val.get("lang").and_then(|v| v.as_str()).unwrap_or("");
        let lang_ok = match lang {
            Lang::En => lang_code == "en" || lang_name.eq_ignore_ascii_case("English"),
            Lang::Tr => {
                lang_code == "tr"
                    || lang_name.eq_ignore_ascii_case("Turkish")
                    || lang_name.eq_ignore_ascii_case("Türkçe")
            }
        };
        if !lang_ok {
            continue;
        }

        let Some(word) = val.get("word").and_then(|v| v.as_str()).map(str::trim) else {
            continue;
        };
        if word.is_empty() || word.len() > 48 || !is_valid_text(word.as_bytes(), lang) {
            continue;
        }

        let pos_raw = val.get("pos").and_then(|v| v.as_str()).unwrap_or("");
        let pos = match pos_raw {
            "noun" => WN_POS_NOUN,
            "verb" => WN_POS_VERB,
            "adj" | "adjective" => WN_POS_ADJ,
            "adv" | "adverb" => WN_POS_ADV,
            _ => continue,
        };

        let mut morph_flags = 0u32;
        let word_low = if lang == Lang::Tr {
            tr_to_lowercase(word)
        } else {
            fold_latin_to_ascii_lower(word)
        };
        if !seen_word_pos.insert((word_low.clone(), pos)) {
            continue;
        }
        if lang == Lang::En && indefinite_article(word, None) == "an" {
            morph_flags |= KAIKKI_STARTS_VOWEL;
        }

        if pos == WN_POS_VERB {
            if lang == Lang::Tr {
                if TR_ACTION_TRANSITIVE_VERBS.contains(&word_low.as_str()) {
                    morph_flags |= KAIKKI_ACTION_TRANSITIVE;
                }
            } else if word_low.contains(' ') {
                morph_flags |= KAIKKI_PHRASAL;
            } else if STATIVE_VERBS.contains(&word_low.as_str()) {
                morph_flags |= KAIKKI_STATIVE;
            } else if ACTION_TRANSITIVE_VERBS.contains(&word_low.as_str()) {
                morph_flags |= KAIKKI_ACTION_TRANSITIVE;
            }
        }

        // Check tags on senses & forms
        let Some(raw_senses) = val.get("senses").and_then(|v| v.as_array()) else {
            continue;
        };

        let sense_start = senses.len() as u32;
        let wn_idx = wn_lookup.get(&(word_low, pos)).copied().unwrap_or(u32::MAX);

        for rs in raw_senses {
            let mut tags_mask = 0u32;
            let mut is_inflection_form = false;
            if let Some(tags) = rs.get("tags").and_then(|t| t.as_array()) {
                for t in tags {
                    if let Some(ts) = t.as_str() {
                        match ts {
                            "form-of" | "alt-of" => {
                                is_inflection_form = true;
                            }
                            "countable" => {
                                morph_flags |= KAIKKI_COUNTABLE;
                                tags_mask |= KAIKKI_COUNTABLE;
                            }
                            "uncountable" => {
                                morph_flags |= KAIKKI_UNCOUNTABLE;
                                tags_mask |= KAIKKI_UNCOUNTABLE;
                            }
                            "stative" => {
                                morph_flags |= KAIKKI_STATIVE;
                                morph_flags &= !KAIKKI_ACTION_TRANSITIVE;
                            }
                            _ => {}
                        }
                    }
                }
            }
            if is_inflection_form
                || rs.get("form_of").is_some_and(|v| !v.is_null())
                || rs.get("alt_of").is_some_and(|v| !v.is_null())
            {
                dropped_form_of += 1;
                continue;
            }
            let Some(gloss) = rs
                .get("glosses")
                .and_then(|g| g.as_array())
                .and_then(|arr| arr.first())
                .and_then(|v| v.as_str())
                .or_else(|| rs.get("gloss").and_then(|v| v.as_str()))
                .map(str::trim)
            else {
                continue;
            };
            if gloss.len() < 8 || gloss.len() > 240 || !is_valid_text(gloss.as_bytes(), lang) {
                continue;
            }
            let gloss_ps = arena.intern(gloss)?;
            senses.push(KaikkiSenseRec {
                gloss: gloss_ps,
                tags_mask,
                wn_synset_idx: wn_idx,
            });
        }

        let sense_len = (senses.len() as u32) - sense_start;
        if sense_len == 0 {
            continue;
        }

        if let Some(forms) = val.get("forms").and_then(|f| f.as_array()) {
            for f in forms {
                if let Some(tags) = f.get("tags").and_then(|t| t.as_array())
                    && tags.iter().any(|t| t.as_str() == Some("irregular"))
                        && tags.iter().any(|t| t.as_str() == Some("plural"))
                    {
                        morph_flags |= KAIKKI_IRREGULAR_PLURAL;
                    }
            }
        }

        let word_ps = arena.intern(word)?;
        entries.push(KaikkiEntryRec {
            word: word_ps,
            sense_start,
            sense_len,
            morph_flags,
            pos,
            is_en_only: if lang == Lang::En { 1 } else { 0 },
            _pad: [0; 2],
        });
    }

    Ok((entries, senses, dropped_form_of))
}

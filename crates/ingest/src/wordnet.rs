use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use lexq_core::pack::schema::{
    SS_NOUN_ANIMAL, SS_NOUN_ARTIFACT, SS_NOUN_FOOD, SS_NOUN_LOCATION, SS_NOUN_PERSON,
    SS_NOUN_PLANT, SS_NOUN_SUBSTANCE, WN_FLAG_CONCRETE, WN_FLAG_MONOSEMOUS_DOMINANT, WN_POS_ADJ,
    WN_POS_ADV, WN_POS_NOUN, WN_POS_VERB, WnHyperEdge, WnLemmaRec, WnSynsetRec,
};
use lexq_core::{PackError, indefinite_article, is_valid_en_text};

use crate::writer::StringArenaBuilder;

struct StagedSynset {
    offset: u32,
    pos: u8,
    supersense: u8,
    lemmas: Vec<String>,
    /// `(ptr_sym, target_offset, target_pos)`
    ptrs: Vec<(String, u32, u8)>,
}

pub struct WordNetBuild {
    pub synsets: Vec<WnSynsetRec>,
    pub lemmas: Vec<WnLemmaRec>,
    pub hypers: Vec<WnHyperEdge>,
    pub lemma_lookup: HashMap<(String, u8), u32>,
}

fn parse_pos_char(c: &str) -> Option<u8> {
    match c {
        "n" => Some(WN_POS_NOUN),
        "v" => Some(WN_POS_VERB),
        "a" | "s" => Some(WN_POS_ADJ),
        "r" => Some(WN_POS_ADV),
        _ => None,
    }
}

fn is_concrete_noun_supersense(ss: u8) -> bool {
    matches!(
        ss,
        SS_NOUN_ANIMAL
            | SS_NOUN_ARTIFACT
            | SS_NOUN_FOOD
            | SS_NOUN_LOCATION
            | SS_NOUN_PERSON
            | SS_NOUN_PLANT
            | SS_NOUN_SUBSTANCE
    )
}

pub fn ingest_wordnet_dir(
    dir: &Path,
    arena: &mut StringArenaBuilder,
) -> Result<WordNetBuild, PackError> {
    let mut staged: Vec<StagedSynset> = Vec::new();
    let mut key_to_idx: HashMap<(u32, u8), u32> = HashMap::new();

    for (fname, default_pos) in [
        ("data.noun", WN_POS_NOUN),
        ("data.verb", WN_POS_VERB),
        ("data.adj", WN_POS_ADJ),
        ("data.adv", WN_POS_ADV),
    ] {
        let p = dir.join(fname);
        if !p.exists() {
            continue;
        }
        let file = File::open(&p)?;
        let reader = BufReader::with_capacity(256 * 1024, file);
        for line_res in reader.lines() {
            let line = line_res?;
            if line.is_empty() || line.starts_with(' ') {
                continue;
            }
            let main_part = line.split('|').next().unwrap_or(&line).trim();
            let toks: Vec<&str> = main_part.split_whitespace().collect();
            if toks.len() < 6 {
                continue;
            }
            let Ok(offset) = toks[0].parse::<u32>() else {
                continue;
            };
            let Ok(supersense) = toks[1].parse::<u8>() else {
                continue;
            };
            let pos = parse_pos_char(toks[2]).unwrap_or(default_pos);
            let Ok(w_cnt) = usize::from_str_radix(toks[3], 16) else {
                continue;
            };

            let mut cursor = 4usize;
            let mut lemmas = Vec::with_capacity(w_cnt);
            for _ in 0..w_cnt {
                if cursor + 1 >= toks.len() {
                    break;
                }
                let raw_w = toks[cursor].replace('_', " ");
                cursor += 2; // word + lex_id
                if is_valid_en_text(raw_w.as_bytes()) && !raw_w.is_empty() {
                    lemmas.push(raw_w);
                }
            }
            if lemmas.is_empty() || cursor >= toks.len() {
                continue;
            }

            let p_cnt = toks[cursor].parse::<usize>().unwrap_or(0);
            cursor += 1;
            let mut ptrs = Vec::new();
            for _ in 0..p_cnt {
                if cursor + 3 >= toks.len() {
                    break;
                }
                let sym = toks[cursor];
                let tgt_off = toks[cursor + 1].parse::<u32>().unwrap_or(u32::MAX);
                let tgt_pos = parse_pos_char(toks[cursor + 2]).unwrap_or(pos);
                cursor += 4; // sym, offset, pos, src/tgt
                if tgt_off != u32::MAX && matches!(sym, "@" | "@i" | "!") {
                    ptrs.push((sym.to_owned(), tgt_off, tgt_pos));
                }
            }

            let idx = staged.len() as u32;
            key_to_idx.insert((offset, pos), idx);
            staged.push(StagedSynset {
                offset,
                pos,
                supersense,
                lemmas,
                ptrs,
            });
        }
    }

    // Optional `index.sense` tag-frequency map: `(lemma_lower, pos, offset) -> (sense_rank, tag_cnt)`
    let mut sense_tags: HashMap<(String, u8, u32), (u8, u64)> = HashMap::new();
    let mut lemma_tag_totals: HashMap<(String, u8), u64> = HashMap::new();
    let index_sense_path = dir.join("index.sense");
    if index_sense_path.exists() {
        let file = File::open(&index_sense_path)?;
        let reader = BufReader::with_capacity(128 * 1024, file);
        for line_res in reader.lines() {
            let line = line_res?;
            let toks: Vec<&str> = line.split_whitespace().collect();
            if toks.len() < 4 {
                continue;
            }
            let Some((lemma_raw, rest)) = toks[0].split_once('%') else {
                continue;
            };
            let ss_type_num = rest.split(':').next().and_then(|s| s.parse::<u8>().ok());
            let pos = match ss_type_num {
                Some(1) => WN_POS_NOUN,
                Some(2) => WN_POS_VERB,
                Some(3 | 5) => WN_POS_ADJ,
                Some(4) => WN_POS_ADV,
                _ => continue,
            };
            let Ok(off) = toks[1].parse::<u32>() else {
                continue;
            };
            let rank = toks[2].parse::<u8>().unwrap_or(1).max(1);
            let tag_cnt = toks[3].parse::<u64>().unwrap_or(0);
            let lemma_low = lemma_raw.replace('_', " ").to_ascii_lowercase();
            *lemma_tag_totals.entry((lemma_low.clone(), pos)).or_insert(0) += tag_cnt;
            sense_tags.insert((lemma_low, pos, off), (rank, tag_cnt));
        }
    }

    // Count total WordNet senses per (lemma_lower, pos)
    let mut lemma_counts: HashMap<(String, u8), usize> = HashMap::new();
    for s in &staged {
        for l in &s.lemmas {
            *lemma_counts
                .entry((l.to_ascii_lowercase(), s.pos))
                .or_insert(0) += 1;
        }
    }

    let mut synsets = Vec::with_capacity(staged.len());
    let mut lemmas = Vec::new();
    let mut hypers = Vec::new();
    let mut lemma_lookup: HashMap<(String, u8), u32> = HashMap::new();
    let mut lemma_best_score: HashMap<(String, u8), u8> = HashMap::new();

    for (s_idx, s) in staged.iter().enumerate() {
        let lemma_start = lemmas.len() as u32;
        let mut any_mono_or_dom = false;

        for (l_ord, l_str) in s.lemmas.iter().enumerate() {
            let l_low = l_str.to_ascii_lowercase();
            let total_senses = *lemma_counts.get(&(l_low.clone(), s.pos)).unwrap_or(&1);
            let saturated_cnt = total_senses.min(255) as u8;

            let (sense_rank, sense_freq_pct) = if let Some(&(rk, cnt)) =
                sense_tags.get(&(l_low.clone(), s.pos, s.offset))
            {
                let tot = *lemma_tag_totals.get(&(l_low.clone(), s.pos)).unwrap_or(&0);
                let pct = match (cnt * 100).checked_div(tot) {
                    Some(v) => v.min(100) as u8,
                    None if saturated_cnt == 1 => 100,
                    None => (100usize / total_senses.max(1)) as u8,
                };
                (rk, pct)
            } else {
                let pct = if saturated_cnt == 1 {
                    100
                } else {
                    (100usize / total_senses.max(1)) as u8
                };
                (((l_ord + 1).min(255)) as u8, pct)
            };

            if saturated_cnt == 1 || sense_freq_pct >= 75 {
                any_mono_or_dom = true;
            }

            let starts_vowel = u8::from(indefinite_article(l_str, None) == "an");
            let ps = arena.intern(l_str)?;
            lemmas.push(WnLemmaRec {
                lemma: ps,
                synset_idx: s_idx as u32,
                sense_rank,
                sense_freq_pct,
                starts_vowel_sound: starts_vowel,
                lemma_sense_count: saturated_cnt,
            });

            let best = lemma_best_score.entry((l_low.clone(), s.pos)).or_insert(0);
            if sense_freq_pct >= *best {
                *best = sense_freq_pct;
                lemma_lookup.insert((l_low, s.pos), s_idx as u32);
            }
        }
        let lemma_len = (lemmas.len() as u32) - lemma_start;

        let hyper_start = hypers.len() as u32;
        let mut antonym_idx = u32::MAX;
        for (sym, tgt_off, tgt_pos) in &s.ptrs {
            if let Some(&tgt_idx) = key_to_idx.get(&(*tgt_off, *tgt_pos)) {
                match sym.as_str() {
                    "@" => {
                        hypers.push(WnHyperEdge {
                            parent_synset_idx: tgt_idx,
                            rel_kind: 0,
                        });
                    }
                    "@i" => {
                        hypers.push(WnHyperEdge {
                            parent_synset_idx: tgt_idx,
                            rel_kind: 1,
                        });
                    }
                    "!" if antonym_idx == u32::MAX => {
                        antonym_idx = tgt_idx;
                    }
                    _ => {}
                }
            }
        }
        let hyper_len = (hypers.len() - hyper_start as usize).min(255) as u8;

        let mut flags = 0u8;
        if s.pos == WN_POS_NOUN && is_concrete_noun_supersense(s.supersense) {
            flags |= WN_FLAG_CONCRETE;
        }
        if any_mono_or_dom {
            flags |= WN_FLAG_MONOSEMOUS_DOMINANT;
        }

        synsets.push(WnSynsetRec {
            synset_offset: s.offset,
            pos: s.pos,
            supersense: s.supersense,
            flags,
            hyper_len,
            lemma_start,
            lemma_len,
            hyper_start,
            antonym_synset_idx: antonym_idx,
        });
    }

    Ok(WordNetBuild {
        synsets,
        lemmas,
        hypers,
        lemma_lookup,
    })
}

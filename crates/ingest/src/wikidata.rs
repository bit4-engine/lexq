use std::cmp::Reverse;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use bzip2::read::BzDecoder;
use flate2::read::GzDecoder;
use serde_json::Value;
use zstd::stream::read::Decoder as ZstdDecoder;

use lexq_core::pack::schema::{
    AliasRec, ClaimRec, DATE_FLAG_HAS_DAY, DATE_FLAG_HAS_MONTH, DATE_FLAG_HISTORICAL_BCE,
    EntityRec, VAL_KIND_DATE_ISO, VAL_KIND_ENTITY_IDX, VAL_KIND_INT, VAL_KIND_QTY,
    VAL_KIND_SCALED_DECIMAL, VAL_KIND_STR,
};
use lexq_core::units::parse_decimal_rational;
use lexq_core::{Lang, PackError, is_valid_text, norm_xxh3_64, tr_to_lowercase};

use crate::props::{find_prop, map_type_from_str, map_wikidata_unit_id};
use crate::writer::StringArenaBuilder;

#[derive(Debug, Clone)]
pub enum RawClaimVal {
    TargetQid(u64),
    Int(i64),
    ScaledDecimal(i64, i64),
    DateIso {
        year: i32,
        month: u8,
        day: u8,
        flags: u8,
    },
    Qty {
        num: i64,
        den: i64,
        unit_id: u16,
    },
    Str(String),
}

#[derive(Debug, Clone, Default)]
pub struct WikidataTelemetry {
    pub dropped_deprecated_claims: u64,
    pub dropped_unmapped_units: u64,
    pub dropped_functional_dups: u64,
}

#[derive(Debug, Clone)]
pub struct StagedClaim {
    pub pid: u32,
    pub val: RawClaimVal,
    pub qual_str: String,
    pub rank_weight: u8,
}

#[derive(Debug, Clone)]
pub struct StagedEntity {
    pub qid_num: u64,
    pub label: String,
    pub enwiki_title: Option<String>,
    pub aliases: Vec<String>,
    pub type_mask: u32,
    pub pop_score: u32,
    pub claims: Vec<StagedClaim>,
}

pub fn open_compressed_reader(path: &Path) -> Result<Box<dyn BufRead>, PackError> {
    let file = File::open(path)?;
    let name = path.to_string_lossy().to_ascii_lowercase();
    if name.ends_with(".zst") {
        let dec = ZstdDecoder::new(file)?;
        Ok(Box::new(BufReader::with_capacity(256 * 1024, dec)))
    } else if name.ends_with(".gz") {
        let dec = GzDecoder::new(file);
        Ok(Box::new(BufReader::with_capacity(256 * 1024, dec)))
    } else if name.ends_with(".bz2") {
        let dec = BzDecoder::new(file);
        Ok(Box::new(BufReader::with_capacity(256 * 1024, dec)))
    } else {
        Ok(Box::new(BufReader::with_capacity(256 * 1024, file)))
    }
}

pub fn parse_qid_num(s: &str) -> Option<u64> {
    let t = s.trim();
    let num_part = t.strip_prefix('Q').or_else(|| t.strip_prefix('q'))?;
    num_part.parse::<u64>().ok()
}

pub fn parse_pid_num(s: &str) -> Option<u32> {
    let t = s.trim();
    let num_part = t.strip_prefix('P').or_else(|| t.strip_prefix('p'))?;
    num_part.parse::<u32>().ok()
}

pub fn ingest_wikidata_stream(
    path: &Path,
    min_sitelinks: u32,
    max_entities: usize,
) -> Result<Vec<StagedEntity>, PackError> {
    ingest_wikidata_stream_with_telemetry(path, min_sitelinks, max_entities)
        .map(|(ents, _)| ents)
}

pub fn ingest_wikidata_stream_with_telemetry(
    path: &Path,
    min_sitelinks: u32,
    max_entities: usize,
) -> Result<(Vec<StagedEntity>, WikidataTelemetry), PackError> {
    ingest_wikidata_stream_with_telemetry_lang(path, min_sitelinks, max_entities, Lang::En)
}

pub fn ingest_wikidata_stream_with_telemetry_lang(
    path: &Path,
    min_sitelinks: u32,
    max_entities: usize,
    lang: Lang,
) -> Result<(Vec<StagedEntity>, WikidataTelemetry), PackError> {
    let mut reader = open_compressed_reader(path)?;
    let mut line = String::with_capacity(4096);
    let cap_limit = max_entities.max(1);
    let prune_threshold = cap_limit.saturating_mul(2).max(1024);
    let mut entities: Vec<StagedEntity> = Vec::new();
    let mut qid_pos: HashMap<u64, usize> = HashMap::new();
    let mut effective_min = min_sitelinks;
    let mut telem = WikidataTelemetry::default();
    let lang_needle = if lang == Lang::Tr {
        b"\"tr\"".as_slice()
    } else {
        b"\"en\"".as_slice()
    };
    let wiki_needle = if lang == Lang::Tr {
        b"\"trwiki\"".as_slice()
    } else {
        b"\"enwiki\"".as_slice()
    };

    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let mut s = line.trim();
        if s.is_empty() || s == "[" || s == "]" {
            continue;
        }
        if let Some(stripped) = s.strip_suffix(',') {
            s = stripped.trim_end();
        }
        // Fast pre-JSON byte filter to avoid parsing 95%+ irrelevant lines on 100M+ Wikidata dumps
        let sb = s.as_bytes();
        if !contains_subslice(sb, lang_needle) && !contains_subslice(sb, b"\"label\"") {
            continue;
        }
        if effective_min > 0
            && !contains_subslice(sb, b"\"sitelinks\"")
            && !contains_subslice(sb, b"\"sitelinks_count\"")
            && !contains_subslice(sb, wiki_needle)
        {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(s) else {
            continue;
        };
        if let Some(ent) = parse_wikidata_item(&val, effective_min, &mut telem, lang) {
            if let Some(&prev_idx) = qid_pos.get(&ent.qid_num) {
                if ent.pop_score > entities[prev_idx].pop_score {
                    entities[prev_idx] = ent;
                }
            } else {
                qid_pos.insert(ent.qid_num, entities.len());
                entities.push(ent);
            }
            if entities.len() >= prune_threshold {
                entities.sort_by_key(|e| (Reverse(e.pop_score), e.qid_num));
                entities.truncate(cap_limit);
                qid_pos.clear();
                for (i, e) in entities.iter().enumerate() {
                    qid_pos.insert(e.qid_num, i);
                }
                if let Some(last) = entities.last() {
                    effective_min = effective_min.max(last.pop_score);
                }
            }
        }
    }

    if entities.len() > max_entities {
        entities.sort_by_key(|e| (Reverse(e.pop_score), e.qid_num));
        entities.truncate(max_entities);
    }

    Ok((entities, telem))
}

#[inline]
fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}

fn parse_wikidata_item(
    val: &Value,
    min_sitelinks: u32,
    telem: &mut WikidataTelemetry,
    lang: Lang,
) -> Option<StagedEntity> {
    let id_str = val.get("id")?.as_str()?;
    let qid_num = parse_qid_num(id_str)?;
    let lang_key = lang.as_str();
    let wiki_key = if lang == Lang::Tr { "trwiki" } else { "enwiki" };

    // Support standard Wikidata `labels.<lang>.value` or simplified `label`
    let label = val
        .get("labels")
        .and_then(|l| l.get(lang_key))
        .and_then(|entry| entry.get("value"))
        .and_then(|v| v.as_str())
        .or_else(|| val.get("label").and_then(|v| v.as_str()))?
        .trim()
        .to_owned();

    if label.is_empty() || label.len() > 128 || !is_valid_text(label.as_bytes(), lang) {
        return None;
    }
    let label_low = if lang == Lang::Tr {
        tr_to_lowercase(&label)
    } else {
        label.to_ascii_lowercase()
    };
    if label_low.starts_with("list of ")
        || label_low.starts_with("index of ")
        || label_low.starts_with("category:")
        || label_low.starts_with("template:")
        || label_low.contains("(disambiguation)")
        || label_low.starts_with("liste:")
        || label_low.starts_with("kategori:")
        || label_low.starts_with("şablon:")
        || label_low.contains("(anlam ayrımı)")
    {
        return None;
    }

    let enwiki_title = val
        .get("sitelinks")
        .and_then(|sl| sl.get(wiki_key))
        .and_then(|ew| ew.get("title"))
        .and_then(|t| t.as_str())
        .or_else(|| {
            if lang == Lang::Tr {
                val.get("trwiki_title").and_then(|v| v.as_str())
            } else {
                val.get("enwiki_title").and_then(|v| v.as_str())
            }
        })
        .map(|s| s.trim().to_owned());

    let pop_score = val
        .get("sitelinks_count")
        .and_then(|v| v.as_u64())
        .map(|n| n as u32)
        .unwrap_or_else(|| {
            val.get("sitelinks")
                .and_then(|sl| sl.as_object())
                .map(|m| m.len() as u32)
                .unwrap_or(0)
        });

    if pop_score < min_sitelinks {
        return None;
    }
    if val.get("sitelinks").is_some() && enwiki_title.is_none() {
        return None;
    }

    // Type mask from explicit `entity_type` or `claims.P31`
    let mut type_mask = val
        .get("entity_type")
        .and_then(|v| v.as_str())
        .map(map_type_from_str)
        .unwrap_or(0);

    if let Some(p31) = val.get("claims").and_then(|c| c.get("P31")).and_then(|v| v.as_array()) {
        for stmt in p31 {
            if let Some(qid_s) = extract_claim_entity_id(stmt) {
                type_mask |= map_type_from_str(qid_s);
            }
        }
    }
    if type_mask == 0 {
        return None;
    }

    // Deduplicate up to 16 EN aliases (2..=64 chars, valid EN text)
    let mut aliases: Vec<String> = Vec::new();
    let mut seen_norm: Vec<u64> = vec![norm_xxh3_64(&label)];
    if let Some(arr) = val
        .get("aliases")
        .and_then(|a| a.get(lang_key))
        .and_then(|v| v.as_array())
        .or_else(|| val.get("aliases").and_then(|v| v.as_array()))
    {
        for item in arr {
            let raw_al = item
                .get("value")
                .and_then(|v| v.as_str())
                .or_else(|| item.as_str());
            if let Some(al) = raw_al {
                let t = al.trim();
                if (2..=64).contains(&t.len()) && is_valid_text(t.as_bytes(), lang) {
                    let h = norm_xxh3_64(t);
                    if !seen_norm.contains(&h) {
                        seen_norm.push(h);
                        aliases.push(t.to_owned());
                        if aliases.len() >= 16 {
                            break;
                        }
                    }
                }
            }
        }
    }

    // Parse curated properties (skipping deprecated ranks and deduplicating functional properties)
    let mut claims: Vec<StagedClaim> = Vec::new();
    let mut functional_pos: HashMap<u32, usize> = HashMap::new();
    if let Some(claim_obj) = val.get("claims").and_then(|c| c.as_object()) {
        for (pid_key, stmts_val) in claim_obj {
            let Some(pid) = parse_pid_num(pid_key) else {
                continue;
            };
            let Some(prop_def) = find_prop(pid) else {
                continue;
            };
            let Some(stmts) = stmts_val.as_array() else {
                continue;
            };
            for stmt in stmts {
                let rank = stmt
                    .get("rank")
                    .and_then(|r| r.as_str())
                    .unwrap_or("normal");
                if rank == "deprecated" {
                    telem.dropped_deprecated_claims += 1;
                    continue;
                }
                let rank_weight = if rank == "preferred" { 2u8 } else { 1u8 };
                if let Some(parsed_val) = parse_claim_statement(stmt, telem, lang) {
                    let cand = StagedClaim {
                        pid,
                        val: parsed_val,
                        qual_str: String::new(),
                        rank_weight,
                    };
                    if prop_def.is_functional != 0 {
                        if let Some(&pos) = functional_pos.get(&pid) {
                            telem.dropped_functional_dups += 1;
                            if cand.rank_weight > claims[pos].rank_weight {
                                claims[pos] = cand;
                            }
                        } else {
                            functional_pos.insert(pid, claims.len());
                            claims.push(cand);
                        }
                    } else {
                        claims.push(cand);
                    }
                }
            }
        }
    }

    Some(StagedEntity {
        qid_num,
        label,
        enwiki_title,
        aliases,
        type_mask,
        pop_score,
        claims,
    })
}

fn extract_claim_entity_id(stmt: &Value) -> Option<&str> {
    stmt.get("mainsnak")
        .and_then(|m| m.get("datavalue"))
        .and_then(|dv| dv.get("value"))
        .and_then(|v| v.get("id"))
        .and_then(|id| id.as_str())
        .or_else(|| stmt.get("value").and_then(|v| v.as_str()))
}

fn parse_claim_statement(
    stmt: &Value,
    telem: &mut WikidataTelemetry,
    lang: Lang,
) -> Option<RawClaimVal> {
    let dv = stmt.get("mainsnak").and_then(|m| m.get("datavalue"))?;
    let ty = dv.get("type")?.as_str()?;
    let val = dv.get("value")?;

    match ty {
        "wikibase-entityid" => {
            let qid_s = val.get("id")?.as_str()?;
            Some(RawClaimVal::TargetQid(parse_qid_num(qid_s)?))
        }
        "time" => {
            let time_s = val.get("time")?.as_str()?;
            let precision = val.get("precision").and_then(|p| p.as_u64()).unwrap_or(11);
            if precision < 9 {
                return None; // Reject ambiguous century/millennium-only dates
            }
            parse_wikidata_time(time_s, precision as u8)
        }
        "quantity" => {
            let amount_s = val.get("amount")?.as_str()?;
            let cleaned = amount_s.trim().trim_start_matches('+');
            let (n, d) = parse_decimal_rational(cleaned).ok()?;
            let n64 = i64::try_from(n).ok()?;
            let d64 = i64::try_from(d).ok()?;
            let unit_s = val.get("unit").and_then(|u| u.as_str()).unwrap_or("1");
            let unit_tail = unit_s.trim().rsplit('/').next().unwrap_or(unit_s.trim());
            let unit_id = map_wikidata_unit_id(unit_s);
            let explicitly_dimensionless =
                unit_tail.is_empty() || unit_tail == "1" || unit_tail == "Q199";
            if unit_id == 0 && !explicitly_dimensionless {
                telem.dropped_unmapped_units += 1;
                return None;
            }
            if d64 == 1 && unit_id == 0 {
                Some(RawClaimVal::Int(n64))
            } else {
                Some(RawClaimVal::Qty {
                    num: n64,
                    den: d64.max(1),
                    unit_id,
                })
            }
        }
        "string" => {
            let s = val.as_str()?.trim();
            if !s.is_empty() && s.len() <= 128 && is_valid_text(s.as_bytes(), lang) {
                Some(RawClaimVal::Str(s.to_owned()))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Parses Wikidata ISO time string `+1867-11-07T00:00:00Z` or `-0044-03-15T00:00:00Z`.
fn parse_wikidata_time(time_s: &str, precision: u8) -> Option<RawClaimVal> {
    let t = time_s.trim();
    let (neg, rest) = if let Some(r) = t.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = t.strip_prefix('+') {
        (false, r)
    } else {
        (false, t)
    };
    let date_part = rest.split('T').next()?;
    let mut parts = date_part.split('-');
    let y_abs: i32 = parts.next()?.parse().ok()?;
    if y_abs == 0 {
        return None; // Historical year 0 forbidden
    }
    let year = if neg { -y_abs } else { y_abs };
    let month_raw: u8 = parts.next().and_then(|m| m.parse().ok()).unwrap_or(1);
    let day_raw: u8 = parts.next().and_then(|d| d.parse().ok()).unwrap_or(1);

    let has_month = precision >= 10 && (1..=12).contains(&month_raw);
    let has_day = precision >= 11 && has_month && (1..=31).contains(&day_raw);
    let month = if has_month { month_raw } else { 1 };
    let day = if has_day { day_raw } else { 1 };

    let mut flags = 0u8;
    if has_month {
        flags |= DATE_FLAG_HAS_MONTH;
    }
    if has_day {
        flags |= DATE_FLAG_HAS_DAY;
    }
    if year < 0 {
        flags |= DATE_FLAG_HISTORICAL_BCE;
    }

    // Validate against proleptic Gregorian calendar
    lexq_core::days_from_civil(year, month, day).ok()?;

    Some(RawClaimVal::DateIso {
        year,
        month,
        day,
        flags,
    })
}

pub type FinalizedWikidata = (
    Vec<EntityRec>,
    Vec<AliasRec>,
    Vec<ClaimRec>,
    HashMap<u64, u32>,
);

pub fn finalize_wikidata_tables(
    staged: &[StagedEntity],
    arena: &mut StringArenaBuilder,
) -> Result<FinalizedWikidata, PackError> {
    let mut qid_to_idx: HashMap<u64, u32> = HashMap::with_capacity(staged.len());
    for (i, e) in staged.iter().enumerate() {
        qid_to_idx.insert(e.qid_num, i as u32);
    }

    let mut entities = Vec::with_capacity(staged.len());
    let mut aliases = Vec::new();
    let mut claims = Vec::new();

    for e in staged {
        let label_ps = arena.intern(&e.label)?;
        let alias_start = aliases.len() as u32;
        for al in &e.aliases {
            let ps = arena.intern(al)?;
            aliases.push(AliasRec {
                alias: ps,
                norm_xxh3_64: norm_xxh3_64(al),
            });
        }
        let alias_len = (aliases.len() as u32) - alias_start;

        let claim_start = claims.len() as u32;
        for c in &e.claims {
            let qual_ps = arena.intern(&c.qual_str)?;
            let rec = match &c.val {
                RawClaimVal::TargetQid(target_qid) => {
                    let Some(&target_idx) = qid_to_idx.get(target_qid) else {
                        continue; // Target entity not in pack
                    };
                    ClaimRec {
                        prop_pid: c.pid,
                        val_kind: VAL_KIND_ENTITY_IDX,
                        val_flags: 0,
                        unit_id: 0,
                        val_a: target_idx as i64,
                        val_b: 0,
                        qual_str: qual_ps,
                    }
                }
                RawClaimVal::Int(v) => ClaimRec {
                    prop_pid: c.pid,
                    val_kind: VAL_KIND_INT,
                    val_flags: 0,
                    unit_id: 0,
                    val_a: *v,
                    val_b: 0,
                    qual_str: qual_ps,
                },
                RawClaimVal::ScaledDecimal(m, exp) => ClaimRec {
                    prop_pid: c.pid,
                    val_kind: VAL_KIND_SCALED_DECIMAL,
                    val_flags: 0,
                    unit_id: 0,
                    val_a: *m,
                    val_b: *exp,
                    qual_str: qual_ps,
                },
                RawClaimVal::DateIso {
                    year,
                    month,
                    day,
                    flags,
                } => ClaimRec {
                    prop_pid: c.pid,
                    val_kind: VAL_KIND_DATE_ISO,
                    val_flags: *flags,
                    unit_id: 0,
                    val_a: ClaimRec::pack_date_iso(*year, *month, *day),
                    val_b: 0,
                    qual_str: qual_ps,
                },
                RawClaimVal::Qty { num, den, unit_id } => ClaimRec {
                    prop_pid: c.pid,
                    val_kind: VAL_KIND_QTY,
                    val_flags: 0,
                    unit_id: *unit_id,
                    val_a: *num,
                    val_b: *den,
                    qual_str: qual_ps,
                },
                RawClaimVal::Str(st) => {
                    let ps = arena.intern(st)?;
                    ClaimRec {
                        prop_pid: c.pid,
                        val_kind: VAL_KIND_STR,
                        val_flags: 0,
                        unit_id: 0,
                        val_a: ps.0 as i64,
                        val_b: 0,
                        qual_str: qual_ps,
                    }
                }
            };
            claims.push(rec);
        }
        let claim_len = (claims.len() as u32) - claim_start;

        entities.push(EntityRec {
            qid_num: e.qid_num,
            label: label_ps,
            alias_start,
            alias_len,
            claim_start,
            claim_len,
            type_mask: e.type_mask,
            pop_score: e.pop_score,
        });
    }

    Ok((entities, aliases, claims, qid_to_idx))
}

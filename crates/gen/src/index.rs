use std::collections::HashMap;

use lexq_core::{KnowledgePack, PackSplit, PackedStr};
use lexq_core::pack::schema::{
    CN_REL_ANTONYM, CN_REL_AT_LOCATION, CN_REL_CAPABLE_OF, CN_REL_DISTINCT_FROM,
    CN_REL_MADE_OF, CN_REL_NOT_CAPABLE_OF, CN_REL_NOT_HAS_PROPERTY, CN_REL_NOT_USED_FOR,
    CN_REL_USED_FOR, COARSE_TYPE_MASK, ClaimRec, FLAG_CONCEPTNET, FLAG_KAIKKI, FLAG_WORDNET,
    KAIKKI_ACTION_TRANSITIVE, SS_NOUN_ARTIFACT, SS_NOUN_FEELING, SS_NOUN_FOOD, SS_NOUN_PERSON,
    SS_NOUN_SUBSTANCE, SUBTYPE_MASK, VAL_KIND_DATE_ISO, VAL_KIND_ENTITY_IDX, VAL_KIND_INT,
    VAL_KIND_QTY, VAL_KIND_SCALED_DECIMAL, VAL_KIND_STR, WN_POS_ADJ, WN_POS_ADV, WN_POS_NOUN,
    WN_POS_VERB,
};
use lexq_core::units::{DimVec, to_si_rational, unit_by_id};

use crate::p2::{best_lemma_for_synset, dominant_concrete_lemma, shares_stem};

const MAX_TWO_HOP_CHAINS: usize = 500_000;

#[derive(Debug, Clone, Copy)]
pub struct IndexedDateFact {
    pub ent_idx: u32,
    pub pid: u32,
    pub year: i32,
    pub month: u8,
    pub day: u8,
    pub flags: u8,
}

#[derive(Debug, Clone, Copy)]
pub struct IndexedQtyFact {
    pub ent_idx: u32,
    pub pid: u32,
    pub num: i128,
    pub den: u128,
    pub unit_id: u16,
}

/// Pre-built `Send + Sync` read-only lookup tables constructed ONCE per `KnowledgePack`
/// so all P2/P3/P4 generators sample in `O(1)` regardless of pack size (50k–100k+ entities).
pub struct PackGenIndex {
    // Pillar 2
    pub wn_chains: Vec<(u32, u32)>,
    pub action_verbs: Vec<u32>,
    pub wn_persons: Vec<u32>,
    pub wn_artifacts: Vec<u32>,
    pub wn_foods: Vec<u32>,
    pub wn_artifacts_or_substances: Vec<u32>,
    pub wn_feelings: Vec<u32>,
    pub kaikki_valid_all: Vec<(u8, u32, u32)>,
    pub kaikki_valid_by_pos: [Vec<(u32, u32)>; 4],
    pub cn_pos_edges: Vec<u32>,
    pub cn_neg_edges: Vec<u32>,

    // Pillar 3
    pub summary_entities: Vec<u32>,
    pub date_facts: Vec<IndexedDateFact>,
    pub two_hop_chains: Vec<(u32, u32, u32, u32, u32)>,
    pub all_qty_facts: Vec<IndexedQtyFact>,
    pub qty_buckets: Vec<Vec<IndexedQtyFact>>,

    // Pillar 4
    pub siblings_by_type: HashMap<(u32, u32), Vec<u32>>,
    pub docs_with_entity: Vec<u32>,
    pub wiki_lead_docs: Vec<u32>,

    // Per-entity cross-topic indices (curriculum lesson compiler)
    pub entity_to_doc: HashMap<u32, u32>,
    pub entity_two_hops: HashMap<u32, Vec<usize>>,
    pub entity_date_facts: HashMap<u32, Vec<usize>>,
    pub entity_qty_buckets: HashMap<u32, Vec<usize>>,
    pub entities_by_sitelinks: Vec<u32>,
}

#[inline]
pub fn pack_has_m3(pack: &KnowledgePack) -> bool {
    (pack.header().flags & (FLAG_WORDNET | FLAG_KAIKKI | FLAG_CONCEPTNET)) != 0
}

#[inline]
pub(crate) fn pos_bucket_idx(pos: u8) -> usize {
    match pos {
        WN_POS_NOUN => 0,
        WN_POS_VERB => 1,
        WN_POS_ADJ => 2,
        WN_POS_ADV => 3,
        _ => 0,
    }
}

#[inline]
fn can_format_claim_value(pack: &KnowledgePack, c: &ClaimRec) -> bool {
    match c.val_kind {
        VAL_KIND_ENTITY_IDX => usize::try_from(c.val_a)
            .ok()
            .is_some_and(|idx| idx < pack.entities().len()),
        VAL_KIND_INT => true,
        VAL_KIND_SCALED_DECIMAL => {
            c.val_b <= 0 || 10i128.checked_pow(c.val_b as u32).is_some()
        }
        VAL_KIND_DATE_ISO => ClaimRec::unpack_date_iso(c.val_a).0 != 0,
        VAL_KIND_QTY => unit_by_id(c.unit_id).is_some(),
        VAL_KIND_STR => !pack.str_at(PackedStr(c.val_a as u64)).is_empty(),
        _ => false,
    }
}

impl PackGenIndex {
    pub fn build(pack: &KnowledgePack) -> Self {
        Self::build_with_split(pack, PackSplit::All)
    }

    pub fn build_with_split(pack: &KnowledgePack, split: PackSplit) -> Self {
        let synsets = pack.wn_synsets();
        let mut wn_chains = Vec::with_capacity(synsets.len());
        let mut wn_persons = Vec::new();
        let mut wn_artifacts = Vec::new();
        let mut wn_foods = Vec::new();
        let mut wn_artifacts_or_substances = Vec::new();
        let mut wn_feelings = Vec::new();

        for (s_idx, s) in synsets.iter().enumerate() {
            let s_u32 = s_idx as u32;
            if let Some(sub_lemma) = dominant_concrete_lemma(pack, s) {
                match s.supersense {
                    SS_NOUN_PERSON => wn_persons.push(s_u32),
                    SS_NOUN_ARTIFACT => {
                        wn_artifacts.push(s_u32);
                        wn_artifacts_or_substances.push(s_u32);
                    }
                    SS_NOUN_SUBSTANCE => wn_artifacts_or_substances.push(s_u32),
                    SS_NOUN_FOOD => wn_foods.push(s_u32),
                    _ => {}
                }
                for h in pack.synset_hypers(s) {
                    let p_idx = h.parent_synset_idx as usize;
                    if let Some(parent) = synsets.get(p_idx)
                        && parent.pos == WN_POS_NOUN
                        && let Some(sup_lemma) = dominant_concrete_lemma(pack, parent)
                            .or_else(|| best_lemma_for_synset(pack, parent))
                        && !sub_lemma.eq_ignore_ascii_case(sup_lemma)
                    {
                        wn_chains.push((s_u32, h.parent_synset_idx));
                    }
                }
            } else if s.supersense == SS_NOUN_FEELING && best_lemma_for_synset(pack, s).is_some() {
                wn_feelings.push(s_u32);
            }
        }

        let k_entries = pack.kaikki_entries();
        let mut action_verbs = Vec::new();
        let mut kaikki_valid_all = Vec::with_capacity(k_entries.len());
        let mut kaikki_valid_by_pos: [Vec<(u32, u32)>; 4] = [
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ];

        for (e_idx, e) in k_entries.iter().enumerate() {
            let word = pack.str_at(e.word);
            if word.is_empty() {
                continue;
            }
            let e_u32 = e_idx as u32;
            if (e.morph_flags & KAIKKI_ACTION_TRANSITIVE) != 0 {
                action_verbs.push(e_u32);
            }
            let b_idx = pos_bucket_idx(e.pos);
            for (s_off, s) in pack.kaikki_entry_senses(e).iter().enumerate() {
                let gloss = pack.str_at(s.gloss);
                if !gloss.is_empty() && !shares_stem(word, gloss) {
                    let abs_s_idx = e.sense_start + (s_off as u32);
                    kaikki_valid_all.push((e.pos, e_u32, abs_s_idx));
                    kaikki_valid_by_pos[b_idx].push((e_u32, abs_s_idx));
                }
            }
        }

        let mut cn_pos_edges = Vec::new();
        let mut cn_neg_edges = Vec::new();
        for (edge_idx, e) in pack.cn_edges().iter().enumerate() {
            let idx_u32 = edge_idx as u32;
            match e.rel {
                CN_REL_CAPABLE_OF | CN_REL_USED_FOR | CN_REL_AT_LOCATION | CN_REL_MADE_OF => {
                    cn_pos_edges.push(idx_u32);
                }
                CN_REL_NOT_CAPABLE_OF
                | CN_REL_NOT_HAS_PROPERTY
                | CN_REL_NOT_USED_FOR
                | CN_REL_ANTONYM
                | CN_REL_DISTINCT_FROM => {
                    cn_neg_edges.push(idx_u32);
                }
                _ => {}
            }
        }

        // Precompute functional PID lookup table (preserving first-occurrence semantics of property_meta)
        let prop_metas = pack.property_metas();
        let mut functional_pids = Vec::with_capacity(prop_metas.len());
        {
            let mut seen_meta_pids = Vec::with_capacity(prop_metas.len());
            for m in prop_metas {
                if !seen_meta_pids.contains(&m.pid) {
                    seen_meta_pids.push(m.pid);
                    if m.is_functional == 1 {
                        functional_pids.push(m.pid);
                    }
                }
            }
            functional_pids.sort_unstable();
        }
        let is_functional_pid = |pid: u32| functional_pids.binary_search(&pid).is_ok();

        // Pillar 3 & Pillar 4 single pass over entities
        let ents = pack.entities();
        let ent_len = ents.len();
        let ent_allowed = |idx: usize| -> bool {
            ents.get(idx)
                .is_some_and(|e| split.allows_entity_qid(e.qid_num, ent_len))
        };
        let strict_subgraph = ent_len >= 5_000;
        let mut summary_entities = Vec::with_capacity(ent_len / 2);
        let mut date_facts = Vec::with_capacity(ent_len / 2);
        let mut two_hop_chains = Vec::new();
        let mut all_qty_facts = Vec::with_capacity(ent_len / 2);
        let mut qty_bucket_map: HashMap<(u32, u32, u32, DimVec), Vec<IndexedQtyFact>> =
            HashMap::new();
        let mut siblings_by_type: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        let mut entity_date_facts: HashMap<u32, Vec<usize>> =
            HashMap::with_capacity(ent_len / 2);
        let mut entity_two_hops: HashMap<u32, Vec<usize>> =
            HashMap::with_capacity(ent_len / 4);
        let mut ranked_entities: Vec<(u32, u32, u64)> = Vec::with_capacity(ent_len);

        for (a_idx, ent) in ents.iter().enumerate() {
            if !split.allows_entity_qid(ent.qid_num, ent_len) {
                continue;
            }
            let ent_u32 = a_idx as u32;
            ranked_entities.push((ent_u32, ent.pop_score, ent.qid_num));
            let coarse = ent.type_mask & COARSE_TYPE_MASK;
            let sub = ent.type_mask & SUBTYPE_MASK;
            if coarse != 0 {
                siblings_by_type
                    .entry((coarse, sub))
                    .or_default()
                    .push(ent_u32);
            }

            let mut first_pid: Option<u32> = None;
            let mut has_two_summary_attrs = false;

            for c in pack.entity_claims(ent) {
                if !has_two_summary_attrs {
                    match first_pid {
                        None => {
                            if can_format_claim_value(pack, c) {
                                first_pid = Some(c.prop_pid);
                            }
                        }
                        Some(p0) => {
                            if c.prop_pid != p0 && can_format_claim_value(pack, c) {
                                has_two_summary_attrs = true;
                            }
                        }
                    }
                }

                if c.val_kind == VAL_KIND_DATE_ISO {
                    let (year, month, day) = ClaimRec::unpack_date_iso(c.val_a);
                    if year != 0 {
                        let df_idx = date_facts.len();
                        date_facts.push(IndexedDateFact {
                            ent_idx: ent_u32,
                            pid: c.prop_pid,
                            year,
                            month,
                            day,
                            flags: c.val_flags,
                        });
                        entity_date_facts.entry(ent_u32).or_default().push(df_idx);
                    }
                } else if c.val_kind == VAL_KIND_QTY
                    && c.val_b >= 1
                    && let Some(u) = unit_by_id(c.unit_id)
                {
                    let qf = IndexedQtyFact {
                        ent_idx: ent_u32,
                        pid: c.prop_pid,
                        num: c.val_a as i128,
                        den: c.val_b as u128,
                        unit_id: c.unit_id,
                    };
                    all_qty_facts.push(qf);
                    if coarse != 0 && to_si_rational(qf.num, qf.den, u).is_ok() {
                        qty_bucket_map
                            .entry((c.prop_pid, coarse, sub, u.dim))
                            .or_default()
                            .push(qf);
                    }
                } else if c.val_kind == VAL_KIND_ENTITY_IDX && two_hop_chains.len() < MAX_TWO_HOP_CHAINS {
                    let p1_func = is_functional_pid(c.prop_pid);
                    let b_idx = c.val_a as usize;
                    if p1_func
                        && b_idx != a_idx
                        && b_idx < ent_len
                        && (!strict_subgraph || ent_allowed(b_idx))
                    {
                        let b_ent = &ents[b_idx];
                        for c2 in pack.entity_claims(b_ent) {
                            if c2.val_kind != VAL_KIND_ENTITY_IDX {
                                continue;
                            }
                            let p2_func = is_functional_pid(c2.prop_pid);
                            let c_idx = c2.val_a as usize;
                            if p2_func
                                && c_idx != b_idx
                                && c_idx != a_idx
                                && c_idx < ent_len
                                && (!strict_subgraph || ent_allowed(c_idx))
                            {
                                let th_idx = two_hop_chains.len();
                                two_hop_chains.push((
                                    ent_u32,
                                    c.prop_pid,
                                    b_idx as u32,
                                    c2.prop_pid,
                                    c_idx as u32,
                                ));
                                entity_two_hops.entry(ent_u32).or_default().push(th_idx);
                                if two_hop_chains.len() >= MAX_TWO_HOP_CHAINS {
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            if has_two_summary_attrs {
                summary_entities.push(ent_u32);
            }
        }

        // Keep only qty_buckets with >= 2 distinct entities AND >= 2 distinct SI values
        let mut qty_buckets = Vec::new();
        for (_, items) in qty_bucket_map {
            if items.len() < 2 {
                continue;
            }
            let first_qid = ents[items[0].ent_idx as usize].qid_num;
            let first_u = unit_by_id(items[0].unit_id);
            let first_si = first_u.and_then(|u| to_si_rational(items[0].num, items[0].den, u).ok());
            let Some(s0) = first_si else {
                continue;
            };
            let has_distinct_qid = items
                .iter()
                .skip(1)
                .any(|it| ents[it.ent_idx as usize].qid_num != first_qid);
            let has_distinct_si = has_distinct_qid
                && items.iter().skip(1).any(|it| {
                    unit_by_id(it.unit_id)
                        .and_then(|u| to_si_rational(it.num, it.den, u).ok())
                        .is_some_and(|s| s != s0)
                });
            if has_distinct_si {
                qty_buckets.push(items);
            }
        }

        let mut entity_qty_buckets: HashMap<u32, Vec<usize>> =
            HashMap::with_capacity(all_qty_facts.len().min(ent_len));
        for (b_idx, bucket) in qty_buckets.iter().enumerate() {
            for qf in bucket {
                let entry = entity_qty_buckets.entry(qf.ent_idx).or_default();
                if entry.last().copied() != Some(b_idx) {
                    entry.push(b_idx);
                }
            }
        }

        ranked_entities.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2)));
        let entities_by_sitelinks: Vec<u32> = ranked_entities.into_iter().map(|x| x.0).collect();

        let all_docs = pack.wiki_docs();
        let doc_len = all_docs.len();
        let mut docs_with_entity = Vec::with_capacity(doc_len);
        let mut wiki_lead_docs = Vec::with_capacity(doc_len);
        let mut entity_to_doc: HashMap<u32, u32> = HashMap::with_capacity(doc_len);
        for (doc_idx, doc) in all_docs.iter().enumerate() {
            let doc_allowed = if (doc.entity_idx as usize) < ent_len {
                split.allows_entity_qid(ents[doc.entity_idx as usize].qid_num, ent_len)
            } else {
                split.allows_doc_id(doc.page_id, doc_len)
            };
            if !doc_allowed {
                continue;
            }
            if (doc.entity_idx as usize) < ent_len && doc.sent_len > 0 {
                docs_with_entity.push(doc_idx as u32);
                entity_to_doc.entry(doc.entity_idx).or_insert(doc_idx as u32);
            }
            if doc.sent_len > 0 {
                let sents = pack.doc_sents(doc);
                let words: usize = sents
                    .iter()
                    .map(|s| lexq_core::count_words_bytes(pack.str_at(s.text).as_bytes()))
                    .sum();
                let title_ok = !pack.str_at(doc.title).is_empty();
                if title_ok && words >= 20 {
                    wiki_lead_docs.push(doc_idx as u32);
                }
            }
        }

        Self {
            wn_chains,
            action_verbs,
            wn_persons,
            wn_artifacts,
            wn_foods,
            wn_artifacts_or_substances,
            wn_feelings,
            kaikki_valid_all,
            kaikki_valid_by_pos,
            cn_pos_edges,
            cn_neg_edges,
            summary_entities,
            date_facts,
            two_hop_chains,
            all_qty_facts,
            qty_buckets,
            siblings_by_type,
            docs_with_entity,
            wiki_lead_docs,
            entity_to_doc,
            entity_two_hops,
            entity_date_facts,
            entity_qty_buckets,
            entities_by_sitelinks,
        }
    }
}

#![forbid(unsafe_code)]

pub mod conceptnet;
pub mod kaikki;
pub mod props;
pub mod wiki;
pub mod wikidata;
pub mod wordnet;
pub mod writer;

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

use lexq_core::PackError;
use lexq_core::pack::schema::{
    FLAG_CONCEPTNET, FLAG_KAIKKI, FLAG_WIKIDATA, FLAG_WIKIPEDIA_LEADS, FLAG_WORDNET,
    PropertyMetaRec,
};

use crate::conceptnet::ingest_conceptnet_stream;
use crate::kaikki::ingest_kaikki_stream;
use crate::props::CURATED_PROPERTIES;
use crate::wiki::ingest_wiki_leads_stream;
use crate::wikidata::{finalize_wikidata_tables, ingest_wikidata_stream};
use crate::wordnet::{WordNetBuild, ingest_wordnet_dir};
use crate::writer::{PackWriteData, StringArenaBuilder, write_pack_atomic};

#[derive(Debug, Clone)]
pub struct IngestConfig {
    pub out_path: PathBuf,
    pub wikidata_path: Option<PathBuf>,
    pub wiki_leads_path: Option<PathBuf>,
    pub wordnet_dir: Option<PathBuf>,
    pub kaikki_path: Option<PathBuf>,
    pub conceptnet_path: Option<PathBuf>,
    pub min_sitelinks: u32,
    pub max_entities: usize,
}

impl Default for IngestConfig {
    fn default() -> Self {
        Self {
            out_path: PathBuf::from("lexq_pack.bin"),
            wikidata_path: None,
            wiki_leads_path: None,
            wordnet_dir: None,
            kaikki_path: None,
            conceptnet_path: None,
            min_sitelinks: 3,
            max_entities: 100_000,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct IngestStats {
    pub entity_count: u64,
    pub alias_count: u64,
    pub claim_count: u64,
    pub wiki_doc_count: u64,
    pub wiki_sent_count: u64,
    pub wn_synset_count: u64,
    pub kaikki_entry_count: u64,
    pub cn_edge_count: u64,
    pub string_arena_bytes: u64,
    pub payload_xxh3_64: u64,
}

impl IngestStats {
    pub fn to_json_string(&self) -> String {
        format!(
            "{{\n  \"entity_count\": {},\n  \"alias_count\": {},\n  \"claim_count\": {},\n  \"wiki_doc_count\": {},\n  \"wiki_sent_count\": {},\n  \"wn_synset_count\": {},\n  \"kaikki_entry_count\": {},\n  \"cn_edge_count\": {},\n  \"string_arena_bytes\": {},\n  \"payload_xxh3_64\": \"{:016x}\"\n}}\n",
            self.entity_count,
            self.alias_count,
            self.claim_count,
            self.wiki_doc_count,
            self.wiki_sent_count,
            self.wn_synset_count,
            self.kaikki_entry_count,
            self.cn_edge_count,
            self.string_arena_bytes,
            self.payload_xxh3_64
        )
    }
}

pub fn run_ingest(cfg: &IngestConfig) -> Result<IngestStats, PackError> {
    let mut flags = 0u32;
    let mut arena = StringArenaBuilder::new();

    let mut prop_meta = Vec::with_capacity(CURATED_PROPERTIES.len());
    for p in CURATED_PROPERTIES {
        prop_meta.push(PropertyMetaRec {
            pid: p.pid,
            domain_mask: p.domain_mask,
            label: arena.intern(p.label)?,
            trigger_keywords: arena.intern(p.trigger_keywords)?,
            range_kind: p.range_kind,
            is_functional: p.is_functional,
            is_temporal: p.is_temporal,
            _pad: [0; 5],
        });
    }

    let staged_entities = if let Some(ref wd_path) = cfg.wikidata_path {
        flags |= FLAG_WIKIDATA;
        ingest_wikidata_stream(wd_path, cfg.min_sitelinks, cfg.max_entities)?
    } else {
        Vec::new()
    };

    let (entities, aliases, claims, qid_to_idx) = if !staged_entities.is_empty() {
        finalize_wikidata_tables(&staged_entities, &mut arena)?
    } else {
        (Vec::new(), Vec::new(), Vec::new(), HashMap::new())
    };

    let (wiki_docs, wiki_sents) = if let Some(ref wl_path) = cfg.wiki_leads_path {
        flags |= FLAG_WIKIPEDIA_LEADS;
        ingest_wiki_leads_stream(wl_path, &staged_entities, &qid_to_idx, &mut arena)?
    } else {
        (Vec::new(), Vec::new())
    };

    let wn_build = if let Some(ref wn_dir) = cfg.wordnet_dir {
        flags |= FLAG_WORDNET;
        ingest_wordnet_dir(wn_dir, &mut arena)?
    } else {
        WordNetBuild {
            synsets: Vec::new(),
            lemmas: Vec::new(),
            hypers: Vec::new(),
            lemma_lookup: HashMap::new(),
        }
    };

    let (kaikki_entries, kaikki_senses) = if let Some(ref kk_path) = cfg.kaikki_path {
        flags |= FLAG_KAIKKI;
        ingest_kaikki_stream(kk_path, &wn_build.lemma_lookup, &mut arena)?
    } else {
        (Vec::new(), Vec::new())
    };

    let cn_edges = if let Some(ref cn_path) = cfg.conceptnet_path {
        flags |= FLAG_CONCEPTNET;
        ingest_conceptnet_stream(cn_path, &wn_build.synsets, &wn_build.lemma_lookup, &mut arena)?
    } else {
        Vec::new()
    };

    let write_data = PackWriteData {
        flags,
        entities: &entities,
        aliases: &aliases,
        claims: &claims,
        prop_meta: &prop_meta,
        wiki_docs: &wiki_docs,
        wiki_sents: &wiki_sents,
        wn_synsets: &wn_build.synsets,
        wn_lemmas: &wn_build.lemmas,
        wn_hypers: &wn_build.hypers,
        kaikki_entries: &kaikki_entries,
        kaikki_senses: &kaikki_senses,
        cn_edges: &cn_edges,
        arena: arena.bytes(),
    };
    let payload_xxh3_64 = write_pack_atomic(&cfg.out_path, &write_data)?;

    let stats = IngestStats {
        entity_count: entities.len() as u64,
        alias_count: aliases.len() as u64,
        claim_count: claims.len() as u64,
        wiki_doc_count: wiki_docs.len() as u64,
        wiki_sent_count: wiki_sents.len() as u64,
        wn_synset_count: wn_build.synsets.len() as u64,
        kaikki_entry_count: kaikki_entries.len() as u64,
        cn_edge_count: cn_edges.len() as u64,
        string_arena_bytes: arena.bytes().len() as u64,
        payload_xxh3_64,
    };

    let stats_path = cfg.out_path.with_file_name("pack_stats.json");
    fs::write(stats_path, stats.to_json_string())?;
    Ok(stats)
}

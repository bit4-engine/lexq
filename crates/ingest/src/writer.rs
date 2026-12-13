use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use bytemuck::bytes_of;
use xxhash_rust::xxh3::xxh3_64;

use lexq_core::PackError;
use lexq_core::pack::schema::{
    AliasRec, ClaimRec, CnEdgeRec, EntityRec, KaikkiEntryRec, KaikkiSenseRec, PACK_ENDIAN_BOM,
    PACK_FORMAT_VERSION, PACK_MAGIC, PackHeader, PackedStr, PropertyMetaRec, SectionEntry,
    SectionKind, WikiDocRec, WikiSentRec, WnHyperEdge, WnLemmaRec, WnSynsetRec,
};

#[derive(Default)]
pub struct StringArenaBuilder {
    buf: Vec<u8>,
    dedup: HashMap<u64, Vec<(usize, usize)>>,
}

impl StringArenaBuilder {
    pub fn new() -> Self {
        let mut s = Self::default();
        s.buf.push(0);
        s
    }

    pub fn intern(&mut self, text: &str) -> Result<PackedStr, PackError> {
        if text.is_empty() {
            return Ok(PackedStr::EMPTY);
        }
        let h = xxh3_64(text.as_bytes());
        if let Some(cands) = self.dedup.get(&h) {
            for &(off, len) in cands {
                if &self.buf[off..off + len] == text.as_bytes() {
                    return PackedStr::new(off as u64, len as u32).ok_or(PackError::Overflow);
                }
            }
        }
        let off = self.buf.len();
        let len = text.len();
        let ps = PackedStr::new(off as u64, len as u32).ok_or(PackError::Overflow)?;
        self.buf.extend_from_slice(text.as_bytes());
        self.dedup.entry(h).or_default().push((off, len));
        Ok(ps)
    }

    pub fn bytes(&self) -> &[u8] {
        &self.buf
    }
}

pub struct PackWriteData<'a> {
    pub flags: u32,
    pub entities: &'a [EntityRec],
    pub aliases: &'a [AliasRec],
    pub claims: &'a [ClaimRec],
    pub prop_meta: &'a [PropertyMetaRec],
    pub wiki_docs: &'a [WikiDocRec],
    pub wiki_sents: &'a [WikiSentRec],
    pub wn_synsets: &'a [WnSynsetRec],
    pub wn_lemmas: &'a [WnLemmaRec],
    pub wn_hypers: &'a [WnHyperEdge],
    pub kaikki_entries: &'a [KaikkiEntryRec],
    pub kaikki_senses: &'a [KaikkiSenseRec],
    pub cn_edges: &'a [CnEdgeRec],
    pub arena: &'a [u8],
}

pub fn write_pack_atomic(out_path: &Path, data: &PackWriteData<'_>) -> Result<u64, PackError> {
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }

    let mut sections_raw: Vec<(SectionKind, u32, &[u8], u64)> = Vec::new();
    sections_raw.push((
        SectionKind::StringArena,
        1,
        data.arena,
        data.arena.len() as u64,
    ));
    if !data.entities.is_empty() {
        sections_raw.push((
            SectionKind::WikidataEntities,
            8,
            bytemuck::cast_slice(data.entities),
            data.entities.len() as u64,
        ));
    }
    if !data.aliases.is_empty() {
        sections_raw.push((
            SectionKind::WikidataAliases,
            8,
            bytemuck::cast_slice(data.aliases),
            data.aliases.len() as u64,
        ));
    }
    if !data.claims.is_empty() {
        sections_raw.push((
            SectionKind::WikidataClaims,
            8,
            bytemuck::cast_slice(data.claims),
            data.claims.len() as u64,
        ));
    }
    if !data.prop_meta.is_empty() {
        sections_raw.push((
            SectionKind::PropertyMeta,
            8,
            bytemuck::cast_slice(data.prop_meta),
            data.prop_meta.len() as u64,
        ));
    }
    if !data.wiki_docs.is_empty() {
        sections_raw.push((
            SectionKind::WikiDocs,
            8,
            bytemuck::cast_slice(data.wiki_docs),
            data.wiki_docs.len() as u64,
        ));
    }
    if !data.wiki_sents.is_empty() {
        sections_raw.push((
            SectionKind::WikiSentences,
            8,
            bytemuck::cast_slice(data.wiki_sents),
            data.wiki_sents.len() as u64,
        ));
    }
    if !data.wn_synsets.is_empty() {
        sections_raw.push((
            SectionKind::WnSynsets,
            8,
            bytemuck::cast_slice(data.wn_synsets),
            data.wn_synsets.len() as u64,
        ));
    }
    if !data.wn_lemmas.is_empty() {
        sections_raw.push((
            SectionKind::WnLemmas,
            8,
            bytemuck::cast_slice(data.wn_lemmas),
            data.wn_lemmas.len() as u64,
        ));
    }
    if !data.wn_hypers.is_empty() {
        sections_raw.push((
            SectionKind::WnHyperEdges,
            8,
            bytemuck::cast_slice(data.wn_hypers),
            data.wn_hypers.len() as u64,
        ));
    }
    if !data.kaikki_entries.is_empty() {
        sections_raw.push((
            SectionKind::KaikkiEntries,
            8,
            bytemuck::cast_slice(data.kaikki_entries),
            data.kaikki_entries.len() as u64,
        ));
    }
    if !data.kaikki_senses.is_empty() {
        sections_raw.push((
            SectionKind::KaikkiSenses,
            8,
            bytemuck::cast_slice(data.kaikki_senses),
            data.kaikki_senses.len() as u64,
        ));
    }
    if !data.cn_edges.is_empty() {
        sections_raw.push((
            SectionKind::ConceptNetEdges,
            8,
            bytemuck::cast_slice(data.cn_edges),
            data.cn_edges.len() as u64,
        ));
    }

    let section_count = sections_raw.len() as u32;
    let dir_bytes = (section_count as usize) * core::mem::size_of::<SectionEntry>();
    let mut cursor = 128usize + dir_bytes;

    let mut entries = Vec::with_capacity(sections_raw.len());
    for &(kind, align, bytes, elem_count) in &sections_raw {
        let a = align as usize;
        let rem = cursor % a;
        if rem != 0 {
            cursor += a - rem;
        }
        entries.push(SectionEntry {
            kind: kind as u32,
            align,
            offset: cursor as u64,
            byte_len: bytes.len() as u64,
            elem_count,
        });
        cursor += bytes.len();
    }

    let mut payload = Vec::with_capacity(cursor - 128);
    for e in &entries {
        payload.extend_from_slice(bytes_of(e));
    }
    for (entry, &(_, _, bytes, _)) in entries.iter().zip(sections_raw.iter()) {
        let target_off = (entry.offset as usize) - 128;
        if payload.len() < target_off {
            payload.resize(target_off, 0);
        }
        payload.extend_from_slice(bytes);
    }

    let payload_xxh3_64 = xxh3_64(&payload);
    let now_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let header = PackHeader {
        magic: PACK_MAGIC,
        format_version: PACK_FORMAT_VERSION,
        endian_bom: PACK_ENDIAN_BOM,
        flags: data.flags,
        build_timestamp_unix: now_unix,
        payload_xxh3_64,
        section_count,
        reserved_u32: 0,
        entity_count: data.entities.len() as u64,
        claim_count: data.claims.len() as u64,
        wiki_doc_count: data.wiki_docs.len() as u64,
        wn_synset_count: data.wn_synsets.len() as u64,
        kaikki_entry_count: data.kaikki_entries.len() as u64,
        cn_edge_count: data.cn_edges.len() as u64,
        string_arena_bytes: data.arena.len() as u64,
        reserved_tail: [0; 4],
    };

    let tmp_path = PathBuf::from(format!("{}.{}.tmp", out_path.display(), std::process::id()));
    {
        let file = File::create(&tmp_path)?;
        let mut bw = BufWriter::with_capacity(256 * 1024, file);
        bw.write_all(bytes_of(&header))?;
        bw.write_all(&payload)?;
        bw.flush()?;
        bw.get_ref().sync_all()?;
    }
    fs::rename(&tmp_path, out_path)?;
    Ok(payload_xxh3_64)
}

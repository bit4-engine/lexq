use core::fmt::Write as _;
#[cfg(not(target_arch = "wasm32"))]
use std::fs::File;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use bytemuck::{Pod, cast_slice_mut, try_cast_slice};
#[cfg(not(target_arch = "wasm32"))]
use memmap2::Mmap;
use xxhash_rust::xxh3::xxh3_64;

use super::schema::{
    AliasRec, ClaimRec, CnEdgeRec, EntityRec, FLAG_LANG_TR, KaikkiEntryRec, KaikkiSenseRec,
    PACK_ENDIAN_BOM, PACK_FORMAT_VERSION, PACK_MAGIC, PackHeader, PackedStr, PropertyMetaRec,
    SectionEntry, SectionKind, VAL_KIND_ENTITY_IDX, VAL_KIND_STR, WikiDocRec, WikiSentRec,
    WnHyperEdge,
    WnLemmaRec, WnSynsetRec,
};
use crate::PackError;

#[derive(Debug, Clone, Copy, Default)]
struct SectionRange {
    start: usize,
    end: usize,
}

impl SectionRange {
    #[inline]
    fn is_present(self) -> bool {
        self.end > self.start || self.start > 0
    }
}

#[derive(Debug)]
enum PackBacking {
    #[cfg(not(target_arch = "wasm32"))]
    Mmap(Mmap),
    Owned {
        words: Vec<u64>,
        len: usize,
    },
}

impl PackBacking {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::Mmap(m) => m.as_ref(),
            Self::Owned { words, len } => &bytemuck::cast_slice::<u64, u8>(words)[..*len],
        }
    }
}

#[derive(Debug)]
pub struct KnowledgePack {
    backing: PackBacking,
    header: PackHeader,
    arena: SectionRange,
    entities: SectionRange,
    aliases: SectionRange,
    claims: SectionRange,
    prop_meta: SectionRange,
    wiki_docs: SectionRange,
    wiki_sents: SectionRange,
    wn_synsets: SectionRange,
    wn_lemmas: SectionRange,
    wn_hypers: SectionRange,
    kaikki_entries: SectionRange,
    kaikki_senses: SectionRange,
    cn_edges: SectionRange,
}

impl KnowledgePack {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(path: impl AsRef<Path>) -> Result<Self, PackError> {
        let file = File::open(path)?;
        #[allow(unsafe_code)]
        let mmap = unsafe { Mmap::map(&file)? };
        Self::from_backing(PackBacking::Mmap(mmap))
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PackError> {
        let mut words = vec![0u64; bytes.len().div_ceil(8)];
        if !bytes.is_empty() {
            cast_slice_mut::<u64, u8>(&mut words)[..bytes.len()].copy_from_slice(bytes);
        }
        Self::from_backing(PackBacking::Owned {
            words,
            len: bytes.len(),
        })
    }

    fn from_backing(backing: PackBacking) -> Result<Self, PackError> {
        let mmap = backing.as_bytes();
        let file_len = mmap.len() as u64;
        if file_len < 128 {
            return Err(PackError::TooSmall);
        }
        let header: PackHeader = *bytemuck::try_from_bytes(&mmap[..128])
            .map_err(|_| PackError::AlignmentMismatch)?;

        if header.magic != PACK_MAGIC {
            return Err(PackError::BadMagic);
        }
        if header.format_version != PACK_FORMAT_VERSION {
            return Err(PackError::UnsupportedVersion);
        }
        if header.endian_bom != PACK_ENDIAN_BOM {
            return Err(PackError::UnsupportedEndianness);
        }

        // Unconditionally verify xxh3_64 payload checksum across mmap[128..]
        let computed = xxh3_64(&mmap[128..]);
        if computed != header.payload_xxh3_64 {
            return Err(PackError::ChecksumMismatch);
        }

        if header.section_count == 0 || header.section_count > 13 {
            return Err(PackError::MissingSection);
        }
        let dir_bytes = (header.section_count as u64)
            .checked_mul(core::mem::size_of::<SectionEntry>() as u64)
            .ok_or(PackError::Overflow)?;
        let dir_end = 128u64.checked_add(dir_bytes).ok_or(PackError::Overflow)?;
        if dir_end > file_len {
            return Err(PackError::OutOfBounds);
        }

        let dir_entries: &[SectionEntry] = try_cast_slice(&mmap[128..dir_end as usize])
            .map_err(|_| PackError::AlignmentMismatch)?;

        let mut seen_kinds = 0u32;
        let mut intervals: Vec<(u64, u64)> = Vec::with_capacity(dir_entries.len());

        let mut arena = SectionRange::default();
        let mut entities = SectionRange::default();
        let mut aliases = SectionRange::default();
        let mut claims = SectionRange::default();
        let mut prop_meta = SectionRange::default();
        let mut wiki_docs = SectionRange::default();
        let mut wiki_sents = SectionRange::default();
        let mut wn_synsets = SectionRange::default();
        let mut wn_lemmas = SectionRange::default();
        let mut wn_hypers = SectionRange::default();
        let mut kaikki_entries = SectionRange::default();
        let mut kaikki_senses = SectionRange::default();
        let mut cn_edges = SectionRange::default();

        for entry in dir_entries {
            let kind = SectionKind::from_u32(entry.kind).ok_or(PackError::MissingSection)?;
            let bit = 1u32 << (entry.kind - 1);
            if (seen_kinds & bit) != 0 {
                return Err(PackError::DuplicateSection);
            }
            seen_kinds |= bit;

            let expected_align = if kind == SectionKind::StringArena {
                1u32
            } else {
                8u32
            };
            if entry.align != expected_align || entry.offset < dir_end || entry.offset % (entry.align as u64) != 0 {
                return Err(PackError::AlignmentMismatch);
            }

            let end = entry
                .offset
                .checked_add(entry.byte_len)
                .ok_or(PackError::Overflow)?;
            if end > file_len {
                return Err(PackError::OutOfBounds);
            }

            let elem_size = match kind {
                SectionKind::StringArena => 1u64,
                SectionKind::WikidataEntities => core::mem::size_of::<EntityRec>() as u64,
                SectionKind::WikidataAliases => core::mem::size_of::<AliasRec>() as u64,
                SectionKind::WikidataClaims => core::mem::size_of::<ClaimRec>() as u64,
                SectionKind::PropertyMeta => core::mem::size_of::<PropertyMetaRec>() as u64,
                SectionKind::WikiDocs => core::mem::size_of::<WikiDocRec>() as u64,
                SectionKind::WikiSentences => core::mem::size_of::<WikiSentRec>() as u64,
                SectionKind::WnSynsets => core::mem::size_of::<WnSynsetRec>() as u64,
                SectionKind::WnLemmas => core::mem::size_of::<WnLemmaRec>() as u64,
                SectionKind::WnHyperEdges => core::mem::size_of::<WnHyperEdge>() as u64,
                SectionKind::KaikkiEntries => core::mem::size_of::<KaikkiEntryRec>() as u64,
                SectionKind::KaikkiSenses => core::mem::size_of::<KaikkiSenseRec>() as u64,
                SectionKind::ConceptNetEdges => core::mem::size_of::<CnEdgeRec>() as u64,
            };

            let expected_bytes = entry
                .elem_count
                .checked_mul(elem_size)
                .ok_or(PackError::Overflow)?;
            if expected_bytes != entry.byte_len {
                return Err(PackError::OutOfBounds);
            }

            intervals.push((entry.offset, end));
            let range = SectionRange {
                start: entry.offset as usize,
                end: end as usize,
            };

            match kind {
                SectionKind::StringArena => arena = range,
                SectionKind::WikidataEntities => entities = range,
                SectionKind::WikidataAliases => aliases = range,
                SectionKind::WikidataClaims => claims = range,
                SectionKind::PropertyMeta => prop_meta = range,
                SectionKind::WikiDocs => wiki_docs = range,
                SectionKind::WikiSentences => wiki_sents = range,
                SectionKind::WnSynsets => wn_synsets = range,
                SectionKind::WnLemmas => wn_lemmas = range,
                SectionKind::WnHyperEdges => wn_hypers = range,
                SectionKind::KaikkiEntries => kaikki_entries = range,
                SectionKind::KaikkiSenses => kaikki_senses = range,
                SectionKind::ConceptNetEdges => cn_edges = range,
            }
        }

        if (seen_kinds & 1) == 0 {
            return Err(PackError::MissingSection);
        }

        // Check non-overlapping intervals
        intervals.sort_unstable_by_key(|&(s, e)| (s, e));
        for win in intervals.windows(2) {
            if win[0].1 > win[1].0 {
                return Err(PackError::OverlappingSections);
            }
        }

        // Validate slice casts and upfront UTF-8 + CSR ranges + foreign indices
        let arena_bytes = &mmap[arena.start..arena.end];
        let ent_slice: &[EntityRec] = cast_range(mmap, entities)?;
        let alias_slice: &[AliasRec] = cast_range(mmap, aliases)?;
        let claim_slice: &[ClaimRec] = cast_range(mmap, claims)?;
        let prop_slice: &[PropertyMetaRec] = cast_range(mmap, prop_meta)?;
        let wdoc_slice: &[WikiDocRec] = cast_range(mmap, wiki_docs)?;
        let wsent_slice: &[WikiSentRec] = cast_range(mmap, wiki_sents)?;
        let wns_slice: &[WnSynsetRec] = cast_range(mmap, wn_synsets)?;
        let wnl_slice: &[WnLemmaRec] = cast_range(mmap, wn_lemmas)?;
        let wnh_slice: &[WnHyperEdge] = cast_range(mmap, wn_hypers)?;
        let ke_slice: &[KaikkiEntryRec] = cast_range(mmap, kaikki_entries)?;
        let ks_slice: &[KaikkiSenseRec] = cast_range(mmap, kaikki_senses)?;
        let cn_slice: &[CnEdgeRec] = cast_range(mmap, cn_edges)?;

        for e in ent_slice {
            validate_packed_str(arena_bytes, e.label)?;
            check_csr_range(e.alias_start, e.alias_len, alias_slice.len())?;
            check_csr_range(e.claim_start, e.claim_len, claim_slice.len())?;
        }
        for a in alias_slice {
            validate_packed_str(arena_bytes, a.alias)?;
        }
        for c in claim_slice {
            validate_packed_str(arena_bytes, c.qual_str)?;
            if c.val_kind == VAL_KIND_ENTITY_IDX {
                if c.val_a < 0 || (c.val_a as usize) >= ent_slice.len() {
                    return Err(PackError::InvalidForeignIndex);
                }
            } else if c.val_kind == VAL_KIND_STR {
                validate_packed_str(arena_bytes, PackedStr(c.val_a as u64))?;
            }
        }
        for p in prop_slice {
            validate_packed_str(arena_bytes, p.label)?;
            validate_packed_str(arena_bytes, p.trigger_keywords)?;
        }
        for d in wdoc_slice {
            validate_packed_str(arena_bytes, d.title)?;
            if d.entity_idx != u32::MAX && (d.entity_idx as usize) >= ent_slice.len() {
                return Err(PackError::InvalidForeignIndex);
            }
            check_csr_range(d.sent_start, d.sent_len, wsent_slice.len())?;
        }
        for s in wsent_slice {
            validate_packed_str(arena_bytes, s.text)?;
            if (s.doc_idx as usize) >= wdoc_slice.len() {
                return Err(PackError::InvalidForeignIndex);
            }
        }
        for s in wns_slice {
            check_csr_range(s.lemma_start, s.lemma_len, wnl_slice.len())?;
            check_csr_range(s.hyper_start, s.hyper_len as u32, wnh_slice.len())?;
            if s.antonym_synset_idx != u32::MAX && (s.antonym_synset_idx as usize) >= wns_slice.len()
            {
                return Err(PackError::InvalidForeignIndex);
            }
        }
        for l in wnl_slice {
            validate_packed_str(arena_bytes, l.lemma)?;
            if (l.synset_idx as usize) >= wns_slice.len() {
                return Err(PackError::InvalidForeignIndex);
            }
        }
        for h in wnh_slice {
            if (h.parent_synset_idx as usize) >= wns_slice.len() {
                return Err(PackError::InvalidForeignIndex);
            }
        }
        for ke in ke_slice {
            validate_packed_str(arena_bytes, ke.word)?;
            check_csr_range(ke.sense_start, ke.sense_len, ks_slice.len())?;
        }
        for ks in ks_slice {
            validate_packed_str(arena_bytes, ks.gloss)?;
            if ks.wn_synset_idx != u32::MAX && (ks.wn_synset_idx as usize) >= wns_slice.len() {
                return Err(PackError::InvalidForeignIndex);
            }
        }
        for cn in cn_slice {
            validate_packed_str(arena_bytes, cn.subj)?;
            validate_packed_str(arena_bytes, cn.obj)?;
            if cn.subj_wn_synset != u32::MAX && (cn.subj_wn_synset as usize) >= wns_slice.len() {
                return Err(PackError::InvalidForeignIndex);
            }
            if cn.obj_wn_synset != u32::MAX && (cn.obj_wn_synset as usize) >= wns_slice.len() {
                return Err(PackError::InvalidForeignIndex);
            }
        }

        Ok(Self {
            backing,
            header,
            arena,
            entities,
            aliases,
            claims,
            prop_meta,
            wiki_docs,
            wiki_sents,
            wn_synsets,
            wn_lemmas,
            wn_hypers,
            kaikki_entries,
            kaikki_senses,
            cn_edges,
        })
    }

    #[inline]
    pub fn header(&self) -> &PackHeader {
        &self.header
    }

    #[inline]
    pub fn pack_lang(&self) -> crate::types::Lang {
        if (self.header.flags & FLAG_LANG_TR) != 0 {
            crate::types::Lang::Tr
        } else {
            crate::types::Lang::En
        }
    }

    #[inline]
    pub fn str_at(&self, ps: PackedStr) -> &str {
        if ps.is_empty() {
            return "";
        }
        let off = ps.offset() as usize;
        let len = ps.len();
        let bytes = &self.backing.as_bytes()[self.arena.start + off..self.arena.start + off + len];
        core::str::from_utf8(bytes).unwrap_or("")
    }

    #[inline]
    pub fn entities(&self) -> &[EntityRec] {
        slice_unchecked(self.backing.as_bytes(), self.entities)
    }

    #[inline]
    pub fn aliases(&self) -> &[AliasRec] {
        slice_unchecked(self.backing.as_bytes(), self.aliases)
    }

    #[inline]
    pub fn claims(&self) -> &[ClaimRec] {
        slice_unchecked(self.backing.as_bytes(), self.claims)
    }

    #[inline]
    pub fn property_metas(&self) -> &[PropertyMetaRec] {
        slice_unchecked(self.backing.as_bytes(), self.prop_meta)
    }

    #[inline]
    pub fn wiki_docs(&self) -> &[WikiDocRec] {
        slice_unchecked(self.backing.as_bytes(), self.wiki_docs)
    }

    #[inline]
    pub fn wiki_sents(&self) -> &[WikiSentRec] {
        slice_unchecked(self.backing.as_bytes(), self.wiki_sents)
    }

    #[inline]
    pub fn entity_aliases(&self, e: &EntityRec) -> &[AliasRec] {
        let s = e.alias_start as usize;
        let l = e.alias_len as usize;
        &self.aliases()[s..s + l]
    }

    #[inline]
    pub fn entity_claims(&self, e: &EntityRec) -> &[ClaimRec] {
        let s = e.claim_start as usize;
        let l = e.claim_len as usize;
        &self.claims()[s..s + l]
    }

    #[inline]
    pub fn doc_sents(&self, doc: &WikiDocRec) -> &[WikiSentRec] {
        let s = doc.sent_start as usize;
        let l = doc.sent_len as usize;
        &self.wiki_sents()[s..s + l]
    }

    #[inline]
    pub fn wn_synsets(&self) -> &[WnSynsetRec] {
        slice_unchecked(self.backing.as_bytes(), self.wn_synsets)
    }

    #[inline]
    pub fn wn_lemmas(&self) -> &[WnLemmaRec] {
        slice_unchecked(self.backing.as_bytes(), self.wn_lemmas)
    }

    #[inline]
    pub fn wn_hypers(&self) -> &[WnHyperEdge] {
        slice_unchecked(self.backing.as_bytes(), self.wn_hypers)
    }

    #[inline]
    pub fn kaikki_entries(&self) -> &[KaikkiEntryRec] {
        slice_unchecked(self.backing.as_bytes(), self.kaikki_entries)
    }

    #[inline]
    pub fn kaikki_senses(&self) -> &[KaikkiSenseRec] {
        slice_unchecked(self.backing.as_bytes(), self.kaikki_senses)
    }

    #[inline]
    pub fn cn_edges(&self) -> &[CnEdgeRec] {
        slice_unchecked(self.backing.as_bytes(), self.cn_edges)
    }

    #[inline]
    pub fn synset_lemmas(&self, s: &WnSynsetRec) -> &[WnLemmaRec] {
        let st = s.lemma_start as usize;
        let ln = s.lemma_len as usize;
        &self.wn_lemmas()[st..st + ln]
    }

    #[inline]
    pub fn synset_hypers(&self, s: &WnSynsetRec) -> &[WnHyperEdge] {
        let st = s.hyper_start as usize;
        let ln = s.hyper_len as usize;
        &self.wn_hypers()[st..st + ln]
    }

    #[inline]
    pub fn kaikki_entry_senses(&self, e: &KaikkiEntryRec) -> &[KaikkiSenseRec] {
        let st = e.sense_start as usize;
        let ln = e.sense_len as usize;
        &self.kaikki_senses()[st..st + ln]
    }

    pub fn property_meta(&self, pid: u32) -> Option<&PropertyMetaRec> {
        self.property_metas().iter().find(|p| p.pid == pid)
    }

    pub fn pack_info_json(&self) -> String {
        let mut out = String::with_capacity(512);
        let _ = write!(
            out,
            "{{\"format_version\":{},\"lang\":\"{}\",\"flags\":{},\"build_timestamp_unix\":{},\"payload_xxh3_64\":\"{:016x}\",\"section_count\":{},\"entity_count\":{},\"claim_count\":{},\"wiki_doc_count\":{},\"wiki_sent_count\":{},\"wn_synset_count\":{},\"kaikki_entry_count\":{},\"cn_edge_count\":{},\"string_arena_bytes\":{}}}",
            self.header.format_version,
            self.pack_lang().as_str(),
            self.header.flags,
            self.header.build_timestamp_unix,
            self.header.payload_xxh3_64,
            self.header.section_count,
            self.header.entity_count,
            self.header.claim_count,
            self.header.wiki_doc_count,
            self.wiki_sents().len(),
            self.header.wn_synset_count,
            self.header.kaikki_entry_count,
            self.header.cn_edge_count,
            self.header.string_arena_bytes
        );
        out
    }
}

fn cast_range<T: Pod>(mmap: &[u8], range: SectionRange) -> Result<&[T], PackError> {
    if !range.is_present() || range.start == range.end {
        return Ok(&[]);
    }
    try_cast_slice(&mmap[range.start..range.end]).map_err(|_| PackError::AlignmentMismatch)
}

#[inline]
fn slice_unchecked<T: Pod>(mmap: &[u8], range: SectionRange) -> &[T] {
    if !range.is_present() || range.start == range.end {
        return &[];
    }
    bytemuck::cast_slice(&mmap[range.start..range.end])
}

fn validate_packed_str(arena: &[u8], ps: PackedStr) -> Result<(), PackError> {
    if ps.is_empty() {
        return Ok(());
    }
    let off = ps.offset() as usize;
    let len = ps.len();
    let end = off.checked_add(len).ok_or(PackError::Overflow)?;
    if end > arena.len() {
        return Err(PackError::OutOfBounds);
    }
    if core::str::from_utf8(&arena[off..end]).is_err() {
        return Err(PackError::InvalidUtf8);
    }
    Ok(())
}

fn check_csr_range(start: u32, len: u32, target_len: usize) -> Result<(), PackError> {
    let end = (start as usize)
        .checked_add(len as usize)
        .ok_or(PackError::Overflow)?;
    if end > target_len {
        return Err(PackError::InvalidCsrRange);
    }
    Ok(())
}

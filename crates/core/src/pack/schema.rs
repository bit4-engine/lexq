use bytemuck::{Pod, Zeroable};

pub const PACK_MAGIC: [u8; 4] = *b"LEXQ";
pub const PACK_FORMAT_VERSION: u32 = 1;
pub const PACK_ENDIAN_BOM: u32 = 0x0102_0304;

pub const FLAG_WIKIDATA: u32 = 1 << 0;
pub const FLAG_WIKIPEDIA_LEADS: u32 = 1 << 1;
pub const FLAG_WORDNET: u32 = 1 << 2;
pub const FLAG_KAIKKI: u32 = 1 << 3;
pub const FLAG_CONCEPTNET: u32 = 1 << 4;
pub const FLAG_LANG_TR: u32 = 1 << 5;

pub const TYPE_PERSON: u32 = 1 << 0;
pub const TYPE_PLACE: u32 = 1 << 1;
pub const TYPE_ORG: u32 = 1 << 2;
pub const TYPE_WORK: u32 = 1 << 3;
pub const TYPE_EVENT: u32 = 1 << 4;
pub const TYPE_TAXON: u32 = 1 << 5;
pub const TYPE_CHEMICAL: u32 = 1 << 6;
pub const TYPE_ASTRONOMY: u32 = 1 << 7;
pub const TYPE_LANGUAGE: u32 = 1 << 8;
pub const TYPE_AWARD: u32 = 1 << 9;
pub const TYPE_SPORT_TEAM: u32 = 1 << 10;
pub const TYPE_PRODUCT: u32 = 1 << 11;

pub const COARSE_TYPE_MASK: u32 = 0x0000_FFFF;
pub const SUBTYPE_MASK: u32 = 0x00FF_0000;
pub const SUBTYPE_CITY: u32 = 1 << 16;
pub const SUBTYPE_COUNTRY: u32 = 1 << 17;
pub const SUBTYPE_CONTINENT: u32 = 1 << 18;
pub const SUBTYPE_STRUCTURE: u32 = 1 << 19;
pub const SUBTYPE_NATURAL_GEO: u32 = 1 << 20;

pub const VAL_KIND_ENTITY_IDX: u8 = 0;
pub const VAL_KIND_INT: u8 = 1;
pub const VAL_KIND_SCALED_DECIMAL: u8 = 2;
pub const VAL_KIND_DATE_ISO: u8 = 3;
pub const VAL_KIND_QTY: u8 = 4;
pub const VAL_KIND_STR: u8 = 5;

pub const DATE_FLAG_HAS_MONTH: u8 = 1 << 0;
pub const DATE_FLAG_HAS_DAY: u8 = 1 << 1;
pub const DATE_FLAG_HISTORICAL_BCE: u8 = 1 << 2;

pub const WN_FLAG_CONCRETE: u8 = 1 << 0;
pub const WN_FLAG_MONOSEMOUS_DOMINANT: u8 = 1 << 1;

pub const WN_POS_NOUN: u8 = 0;
pub const WN_POS_VERB: u8 = 1;
pub const WN_POS_ADJ: u8 = 2;
pub const WN_POS_ADV: u8 = 3;

// WordNet 3.1 lexnames concrete & core supersense IDs
pub const SS_NOUN_ANIMAL: u8 = 5;
pub const SS_NOUN_ARTIFACT: u8 = 6;
pub const SS_NOUN_FEELING: u8 = 12;
pub const SS_NOUN_FOOD: u8 = 13;
pub const SS_NOUN_LOCATION: u8 = 15;
pub const SS_NOUN_PERSON: u8 = 18;
pub const SS_NOUN_PLANT: u8 = 20;
pub const SS_NOUN_SUBSTANCE: u8 = 27;
pub const SS_VERB_COGNITION: u8 = 31;
pub const SS_VERB_CONSUMPTION: u8 = 34;
pub const SS_VERB_MOTION: u8 = 38;

pub const KAIKKI_ACTION_TRANSITIVE: u32 = 1 << 0;
pub const KAIKKI_STATIVE: u32 = 1 << 1;
pub const KAIKKI_PHRASAL: u32 = 1 << 2;
pub const KAIKKI_STARTS_VOWEL: u32 = 1 << 3;
pub const KAIKKI_COUNTABLE: u32 = 1 << 4;
pub const KAIKKI_UNCOUNTABLE: u32 = 1 << 5;
pub const KAIKKI_IRREGULAR_PLURAL: u32 = 1 << 6;

pub const CN_REL_IS_A: u8 = 0;
pub const CN_REL_CAPABLE_OF: u8 = 1;
pub const CN_REL_USED_FOR: u8 = 2;
pub const CN_REL_AT_LOCATION: u8 = 3;
pub const CN_REL_HAS_PROPERTY: u8 = 4;
pub const CN_REL_PART_OF: u8 = 5;
pub const CN_REL_CAUSES: u8 = 6;
pub const CN_REL_MADE_OF: u8 = 7;
pub const CN_REL_ANTONYM: u8 = 8;
pub const CN_REL_DISTINCT_FROM: u8 = 9;
pub const CN_REL_NOT_CAPABLE_OF: u8 = 10;
pub const CN_REL_NOT_HAS_PROPERTY: u8 = 11;
pub const CN_REL_NOT_USED_FOR: u8 = 12;

pub const CN_FLAG_DISJOINT_SUPERSENSE: u8 = 1 << 0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum SectionKind {
    StringArena = 1,
    WikidataEntities = 2,
    WikidataAliases = 3,
    WikidataClaims = 4,
    PropertyMeta = 5,
    WikiDocs = 6,
    WikiSentences = 7,
    WnSynsets = 8,
    WnLemmas = 9,
    WnHyperEdges = 10,
    KaikkiEntries = 11,
    KaikkiSenses = 12,
    ConceptNetEdges = 13,
}

impl SectionKind {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            1 => Some(Self::StringArena),
            2 => Some(Self::WikidataEntities),
            3 => Some(Self::WikidataAliases),
            4 => Some(Self::WikidataClaims),
            5 => Some(Self::PropertyMeta),
            6 => Some(Self::WikiDocs),
            7 => Some(Self::WikiSentences),
            8 => Some(Self::WnSynsets),
            9 => Some(Self::WnLemmas),
            10 => Some(Self::WnHyperEdges),
            11 => Some(Self::KaikkiEntries),
            12 => Some(Self::KaikkiSenses),
            13 => Some(Self::ConceptNetEdges),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, Pod, Zeroable, PartialEq, Eq)]
#[repr(transparent)]
pub struct PackedStr(pub u64);

impl PackedStr {
    pub const EMPTY: Self = Self(0);

    #[inline]
    pub const fn new(offset: u64, len: u32) -> Option<Self> {
        if offset >= (1u64 << 40) || len > 0x00FF_FFFF {
            None
        } else {
            Some(Self((offset & 0x0000_00FF_FFFF_FFFF) | ((len as u64) << 40)))
        }
    }

    #[inline]
    pub const fn offset(self) -> u64 {
        self.0 & 0x0000_00FF_FFFF_FFFF
    }

    #[inline]
    pub const fn len(self) -> usize {
        (self.0 >> 40) as usize
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.len() == 0
    }
}

#[derive(Debug, Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct PackHeader {
    pub magic: [u8; 4],
    pub format_version: u32,
    pub endian_bom: u32,
    pub flags: u32,
    pub build_timestamp_unix: u64,
    pub payload_xxh3_64: u64,
    pub section_count: u32,
    pub reserved_u32: u32,
    pub entity_count: u64,
    pub claim_count: u64,
    pub wiki_doc_count: u64,
    pub wn_synset_count: u64,
    pub kaikki_entry_count: u64,
    pub cn_edge_count: u64,
    pub string_arena_bytes: u64,
    pub reserved_tail: [u64; 4],
}

#[derive(Debug, Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct SectionEntry {
    pub kind: u32,
    pub align: u32,
    pub offset: u64,
    pub byte_len: u64,
    pub elem_count: u64,
}

#[derive(Debug, Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct EntityRec {
    pub qid_num: u64,
    pub label: PackedStr,
    pub alias_start: u32,
    pub alias_len: u32,
    pub claim_start: u32,
    pub claim_len: u32,
    pub type_mask: u32,
    pub pop_score: u32,
}

#[derive(Debug, Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct AliasRec {
    pub alias: PackedStr,
    pub norm_xxh3_64: u64,
}

#[derive(Debug, Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct ClaimRec {
    pub prop_pid: u32,
    pub val_kind: u8,
    pub val_flags: u8,
    pub unit_id: u16,
    pub val_a: i64,
    pub val_b: i64,
    pub qual_str: PackedStr,
}

impl ClaimRec {
    #[inline]
    pub const fn pack_date_iso(year: i32, month: u8, day: u8) -> i64 {
        ((year as i64) << 16) | ((month as i64) << 8) | (day as i64)
    }

    #[inline]
    pub const fn unpack_date_iso(val_a: i64) -> (i32, u8, u8) {
        let year = (val_a >> 16) as i32;
        let month = ((val_a >> 8) & 0xFF) as u8;
        let day = (val_a & 0xFF) as u8;
        (year, month, day)
    }
}

#[derive(Debug, Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct PropertyMetaRec {
    pub pid: u32,
    pub domain_mask: u32,
    pub label: PackedStr,
    pub trigger_keywords: PackedStr,
    pub range_kind: u8,
    pub is_functional: u8,
    pub is_temporal: u8,
    pub _pad: [u8; 5],
}

#[derive(Debug, Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct WikiDocRec {
    pub page_id: u64,
    pub title: PackedStr,
    pub entity_idx: u32,
    pub sent_start: u32,
    pub sent_len: u32,
    pub cat_mask: u32,
}

pub const WIKI_SENT_FLAG_PARA_START: u16 = 1 << 3;

#[derive(Debug, Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct WikiSentRec {
    pub text: PackedStr,
    pub doc_idx: u32,
    pub sent_ord: u16,
    pub flags: u16,
}

#[derive(Debug, Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct WnSynsetRec {
    pub synset_offset: u32,
    pub pos: u8,
    pub supersense: u8,
    pub flags: u8,
    pub hyper_len: u8,
    pub lemma_start: u32,
    pub lemma_len: u32,
    pub hyper_start: u32,
    pub antonym_synset_idx: u32,
}

#[derive(Debug, Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct WnLemmaRec {
    pub lemma: PackedStr,
    pub synset_idx: u32,
    pub sense_rank: u8,
    pub sense_freq_pct: u8,
    pub starts_vowel_sound: u8,
    pub lemma_sense_count: u8,
}

#[derive(Debug, Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct WnHyperEdge {
    pub parent_synset_idx: u32,
    pub rel_kind: u32,
}

#[derive(Debug, Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct KaikkiEntryRec {
    pub word: PackedStr,
    pub sense_start: u32,
    pub sense_len: u32,
    pub morph_flags: u32,
    pub pos: u8,
    pub is_en_only: u8,
    pub _pad: [u8; 2],
}

#[derive(Debug, Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct KaikkiSenseRec {
    pub gloss: PackedStr,
    pub tags_mask: u32,
    pub wn_synset_idx: u32,
}

#[derive(Debug, Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct CnEdgeRec {
    pub subj: PackedStr,
    pub obj: PackedStr,
    pub subj_wn_synset: u32,
    pub obj_wn_synset: u32,
    pub rel: u8,
    pub flags: u8,
    pub weight_q100: u16,
    pub edge_id_hash: u32,
}

const _: () = {
    assert!(core::mem::size_of::<PackHeader>() == 128);
    assert!(core::mem::size_of::<SectionEntry>() == 32);
    assert!(core::mem::size_of::<PackedStr>() == 8);
    assert!(core::mem::size_of::<EntityRec>() == 40);
    assert!(core::mem::size_of::<AliasRec>() == 16);
    assert!(core::mem::size_of::<ClaimRec>() == 32);
    assert!(core::mem::size_of::<PropertyMetaRec>() == 32);
    assert!(core::mem::size_of::<WikiDocRec>() == 32);
    assert!(core::mem::size_of::<WikiSentRec>() == 16);
    assert!(core::mem::size_of::<WnSynsetRec>() == 24);
    assert!(core::mem::size_of::<WnLemmaRec>() == 16);
    assert!(core::mem::size_of::<WnHyperEdge>() == 8);
    assert!(core::mem::size_of::<KaikkiEntryRec>() == 24);
    assert!(core::mem::size_of::<KaikkiSenseRec>() == 16);
    assert!(core::mem::size_of::<CnEdgeRec>() == 32);
};

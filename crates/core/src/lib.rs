pub mod datetime;
pub mod demonyms;
pub mod episode;
pub mod episode_bin;
pub mod hash;
pub mod json;
pub mod pack;
pub mod rng;
pub mod text;
pub mod tr_morph;
pub mod types;
pub mod units;

pub use datetime::{CivilDate, completed_years, days_from_civil, hist_to_astro, is_leap_astro};
pub use demonyms::{COUNTRY_DEMONYMS, related_country_demonyms};
pub use episode::{
    AnchorMode, BeliefRec, BitemporalSpan, CandidateQuery, ContrastKind, ContrastLink,
    CountPrecision, DescriptiveHints, EntityNode, EpistemicStatus, EpisodeQuery, EpisodeSplitMode,
    EpisodeViewMask, EventRec, Evidentiality, FactRec, InfoStepRec, InfoStepRole, MentionKind,
    Modality, ObservationMode, ObservationRec, Polarity, QueryKind, RevisionKind, SemanticValue,
    SourceReliability, SpanTarget, StructuralFingerprints, SurfaceRealization, Tense, TextSpan,
    TimePoint, VarEntropy, VisibilitySpec, WORLD_EPISODE_SCHEMA_VERSION, WorldEpisode, allows_episode_split,
    compute_eig_per_cost, entropy_bits_from_counts, entropy_bits_from_uniform_count,
    expected_info_gain_target, expected_info_gain_world, info_gain_bits_from_counts,
};
pub use episode_bin::{
    LXEP_ENDIAN_BOM, LXEP_FORMAT_VERSION, LXEP_HEADER_LEN, LXEP_INDEX_ENTRY_LEN, LXEP_MAGIC,
    LxepError, LxepHeader, LxepIndexEntry, LxepShard, LxepShardRef, decode_episode_bin,
    encode_episode_bin, write_lxep_shard,
};
#[cfg(not(target_arch = "wasm32"))]
pub use episode_bin::write_lxep_file;
pub use hash::{IdentityHasher, norm_xxh3_64, prompt_fingerprint};
pub use json::{JsonVal, parse_json_bytes, write_json_str, write_json_val};
pub use pack::{KnowledgePack, PackHeader, PackedStr, SectionEntry, SectionKind};
pub use rng::SplitMix64;
pub use text::{
    approx_tokens, contains_word_bounded_folded, contains_word_bounded_str, count_sentences_bytes,
    count_words_bytes, find_word_bounded_unique, fold_latin_char, fold_latin_to_ascii_lower,
    fold_latin_to_ascii_lower_into, has_forbidden_tag, indefinite_article, is_valid_en_text,
    is_valid_text, tr_to_lowercase,
};
pub use types::{
    AnswerStyle, Compression, CurriculumProfile, DateError, DifficultyTier, Domain, FamilyId,
    GenMode, Lang, OutputFormat, PackError, PackSplit, Pillar, TraceStyle, UnitError,
};
pub use units::{DimVec, RationalQty};

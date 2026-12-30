pub mod datetime;
pub mod demonyms;
pub mod hash;
pub mod pack;
pub mod rng;
pub mod text;
pub mod tr_morph;
pub mod types;
pub mod units;

pub use datetime::{CivilDate, completed_years, days_from_civil, hist_to_astro, is_leap_astro};
pub use demonyms::{COUNTRY_DEMONYMS, related_country_demonyms};
pub use hash::{IdentityHasher, norm_xxh3_64, prompt_fingerprint};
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

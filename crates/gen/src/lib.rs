#![forbid(unsafe_code)]

pub mod csp;
pub mod curriculum;
pub mod episode_gen;
#[cfg(feature = "native")]
pub mod filter;
pub mod index;
#[cfg(feature = "native")]
pub mod lesson;
pub mod miner;
pub mod p1;
pub mod p2;
pub mod p3;
pub mod p4;
pub mod quota;
pub mod sample;
pub mod skins;
#[cfg(feature = "native")]
pub mod stream;
pub mod tr;

pub use episode_gen::{
    CompoundOodReport, EpisodeFamily, EpisodeGenConfig, generate_compound_ood_split,
    generate_episode_batch,
};
#[cfg(feature = "native")]
pub use episode_gen::{
    EpisodeManifest, generate_episode_batch_parallel, generate_episode_stream, read_episodes_file,
    write_episodes_jsonl_file,
};

#[cfg(feature = "native")]
pub use filter::{
    AuditConfig, AuditReport, FilterConfig, FilterReport, audit_dataset, audit_dataset_with_mode,
    audit_dataset_with_mode_lang, collect_prompt_fingerprints, filter_dataset,
};
pub use index::{PackGenIndex, pack_has_m3};
#[cfg(feature = "native")]
pub use lesson::{
    CrossTopicLesson, LessonConfig, LessonManifest, generate_lesson_batch_with_pack_and_index,
    generate_lesson_batch_with_packs, generate_lesson_stream_with_pack_and_index,
    generate_lesson_stream_with_packs,
};
pub use miner::{
    DrillConfig, generate_drill_with_index, generate_drill_with_pack,
};
#[cfg(feature = "native")]
pub use miner::{
    MineConfig, generate_drill, mine_hard_examples, mine_hard_examples_with_pack,
    mine_hard_examples_with_pack_and_index,
};
pub use quota::{QuotaTracker, StreamManifest};
pub use sample::{SyntheticSample, format_sample};
pub use tr::generate_tr_sample;
#[cfg(feature = "native")]
pub use stream::{
    GenerateConfig, generate_batch, generate_batch_with_pack,
    generate_batch_with_pack_and_index, generate_stream, generate_stream_with_pack,
    generate_stream_with_pack_and_index,
};

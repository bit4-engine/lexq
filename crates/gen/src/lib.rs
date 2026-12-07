#![forbid(unsafe_code)]

pub mod csp;
#[cfg(feature = "native")]
pub mod filter;
pub mod index;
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

#[cfg(feature = "native")]
pub use filter::{AuditConfig, AuditReport, FilterConfig, FilterReport, audit_dataset, filter_dataset};
pub use index::{PackGenIndex, pack_has_m3};
pub use miner::{
    DrillConfig, generate_drill_with_index, generate_drill_with_pack,
};
#[cfg(feature = "native")]
pub use miner::{MineConfig, generate_drill, mine_hard_examples};
pub use quota::{QuotaTracker, StreamManifest};
pub use sample::{SyntheticSample, format_sample};
#[cfg(feature = "native")]
pub use stream::{GenerateConfig, generate_batch, generate_batch_with_pack, generate_stream, generate_stream_with_pack};

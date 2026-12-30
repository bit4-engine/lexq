use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

use rayon::prelude::*;

use lexq_core::{
    Compression, CurriculumProfile, Domain, FamilyId, GenMode, KnowledgePack, Lang, OutputFormat,
    PackError, PackSplit, Pillar, SplitMix64, has_forbidden_tag, is_valid_text,
};
use lexq_verify::{VerifyScratch, verify_with_steps_lang};

use crate::index::PackGenIndex;
pub use crate::index::pack_has_m3;
use crate::p1::generate_p1_sample_for_split;
use crate::p2::generate_p2_sample;
use crate::p3::generate_p3_sample;
use crate::p4::generate_p4_sample_for_split;
use crate::quota::{
    QuotaTracker, RejectOutcome, StreamManifest, answer_style_counts_init, pillar_counts_init,
    telemetry_init, tier_counts_init, trace_style_counts_init,
};
use crate::sample::{SyntheticSample, format_sample};

pub const CHUNK_SAMPLES: usize = 16_384;
pub const MAX_SLOT_RETRIES: u32 = 12;
const BUF_WRITER_CAP: usize = 256 * 1024;
const ZSTD_LEVEL: i32 = 3;

pub const P2_FAMILIES: [FamilyId; 4] = [
    FamilyId::NatlogMonotonicity,
    FamilyId::SyntaxIsomorphism,
    FamilyId::LexSenseContrast,
    FamilyId::CommonsenseConflict,
];

pub const P3_FAMILIES: [FamilyId; 4] = [
    FamilyId::WorldCleanSummary,
    FamilyId::WorldTemporalMath,
    FamilyId::WorldTwoHopGraph,
    FamilyId::WorldQuantCompare,
];

pub const P4_FAMILIES: [FamilyId; 3] = [
    FamilyId::RagClaimVerify,
    FamilyId::RagExtractiveQa,
    FamilyId::RagTwoDocConflict,
];

pub const M2_MIXED_FAMILIES: [FamilyId; 14] = [
    FamilyId::DrtTransitiveOrder,
    FamilyId::DrtEntityState,
    FamilyId::DrtScheduleGrid,
    FamilyId::DrtUnsolvableTrap,
    FamilyId::ConstraintNumberedList,
    FamilyId::ConstraintStrictJson,
    FamilyId::ConstraintMultiRule,
    FamilyId::WorldCleanSummary,
    FamilyId::WorldTemporalMath,
    FamilyId::WorldTwoHopGraph,
    FamilyId::WorldQuantCompare,
    FamilyId::RagClaimVerify,
    FamilyId::RagExtractiveQa,
    FamilyId::RagTwoDocConflict,
];

#[derive(Debug, Clone)]
pub struct GenerateConfig {
    pub seed: u64,
    pub shard_id: u32,
    pub domain: Domain,
    pub format: OutputFormat,
    pub mode: GenMode,
    pub curriculum: CurriculumProfile,
    pub tier_mask: u8,
    pub families: Vec<FamilyId>,
    pub compress: Compression,
    pub out_dir: PathBuf,
    pub target_tokens: u64,
    pub shard_tokens: u64,
    pub pack_path: Option<PathBuf>,
    pub split: PackSplit,
    pub lang: Lang,
    pub emit_verify_manifest: bool,
    pub family_weights: [u32; FamilyId::COUNT],
}

impl Default for GenerateConfig {
    fn default() -> Self {
        Self {
            seed: 2026,
            shard_id: 0,
            domain: Domain::Mixed,
            format: OutputFormat::Textbook,
            mode: GenMode::Pretrain,
            curriculum: CurriculumProfile::Balanced,
            tier_mask: 0,
            families: Vec::new(),
            compress: Compression::Zstd,
            out_dir: PathBuf::from("./data/lexq_out"),
            target_tokens: 50_000_000,
            shard_tokens: 50_000_000,
            pack_path: None,
            split: PackSplit::All,
            lang: Lang::En,
            emit_verify_manifest: false,
            family_weights: [0u32; FamilyId::COUNT],
        }
    }
}

pub fn default_weights_for_domain(
    domain: Domain,
    pack: Option<&KnowledgePack>,
) -> [u32; FamilyId::COUNT] {
    let mut w = [0u32; FamilyId::COUNT];
    match domain {
        Domain::Logic => {
            for f in FamilyId::P1_FAMILIES {
                w[f.index()] = 100;
            }
        }
        Domain::Ling => {
            for f in P2_FAMILIES {
                w[f.index()] = 100;
            }
        }
        Domain::World => {
            for f in P3_FAMILIES {
                w[f.index()] = 100;
            }
        }
        Domain::Rag => {
            for f in P4_FAMILIES {
                w[f.index()] = 100;
            }
        }
        Domain::Mixed => {
            if let Some(p) = pack {
                if pack_has_m3(p) {
                    // Full 4-pillar mix: 25% P1 / 15% P2 / 30% P3 / 30% P4
                    for f in FamilyId::P1_FAMILIES {
                        w[f.index()] = 357;
                    }
                    for f in P2_FAMILIES {
                        w[f.index()] = 375;
                    }
                    for f in P3_FAMILIES {
                        w[f.index()] = 750;
                    }
                    for f in P4_FAMILIES {
                        w[f.index()] = 1000;
                    }
                } else {
                    // M2 3-pillar mix: 25 : 30 : 30 across P1 : P3 : P4
                    for f in FamilyId::P1_FAMILIES {
                        w[f.index()] = 357;
                    }
                    for f in P3_FAMILIES {
                        w[f.index()] = 750;
                    }
                    for f in P4_FAMILIES {
                        w[f.index()] = 1000;
                    }
                }
            } else {
                for f in FamilyId::P1_FAMILIES {
                    w[f.index()] = 100;
                }
            }
        }
    }
    w
}

pub fn active_families_for_domain(
    domain: Domain,
    pack: Option<&KnowledgePack>,
) -> Result<&'static [FamilyId], PackError> {
    match domain {
        Domain::Logic => Ok(&FamilyId::P1_FAMILIES),
        Domain::Ling => {
            let Some(p) = pack else {
                return Err(PackError::MissingSection);
            };
            if !pack_has_m3(p) {
                return Err(PackError::UnsupportedInMilestone(3));
            }
            Ok(&P2_FAMILIES)
        }
        Domain::World => {
            if pack.is_none() {
                return Err(PackError::MissingSection);
            }
            Ok(&P3_FAMILIES)
        }
        Domain::Rag => {
            if pack.is_none() {
                return Err(PackError::MissingSection);
            }
            Ok(&P4_FAMILIES)
        }
        Domain::Mixed => {
            if let Some(p) = pack {
                if pack_has_m3(p) {
                    Ok(&FamilyId::ALL)
                } else {
                    Ok(&M2_MIXED_FAMILIES)
                }
            } else {
                Ok(&FamilyId::P1_FAMILIES)
            }
        }
    }
}

pub const TR_P1_P2_FAMILIES: [FamilyId; 11] = [
    FamilyId::DrtTransitiveOrder,
    FamilyId::DrtEntityState,
    FamilyId::DrtScheduleGrid,
    FamilyId::DrtUnsolvableTrap,
    FamilyId::ConstraintNumberedList,
    FamilyId::ConstraintStrictJson,
    FamilyId::ConstraintMultiRule,
    FamilyId::NatlogMonotonicity,
    FamilyId::SyntaxIsomorphism,
    FamilyId::LexSenseContrast,
    FamilyId::CommonsenseConflict,
];

fn resolve_active_families_and_weights(
    cfg: &GenerateConfig,
    pack: Option<&KnowledgePack>,
) -> Result<(Vec<FamilyId>, [u32; FamilyId::COUNT]), PackError> {
    if !cfg.families.is_empty() {
        let mut active = Vec::with_capacity(cfg.families.len());
        let has_custom_weights = cfg.families.iter().any(|f| cfg.family_weights[f.index()] > 0);
        let mut weights = [0u32; FamilyId::COUNT];
        for &f in &cfg.families {
            match f.pillar() {
                Pillar::Logic => {}
                Pillar::Ling => {
                    if cfg.lang == Lang::En {
                        let Some(p) = pack else {
                            return Err(PackError::MissingSection);
                        };
                        if !pack_has_m3(p) {
                            return Err(PackError::UnsupportedInMilestone(3));
                        }
                    }
                }
                Pillar::World | Pillar::Rag => {
                    if pack.is_none() {
                        return Err(PackError::MissingSection);
                    }
                }
            }
            if !active.contains(&f) {
                active.push(f);
            }
            weights[f.index()] = if has_custom_weights {
                cfg.family_weights[f.index()]
            } else {
                100
            };
        }
        return Ok((active, weights));
    }

    let mut active = if cfg.lang == Lang::Tr {
        match cfg.domain {
            Domain::Logic => FamilyId::P1_FAMILIES.to_vec(),
            Domain::Ling => P2_FAMILIES.to_vec(),
            Domain::World => {
                if pack.is_none() {
                    return Err(PackError::MissingSection);
                }
                P3_FAMILIES.to_vec()
            }
            Domain::Rag => {
                if pack.is_none() {
                    return Err(PackError::MissingSection);
                }
                P4_FAMILIES.to_vec()
            }
            Domain::Mixed => {
                if pack.is_some() {
                    FamilyId::ALL.to_vec()
                } else {
                    TR_P1_P2_FAMILIES.to_vec()
                }
            }
        }
    } else {
        active_families_for_domain(cfg.domain, pack)?.to_vec()
    };
    let weights = if cfg.family_weights.iter().all(|&w| w == 0) {
        if let Some(ratios) = cfg.curriculum.stratum_ratios() {
            const ST0: &[FamilyId] = &[
                FamilyId::LexSenseContrast,
                FamilyId::SyntaxIsomorphism,
                FamilyId::WorldQuantCompare,
            ];
            const ST1: &[FamilyId] = &[
                FamilyId::WorldCleanSummary,
                FamilyId::WorldTemporalMath,
            ];
            const ST2: &[FamilyId] = &[
                FamilyId::DrtTransitiveOrder,
                FamilyId::DrtEntityState,
                FamilyId::DrtScheduleGrid,
                FamilyId::ConstraintNumberedList,
                FamilyId::ConstraintStrictJson,
                FamilyId::ConstraintMultiRule,
            ];
            const ST3: &[FamilyId] = &[
                FamilyId::NatlogMonotonicity,
                FamilyId::CommonsenseConflict,
                FamilyId::WorldTwoHopGraph,
                FamilyId::WorldQuantCompare,
            ];
            const ST4: &[FamilyId] = &[
                FamilyId::DrtUnsolvableTrap,
                FamilyId::RagClaimVerify,
                FamilyId::RagExtractiveQa,
                FamilyId::RagTwoDocConflict,
            ];
            let strata = [ST0, ST1, ST2, ST3, ST4];
            let mut w = [0u32; FamilyId::COUNT];
            for (s_idx, s_fams) in strata.iter().enumerate() {
                let share = ratios[s_idx];
                if share == 0 {
                    continue;
                }
                let n_active = s_fams.iter().filter(|f| active.contains(f)).count() as u32;
                if let Some(q) = (share * 100).checked_div(n_active) {
                    let per_fam = q.max(1);
                    for &f in *s_fams {
                        if active.contains(&f) {
                            w[f.index()] += per_fam;
                        }
                    }
                }
            }
            if active.iter().any(|f| w[f.index()] > 0) {
                active.retain(|f| w[f.index()] > 0);
                w
            } else {
                default_weights_for_domain(cfg.domain, pack)
            }
        } else {
            default_weights_for_domain(cfg.domain, pack)
        }
    } else {
        cfg.family_weights
    };
    Ok((active, weights))
}

struct ChunkItem {
    accepted: Option<SyntheticSample>,
    verify_rejects: [u32; FamilyId::COUNT],
}

fn select_unfrozen_family(
    active: &[FamilyId],
    weights: &[u32; FamilyId::COUNT],
    frozen_mask: u32,
    rng: &mut SplitMix64,
) -> Option<FamilyId> {
    let mut total_w = 0u64;
    for &f in active {
        if (frozen_mask & (1u32 << f.index())) == 0 {
            total_w += weights[f.index()].max(1) as u64;
        }
    }
    if total_w == 0 {
        return None;
    }
    let mut pick = rng.gen_range_u64(total_w);
    for &f in active {
        if (frozen_mask & (1u32 << f.index())) != 0 {
            continue;
        }
        let w = weights[f.index()].max(1) as u64;
        if pick < w {
            return Some(f);
        }
        pick -= w;
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn generate_verified_slot(
    slot_id: u64,
    seed: u64,
    shard_id: u32,
    active: &[FamilyId],
    weights: &[u32; FamilyId::COUNT],
    frozen_mask: u32,
    curriculum: CurriculumProfile,
    tier_mask: u8,
    mode: GenMode,
    split: PackSplit,
    lang: Lang,
    pack: Option<&KnowledgePack>,
    pack_index: Option<&PackGenIndex>,
    scratch: &mut VerifyScratch,
) -> ChunkItem {
    let mut verify_rejects = [0u32; FamilyId::COUNT];
    for retry in 0..MAX_SLOT_RETRIES {
        let mut rng = SplitMix64::from_coords(seed, shard_id, slot_id, retry);
        let Some(family) = select_unfrozen_family(active, weights, frozen_mask, &mut rng) else {
            return ChunkItem {
                accepted: None,
                verify_rejects,
            };
        };
        let tier = curriculum.sample_tier_masked(rng.next_u64(), tier_mask);
        let maybe_sample = if lang == Lang::Tr {
            crate::tr::generate_tr_sample(
                slot_id,
                family,
                tier,
                mode,
                split,
                pack,
                pack_index,
                &mut rng,
            )
        } else {
            match family.pillar() {
                Pillar::Logic => Some(generate_p1_sample_for_split(
                    slot_id,
                    family,
                    tier,
                    mode,
                    split,
                    pack,
                    pack_index,
                    &mut rng,
                )),
                Pillar::Ling => pack.zip(pack_index).and_then(|(p, idx)| {
                    generate_p2_sample(slot_id, family, tier, mode, p, idx, &mut rng)
                }),
                Pillar::World => pack.zip(pack_index).and_then(|(p, idx)| {
                    generate_p3_sample(slot_id, family, tier, mode, p, idx, &mut rng)
                }),
                Pillar::Rag => pack.zip(pack_index).and_then(|(p, idx)| {
                    generate_p4_sample_for_split(slot_id, family, tier, mode, split, p, idx, &mut rng)
                }),
            }
        };

        let Some(mut sample) = maybe_sample else {
            verify_rejects[family.index()] += 1;
            continue;
        };

        let step_refs: Vec<&str> = sample.steps.iter().map(String::as_str).collect();
        let vr = verify_with_steps_lang(
            sample.response.as_bytes(),
            if step_refs.len() >= 2 {
                Some(&step_refs)
            } else {
                None
            },
            &sample.verifier_spec,
            lang,
            scratch,
        );
        if vr.outcome_ok && vr.format_ok && (step_refs.len() < 2 || vr.prm_score >= 1.0 - 1e-9) {
            sample.verified = true;
            return ChunkItem {
                accepted: Some(sample),
                verify_rejects,
            };
        }
        verify_rejects[family.index()] += 1;
    }

    ChunkItem {
        accepted: None,
        verify_rejects,
    }
}

pub fn generate_batch(cfg: &GenerateConfig, count: usize) -> Result<Vec<SyntheticSample>, PackError> {
    let loaded = match &cfg.pack_path {
        Some(p) => Some(KnowledgePack::open(p)?),
        None => None,
    };
    generate_batch_with_pack(cfg, count, loaded.as_ref())
}

pub fn generate_batch_with_pack(
    cfg: &GenerateConfig,
    count: usize,
    pack: Option<&KnowledgePack>,
) -> Result<Vec<SyntheticSample>, PackError> {
    let pack_index = pack.map(|p| PackGenIndex::build_with_split(p, cfg.split));
    generate_batch_with_pack_and_index(cfg, count, pack, pack_index.as_ref())
}

pub fn generate_batch_with_pack_and_index(
    cfg: &GenerateConfig,
    count: usize,
    pack: Option<&KnowledgePack>,
    pack_index: Option<&PackGenIndex>,
) -> Result<Vec<SyntheticSample>, PackError> {
    let (active, weights) = resolve_active_families_and_weights(cfg, pack)?;

    let mut out = Vec::with_capacity(count);
    if count == 0 {
        return Ok(out);
    }

    let items: Vec<ChunkItem> = (0..count as u64)
        .into_par_iter()
        .map_init(VerifyScratch::new, |scratch, slot_id| {
            generate_verified_slot(
                slot_id,
                cfg.seed,
                cfg.shard_id,
                &active,
                &weights,
                0,
                cfg.curriculum,
                cfg.tier_mask,
                cfg.mode,
                cfg.split,
                cfg.lang,
                pack,
                pack_index,
                scratch,
            )
        })
        .collect();

    for item in items {
        if let Some(mut s) = item.accepted {
            s.id = out.len() as u64;
            out.push(s);
        }
    }
    Ok(out)
}

enum ShardSink {
    Zstd(zstd::stream::write::Encoder<'static, BufWriter<File>>),
    Raw(BufWriter<File>),
}

impl ShardSink {
    fn open(path: &std::path::Path, compress: Compression) -> std::io::Result<Self> {
        let file = File::create(path)?;
        let bw = BufWriter::with_capacity(BUF_WRITER_CAP, file);
        match compress {
            Compression::Zstd => {
                let enc = zstd::stream::write::Encoder::new(bw, ZSTD_LEVEL)?;
                Ok(Self::Zstd(enc))
            }
            Compression::None => Ok(Self::Raw(bw)),
        }
    }

    fn write_record(&mut self, text: &str, is_jsonl: bool) -> std::io::Result<()> {
        match self {
            Self::Zstd(enc) => {
                enc.write_all(text.as_bytes())?;
                enc.write_all(if is_jsonl { b"\n" } else { b"\n\n" })
            }
            Self::Raw(bw) => {
                bw.write_all(text.as_bytes())?;
                bw.write_all(if is_jsonl { b"\n" } else { b"\n\n" })
            }
        }
    }

    fn finish(self) -> std::io::Result<()> {
        match self {
            Self::Zstd(enc) => {
                let mut bw = enc.finish()?;
                bw.flush()?;
                Ok(())
            }
            Self::Raw(mut bw) => bw.flush(),
        }
    }
}

pub fn generate_stream(cfg: &GenerateConfig) -> Result<StreamManifest, PackError> {
    let loaded = match &cfg.pack_path {
        Some(p) => Some(KnowledgePack::open(p)?),
        None => None,
    };
    generate_stream_with_pack(cfg, loaded.as_ref())
}

pub fn generate_stream_with_pack(
    cfg: &GenerateConfig,
    pack: Option<&KnowledgePack>,
) -> Result<StreamManifest, PackError> {
    let built = pack.map(|p| PackGenIndex::build_with_split(p, cfg.split));
    generate_stream_with_pack_and_index(cfg, pack, built.as_ref())
}

pub fn generate_stream_with_pack_and_index(
    cfg: &GenerateConfig,
    pack: Option<&KnowledgePack>,
    pack_index: Option<&PackGenIndex>,
) -> Result<StreamManifest, PackError> {
    let (active, weights) = resolve_active_families_and_weights(cfg, pack)?;
    let owned_index = if pack_index.is_none() {
        pack.map(|p| PackGenIndex::build_with_split(p, cfg.split))
    } else {
        None
    };
    let effective_index = pack_index.or(owned_index.as_ref());

    fs::create_dir_all(&cfg.out_dir)?;

    let start = Instant::now();
    let est_samples = (cfg.target_tokens / 120).max(16_384);
    let mut quota = QuotaTracker::new(est_samples, &active);

    let mut total_samples: u64 = 0;
    let mut total_tokens: u64 = 0;
    let mut shard_tokens_acc: u64 = 0;
    let mut current_shard_id: u32 = cfg.shard_id;
    let mut slot_cursor: u64 = 0;
    let mut shards: Vec<String> = Vec::new();
    let mut verify_shards: Vec<String> = Vec::new();

    let mut by_pillar = pillar_counts_init();
    let mut by_family: BTreeMap<String, u64> = BTreeMap::new();
    let mut by_tier = tier_counts_init();
    let mut by_answer_style = answer_style_counts_init();
    let mut by_style = trace_style_counts_init();

    let ext = cfg.format.extension();
    let zext = if cfg.compress == Compression::Zstd {
        ".zst"
    } else {
        ""
    };
    let is_jsonl = cfg.format == OutputFormat::Jsonl;
    let want_verify = !is_jsonl && (cfg.emit_verify_manifest || cfg.mode == GenMode::Pretrain);

    struct OpenShardPair {
        fname: String,
        sink: ShardSink,
        verify: Option<(String, ShardSink)>,
    }

    let open_shard = |sid: u32| -> Result<OpenShardPair, PackError> {
        let fname = format!("shard_{sid:05}.{ext}{zext}");
        let p = cfg.out_dir.join(&fname);
        let sink = ShardSink::open(&p, cfg.compress)?;
        let verify = if want_verify {
            let vfname = format!("shard_{sid:05}.verify.jsonl{zext}");
            let vp = cfg.out_dir.join(&vfname);
            let vsink = ShardSink::open(&vp, cfg.compress)?;
            Some((vfname, vsink))
        } else {
            None
        };
        Ok(OpenShardPair { fname, sink, verify })
    };

    let OpenShardPair {
        fname: mut cur_fname,
        sink: mut cur_sink,
        verify: mut cur_verify,
    } = open_shard(current_shard_id)?;
    let mut stopped_early = false;
    let mut stop_reason: Option<String> = None;

    while total_tokens < cfg.target_tokens {
        if let Some(reason) = quota.check_stop_reason() {
            stopped_early = true;
            stop_reason = Some(reason.to_owned());
            break;
        }

        let frozen_snapshot = quota.frozen_mask;
        let base_slot = slot_cursor;
        slot_cursor += CHUNK_SAMPLES as u64;

        let chunk: Vec<ChunkItem> = (0..CHUNK_SAMPLES as u64)
            .into_par_iter()
            .map_init(VerifyScratch::new, |scratch, offset| {
                generate_verified_slot(
                    base_slot + offset,
                    cfg.seed,
                    cfg.shard_id,
                    &active,
                    &weights,
                    frozen_snapshot,
                    cfg.curriculum,
                    cfg.tier_mask,
                    cfg.mode,
                    cfg.split,
                    cfg.lang,
                    pack,
                    effective_index,
                    scratch,
                )
            })
            .collect();

        for item in chunk {
            for (idx, &cnt) in item.verify_rejects.iter().enumerate() {
                if cnt > 0 {
                    quota.record_verify_reject(FamilyId::ALL[idx], cnt);
                }
            }

            if let Some(mut sample) = item.accepted
                && quota.try_accept(&sample) == RejectOutcome::Accepted {
                    sample.id = total_samples;
                    let rendered = format_sample(&sample, cfg.format);
                    if !is_jsonl
                        && (has_forbidden_tag(rendered.as_bytes())
                            || !is_valid_text(rendered.as_bytes(), cfg.lang))
                    {
                        continue;
                    }
                    cur_sink.write_record(&rendered, is_jsonl)?;
                    if let Some((_, ref mut vsink)) = cur_verify {
                        vsink.write_record(&sample.to_jsonl_line(), true)?;
                    }

                    telemetry_init(
                        &mut by_pillar,
                        &mut by_family,
                        &mut by_tier,
                        &mut by_answer_style,
                        &mut by_style,
                        &sample,
                    );

                    total_samples += 1;
                    total_tokens += sample.approx_tokens;
                    shard_tokens_acc += sample.approx_tokens;

                    if total_tokens >= cfg.target_tokens {
                        break;
                    }
                    if cfg.shard_tokens > 0 && shard_tokens_acc >= cfg.shard_tokens {
                        cur_sink.finish()?;
                        shards.push(cur_fname);
                        if let Some((vfname, vsink)) = cur_verify.take() {
                            vsink.finish()?;
                            verify_shards.push(vfname);
                        }
                        current_shard_id += 1;
                        shard_tokens_acc = 0;
                        let next = open_shard(current_shard_id)?;
                        cur_fname = next.fname;
                        cur_sink = next.sink;
                        cur_verify = next.verify;
                    }
                }

            if let Some(reason) = quota.check_stop_reason() {
                stopped_early = true;
                stop_reason = Some(reason.to_owned());
                break;
            }
        }

        if stopped_early {
            break;
        }
    }

    cur_sink.finish()?;
    if shard_tokens_acc > 0 || shards.is_empty() {
        shards.push(cur_fname);
        if let Some((vfname, vsink)) = cur_verify.take() {
            vsink.finish()?;
            verify_shards.push(vfname);
        }
    } else if let Some((_vfname, vsink)) = cur_verify.take() {
        vsink.finish()?;
    }

    let elapsed = start.elapsed().as_secs_f64().max(1e-6);
    let mut dedup_rejects_by_family = BTreeMap::new();
    let mut verify_rejects_by_family = BTreeMap::new();
    for f in FamilyId::ALL {
        let d = quota.dedup_rejects_by_family[f.index()];
        if d > 0 {
            dedup_rejects_by_family.insert(f.as_str().to_owned(), d);
        }
        let v = quota.verify_rejects_by_family[f.index()];
        if v > 0 {
            verify_rejects_by_family.insert(f.as_str().to_owned(), v);
        }
    }

    let (pack_version, pack_payload_xxh3_64) = match pack {
        Some(p) => (
            Some(p.header().format_version),
            Some(format!("{:016x}", p.header().payload_xxh3_64)),
        ),
        None => (None, None),
    };

    let manifest = StreamManifest {
        out_dir: cfg.out_dir.display().to_string(),
        total_samples,
        total_approx_tokens: total_tokens,
        elapsed_secs: elapsed,
        tokens_per_sec: (total_tokens as f64) / elapsed,
        dedup_hash: "xxh3_64",
        dedup_rejects: quota.dedup_rejects,
        quota_rejects: quota.quota_rejects,
        verify_rejects: quota.verify_rejects,
        dedup_rejects_by_family,
        verify_rejects_by_family,
        frozen_families: quota
            .frozen_families
            .iter()
            .map(|f| f.as_str().to_owned())
            .collect(),
        stopped_early,
        stop_reason,
        pack_version,
        pack_payload_xxh3_64,
        shards,
        verify_shards,
        by_pillar,
        by_family,
        by_tier,
        by_answer_style,
        by_style,
    };

    let manifest_path = cfg.out_dir.join("manifest.json");
    fs::write(manifest_path, manifest.to_json_string())?;
    Ok(manifest)
}

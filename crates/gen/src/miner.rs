use std::collections::HashSet;
use std::path::PathBuf;

use lexq_core::{
    DifficultyTier, FamilyId, GenMode, KnowledgePack, Lang, PackError, PackSplit, Pillar,
    SplitMix64, prompt_fingerprint,
};
#[cfg(feature = "native")]
use lexq_core::{CurriculumProfile, Domain};
use lexq_verify::{VerifyScratch, verify_with_steps_lang};

use crate::index::{PackGenIndex, pack_has_m3};
use crate::p1::generate_p1_sample;
use crate::p2::generate_p2_sample;
use crate::p3::generate_p3_sample;
use crate::p4::generate_p4_sample;
use crate::sample::SyntheticSample;
#[cfg(feature = "native")]
use crate::stream::{GenerateConfig, P2_FAMILIES, P3_FAMILIES, P4_FAMILIES, default_weights_for_domain};

#[cfg(feature = "native")]
#[derive(Debug, Clone)]
pub struct MineConfig {
    pub seed: u64,
    pub shard_id: u32,
    pub count: usize,
    pub failed_rules_csv: String,
    pub failed_domains_csv: String,
    pub pack_path: Option<PathBuf>,
}

#[cfg(feature = "native")]
pub fn mine_hard_examples(cfg: &MineConfig) -> Result<Vec<SyntheticSample>, PackError> {
    mine_hard_examples_lang(cfg, Lang::En)
}

#[cfg(feature = "native")]
pub fn mine_hard_examples_lang(
    cfg: &MineConfig,
    lang: Lang,
) -> Result<Vec<SyntheticSample>, PackError> {
    let loaded = match &cfg.pack_path {
        Some(p) => Some(KnowledgePack::open(p)?),
        None => None,
    };
    mine_hard_examples_with_pack_lang(cfg, loaded.as_ref(), lang)
}

#[cfg(feature = "native")]
pub fn mine_hard_examples_with_pack(
    cfg: &MineConfig,
    pack: Option<&KnowledgePack>,
) -> Result<Vec<SyntheticSample>, PackError> {
    mine_hard_examples_with_pack_lang(cfg, pack, Lang::En)
}

#[cfg(feature = "native")]
pub fn mine_hard_examples_with_pack_lang(
    cfg: &MineConfig,
    pack: Option<&KnowledgePack>,
    lang: Lang,
) -> Result<Vec<SyntheticSample>, PackError> {
    let built = pack.map(crate::index::PackGenIndex::build);
    mine_hard_examples_with_pack_and_index_lang(cfg, pack, built.as_ref(), lang)
}

#[cfg(feature = "native")]
pub fn mine_hard_examples_with_pack_and_index(
    cfg: &MineConfig,
    pack: Option<&KnowledgePack>,
    pack_index: Option<&crate::index::PackGenIndex>,
) -> Result<Vec<SyntheticSample>, PackError> {
    mine_hard_examples_with_pack_and_index_lang(cfg, pack, pack_index, Lang::En)
}

#[cfg(feature = "native")]
pub fn mine_hard_examples_with_pack_and_index_lang(
    cfg: &MineConfig,
    pack: Option<&KnowledgePack>,
    pack_index: Option<&crate::index::PackGenIndex>,
    lang: Lang,
) -> Result<Vec<SyntheticSample>, PackError> {
    let has_pack = pack.is_some();
    let has_m3 = pack.is_some_and(pack_has_m3);
    let allow_ling = has_m3 || lang == Lang::Tr;
    let mut domain = if has_pack {
        Domain::Mixed
    } else {
        Domain::Logic
    };
    let mut weights = default_weights_for_domain(domain, pack);

    for raw in cfg
        .failed_rules_csv
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if let Some(fam) = FamilyId::parse(raw) {
            let req = fam.required_milestone();
            if req == 1 || (req == 2 && has_pack) || (req == 3 && allow_ling) {
                weights[fam.index()] += 450;
            }
        } else {
            let mapped = match raw {
                "csp_unique" | "0kv_checkpoint" => Some(FamilyId::DrtTransitiveOrder),
                "state_tracking" => Some(FamilyId::DrtEntityState),
                "csp_grid" => Some(FamilyId::DrtScheduleGrid),
                "unsolvable_trap" | "trap_contradiction" | "trap_underdetermined" => {
                    Some(FamilyId::DrtUnsolvableTrap)
                }
                "numbered_list" => Some(FamilyId::ConstraintNumberedList),
                "strict_json" | "no_fences" => Some(FamilyId::ConstraintStrictJson),
                "format_obedience" | "multi_rule" => Some(FamilyId::ConstraintMultiRule),
                "monotonicity" if allow_ling => Some(FamilyId::NatlogMonotonicity),
                "action_transitive" if allow_ling => Some(FamilyId::SyntaxIsomorphism),
                "stem_safe" if allow_ling => Some(FamilyId::LexSenseContrast),
                "supersense_guard" if allow_ling => Some(FamilyId::CommonsenseConflict),
                "wikidata_grounded" if has_pack => Some(FamilyId::WorldCleanSummary),
                "temporal_bce" | "days" | "completed_years" if has_pack => {
                    Some(FamilyId::WorldTemporalMath)
                }
                "two_hop" if has_pack => Some(FamilyId::WorldTwoHopGraph),
                "unit_convert" if has_pack => Some(FamilyId::WorldQuantCompare),
                "nli_span" | "supported" | "refuted" if has_pack => Some(FamilyId::RagClaimVerify),
                "abstention" | "grounded_qa" if has_pack => Some(FamilyId::RagExtractiveQa),
                "two_doc_conflict" if has_pack => Some(FamilyId::RagTwoDocConflict),
                _ => None,
            };
            if let Some(f) = mapped {
                weights[f.index()] += 350;
            }
        }
    }

    for dom in cfg
        .failed_domains_csv
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        match dom.to_ascii_lowercase().as_str() {
            "logic" | "p1" => {
                for f in FamilyId::P1_FAMILIES {
                    weights[f.index()] += 200;
                }
            }
            "ling" | "p2" if allow_ling => {
                for f in P2_FAMILIES {
                    weights[f.index()] += 250;
                }
            }
            "world" | "p3" if has_pack => {
                for f in P3_FAMILIES {
                    weights[f.index()] += 250;
                }
            }
            "rag" | "p4" if has_pack => {
                for f in P4_FAMILIES {
                    weights[f.index()] += 250;
                }
            }
            _ => {}
        }
    }

    if !has_pack && lang == Lang::Tr && P2_FAMILIES.iter().any(|f| weights[f.index()] > 0) {
        domain = Domain::Mixed;
    }

    let gcfg = GenerateConfig {
        seed: cfg.seed,
        shard_id: cfg.shard_id,
        domain,
        mode: GenMode::Rlvr,
        curriculum: CurriculumProfile::Hard,
        pack_path: cfg.pack_path.clone(),
        lang,
        family_weights: weights,
        ..GenerateConfig::default()
    };

    crate::stream::generate_batch_with_pack_and_index(&gcfg, cfg.count, pack, pack_index)
}

#[derive(Debug, Clone)]
pub struct DrillConfig {
    pub family: FamilyId,
    pub tier: DifficultyTier,
    pub count: usize,
    pub seed: u64,
    pub shard_id: u32,
    pub mode: GenMode,
    pub exclude_prompt_fps: Vec<u64>,
    pub pack_path: Option<PathBuf>,
}

#[cfg(feature = "native")]
pub fn generate_drill(cfg: &DrillConfig) -> Result<Vec<SyntheticSample>, PackError> {
    generate_drill_lang(cfg, Lang::En)
}

#[cfg(feature = "native")]
pub fn generate_drill_lang(
    cfg: &DrillConfig,
    lang: Lang,
) -> Result<Vec<SyntheticSample>, PackError> {
    let loaded = match &cfg.pack_path {
        Some(p) => Some(KnowledgePack::open(p)?),
        None => None,
    };
    generate_drill_with_pack_lang(cfg, loaded.as_ref(), lang)
}

pub fn generate_drill_with_pack(
    cfg: &DrillConfig,
    pack: Option<&KnowledgePack>,
) -> Result<Vec<SyntheticSample>, PackError> {
    generate_drill_with_pack_lang(cfg, pack, Lang::En)
}

pub fn generate_drill_with_pack_lang(
    cfg: &DrillConfig,
    pack: Option<&KnowledgePack>,
    lang: Lang,
) -> Result<Vec<SyntheticSample>, PackError> {
    let idx = pack.map(PackGenIndex::build);
    generate_drill_with_index_lang(cfg, pack, idx.as_ref(), lang)
}

/// Fast `O(1)` same-family / same-tier Mastery Exam drill generator using pre-built `PackGenIndex`.
/// Produces up to `cfg.count` distinct verified samples excluding `cfg.exclude_prompt_fps`.
pub fn generate_drill_with_index(
    cfg: &DrillConfig,
    pack: Option<&KnowledgePack>,
    index: Option<&PackGenIndex>,
) -> Result<Vec<SyntheticSample>, PackError> {
    generate_drill_with_index_lang(cfg, pack, index, Lang::En)
}

/// Language-aware `O(1)` same-family / same-tier Mastery Exam drill generator (`Lang::En` | `Lang::Tr`).
pub fn generate_drill_with_index_lang(
    cfg: &DrillConfig,
    pack: Option<&KnowledgePack>,
    index: Option<&PackGenIndex>,
    lang: Lang,
) -> Result<Vec<SyntheticSample>, PackError> {
    let req = cfg.family.required_milestone();
    if req >= 2 && pack.is_none() && !(lang == Lang::Tr && cfg.family.pillar() == Pillar::Ling) {
        return Err(PackError::MissingSection);
    }
    if req >= 3 && lang == Lang::En && !pack.is_some_and(pack_has_m3) {
        return Err(PackError::UnsupportedInMilestone(3));
    }

    let target = cfg.count;
    let mut out = Vec::with_capacity(target);
    if target == 0 {
        return Ok(out);
    }

    let mut seen_fps: HashSet<u64> = cfg.exclude_prompt_fps.iter().copied().collect();
    let max_attempts = (target.saturating_mul(20)).max(80) as u64;
    let mut scratch = VerifyScratch::new();

    for attempt in 0..max_attempts {
        if out.len() >= target {
            break;
        }
        let mut rng = SplitMix64::from_coords(
            cfg.seed,
            cfg.shard_id,
            attempt,
            cfg.tier.as_u8() as u32,
        );
        let slot_id = (out.len() as u64) ^ (attempt.wrapping_mul(0x9E37_79B9_7F4A_7C15));

        let maybe_sample = if lang == Lang::Tr {
            crate::tr::generate_tr_sample(
                slot_id,
                cfg.family,
                cfg.tier,
                cfg.mode,
                PackSplit::All,
                pack,
                index,
                &mut rng,
            )
        } else {
            match cfg.family.pillar() {
                Pillar::Logic => Some(generate_p1_sample(
                    slot_id,
                    cfg.family,
                    cfg.tier,
                    cfg.mode,
                    pack,
                    index,
                    &mut rng,
                )),
                Pillar::Ling => pack.zip(index).and_then(|(p, idx)| {
                    generate_p2_sample(slot_id, cfg.family, cfg.tier, cfg.mode, p, idx, &mut rng)
                }),
                Pillar::World => pack.zip(index).and_then(|(p, idx)| {
                    generate_p3_sample(slot_id, cfg.family, cfg.tier, cfg.mode, p, idx, &mut rng)
                }),
                Pillar::Rag => pack.zip(index).and_then(|(p, idx)| {
                    generate_p4_sample(slot_id, cfg.family, cfg.tier, cfg.mode, p, idx, &mut rng)
                }),
            }
        };

        let Some(mut sample) = maybe_sample else {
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
            &mut scratch,
        );
        if vr.outcome_ok
            && vr.format_ok
            && (step_refs.len() < 2 || vr.prm_score >= 1.0 - 1e-9)
        {
            let fp = prompt_fingerprint(&sample.prompt);
            if seen_fps.insert(fp) {
                sample.verified = true;
                sample.id = out.len() as u64;
                out.push(sample);
            }
        }
    }

    Ok(out)
}

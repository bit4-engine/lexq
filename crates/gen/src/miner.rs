use std::path::PathBuf;

use lexq_core::{CurriculumProfile, Domain, FamilyId, GenMode, KnowledgePack, PackError};

use crate::sample::SyntheticSample;
use crate::stream::{
    GenerateConfig, P2_FAMILIES, P3_FAMILIES, P4_FAMILIES, default_weights_for_domain,
    generate_batch_with_pack, pack_has_m3,
};

#[derive(Debug, Clone)]
pub struct MineConfig {
    pub seed: u64,
    pub shard_id: u32,
    pub count: usize,
    pub failed_rules_csv: String,
    pub failed_domains_csv: String,
    pub pack_path: Option<PathBuf>,
}

pub fn mine_hard_examples(cfg: &MineConfig) -> Result<Vec<SyntheticSample>, PackError> {
    let loaded = match &cfg.pack_path {
        Some(p) => Some(KnowledgePack::open(p)?),
        None => None,
    };
    mine_hard_examples_with_pack(cfg, loaded.as_ref())
}

pub fn mine_hard_examples_with_pack(
    cfg: &MineConfig,
    pack: Option<&KnowledgePack>,
) -> Result<Vec<SyntheticSample>, PackError> {
    let has_pack = pack.is_some();
    let has_m3 = pack.is_some_and(pack_has_m3);
    let domain = if has_pack {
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
            if req == 1 || (req == 2 && has_pack) || (req == 3 && has_m3) {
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
                "monotonicity" if has_m3 => Some(FamilyId::NatlogMonotonicity),
                "action_transitive" if has_m3 => Some(FamilyId::SyntaxIsomorphism),
                "stem_safe" if has_m3 => Some(FamilyId::LexSenseContrast),
                "supersense_guard" if has_m3 => Some(FamilyId::CommonsenseConflict),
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
            "ling" | "p2" if has_m3 => {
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

    let gcfg = GenerateConfig {
        seed: cfg.seed,
        shard_id: cfg.shard_id,
        domain,
        mode: GenMode::Rlvr,
        curriculum: CurriculumProfile::Hard,
        pack_path: cfg.pack_path.clone(),
        family_weights: weights,
        ..GenerateConfig::default()
    };

    generate_batch_with_pack(&gcfg, cfg.count, pack)
}

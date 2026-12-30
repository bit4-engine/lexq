pub mod constraints;
pub mod drt;

use lexq_core::{
    AnswerStyle, DifficultyTier, FamilyId, GenMode, KnowledgePack, PackSplit, SplitMix64,
};

use crate::index::PackGenIndex;
use crate::sample::SyntheticSample;

#[inline]
pub fn choose_answer_style(
    family: FamilyId,
    mode: GenMode,
    slot_roll: u64,
) -> AnswerStyle {
    if family == FamilyId::ConstraintStrictJson {
        return AnswerStyle::StrictStructured;
    }
    if matches!(
        family,
        FamilyId::ConstraintNumberedList | FamilyId::ConstraintMultiRule
    ) {
        return AnswerStyle::StrictStructured;
    }
    let r = slot_roll % 100;
    match mode {
        GenMode::Rlvr => {
            if r < 90 {
                AnswerStyle::Labeled
            } else {
                AnswerStyle::StrictStructured
            }
        }
        GenMode::Pretrain | GenMode::Sft => {
            if r < 45 {
                AnswerStyle::Natural
            } else if r < 90 {
                AnswerStyle::Labeled
            } else {
                AnswerStyle::StrictStructured
            }
        }
    }
}

pub fn generate_p1_sample(
    id: u64,
    family: FamilyId,
    tier: DifficultyTier,
    mode: GenMode,
    pack: Option<&KnowledgePack>,
    pack_index: Option<&PackGenIndex>,
    rng: &mut SplitMix64,
) -> SyntheticSample {
    generate_p1_sample_for_split(id, family, tier, mode, PackSplit::All, pack, pack_index, rng)
}

#[allow(clippy::too_many_arguments)]
pub fn generate_p1_sample_for_split(
    id: u64,
    family: FamilyId,
    tier: DifficultyTier,
    mode: GenMode,
    split: PackSplit,
    pack: Option<&KnowledgePack>,
    pack_index: Option<&PackGenIndex>,
    rng: &mut SplitMix64,
) -> SyntheticSample {
    let style_roll = rng.next_u64();
    let answer_style = choose_answer_style(family, mode, style_roll);
    match family {
        FamilyId::DrtTransitiveOrder => {
            drt::gen_transitive_order_for_split(id, tier, mode, answer_style, split, rng)
        }
        FamilyId::DrtEntityState => {
            drt::gen_entity_state_for_split(id, tier, mode, answer_style, split, rng)
        }
        FamilyId::DrtScheduleGrid => {
            drt::gen_schedule_grid_for_split(id, tier, mode, answer_style, split, rng)
        }
        FamilyId::DrtUnsolvableTrap => {
            drt::gen_unsolvable_trap_for_split(id, tier, mode, answer_style, split, rng)
        }
        FamilyId::ConstraintNumberedList => {
            constraints::gen_numbered_list_for_split(id, tier, mode, split, rng)
        }
        FamilyId::ConstraintStrictJson => {
            constraints::gen_strict_json_for_split(id, tier, mode, split, rng)
        }
        FamilyId::ConstraintMultiRule => {
            constraints::gen_multi_rule_for_split(id, tier, mode, split, pack, pack_index, rng)
        }
        _ => unreachable!("non-P1 family passed to generate_p1_sample"),
    }
}

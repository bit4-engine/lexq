#![forbid(unsafe_code)]

pub mod coach;
pub mod episode;
pub mod extract;
pub mod json;
pub mod prm;
pub mod spec;
pub mod verify;

pub use coach::{
    CoachHint, TutorRewardConfig, compute_drill_step_reward, compute_episode_reward,
    diagnose_and_coach, diagnose_and_coach_lang, per_drill_fail_penalty, per_drill_pass_bonus,
    tutor_fix_reward_for_round,
};
pub use episode::{
    AdversarialCategoryStats, EpisodeAuditResult, SemanticIsoOptions, SemanticIsoResult,
    TwinProbeScore, VariantEval, audit_world_episode, run_adversarial_verifier_matrix,
    score_twin_probe, verify_episode_state_isomorphic, verify_semantic_state_isomorphic,
};
pub use extract::{extract_rlvr_answer, extract_rlvr_answer_lang};
pub use json::{JsonVal, parse_json_bytes, write_json_str};
pub use prm::{
    compute_grpo_reward, compute_grpo_reward_for_spec, score_lexq_steps, score_lexq_steps_lang,
};
pub use spec::{
    JsonExpectedVal, JsonFieldSpec, JsonFieldType, LexqErrorKind, NliLabel, PrmResult, StepScore,
    VerifierSpec, VerifyResult,
};
pub use verify::{
    VerifyScratch, verify_bytes, verify_bytes_lang, verify_response, verify_response_lang,
    verify_with_steps, verify_with_steps_lang,
};

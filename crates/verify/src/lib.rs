#![forbid(unsafe_code)]

pub mod coach;
pub mod extract;
pub mod json;
pub mod prm;
pub mod spec;
pub mod verify;

pub use coach::{
    CoachHint, TutorRewardConfig, compute_drill_step_reward, compute_episode_reward,
    diagnose_and_coach, per_drill_fail_penalty, per_drill_pass_bonus, tutor_fix_reward_for_round,
};
pub use extract::extract_rlvr_answer;
pub use json::{JsonVal, parse_json_bytes, write_json_str};
pub use prm::{compute_grpo_reward, compute_grpo_reward_for_spec, score_lexq_steps};
pub use spec::{
    JsonExpectedVal, JsonFieldSpec, JsonFieldType, LexqErrorKind, NliLabel, PrmResult, StepScore,
    VerifierSpec, VerifyResult,
};
pub use verify::{VerifyScratch, verify_bytes, verify_response, verify_with_steps};

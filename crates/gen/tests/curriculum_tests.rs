use std::collections::BTreeSet;

use lexq_core::episode::{EpisodeSplitMode, allows_episode_split};
use lexq_core::types::PackSplit;
use lexq_core::SplitMix64;
use lexq_gen::curriculum::{
    CurriculumMixRatios, CurriculumSpec, FailureBucket, PhenomenonTag, TopologyKind,
    build_dag_first_world_group, build_dag_sim_plan, generate_curriculum_episodes,
    realize_dag_plan, verify_plan_minimality,
};
use lexq_verify::audit_world_episode;

#[test]
fn dag_first_exact_controlled_depths_all_topologies() {
    for &depth in &[2usize, 4, 8, 16, 32] {
        for &topo in &TopologyKind::ALL {
            for trial in 0..4u64 {
                let mut rng = SplitMix64::from_coords(1337, depth as u32, trial, topo as u32);
                let (grp, plan) = build_dag_first_world_group(
                    topo,
                    depth,
                    2,
                    &[],
                    false,
                    1000 + trial,
                    2000 + trial,
                    &mut rng,
                );
                let ep = &grp[0];
                let audit = audit_world_episode(ep);
                assert!(
                    audit.ok,
                    "topo={} depth={depth} failed audit: {:?}",
                    topo.as_str(),
                    audit.errors
                );
                let pq = ep.per_query_reasoning_metrics();
                assert_eq!(
                    pq[0].query_causal_depth, depth as u32,
                    "topo={} expected exact depth {depth}, got {}",
                    topo.as_str(),
                    pq[0].query_causal_depth
                );
                if matches!(topo, TopologyKind::ForkJoin | TopologyKind::BranchingTree | TopologyKind::ConditionalGate) {
                    assert!(
                        pq[0].derivation_path_count >= 2,
                        "expected multi-path derivation for {}",
                        topo.as_str()
                    );
                }
                let mrep = verify_plan_minimality(&plan);
                assert!(
                    mrep.exact_intervention_match,
                    "topo={} depth={depth} closure={:?} vs necessary={:?}",
                    topo.as_str(),
                    mrep.closure_steps,
                    mrep.intervention_necessary_steps
                );
            }
        }
    }
}

#[test]
fn small_world_exhaustive_removal_minimality_and_distractor_pruning() {
    for &distractors in &[0usize, 3usize] {
        for &topo in &TopologyKind::ALL {
            for &depth in &[2usize, 4] {
                let mut rng = SplitMix64::from_coords(9001, depth as u32, distractors as u64, topo as u32);
                let plan = build_dag_sim_plan(topo, depth, distractors, &[], &mut rng);
                let (ep, _) = realize_dag_plan(&plan, 1, 1, Vec::new());
                assert!(audit_world_episode(&ep).ok);

                let mrep = verify_plan_minimality(&plan);
                assert!(mrep.exhaustive_checked, "small plan should run exhaustive 2^n");
                assert!(
                    mrep.exact_intervention_match,
                    "topo={} d={depth} dist={distractors}: {:?}",
                    topo.as_str(),
                    mrep
                );
                assert!(
                    mrep.single_init_minimal_subsets_count >= 1,
                    "expected valid exhaustive minimal subset analysis: {mrep:?}"
                );
                if distractors > 0 {
                    let pq0 = &ep.per_query_reasoning_metrics()[0];
                    assert!(pq0.query_irrelevant_events >= distractors as u32);
                }
            }
        }
    }
}

#[test]
fn parametric_curriculum_mix_and_strict_eval_isolation() {
    for mode in [EpisodeSplitMode::GroupRandom, EpisodeSplitMode::CompoundOod] {
        let spec = CurriculumSpec {
            seed: 4242,
            shard_id: 0,
            count: 200,
            target_depth_min: 2,
            target_depth_max: 16,
            topologies: Vec::new(),
            distractor_count: 2,
            mix: CurriculumMixRatios {
                targeted_ratio: 0.60,
                exploration_ratio: 0.20,
                replay_ratio: 0.20,
            },
            failure_buckets: vec![
                FailureBucket {
                    bucket_id: "d8_fj".to_owned(),
                    target_depth: Some(8),
                    topology: Some(TopologyKind::ForkJoin),
                    required_phenomena: vec![PhenomenonTag::StateRelaySwap],
                    fail_rate: 0.85,
                    prev_fail_rate: Some(0.95),
                    learning_progress: None,
                    forgetting_rate: None,
                    sample_count: 25,
                    frozen_on_orig_rate: 0.45,
                },
                FailureBucket {
                    bucket_id: "d16_ne".to_owned(),
                    target_depth: Some(16),
                    topology: Some(TopologyKind::NestedEpistemic),
                    required_phenomena: vec![
                        PhenomenonTag::AsymmetricObserver,
                        PhenomenonTag::NestedBelief,
                    ],
                    fail_rate: 0.90,
                    prev_fail_rate: None,
                    learning_progress: None,
                    forgetting_rate: None,
                    sample_count: 10,
                    frozen_on_orig_rate: 0.10,
                },
            ],
            replay_buckets: Vec::new(),
            include_contrasts: true,
            split_mode: mode,
            ..CurriculumSpec::default()
        };
        let (eps, rep) = generate_curriculum_episodes(&spec);
        assert_eq!(eps.len(), 200);
        assert_eq!(rep.audit_failed, 0);
        assert!(rep.targeted_episodes >= 100);
        assert!(rep.exploration_episodes >= 30);
        assert!(rep.replay_episodes >= 30);
        assert!(rep.unique_ordered_strategies >= rep.unique_solution_strategies);

        let mut seen_groups = BTreeSet::new();
        for ep in &eps {
            let sig = ep.compound_signature();
            assert!(
                allows_episode_split(PackSplit::Train, ep.episode_group_id, sig, mode),
                "eval episode leaked into curriculum under {mode:?}!"
            );
            seen_groups.insert(ep.episode_group_id);
        }
        assert!(seen_groups.len() >= 100);
    }
}

#[test]
fn ordered_strategy_exceeds_coarse_strategy_on_controlled_depths() {
    let spec = CurriculumSpec {
        seed: 555,
        count: 150,
        target_depth_min: 2,
        target_depth_max: 16,
        distractor_count: 0,
        mix: CurriculumMixRatios {
            targeted_ratio: 0.0,
            exploration_ratio: 1.0,
            replay_ratio: 0.0,
        },
        include_contrasts: false,
        ..CurriculumSpec::default()
    };
    let (_, rep) = generate_curriculum_episodes(&spec);
    assert!(
        rep.unique_ordered_strategies > rep.unique_solution_strategies,
        "expected ordered_strategy ({}) > solution_strategy ({})",
        rep.unique_ordered_strategies,
        rep.unique_solution_strategies
    );
}

#[test]
fn conditional_gate_100pct_exhaustive_single_and_universal_minimality() {
    for &distractors in &[0usize, 2usize] {
        for &depth in &[2usize, 4, 6] {
            let mut rng = SplitMix64::from_coords(7777, depth as u32, distractors as u64, 1);
            let (grp, plan) = build_dag_first_world_group(
                TopologyKind::ConditionalGate,
                depth,
                distractors,
                &[],
                true,
                100,
                200,
                &mut rng,
            );
            assert_eq!(grp.len(), 2, "expected root + counterfactual sibling");
            for ep in &grp {
                assert!(
                    audit_world_episode(ep).ok,
                    "conditional gate audit failed: {:?}",
                    audit_world_episode(ep).errors
                );
            }
            assert_ne!(
                grp[0].queries[0].expected_answer,
                grp[1].queries[0].expected_answer,
                "counterfactual precondition flip must flip final gate level"
            );
            let mrep = verify_plan_minimality(&plan);
            assert_eq!(mrep.generation_depth, depth);
            assert_eq!(mrep.dependency_depth, depth as u32);
            assert!(mrep.exact_intervention_match);
            assert!(mrep.exhaustive_checked);
            assert!(
                mrep.single_init_closure_exact_minimal && mrep.single_init_minimal_subsets_count == 1,
                "d={depth} dist={distractors}: {mrep:?}"
            );
            assert!(
                mrep.universal_transform_closure_exact_minimal && mrep.universal_transform_minimal_subsets_count == 1,
                "d={depth} dist={distractors}: {mrep:?}"
            );
        }
    }
    for &depth in &[8usize, 16, 32] {
        let mut rng = SplitMix64::from_coords(8888, depth as u32, 0, 1);
        let plan = build_dag_sim_plan(TopologyKind::ConditionalGate, depth, 2, &[], &mut rng);
        let mrep = verify_plan_minimality(&plan);
        assert_eq!(mrep.dependency_depth, depth as u32);
        assert!(mrep.exact_intervention_match);
    }
}

#[test]
fn learning_progress_and_forgetting_separated_in_curriculum() {
    let improving = FailureBucket {
        bucket_id: "improving_d8".to_owned(),
        target_depth: Some(8),
        topology: Some(TopologyKind::ConditionalGate),
        required_phenomena: Vec::new(),
        fail_rate: 0.60,
        prev_fail_rate: Some(0.90),
        learning_progress: None,
        forgetting_rate: None,
        sample_count: 50,
        frozen_on_orig_rate: 0.0,
    };
    let regressing = FailureBucket {
        bucket_id: "forgetting_d4".to_owned(),
        target_depth: Some(4),
        topology: Some(TopologyKind::ConditionalGate),
        required_phenomena: Vec::new(),
        fail_rate: 0.45,
        prev_fail_rate: Some(0.10),
        learning_progress: None,
        forgetting_rate: None,
        sample_count: 50,
        frozen_on_orig_rate: 0.0,
    };
    assert!((improving.learning_progress_signal() - 0.30).abs() < 1e-6);
    assert!(improving.forgetting_signal().abs() < 1e-6);
    assert!(regressing.learning_progress_signal().abs() < 1e-6);
    assert!((regressing.forgetting_signal() - 0.35).abs() < 1e-6);
    assert!(regressing.replay_priority_score() > improving.replay_priority_score());

    let spec = CurriculumSpec {
        seed: 123,
        count: 100,
        mix: CurriculumMixRatios {
            targeted_ratio: 0.60,
            exploration_ratio: 0.20,
            replay_ratio: 0.20,
        },
        failure_buckets: vec![improving, regressing],
        include_contrasts: false,
        ..CurriculumSpec::default()
    };
    let (_eps, rep) = generate_curriculum_episodes(&spec);
    assert_eq!(rep.audit_failed, 0);
    assert!(
        rep.replay_from_forgetting_episodes > 0,
        "expected regressing bucket to automatically populate replay arm: {}",
        rep.to_json_string()
    );
}

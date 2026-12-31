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
            assert_eq!(mrep.critical_path_depth, depth as u32);
            assert_eq!(mrep.total_work, mrep.closure_steps.len());
            assert!(mrep.parallel_width >= 1);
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
            assert_eq!(mrep.single_init_min_subset_size, mrep.total_work);
            assert_eq!(mrep.universal_transform_min_subset_size, mrep.total_work);
        }
    }
    for &depth in &[8usize, 16, 32] {
        let mut rng = SplitMix64::from_coords(8888, depth as u32, 0, 1);
        let plan = build_dag_sim_plan(TopologyKind::ConditionalGate, depth, 2, &[], &mut rng);
        let mrep = verify_plan_minimality(&plan);
        assert_eq!(mrep.critical_path_depth, depth as u32);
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
    assert_eq!(
        rep.by_bucket_targeted.values().sum::<usize>(),
        rep.targeted_episodes
    );
    assert_eq!(
        rep.by_bucket_replay.values().sum::<usize>(),
        rep.replay_episodes
    );
    assert!(rep.max_single_bucket_share > 0.0 && rep.max_single_bucket_share <= 1.0);
}

#[test]
fn hardening_edge_cases_nan_bounds_truthful_tags_and_determinism() {
    use lexq_core::episode_bin::write_lxep_shard;
    use lexq_gen::episode_gen::{EpisodeGenConfig, generate_episode_batch_parallel};

    // 1. NaN / Inf / negative mix & bucket signals must never panic or poison reports
    let nan_spec = CurriculumSpec {
        seed: 9,
        count: 20,
        mix: CurriculumMixRatios {
            targeted_ratio: f64::NAN,
            exploration_ratio: f64::INFINITY,
            replay_ratio: -1.0,
        },
        failure_buckets: vec![FailureBucket {
            bucket_id: "nan_b".to_owned(),
            target_depth: Some(4),
            topology: Some(TopologyKind::ConditionalGate),
            required_phenomena: vec![PhenomenonTag::BitemporalCorrection],
            fail_rate: f64::NAN,
            prev_fail_rate: Some(f64::NEG_INFINITY),
            learning_progress: Some(f64::NAN),
            forgetting_rate: Some(f64::INFINITY),
            sample_count: 0,
            frozen_on_orig_rate: f64::NAN,
        }],
        include_contrasts: false,
        ..CurriculumSpec::default()
    };
    let (nan_eps, nan_rep) = generate_curriculum_episodes(&nan_spec);
    assert_eq!(nan_eps.len(), 20);
    assert_eq!(nan_rep.audit_failed, 0);
    assert!(nan_rep.max_single_bucket_share.is_finite());

    // 2. count=0 returns cleanly
    let zero_spec = CurriculumSpec {
        count: 0,
        ..CurriculumSpec::default()
    };
    let (z_eps, z_rep) = generate_curriculum_episodes(&zero_spec);
    assert!(z_eps.is_empty());
    assert_eq!(z_rep.total_episodes, 0);

    // 3. Truthful ConditionalGate tags (never emit unrealized bitemporal/source_claim tags)
    let mut rng = SplitMix64::from_coords(77, 1, 2, 3);
    let (cg_grp, _) = build_dag_first_world_group(
        TopologyKind::ConditionalGate,
        4,
        2,
        &[PhenomenonTag::BitemporalCorrection, PhenomenonTag::SourceClaim],
        false,
        50,
        60,
        &mut rng,
    );
    assert!(!cg_grp[0].compound_tags.iter().any(|t| t == "bitemporal_correction"));
    assert!(!cg_grp[0].compound_tags.iter().any(|t| t == "source_claim"));

    // 4. Boundary depths (1 and 48) + heavy distractors across all 6 topologies
    for &topo in &TopologyKind::ALL {
        for &(d, dist) in &[(1usize, 0usize), (48usize, 10usize)] {
            let mut brng = SplitMix64::from_coords(333, d as u32, dist as u64, topo as u32);
            let (grp, _) =
                build_dag_first_world_group(topo, d, dist, &[], false, 100, 200, &mut brng);
            let ep = &grp[0];
            assert!(
                audit_world_episode(ep).ok,
                "boundary topo={} d={d} dist={dist} failed audit: {:?}",
                topo.as_str(),
                audit_world_episode(ep).errors
            );
            assert_eq!(ep.per_query_reasoning_metrics()[0].query_causal_depth, d as u32);
        }
    }

    // 5. view_mask parsing from JSON
    let masked_spec = CurriculumSpec::from_json_bytes(
        br#"{"seed":5,"count":4,"view_mask":"surfaces_only","target_depth_min":2,"target_depth_max":2}"#,
    )
    .expect("valid view_mask JSON");
    let (m_eps, m_rep) = generate_curriculum_episodes(&masked_spec);
    assert_eq!(m_eps.len(), 4);
    assert_eq!(m_rep.audit_failed, 0);
    assert!(m_eps.iter().all(|e| e.facts.is_empty() && e.events.is_empty() && !e.surfaces.is_empty()));
    assert!(CurriculumSpec::from_json_bytes(br#"{"view_mask":"bogus"}"#).is_err());

    // 6. Curriculum determinism & Rayon thread-count invariance
    let det_spec = CurriculumSpec {
        seed: 2026,
        count: 60,
        target_depth_min: 2,
        target_depth_max: 8,
        distractor_count: 2,
        ..CurriculumSpec::default()
    };
    let (d1, _) = generate_curriculum_episodes(&det_spec);
    let (d2, _) = generate_curriculum_episodes(&det_spec);
    assert_eq!(write_lxep_shard(&d1), write_lxep_shard(&d2));

    let ep_cfg = EpisodeGenConfig {
        seed: 2026,
        count: 100,
        ..EpisodeGenConfig::default()
    };
    let p1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let p4 = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let b1 = p1.install(|| generate_episode_batch_parallel(&ep_cfg, false, None, None));
    let b4 = p4.install(|| generate_episode_batch_parallel(&ep_cfg, false, None, None));
    assert_eq!(write_lxep_shard(&b1), write_lxep_shard(&b4));
}

#[test]
fn counterfactual_siblings_never_share_surface_text_with_root() {
    use lexq_core::episode::ContrastKind;
    use lexq_core::types::Lang;
    use lexq_gen::curriculum::{
        SyntacticStyle, VarianceControls, build_dag_first_world_group_with_variance,
    };

    for &topo in &TopologyKind::ALL {
        for &ck in &[
            ContrastKind::PolarityFlip,
            ContrastKind::ModalityFlip,
            ContrastKind::RoleSwap,
        ] {
            for &style in &SyntacticStyle::ALL {
                let mut rng = SplitMix64::from_coords(4242, topo as u32, ck as u64, style as u32);
                let var = VarianceControls {
                    syntactic_styles: vec![style],
                    lexical_verb_diversity: true,
                    epistemic_rate: 0.0,
                    counterfactual_rate: 1.0,
                    counterfactual_kinds: vec![ck],
                    ..VarianceControls::default()
                };
                let (grp, _) = build_dag_first_world_group_with_variance(
                    topo,
                    4,
                    1,
                    &[],
                    &var,
                    1001,
                    2001,
                    &mut rng,
                );
                assert_eq!(
                    grp.len(),
                    2,
                    "expected root + counterfactual sibling for topo={} ck={:?} style={:?}",
                    topo.as_str(),
                    ck,
                    style
                );
                for ep in &grp {
                    let audit = audit_world_episode(ep);
                    assert!(
                        audit.ok,
                        "audit failed for topo={} ck={:?} style={:?}: {:?}",
                        topo.as_str(),
                        ck,
                        style,
                        audit.errors
                    );
                }
                let r_en = grp[0].surfaces.iter().find(|s| s.lang == Lang::En).unwrap();
                let s_en = grp[1].surfaces.iter().find(|s| s.lang == Lang::En).unwrap();
                let r_tr = grp[0].surfaces.iter().find(|s| s.lang == Lang::Tr).unwrap();
                let s_tr = grp[1].surfaces.iter().find(|s| s.lang == Lang::Tr).unwrap();
                assert_ne!(
                    r_en.text, s_en.text,
                    "EN surface identical for counterfactual sibling: topo={} ck={:?} style={:?}",
                    topo.as_str(),
                    ck,
                    style
                );
                assert_ne!(
                    r_tr.text, s_tr.text,
                    "TR surface identical for counterfactual sibling: topo={} ck={:?} style={:?}",
                    topo.as_str(),
                    ck,
                    style
                );
            }
        }
    }
}

#[test]
fn visibility_agents_json_uses_ids_key_and_roundtrips() {
    use lexq_core::episode::WorldEpisode;
    use lexq_gen::curriculum::{VarianceControls, build_dag_first_world_group_with_variance};

    let mut rng = SplitMix64::from_coords(999, 1, 2, 3);
    let var = VarianceControls {
        epistemic_rate: 1.0,
        allow_asymmetric_visibility: true,
        counterfactual_rate: 0.0,
        ..VarianceControls::default()
    };
    for topo in [TopologyKind::NestedEpistemic, TopologyKind::LinearChain] {
        let (grp, _) =
            build_dag_first_world_group_with_variance(topo, 4, 0, &[], &var, 11, 22, &mut rng);
        let line = grp[0].to_jsonl_line();
        assert!(
            line.contains("\"visibility\":{\"kind\":\"agents\",\"ids\":["),
            "expected visibility.ids wire key for {}: {line}",
            topo.as_str()
        );
        assert!(
            !line.contains("\"entity_ids\""),
            "legacy/wrong entity_ids key must not appear"
        );
        let rt = WorldEpisode::from_jsonl_line(&line).expect("JSONL round-trip must succeed");
        assert_eq!(rt, grp[0]);
    }
}

#[test]
fn orthogonal_stage2d_variance_axes_independent_control() {
    use lexq_core::episode::ContrastKind;
    use lexq_core::types::Lang;
    use lexq_gen::curriculum::{SyntacticStyle, VarianceControls};

    // Axis 1 only: syntactic + lexical + paraphrase sibling (epistemic=0, counterfactual=0)
    let syn_spec = CurriculumSpec {
        seed: 707,
        count: 80,
        topologies: vec![TopologyKind::LinearChain],
        target_depth_min: 3,
        target_depth_max: 4,
        include_contrasts: true,
        variance: VarianceControls {
            syntactic_styles: SyntacticStyle::ALL.to_vec(),
            lexical_verb_diversity: true,
            emit_paraphrase_sibling: true,
            epistemic_rate: 0.0,
            counterfactual_rate: 0.0,
            ..VarianceControls::default()
        },
        ..CurriculumSpec::default()
    };
    let (syn_eps, syn_rep) = generate_curriculum_episodes(&syn_spec);
    assert_eq!(syn_rep.audit_failed, 0);
    assert_eq!(syn_rep.counterfactual_siblings, 0);
    assert!(syn_rep.paraphrase_siblings > 0);
    assert_eq!(syn_rep.private_visibility_events, 0);
    assert_eq!(syn_rep.by_syntactic_style.len(), 6);
    // Verify paraphrase sibling preserves gold answer while changing EN/TR text
    let by_id: std::collections::BTreeMap<u64, &_> =
        syn_eps.iter().map(|e| (e.episode_id, e)).collect();
    for ep in &syn_eps {
        for link in &ep.contrasts {
            if link.kind == ContrastKind::Paraphrase
                && link.preserves_meaning
                && let Some(other) = by_id.get(&link.target_episode_id)
            {
                assert_eq!(ep.queries[0].expected_answer, other.queries[0].expected_answer);
                let a_en = ep.surfaces.iter().find(|s| s.lang == Lang::En).unwrap();
                let b_en = other.surfaces.iter().find(|s| s.lang == Lang::En).unwrap();
                assert_ne!(a_en.text, b_en.text);
            }
        }
    }

    // Axis 2 only: epistemic (canonical syntax, counterfactual=0)
    let ep_spec = CurriculumSpec {
        seed: 708,
        count: 40,
        topologies: vec![TopologyKind::LinearChain],
        target_depth_min: 3,
        target_depth_max: 4,
        variance: VarianceControls {
            syntactic_styles: vec![SyntacticStyle::Canonical],
            epistemic_rate: 1.0,
            allow_asymmetric_visibility: true,
            counterfactual_rate: 0.0,
            ..VarianceControls::default()
        },
        ..CurriculumSpec::default()
    };
    let (_, ep_rep) = generate_curriculum_episodes(&ep_spec);
    assert_eq!(ep_rep.audit_failed, 0);
    assert_eq!(ep_rep.counterfactual_siblings, 0);
    assert!(ep_rep.private_visibility_events > 0);
    assert_eq!(ep_rep.by_syntactic_style.len(), 1);
    assert!(ep_rep.by_syntactic_style.contains_key("active"));

    // Axis 3 only: counterfactuals (canonical syntax, epistemic=0)
    let cf_spec = CurriculumSpec {
        seed: 709,
        count: 60,
        topologies: vec![TopologyKind::LinearChain],
        target_depth_min: 3,
        target_depth_max: 4,
        variance: VarianceControls {
            syntactic_styles: vec![SyntacticStyle::Canonical],
            epistemic_rate: 0.0,
            counterfactual_rate: 1.0,
            counterfactual_kinds: vec![
                ContrastKind::PolarityFlip,
                ContrastKind::ModalityFlip,
                ContrastKind::RoleSwap,
            ],
            ..VarianceControls::default()
        },
        ..CurriculumSpec::default()
    };
    let (cf_eps, cf_rep) = generate_curriculum_episodes(&cf_spec);
    assert_eq!(cf_rep.audit_failed, 0);
    assert!(cf_rep.counterfactual_siblings > 0);
    assert_eq!(cf_rep.private_visibility_events, 0);
    assert_eq!(cf_rep.by_syntactic_style.len(), 1);
    let cf_by_id: std::collections::BTreeMap<u64, &_> =
        cf_eps.iter().map(|e| (e.episode_id, e)).collect();
    for ep in &cf_eps {
        for link in &ep.contrasts {
            if !link.preserves_meaning
                && let Some(other) = cf_by_id.get(&link.target_episode_id)
            {
                let a_en = ep.surfaces.iter().find(|s| s.lang == Lang::En).unwrap();
                let b_en = other.surfaces.iter().find(|s| s.lang == Lang::En).unwrap();
                let a_tr = ep.surfaces.iter().find(|s| s.lang == Lang::Tr).unwrap();
                let b_tr = other.surfaces.iter().find(|s| s.lang == Lang::Tr).unwrap();
                assert_ne!(a_en.text, b_en.text);
                assert_ne!(a_tr.text, b_tr.text);
            }
        }
    }
}

#[test]
fn role_swap_preserves_asymmetric_visibility_and_changes_outcome() {
    use lexq_core::episode::{ContrastKind, SemanticValue, VisibilitySpec};
    use lexq_gen::curriculum::{VarianceControls, build_dag_first_world_group_with_variance};

    for &topo in &TopologyKind::ALL {
        for trial in 0..8u64 {
            let mut rng = SplitMix64::from_coords(1234, topo as u32, trial, 9);
            let var = VarianceControls {
                epistemic_rate: 1.0,
                allow_asymmetric_visibility: true,
                counterfactual_rate: 1.0,
                counterfactual_kinds: vec![ContrastKind::RoleSwap],
                ..VarianceControls::default()
            };
            let (grp, _) = build_dag_first_world_group_with_variance(
                topo, 4, 1, &[], &var, 500 + trial, 900 + trial, &mut rng,
            );
            assert_eq!(grp.len(), 2, "topo={} trial={trial}", topo.as_str());
            assert_ne!(
                grp[0].queries[0].expected_answer,
                grp[1].queries[0].expected_answer,
                "RoleSwap must change primary outcome for topo={} trial={trial}",
                topo.as_str()
            );
            for ev in &grp[1].events {
                if ev.relation == "swap"
                    && let VisibilitySpec::Agents(ids) = &ev.visibility
                {
                    let ua = ev
                        .roles
                        .iter()
                        .find(|(k, _)| k == "agent_a")
                        .and_then(|(_, v)| match v {
                            SemanticValue::Entity(id) => Some(*id),
                            _ => None,
                        })
                        .unwrap();
                    let ub = ev
                        .roles
                        .iter()
                        .find(|(k, _)| k == "agent_b")
                        .and_then(|(_, v)| match v {
                            SemanticValue::Entity(id) => Some(*id),
                            _ => None,
                        })
                        .unwrap();
                    assert!(
                        ids.len() == 2 && ids.contains(&ua) && ids.contains(&ub),
                        "visibility.ids {ids:?} != swap participants ({ua}, {ub}) on {}",
                        topo.as_str()
                    );
                }
            }
        }
    }
}

#[test]
fn variance_axes_decoupled_rng_and_exact_word_boundary_spans() {
    use lexq_core::episode::{MentionKind, SpanTarget};
    use lexq_core::types::Lang;
    use lexq_gen::curriculum::{SyntacticStyle, VarianceControls};

    // 1. Decoupled RNG: changing pronoun_coref_rate must NOT alter events/facts/queries for same seed.
    let base = CurriculumSpec {
        seed: 777,
        count: 40,
        topologies: vec![TopologyKind::LinearChain],
        target_depth_min: 4,
        target_depth_max: 4,
        distractor_count: 1,
        mix: CurriculumMixRatios {
            targeted_ratio: 0.0,
            exploration_ratio: 1.0,
            replay_ratio: 0.0,
        },
        variance: VarianceControls {
            syntactic_styles: vec![SyntacticStyle::Canonical],
            pronoun_coref_rate: 0.0,
            epistemic_rate: 0.5,
            counterfactual_rate: 0.5,
            ..VarianceControls::default()
        },
        ..CurriculumSpec::default()
    };
    let mut changed = base.clone();
    changed.variance.pronoun_coref_rate = 0.5;
    let (eps_a, _) = generate_curriculum_episodes(&base);
    let (eps_b, _) = generate_curriculum_episodes(&changed);
    assert_eq!(eps_a.len(), eps_b.len());
    for (a, b) in eps_a.iter().zip(eps_b.iter()) {
        assert_eq!(a.events, b.events);
        assert_eq!(a.facts, b.facts);
        assert_eq!(a.queries, b.queries);
    }

    // 2. Exact word-boundary pronoun spans, no duplicate byte ranges, JoinTransfer "onu" != marker_obj.
    let span_spec = CurriculumSpec {
        seed: 888,
        count: 120,
        target_depth_min: 2,
        target_depth_max: 5,
        distractor_count: 1,
        mix: CurriculumMixRatios {
            targeted_ratio: 0.0,
            exploration_ratio: 1.0,
            replay_ratio: 0.0,
        },
        variance: VarianceControls {
            syntactic_styles: vec![SyntacticStyle::PronounCoref, SyntacticStyle::ProDrop],
            lexical_verb_diversity: true,
            counterfactual_rate: 0.0,
            ..VarianceControls::default()
        },
        ..CurriculumSpec::default()
    };
    let (s_eps, s_rep) = generate_curriculum_episodes(&span_spec);
    assert_eq!(s_rep.audit_failed, 0);
    let mut checked_join_onu = 0usize;
    for ep in &s_eps {
        let audit = audit_world_episode(ep);
        assert!(audit.ok, "{:?}", audit.errors);
        for surf in &ep.surfaces {
            let mut seen_ranges = BTreeSet::new();
            for sp in &surf.spans {
                if sp.mention_kind == MentionKind::Pronoun {
                    assert!(
                        seen_ranges.insert((sp.byte_start, sp.byte_end)),
                        "duplicate pronoun span range in {}: {:?}",
                        surf.lang.as_str(),
                        sp
                    );
                    let prev_a = surf.text[..sp.byte_start]
                        .chars()
                        .next_back()
                        .is_some_and(char::is_alphabetic);
                    let next_a = surf.text[sp.byte_end..]
                        .chars()
                        .next()
                        .is_some_and(char::is_alphabetic);
                    assert!(
                        !prev_a && !next_a,
                        "mid-word pronoun span {:?} in {:?}",
                        &surf.text[sp.byte_start..sp.byte_end],
                        surf.text
                    );
                    if surf.lang == Lang::Tr
                        && &surf.text[sp.byte_start..sp.byte_end] == "onu"
                        && ep.compound_tags.iter().any(|t| t == "fork_join" || t == "branching_tree")
                        && let SpanTarget::Entity(eid) = sp.target
                    {
                        let obj_base = ep.entities.iter().filter(|e| e.kind == "person").count() as u32;
                        assert_ne!(
                            eid,
                            obj_base + 1,
                            "JoinTransfer TR 'onu' must point to transferred item, not marker_obj"
                        );
                        checked_join_onu += 1;
                    }
                }
            }
        }
    }
    assert!(checked_join_onu > 0, "expected JoinTransfer TR 'onu' spans checked");
}

#[test]
fn order_permutation_bow_invariant_and_equifinal_same_answer_minimal_pairs() {
    use std::collections::BTreeMap;
    use lexq_core::types::Lang;
    use lexq_gen::curriculum::{SyntacticStyle, VarianceControls};

    let bow = |text: &str| -> BTreeMap<String, usize> {
        let mut m = BTreeMap::new();
        for tok in text.split(|c: char| !c.is_alphanumeric()).filter(|s| !s.is_empty()) {
            *m.entry(tok.to_lowercase()).or_default() += 1;
        }
        m
    };

    let spec = CurriculumSpec {
        seed: 2029,
        count: 160,
        target_depth_min: 3,
        target_depth_max: 6,
        distractor_count: 1,
        mix: CurriculumMixRatios {
            targeted_ratio: 0.0,
            exploration_ratio: 1.0,
            replay_ratio: 0.0,
        },
        variance: VarianceControls {
            syntactic_styles: SyntacticStyle::ALL.to_vec(),
            lexical_verb_diversity: true,
            counterfactual_rate: 0.0,
            emit_order_permutation_sibling: true,
            emit_equifinal_sibling: true,
            ..VarianceControls::default()
        },
        ..CurriculumSpec::default()
    };
    let (eps, rep) = generate_curriculum_episodes(&spec);
    assert_eq!(rep.audit_failed, 0);
    assert!(rep.order_permutation_siblings > 0);
    assert!(rep.equifinal_siblings > 0);

    let by_id: BTreeMap<u64, &_> = eps.iter().map(|e| (e.episode_id, e)).collect();
    let mut ord_ok = 0usize;
    let mut eq_ok = 0usize;
    for ep in &eps {
        for link in &ep.contrasts {
            let Some(other) = by_id.get(&link.target_episode_id) else {
                continue;
            };
            if link.changed_axes.iter().any(|a| a == "bow_invariant") {
                assert_ne!(
                    ep.queries[0].expected_answer, other.queries[0].expected_answer,
                    "order-permutation pair must have different outcome"
                );
                for lang in [Lang::En, Lang::Tr] {
                    let t1 = ep.surfaces.iter().find(|s| s.lang == lang).unwrap();
                    let t2 = other.surfaces.iter().find(|s| s.lang == lang).unwrap();
                    assert_ne!(t1.text, t2.text);
                    assert_eq!(
                        bow(&t1.text),
                        bow(&t2.text),
                        "order-permutation pair must have identical {lang:?} BoW!\nA: {}\nB: {}",
                        t1.text,
                        t2.text
                    );
                }
                ord_ok += 1;
            } else if link.changed_axes.iter().any(|a| a == "equifinal_same_answer") {
                assert_eq!(
                    ep.queries[0].expected_answer, other.queries[0].expected_answer,
                    "equifinal pair must share identical q_primary answer"
                );
                let m1 = ep.queries.iter().find(|q| q.query_id == "q_mid_state").unwrap();
                let m2 = other.queries.iter().find(|q| q.query_id == "q_mid_state").unwrap();
                assert_ne!(
                    m1.expected_answer, m2.expected_answer,
                    "equifinal pair must differ on intermediate q_mid_state"
                );
                eq_ok += 1;
            }
        }
    }
    assert!(ord_ok > 0 && eq_ok > 0);
}

#[test]
fn turkish_morphology_zero_hardcoded_errors_and_no_dangling_links_on_truncation() {
    use lexq_core::types::Lang;
    use lexq_gen::curriculum::{SyntacticStyle, VarianceControls};

    // Truncation test: 4-5 episode groups packed into count=10 must leave 0 dangling links.
    let trunc_spec = CurriculumSpec {
        seed: 100,
        count: 10,
        target_depth_min: 3,
        target_depth_max: 3,
        distractor_count: 2,
        variance: VarianceControls {
            syntactic_styles: SyntacticStyle::ALL.to_vec(),
            lexical_verb_diversity: true,
            emit_paraphrase_sibling: true,
            counterfactual_rate: 1.0,
            emit_order_permutation_sibling: true,
            emit_equifinal_sibling: true,
            ..VarianceControls::default()
        },
        ..CurriculumSpec::default()
    };
    let (t_eps, t_rep) = generate_curriculum_episodes(&trunc_spec);
    assert_eq!(t_eps.len(), 10);
    assert_eq!(t_rep.audit_failed, 0);
    let ids: BTreeSet<u64> = t_eps.iter().map(|e| e.episode_id).collect();
    for ep in &t_eps {
        for c in &ep.contrasts {
            assert!(
                ids.contains(&c.target_episode_id),
                "dangling ContrastLink {} -> {}",
                ep.episode_id,
                c.target_episode_id
            );
        }
        let tr = &ep.surfaces.iter().find(|s| s.lang == Lang::Tr).unwrap().text;
        assert!(
            !tr.contains("'ı ")
                && !tr.contains("'ı.")
                && !tr.contains("Ahmet'nin")
                && !tr.contains("Can'e")
                && !tr.contains("Kaan'e"),
            "broken Turkish suffix found: {tr}"
        );
    }
}

#[test]
fn conditional_gate_no_magic_99_and_balanced_realistic_levels() {
    use lexq_gen::curriculum::VarianceControls;

    let spec = CurriculumSpec {
        seed: 3141,
        count: 100,
        topologies: vec![TopologyKind::ConditionalGate],
        target_depth_min: 2,
        target_depth_max: 8,
        distractor_count: 2,
        mix: CurriculumMixRatios {
            targeted_ratio: 0.0,
            exploration_ratio: 1.0,
            replay_ratio: 0.0,
        },
        variance: VarianceControls {
            lexical_verb_diversity: true,
            counterfactual_rate: 1.0,
            ..VarianceControls::default()
        },
        ..CurriculumSpec::default()
    };
    let (eps, rep) = generate_curriculum_episodes(&spec);
    assert_eq!(rep.audit_failed, 0);
    for ep in &eps {
        for s in &ep.surfaces {
            assert!(
                !s.text.contains("level 99") && !s.text.contains("seviye 99"),
                "magic 99 sentinel leaked into ConditionalGate: {}",
                s.text
            );
        }
    }
}

#[test]
fn all_11_fixes_grammar_cond_join_roles_mid_state_tr_antirecency_and_coverage() {
    use std::collections::BTreeMap;
    use lexq_core::types::Lang;
    use lexq_gen::curriculum::{SyntacticStyle, VarianceControls};

    // 1. Grammar checks (EN inverted, TR passive/inverted hypothetical, TR pro_drop reciprocal)
    // + 2. ConditionalGate cond_join explicit roles + 3. q_mid_state uniform across ALL group siblings
    // + 4. q_agent_belief / q_bitemporal / q_source_epistemic have question_tr & expected_answer
    let spec = CurriculumSpec {
        seed: 7070,
        count: 300,
        target_depth_min: 2,
        target_depth_max: 6,
        distractor_count: 1,
        mix: CurriculumMixRatios {
            targeted_ratio: 0.0,
            exploration_ratio: 1.0,
            replay_ratio: 0.0,
        },
        variance: VarianceControls {
            syntactic_styles: SyntacticStyle::ALL.to_vec(),
            lexical_verb_diversity: true,
            emit_paraphrase_sibling: true,
            epistemic_rate: 1.0,
            allow_asymmetric_visibility: true,
            allow_bitemporal_overlay: true,
            allow_source_claim_overlay: true,
            counterfactual_rate: 1.0,
            counterfactual_kinds: vec![
                lexq_core::episode::ContrastKind::PolarityFlip,
                lexq_core::episode::ContrastKind::ModalityFlip,
                lexq_core::episode::ContrastKind::RoleSwap,
            ],
            emit_order_permutation_sibling: true,
            emit_equifinal_sibling: true,
            anti_recency_tail_swaps: true,
            ..VarianceControls::default()
        },
        ..CurriculumSpec::default()
    };
    let (eps, rep) = generate_curriculum_episodes(&spec);
    assert_eq!(rep.audit_failed, 0);

    let mut by_grp: BTreeMap<u64, Vec<_>> = BTreeMap::new();
    for ep in &eps {
        by_grp.entry(ep.episode_group_id).or_default().push(ep);
        let en = &ep.surfaces.iter().find(|s| s.lang == Lang::En).unwrap().text;
        let tr = &ep.surfaces.iter().find(|s| s.lang == Lang::Tr).unwrap().text;
        assert!(
            !en.contains("were swapped the items") && !en.contains("were traded the items")
                && !en.contains("were exchanged the items") && !en.contains("were switched the items")
                && !en.contains("were bartered the items"),
            "ungrammatical EN inverted: {en}"
        );
        assert!(
            !en.contains("According to a report, At step"),
            "capitalized 'At step' after comma in EN reported evidentiality: {en}"
        );
        let en_s = ep.surfaces.iter().find(|s| s.lang == Lang::En).unwrap();
        if en_s.style_tags.iter().any(|t| t == "passive" || t == "inverted") {
            assert!(
                !tr.contains("takas edebilir")
                    && !tr.contains("değiş tokuş yapabilir")
                    && !tr.contains("karşılıklı değiştirebilir")
                    && !tr.contains("birbirine devredebilir")
                    && !tr.contains("karşılıklı aktarabilir"),
                "active hypothetical verb leaked into TR passive/inverted: {tr}"
            );
        }
        if en_s.style_tags.iter().any(|t| t == "pro_drop") {
            assert!(
                !tr.contains("onunla birbirine")
                    && !tr.contains("onunla karşılıklı")
                    && !tr.contains("onunla takas yap"),
                "unnatural verb leaked into TR pro_drop: {tr}"
            );
        }
        assert!(
            !tr.contains("Alice'nin") && !tr.contains("Grace'nin"),
            "orthographic silent-e suffix leaked into TR: {tr}"
        );
        for ev in &ep.events {
            if ev.relation == "cond_join" {
                let rnames: BTreeSet<&str> = ev.roles.iter().map(|(k, _)| k.as_str()).collect();
                assert!(rnames.contains("req_a") && rnames.contains("req_b") && rnames.contains("target_level"));
            }
        }
        for q in &ep.queries {
            assert!(q.question_tr.is_some(), "missing question_tr on {}", q.query_id);
            assert!(q.expected_answer.is_some(), "missing expected_answer on {}", q.query_id);
        }
    }

    // Check q_mid_state presence is strictly uniform across every episode in equifinal groups
    for grp in by_grp.values() {
        let any_mid = grp.iter().any(|e| e.queries.iter().any(|q| q.query_id == "q_mid_state"));
        if any_mid {
            for e in grp {
                assert!(
                    e.queries.iter().any(|q| q.query_id == "q_mid_state"),
                    "q_mid_state missing on sibling {} in equifinal group {}",
                    e.episode_id,
                    e.episode_group_id
                );
            }
        }
    }

    // 5. ConditionalGate roots-only (cf=0) must include BOTH level_0 and fired level_* outcomes
    let cg_roots_spec = CurriculumSpec {
        seed: 1234,
        count: 60,
        topologies: vec![TopologyKind::ConditionalGate],
        target_depth_min: 2,
        target_depth_max: 6,
        distractor_count: 1,
        variance: VarianceControls {
            counterfactual_rate: 0.0,
            ..VarianceControls::default()
        },
        ..CurriculumSpec::default()
    };
    let (cg_roots, _) = generate_curriculum_episodes(&cg_roots_spec);
    let has_zero = cg_roots.iter().any(|e| e.queries[0].expected_answer.as_deref() == Some("level_0"));
    let has_pos = cg_roots.iter().any(|e| e.queries[0].expected_answer.as_deref() != Some("level_0"));
    assert!(has_zero && has_pos, "cf=0 ConditionalGate must balance level_0 and fired levels!");

    // 6. All 6 topologies produce equifinal AND d==2 order_perm pairs
    for &topo in &TopologyKind::ALL {
        let mut eq_found = false;
        let mut ord_d2_found = false;
        for trial in 0..8u64 {
            let mut rng = SplitMix64::from_coords(9999, topo as u32, trial, 7);
            let var = VarianceControls {
                lexical_verb_diversity: true,
                counterfactual_rate: 0.0,
                emit_order_permutation_sibling: true,
                emit_equifinal_sibling: true,
                ..VarianceControls::default()
            };
            let (grp, _) = lexq_gen::curriculum::build_dag_first_world_group_with_variance(
                topo, 2, 0, &[], &var, 100 + trial, 200 + trial, &mut rng,
            );
            for ep in &grp {
                if ep.contrasts.iter().any(|c| c.changed_axes.iter().any(|a| a == "equifinal_same_answer")) {
                    eq_found = true;
                }
                if ep.contrasts.iter().any(|c| c.changed_axes.iter().any(|a| a == "bow_invariant")) {
                    ord_d2_found = true;
                }
            }
        }
        assert!(eq_found, "expected equifinal sibling on {}", topo.as_str());
        assert!(ord_d2_found, "expected d==2 order_perm sibling on {}", topo.as_str());
    }

    // 7. Calibrated anti_recency_tail_swaps equilibrium (no positive AND no inverse recency shortcut)
    let ar_spec = CurriculumSpec {
        seed: 9003,
        count: 400,
        topologies: vec![
            TopologyKind::LinearChain,
            TopologyKind::CycleReturn,
            TopologyKind::NestedEpistemic,
        ],
        target_depth_min: 2,
        target_depth_max: 6,
        distractor_count: 0,
        mix: lexq_gen::curriculum::CurriculumMixRatios {
            targeted_ratio: 0.0,
            exploration_ratio: 1.0,
            replay_ratio: 0.0,
        },
        variance: VarianceControls {
            counterfactual_rate: 0.0,
            anti_recency_tail_swaps: true,
            ..VarianceControls::default()
        },
        ..CurriculumSpec::default()
    };
    let (ar_eps, ar_rep) = generate_curriculum_episodes(&ar_spec);
    assert_eq!(ar_rep.audit_failed, 0);
    let mut ar_hits = 0usize;
    let mut ar_tot = 0usize;
    let mut ar_elim_ok = 0usize;
    let mut ar_elim_tot = 0usize;
    for ep in &ar_eps {
        let Some(last_sw) = ep
            .events
            .iter()
            .rev()
            .find(|ev| ev.relation == "swap" && ev.commits_world_state)
        else {
            continue;
        };
        let ua = match last_sw.roles.iter().find(|(k, _)| k == "agent_a").map(|(_, v)| v) {
            Some(lexq_core::episode::SemanticValue::Entity(id)) => *id,
            _ => continue,
        };
        let ub = match last_sw.roles.iter().find(|(k, _)| k == "agent_b").map(|(_, v)| v) {
            Some(lexq_core::episode::SemanticValue::Entity(id)) => *id,
            _ => continue,
        };
        let ans = ep.queries[0].expected_answer.as_deref().unwrap_or("");
        let in_last = ep
            .entities
            .iter()
            .any(|en| (en.id == ua || en.id == ub) && en.canonical == ans);
        if in_last {
            ar_hits += 1;
        }
        ar_tot += 1;
        // Inverse-recency classifier: eliminate last-swap actors and pick uniformly among remaining
        let rem: Vec<&str> = ep
            .entities
            .iter()
            .filter(|en| en.kind == "person" && en.id != ua && en.id != ub)
            .map(|en| en.canonical.as_str())
            .collect();
        if !rem.is_empty() {
            let pick = rem[ep.episode_id as usize % rem.len()];
            if pick == ans {
                ar_elim_ok += 1;
            }
            ar_elim_tot += 1;
        }
    }
    let last_rate = (ar_hits as f64) / (ar_tot.max(1) as f64);
    let elim_acc = (ar_elim_ok as f64) / (ar_elim_tot.max(1) as f64);
    assert!(
        (0.35..=0.65).contains(&last_rate),
        "anti_recency last-swap rate drifted out of equilibrium: {last_rate:.4}"
    );
    assert!(
        elim_acc <= 0.38,
        "anti_recency inverse-recency elim_last_acc too high: {elim_acc:.4}"
    );
}

#[test]
fn stage2d_v2_opening_multiword_query_and_explicit_distractor_controls() {
    use std::collections::BTreeMap;
    use lexq_core::episode::{SpanTarget, TimePoint};
    use lexq_core::types::Lang;
    use lexq_gen::curriculum::{SyntacticStyle, VarianceControls};

    // 1. Opening diversity + explicit step=0 Fact spans + multiword entities + query paraphrases
    let v2_spec = CurriculumSpec {
        seed: 2028,
        count: 160,
        target_depth_min: 2,
        target_depth_max: 6,
        distractor_count: 2,
        mix: lexq_gen::curriculum::CurriculumMixRatios {
            targeted_ratio: 0.0,
            exploration_ratio: 1.0,
            replay_ratio: 0.0,
        },
        variance: VarianceControls {
            syntactic_styles: SyntacticStyle::ALL.to_vec(),
            lexical_verb_diversity: true,
            opening_style_diversity: true,
            multiword_entity_rate: 0.45,
            query_paraphrase_diversity: true,
            epistemic_rate: 0.5,
            allow_asymmetric_visibility: true,
            bitemporal_note_rate: Some(0.25),
            external_report_rate: Some(0.25),
            evidential_prefix_rate: Some(0.30),
            counterfactual_rate: 1.0,
            emit_paraphrase_sibling: true,
            emit_order_permutation_sibling: true,
            emit_equifinal_sibling: true,
            anti_recency_tail_swaps: true,
            ..VarianceControls::default()
        },
        ..CurriculumSpec::default()
    };
    let (eps, rep) = generate_curriculum_episodes(&v2_spec);
    assert_eq!(rep.audit_failed, 0);
    assert_eq!(eps.len(), 160);

    let mut openings_en = BTreeSet::new();
    let mut openings_tr = BTreeSet::new();
    let mut q_primary_en = BTreeSet::new();
    let mut q_primary_tr = BTreeSet::new();
    let mut q_mid_en = BTreeSet::new();
    let mut q_mid_tr = BTreeSet::new();
    let mut seen_titled_actor = false;
    let mut seen_dr_actor = false;
    let mut seen_obj_1w = false;
    let mut seen_obj_3w = false;

    for ep in &eps {
        for ent in &ep.entities {
            if ent.kind == "person" && ent.canonical.contains(' ') {
                seen_titled_actor = true;
                if ent.canonical.starts_with("Dr. ") {
                    seen_dr_actor = true;
                }
            }
            if ent.kind == "object" || ent.kind == "gate" {
                let wc = ent.canonical.split_whitespace().count();
                if wc == 1 {
                    seen_obj_1w = true;
                } else if wc == 3 {
                    seen_obj_3w = true;
                }
            }
        }
        // Every step=0 initial fact must have an exact verbatim SpanTarget::Fact span in EN and TR
        let init_fids: Vec<u32> = ep
            .facts
            .iter()
            .filter(|f| {
                f.bitemporal.revision_kind == lexq_core::episode::RevisionKind::Initial
                    && matches!(f.bitemporal.valid_from, Some(TimePoint::Step(0)))
                    && (f.predicate == "owner" || f.predicate == "gate_level")
            })
            .map(|f| f.id)
            .collect();
        for s in &ep.surfaces {
            let fact_spans: BTreeMap<u32, &str> = s
                .spans
                .iter()
                .filter_map(|sp| match sp.target {
                    SpanTarget::Fact(fid) => Some((fid, &s.text[sp.byte_start..sp.byte_end])),
                    _ => None,
                })
                .collect();
            for &fid in &init_fids {
                let txt = fact_spans.get(&fid).copied().expect("missing step=0 Fact span");
                assert!(txt.ends_with('.'), "init Fact span must be full sentence: {txt}");
                if s.lang == Lang::En {
                    openings_en.insert(txt.split_whitespace().take(3).collect::<Vec<_>>().join(" "));
                } else {
                    openings_tr.insert(txt.split_whitespace().next().unwrap_or("").to_owned());
                }
            }
            let ev_spans: BTreeSet<u32> = s
                .spans
                .iter()
                .filter_map(|sp| match sp.target {
                    SpanTarget::Event(eid) => Some(eid),
                    _ => None,
                })
                .collect();
            for ev in &ep.events {
                assert!(ev_spans.contains(&ev.id), "missing Event({}) span on ep {}", ev.id, ep.episode_id);
            }
        }
        for q in &ep.queries {
            if q.query_id == "q_primary" {
                q_primary_en.insert(q.question_en.split_whitespace().take(3).collect::<Vec<_>>().join(" "));
                q_primary_tr.insert(q.question_tr.as_deref().unwrap_or("").split_whitespace().take(2).collect::<Vec<_>>().join(" "));
            } else if q.query_id == "q_mid_state" {
                if let lexq_core::episode::QueryKind::BitemporalAsOf { valid_at: TimePoint::Step(sn), .. } = &q.kind {
                    assert!(q.question_en.contains(&sn.to_string()), "missing step {sn} in EN: {}", q.question_en);
                    assert!(q.question_tr.as_deref().unwrap_or("").contains(&sn.to_string()), "missing step {sn} in TR");
                }
                q_mid_en.insert(q.question_en.split_whitespace().take(2).collect::<Vec<_>>().join(" "));
                q_mid_tr.insert(q.question_tr.as_deref().unwrap_or("").split_whitespace().take(2).collect::<Vec<_>>().join(" "));
            }
        }
    }
    assert!(openings_en.len() >= 4 && openings_tr.len() >= 3, "low opening diversity: {openings_en:?} / {openings_tr:?}");
    assert!(seen_titled_actor && seen_dr_actor && seen_obj_1w && seen_obj_3w, "expected multiword actors/objects");
    assert!(q_primary_en.len() >= 4 && q_primary_tr.len() >= 3, "low q_primary diversity: {q_primary_en:?} / {q_primary_tr:?}");
    assert!(q_mid_en.len() >= 3 && q_mid_tr.len() >= 3, "low q_mid_state diversity: {q_mid_en:?} / {q_mid_tr:?}");

    // 2. Explicit 0.0 non-event distractor rates MUST suppress ALL non-event sentences & prefixes
    let zero_spec = CurriculumSpec {
        seed: 777,
        count: 80,
        target_depth_min: 2,
        target_depth_max: 5,
        distractor_count: 1,
        mix: lexq_gen::curriculum::CurriculumMixRatios {
            targeted_ratio: 0.0,
            exploration_ratio: 1.0,
            replay_ratio: 0.0,
        },
        variance: VarianceControls {
            epistemic_rate: 0.8,
            allow_asymmetric_visibility: true,
            allow_reported_evidentiality: true,
            bitemporal_note_rate: Some(0.0),
            external_report_rate: Some(0.0),
            evidential_prefix_rate: Some(0.0),
            ..VarianceControls::default()
        },
        ..CurriculumSpec::default()
    };
    let (zero_eps, zrep) = generate_curriculum_episodes(&zero_spec);
    assert_eq!(zrep.audit_failed, 0);
    for ep in &zero_eps {
        let en = &ep.surfaces.iter().find(|s| s.lang == Lang::En).unwrap().text;
        let tr = &ep.surfaces.iter().find(|s| s.lang == Lang::Tr).unwrap().text;
        assert!(!en.contains("was corrected from") && !tr.contains("değerine düzeltildi"), "bitemporal_note leaked");
        assert!(!en.to_ascii_lowercase().contains("external report") && !tr.to_lowercase().contains("dış rapor"), "external_report leaked");
        assert!(!en.contains("According to a report") && !tr.contains("Bir rapora göre"), "evidential_prefix leaked");
    }

    // 3. Explicit 1.0 non-event distractor rates emit on 100% of non-CG episodes
    let full_spec = CurriculumSpec {
        seed: 778,
        count: 40,
        topologies: vec![TopologyKind::LinearChain],
        target_depth_min: 2,
        target_depth_max: 4,
        variance: VarianceControls {
            counterfactual_rate: 0.0,
            bitemporal_note_rate: Some(1.0),
            external_report_rate: Some(1.0),
            evidential_prefix_rate: Some(1.0),
            ..VarianceControls::default()
        },
        ..CurriculumSpec::default()
    };
    let (full_eps, frep) = generate_curriculum_episodes(&full_spec);
    assert_eq!(frep.audit_failed, 0);
    for ep in &full_eps {
        let en = &ep.surfaces.iter().find(|s| s.lang == Lang::En).unwrap().text;
        assert!(en.to_ascii_lowercase().contains("corrected") || en.to_ascii_lowercase().contains("revised") || en.to_ascii_lowercase().contains("changed") || en.to_ascii_lowercase().contains("amended"), "expected bitemporal_note: {en}");
        assert!(en.to_ascii_lowercase().contains("external report") || en.to_ascii_lowercase().contains("outside ") || en.to_ascii_lowercase().contains("third-party") || en.to_ascii_lowercase().contains("bulletin") || en.to_ascii_lowercase().contains("conflicting claims") || en.to_ascii_lowercase().contains("independent memos"), "expected external_report: {en}");
        assert!(en.contains("According to a report, at step") || en.contains("As a log states, at step") || en.contains("Reportedly, at step") || en.contains("Per an external memo, at step"), "expected evidential_prefix: {en}");
    }

    // 4. Orthogonal entity_name_overlap_rate axis: 0.0 -> 0 collisions, 0.5 -> >0 collisions
    let objs_overlap = |a: &str, b: &str| -> bool {
        let al = a.to_lowercase();
        let bl = b.to_lowercase();
        if al == bl || al.contains(&bl) || bl.contains(&al) {
            return true;
        }
        let ah = al.split_whitespace().last().unwrap_or("");
        let bh = bl.split_whitespace().last().unwrap_or("");
        !ah.is_empty() && ah == bh
    };
    let no_ovl_spec = CurriculumSpec {
        seed: 5150,
        count: 80,
        target_depth_min: 2,
        target_depth_max: 4,
        variance: VarianceControls {
            multiword_entity_rate: 0.6,
            entity_name_overlap_rate: 0.0,
            counterfactual_rate: 0.0,
            ..VarianceControls::default()
        },
        ..CurriculumSpec::default()
    };
    let (no_ovl_eps, _) = generate_curriculum_episodes(&no_ovl_spec);
    for ep in &no_ovl_eps {
        let objs: Vec<&str> = ep
            .entities
            .iter()
            .filter(|e| e.kind == "object" || e.kind == "gate")
            .map(|e| e.canonical.as_str())
            .collect();
        for i in 0..objs.len() {
            for j in (i + 1)..objs.len() {
                assert!(!objs_overlap(objs[i], objs[j]), "unexpected overlap {} vs {}", objs[i], objs[j]);
            }
        }
    }
    let ovl_spec = CurriculumSpec {
        seed: 5150,
        count: 80,
        target_depth_min: 2,
        target_depth_max: 4,
        variance: VarianceControls {
            multiword_entity_rate: 0.6,
            entity_name_overlap_rate: 0.5,
            counterfactual_rate: 0.0,
            ..VarianceControls::default()
        },
        ..CurriculumSpec::default()
    };
    let (ovl_eps, _) = generate_curriculum_episodes(&ovl_spec);
    let mut ovl_hits = 0usize;
    for ep in &ovl_eps {
        let objs: Vec<&str> = ep
            .entities
            .iter()
            .filter(|e| e.kind == "object" || e.kind == "gate")
            .map(|e| e.canonical.as_str())
            .collect();
        for i in 0..objs.len() {
            for j in (i + 1)..objs.len() {
                if objs_overlap(objs[i], objs[j]) {
                    ovl_hits += 1;
                }
            }
        }
    }
    assert!(ovl_hits > 0, "expected controlled head-noun/substring overlaps when entity_name_overlap_rate=0.5");

    // 5. TR q_agent_belief genitive grammar ("görüşüne göre" / "tahminine göre")
    let belief_spec = CurriculumSpec {
        seed: 5151,
        count: 60,
        topologies: vec![TopologyKind::NestedEpistemic],
        target_depth_min: 2,
        target_depth_max: 4,
        variance: VarianceControls {
            multiword_entity_rate: 0.5,
            query_paraphrase_diversity: true,
            counterfactual_rate: 0.0,
            ..VarianceControls::default()
        },
        ..CurriculumSpec::default()
    };
    let (belief_eps, _) = generate_curriculum_episodes(&belief_spec);
    for ep in &belief_eps {
        for q in &ep.queries {
            if q.query_id == "q_agent_belief" {
                let tr = q.question_tr.as_deref().unwrap_or("");
                if let Some(pos) = tr.find(" görüşüne göre").or_else(|| tr.find(" tahminine göre")) {
                    let prev_tok = tr[..pos].split_whitespace().last().unwrap_or("");
                    assert!(
                        prev_tok.contains('\''),
                        "missing TR genitive before görüşüne/tahminine göre: {tr}"
                    );
                }
            }
        }
    }
}

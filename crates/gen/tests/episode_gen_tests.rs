use std::collections::BTreeSet;

use lexq_core::episode::{
    ContrastKind, EpistemicStatus, EpisodeSplitMode, InfoStepRole, MentionKind, QueryKind,
    SpanTarget, WorldEpisode,
};
use lexq_core::episode_bin::{LxepShard, write_lxep_shard};
use lexq_core::types::PackSplit;
use lexq_gen::episode_gen::{
    EpisodeFamily, EpisodeGenConfig, generate_compound_ood_split, generate_episode_batch,
};
use lexq_verify::episode::{
    SemanticIsoOptions, VariantEval, audit_world_episode, score_twin_probe,
    verify_semantic_state_isomorphic,
};

#[test]
fn all_six_families_audit_and_round_trip_jsonl_lxep() {
    let cfg = EpisodeGenConfig {
        seed: 2026,
        shard_id: 0,
        count: 60,
        include_contrasts: true,
        ..EpisodeGenConfig::default()
    };
    let eps = generate_episode_batch(&cfg, None, None);
    assert_eq!(eps.len(), 60);

    // Every episode passes strict audit and round-trips through JSONL and .lxep identically
    let shard_bytes = write_lxep_shard(&eps);
    let shard = LxepShard::from_bytes(shard_bytes).expect("valid .lxep shard");
    assert_eq!(shard.len(), eps.len());

    let mut seen_domains = BTreeSet::new();
    for (i, ep) in eps.iter().enumerate() {
        let audit = audit_world_episode(ep);
        assert!(
            audit.ok,
            "episode {} ({}) failed audit: {:?}",
            ep.episode_id, ep.domain_id, audit.errors
        );
        let j = WorldEpisode::from_jsonl_line(&ep.to_jsonl_line()).unwrap();
        let b = shard.get(i).unwrap();
        assert_eq!(&j, ep);
        assert_eq!(&b, ep);
        seen_domains.insert(ep.domain_id.clone());
    }
    for fam in EpisodeFamily::ALL {
        assert!(
            seen_domains.contains(fam.domain_id()),
            "missing domain {}",
            fam.domain_id()
        );
    }
}

#[test]
fn csp_info_gain_redundant_eig_and_unsat_core() {
    let eps = generate_episode_batch(
        &EpisodeGenConfig {
            seed: 7,
            count: 6,
            families: vec![EpisodeFamily::CspInfoGain],
            include_contrasts: true,
            ..EpisodeGenConfig::default()
        },
        None,
        None,
    );
    let root = &eps[0];
    assert!(
        root.info_trace
            .iter()
            .any(|s| s.world_count_before > s.world_count_after)
    );
    assert!(
        root.info_trace
            .iter()
            .any(|s| s.role == InfoStepRole::Redundant
                && s.world_ig_bits.is_some_and(|g| g.abs() < 1e-9))
    );
    let eig_step = root
        .info_trace
        .iter()
        .find(|s| !s.optimal_next_queries.is_empty())
        .expect("must include EIG candidate queries");
    let best_q = &eig_step.optimal_next_queries[0];
    let q_missing = root
        .queries
        .iter()
        .find(|q| q.kind == QueryKind::MissingInfoBestQuery)
        .expect("must emit MissingInfoBestQuery");
    assert_eq!(
        q_missing.expected_best_query_id.as_deref(),
        Some(best_q.query_id.as_str())
    );

    let contra = eps
        .iter()
        .find(|e| e.info_trace.iter().any(|s| s.role == InfoStepRole::Contradiction))
        .expect("must emit contradiction sibling");
    assert!(
        contra
            .info_trace
            .iter()
            .any(|s| !s.unsat_core_steps.is_empty())
    );
}

#[test]
fn state_transfer_counterfactuals_twin_probe_strict() {
    let eps = generate_episode_batch(
        &EpisodeGenConfig {
            seed: 19,
            count: 4,
            families: vec![EpisodeFamily::StateTransferCounterfactual],
            include_contrasts: true,
            ..EpisodeGenConfig::default()
        },
        None,
        None,
    );
    let root = &eps[0];
    let opts = SemanticIsoOptions::default();
    let root_gold = &root.queries[0].expected_facts;
    assert_eq!(root_gold.len(), 1);

    let mut variants = Vec::new();
    let mut frozen_variants = Vec::new();
    for link in &root.contrasts {
        let sib = eps.iter().find(|e| e.episode_id == link.target_episode_id).unwrap();
        let sib_gold = &sib.queries[0].expected_facts;
        let own_ok = verify_semantic_state_isomorphic(
            &sib.entities,
            sib_gold,
            &sib.entities,
            sib_gold,
            opts,
        )
        .matched;
        let orig_match = verify_semantic_state_isomorphic(
            &root.entities,
            root_gold,
            &sib.entities,
            sib_gold,
            opts,
        )
        .matched;
        variants.push(VariantEval {
            episode_id: sib.episode_id,
            kind: link.kind,
            matched_own_gold: own_ok,
            matched_orig_gold: orig_match,
        });
        if link.kind == ContrastKind::RoleSwap {
            frozen_variants.push(VariantEval {
                episode_id: sib.episode_id,
                kind: link.kind,
                matched_own_gold: false,
                matched_orig_gold: true,
            });
        }
    }
    assert!(score_twin_probe(true, &variants).strict_twin_pass);
    let frozen_res = score_twin_probe(true, &frozen_variants);
    assert!(!frozen_res.strict_twin_pass);
    assert_eq!(frozen_res.counterfactual_frozen_on_orig, 1);
}

#[test]
fn bitemporal_observer_and_wiki_epistemic_invariants() {
    let bt = generate_episode_batch(
        &EpisodeGenConfig {
            seed: 5,
            count: 2,
            families: vec![EpisodeFamily::BitemporalRevision],
            ..EpisodeGenConfig::default()
        },
        None,
        None,
    );
    for q in &bt[0].queries {
        if let QueryKind::BitemporalAsOf {
            valid_at,
            recorded_at,
        } = &q.kind
        {
            let got: Vec<u32> = bt[0]
                .facts_as_of(valid_at, recorded_at)
                .into_iter()
                .map(|f| f.id)
                .collect();
            let exp: Vec<u32> = q.expected_facts.iter().map(|f| f.id).collect();
            assert_eq!(got, exp);
        }
    }

    let obs = generate_episode_batch(
        &EpisodeGenConfig {
            seed: 6,
            count: 1,
            families: vec![EpisodeFamily::MultiAgentObserver],
            ..EpisodeGenConfig::default()
        },
        None,
        None,
    );
    assert!(obs[0].beliefs.iter().any(|b| b.about_belief_id.is_some()));
    assert_ne!(
        obs[0].queries[0].expected_answer,
        obs[0].queries[1].expected_answer
    );

    let wiki = generate_episode_batch(
        &EpisodeGenConfig {
            seed: 8,
            count: 6,
            families: vec![EpisodeFamily::WikiSourceEpistemic],
            ..EpisodeGenConfig::default()
        },
        None,
        None,
    );
    for ep in &wiki {
        for f in &ep.facts {
            assert_ne!(
                f.epistemic,
                EpistemicStatus::SyntheticWorldTruth,
                "wiki claims must never be labeled SyntheticWorldTruth"
            );
        }
    }
}

#[test]
fn episode_split_isolation_group_and_compound_ood() {
    let tr_g = generate_episode_batch(
        &EpisodeGenConfig {
            seed: 99,
            count: 40,
            split: PackSplit::Train,
            split_mode: EpisodeSplitMode::GroupRandom,
            ..EpisodeGenConfig::default()
        },
        None,
        None,
    );
    let ev_g = generate_episode_batch(
        &EpisodeGenConfig {
            seed: 99,
            count: 20,
            split: PackSplit::Eval,
            split_mode: EpisodeSplitMode::GroupRandom,
            ..EpisodeGenConfig::default()
        },
        None,
        None,
    );
    let tr_ids: BTreeSet<u64> = tr_g.iter().map(|e| e.episode_group_id).collect();
    let ev_ids: BTreeSet<u64> = ev_g.iter().map(|e| e.episode_group_id).collect();
    assert!(tr_ids.is_disjoint(&ev_ids));

    let tr_c = generate_episode_batch(
        &EpisodeGenConfig {
            seed: 100,
            count: 40,
            split: PackSplit::Train,
            split_mode: EpisodeSplitMode::CompoundOod,
            ..EpisodeGenConfig::default()
        },
        None,
        None,
    );
    let ev_c = generate_episode_batch(
        &EpisodeGenConfig {
            seed: 100,
            count: 10,
            split: PackSplit::Eval,
            split_mode: EpisodeSplitMode::CompoundOod,
            ..EpisodeGenConfig::default()
        },
        None,
        None,
    );
    let root_sigs = |eps: &[WorldEpisode]| -> BTreeSet<u64> {
        let mut seen_groups = BTreeSet::new();
        let mut sigs = BTreeSet::new();
        for e in eps {
            if seen_groups.insert(e.episode_group_id) {
                sigs.insert(e.compound_signature());
            }
        }
        sigs
    };
    let tr_sigs = root_sigs(&tr_c);
    let ev_sigs = root_sigs(&ev_c);
    assert!(tr_sigs.is_disjoint(&ev_sigs));
}

#[test]
fn event_boundary_role_coref_spans_and_true_compound_ood_split() {
    let eps = generate_episode_batch(
        &EpisodeGenConfig {
            seed: 42,
            count: 24,
            families: vec![EpisodeFamily::StateTransferCounterfactual],
            include_contrasts: true,
            ..EpisodeGenConfig::default()
        },
        None,
        None,
    );
    let root = &eps[0];
    let has_event_span = root
        .surfaces
        .iter()
        .any(|s| s.spans.iter().any(|sp| matches!(sp.target, SpanTarget::Event(_))));
    let has_role_span = root
        .surfaces
        .iter()
        .any(|s| s.spans.iter().any(|sp| matches!(sp.target, SpanTarget::Role { .. })));
    let has_pronoun_span = root
        .surfaces
        .iter()
        .any(|s| s.spans.iter().any(|sp| sp.mention_kind == MentionKind::Pronoun));
    assert!(has_event_span, "missing SpanTarget::Event boundary span");
    assert!(has_role_span, "missing SpanTarget::Role span");
    assert!(has_pronoun_span, "missing Pronoun coreference span");

    let (train, eval, rep) = generate_compound_ood_split(2026, 120, 30, None, None);
    assert!(train.len() >= 120);
    assert_eq!(eval.len(), 30);
    assert_eq!(rep.group_overlap, 0);
    assert_eq!(rep.compound_overlap, 0);
    assert_eq!(
        rep.atomic_tags_covered_in_train, rep.atomic_tags_in_eval,
        "every atomic tag in eval_ood must appear in train: {rep:?}"
    );
    assert!(rep.eval_compound_sigs >= 2 && rep.train_compound_sigs >= 6);
}

#[test]
fn compositional_world_multi_phenomenon_and_large_compound_ood() {
    let eps = generate_episode_batch(
        &EpisodeGenConfig {
            seed: 777,
            count: 200,
            families: vec![EpisodeFamily::CompositionalWorld],
            include_contrasts: true,
            ..EpisodeGenConfig::default()
        },
        None,
        None,
    );
    assert_eq!(eps.len(), 200);
    let mut struct_sigs = BTreeSet::new();
    let mut found_multi = false;
    for ep in &eps {
        let audit = audit_world_episode(ep);
        assert!(audit.ok, "comp world ep {} failed audit: {:?}", ep.episode_id, audit.errors);
        struct_sigs.insert(ep.structural_fingerprints().full_structural_hash);
        let has_bt = ep.compound_tags.iter().any(|t| t == "bitemporal_correction" || t == "bitemporal_retraction");
        let has_obs = ep.compound_tags.iter().any(|t| t == "nested_belief" || t == "asymmetric_observer");
        let has_coref = ep.compound_tags.iter().any(|t| t == "coref_pronoun");
        if has_bt && has_obs && has_coref {
            found_multi = true;
        }
    }
    assert!(found_multi, "expected at least one episode combining bitemporal + observer + coreference");
    assert!(
        struct_sigs.len() >= 100,
        "expected >= 100 unique structural fingerprints in 200 CompositionalWorld eps, got {}",
        struct_sigs.len()
    );

    let (train, eval, rep) = generate_compound_ood_split(2026, 400, 100, None, None);
    assert!(train.len() >= 400 && eval.len() == 100);
    assert_eq!(rep.group_overlap, 0);
    assert_eq!(rep.compound_overlap, 0);
    assert_eq!(
        rep.atomic_tags_covered_in_train, rep.atomic_tags_in_eval,
        "unseen atomic tags in large compound OOD: {rep:?}"
    );
    assert!(
        rep.train_compound_sigs + rep.eval_compound_sigs >= 70,
        "expected >= 70 distinct compound signatures, got {}",
        rep.train_compound_sigs + rep.eval_compound_sigs
    );
    // Strict ALL-episode (root + sibling) compound_signature disjointness!
    let tr_all_sigs: BTreeSet<u64> = train.iter().map(|e| e.compound_signature()).collect();
    let ev_all_sigs: BTreeSet<u64> = eval.iter().map(|e| e.compound_signature()).collect();
    assert!(
        tr_all_sigs.is_disjoint(&ev_all_sigs),
        "sibling compound_signature leaked across CompoundOod train/eval!"
    );

    // Check odd-count truncation has zero dangling ContrastLinks and valid word-boundary pronoun spans
    let odd_eps = generate_episode_batch(
        &EpisodeGenConfig {
            seed: 42,
            count: 7,
            families: vec![EpisodeFamily::CompositionalWorld],
            include_contrasts: true,
            ..EpisodeGenConfig::default()
        },
        None,
        None,
    );
    assert_eq!(odd_eps.len(), 7);
    let odd_ids: BTreeSet<u64> = odd_eps.iter().map(|e| e.episode_id).collect();
    for ep in &odd_eps {
        for c in &ep.contrasts {
            assert!(odd_ids.contains(&c.target_episode_id), "dangling ContrastLink in odd batch");
        }
        for s in &ep.surfaces {
            for sp in &s.spans {
                if sp.mention_kind == MentionKind::Pronoun {
                    let prev_a = s.text[..sp.byte_start]
                        .chars()
                        .next_back()
                        .is_some_and(char::is_alphabetic);
                    let next_a = s.text[sp.byte_end..]
                        .chars()
                        .next()
                        .is_some_and(char::is_alphabetic);
                    assert!(!prev_a && !next_a, "mid-word pronoun span in CompositionalWorld");
                }
            }
        }
    }

    // All 6 episode_gen families (incl. all siblings) must carry both EN and TR surfaces,
    // question_tr on every query, and natural Turkish locatives (no "içinde"/"içine").
    let all_fams = generate_episode_batch(
        &EpisodeGenConfig {
            seed: 2026,
            count: 80,
            include_contrasts: true,
            ..EpisodeGenConfig::default()
        },
        None,
        None,
    );
    for ep in &all_fams {
        let has_en = ep.surfaces.iter().any(|s| s.lang == lexq_core::types::Lang::En);
        let has_tr = ep.surfaces.iter().any(|s| s.lang == lexq_core::types::Lang::Tr);
        assert!(has_en && has_tr, "missing EN or TR surface on {} ep {}", ep.domain_id, ep.episode_id);
        for q in &ep.queries {
            assert!(q.question_tr.is_some(), "missing question_tr on {} / {}", ep.domain_id, q.query_id);
        }
        let tr = &ep.surfaces.iter().find(|s| s.lang == lexq_core::types::Lang::Tr).unwrap().text;
        assert!(
            !tr.contains("içinde") && !tr.contains("içine") && !tr.contains("odasıda"),
            "unnatural Turkish locative in {}: {tr}",
            ep.domain_id
        );
        for s in &ep.surfaces {
            let sp_eids: BTreeSet<u32> = s
                .spans
                .iter()
                .filter_map(|sp| match sp.target {
                    SpanTarget::Event(id) => Some(id),
                    _ => None,
                })
                .collect();
            for ev in &ep.events {
                assert!(
                    sp_eids.contains(&ev.id),
                    "missing Event({}) span ({}) on {} ep {} surf {}",
                    ev.id,
                    ev.relation,
                    ep.domain_id,
                    ep.episode_id,
                    s.surface_id
                );
            }
        }
    }
    for ep in train.iter().chain(eval.iter()) {
        for s in &ep.surfaces {
            let sp_eids: BTreeSet<u32> = s
                .spans
                .iter()
                .filter_map(|sp| match sp.target {
                    SpanTarget::Event(id) => Some(id),
                    _ => None,
                })
                .collect();
            for ev in &ep.events {
                assert!(
                    sp_eids.contains(&ev.id),
                    "missing Event({}) span ({}) in compound_ood {} ep {} surf {}",
                    ev.id,
                    ev.relation,
                    ep.domain_id,
                    ep.episode_id,
                    s.surface_id
                );
            }
        }
    }
}

#[test]
fn compositional_world_step_scaling_and_minimal_dep_graph() {
    let mut avg_depths = Vec::new();
    for (lo, hi) in [(2usize, 6usize), (7, 12), (13, 24)] {
        let eps = generate_episode_batch(
            &EpisodeGenConfig {
                seed: 31415,
                count: 30,
                families: vec![EpisodeFamily::CompositionalWorld],
                include_contrasts: false,
                min_steps: Some(lo),
                max_steps: Some(hi),
                ..EpisodeGenConfig::default()
            },
            None,
            None,
        );
        assert_eq!(eps.len(), 30);
        let mut full_set = BTreeSet::new();
        let mut min_dg_set = BTreeSet::new();
        let mut strat_set = BTreeSet::new();
        let mut depth_sum = 0u64;
        for ep in &eps {
            let audit = audit_world_episode(ep);
            assert!(
                audit.ok,
                "step range {lo}..={hi} ep {} failed audit: {:?}",
                ep.episode_id, audit.errors
            );
            full_set.insert(ep.structural_fingerprints().full_structural_hash);
            let mr = ep.minimal_reasoning_fingerprints();
            min_dg_set.insert(mr.minimal_dep_graph_hash);
            strat_set.insert(mr.solution_strategy_hash);
            depth_sum += mr.causal_depth as u64;
        }
        assert!(
            min_dg_set.len() > 1,
            "expected multiple minimal dep graphs for {lo}..={hi}"
        );
        assert!(
            strat_set.len() <= min_dg_set.len(),
            "solution strategies ({}) should not exceed minimal dep graphs ({})",
            strat_set.len(),
            min_dg_set.len()
        );
        assert!(
            min_dg_set.len() <= full_set.len(),
            "minimal dep graphs ({}) should not exceed full structural ({})",
            min_dg_set.len(),
            full_set.len()
        );
        avg_depths.push(depth_sum as f64 / eps.len() as f64);
    }
    assert!(
        avg_depths[1] > avg_depths[0] && avg_depths[2] > avg_depths[1],
        "expected avg causal depth to grow with step range: {avg_depths:?}"
    );
}

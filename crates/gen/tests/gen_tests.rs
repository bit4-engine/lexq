use std::fs;

use lexq_core::{
    Compression, CurriculumProfile, Domain, FamilyId, GenMode, OutputFormat, PackError,
    has_forbidden_tag, is_valid_en_text,
};
use lexq_gen::csp::{OrderClue, solve_order_count};
use lexq_gen::quota::{AUTO_FREEZE_CONSECUTIVE_REJECTS, QuotaTracker, RejectOutcome};
use lexq_gen::{GenerateConfig, generate_batch, generate_stream};
use lexq_verify::{VerifyScratch, verify_with_steps};

#[test]
fn test_csp_uniqueness_1_0_and_2plus() {
    // Unique linear order: 0 < 1 < 2
    let unique = [OrderClue::Before(0, 1), OrderClue::Before(1, 2)];
    assert_eq!(solve_order_count(3, &unique, 2).count, 1);

    // Contradiction cycle: 0 < 1 < 2 < 0
    let cycle = [
        OrderClue::Before(0, 1),
        OrderClue::Before(1, 2),
        OrderClue::Before(2, 0),
    ];
    assert_eq!(solve_order_count(3, &cycle, 2).count, 0);

    // Underdetermined: 0 < 1 (2 can be anywhere)
    let under = [OrderClue::Before(0, 1)];
    let res = solve_order_count(3, &under, 2);
    assert_eq!(res.count, 2);
    assert_ne!(res.first, res.second);
}

#[test]
fn test_all_p1_families_zero_poisoning_and_anti_swamp() {
    for mode in [GenMode::Pretrain, GenMode::Rlvr] {
        let cfg = GenerateConfig {
            seed: 2026,
            shard_id: 0,
            domain: Domain::Logic,
            mode,
            curriculum: CurriculumProfile::Balanced,
            ..GenerateConfig::default()
        };
        let samples = generate_batch(&cfg, 350).unwrap();
        assert_eq!(samples.len(), 350);

        let mut scratch = VerifyScratch::new();
        let mut seen_families = [false; 7];

        for s in &samples {
            assert!(s.verified);
            assert!(!has_forbidden_tag(s.prompt.as_bytes()));
            assert!(!has_forbidden_tag(s.response.as_bytes()));
            assert!(is_valid_en_text(s.prompt.as_bytes()));
            assert!(is_valid_en_text(s.response.as_bytes()));

            if let Some(pos) = FamilyId::P1_FAMILIES.iter().position(|&f| f == s.family) {
                seen_families[pos] = true;
            }

            let step_refs: Vec<&str> = s.steps.iter().map(String::as_str).collect();
            let vr = verify_with_steps(
                s.response.as_bytes(),
                if step_refs.len() >= 2 {
                    Some(&step_refs)
                } else {
                    None
                },
                &s.verifier_spec,
                &mut scratch,
            );
            assert!(vr.outcome_ok && vr.format_ok, "failed on {:?}", s.family);
            if step_refs.len() >= 2 {
                assert!((vr.prm_score - 1.0).abs() < 1e-9);
            }
        }
        assert!(seen_families.iter().all(|&x| x));
    }
}

#[test]
fn test_pack_required_for_external_domains() {
    let cfg_w = GenerateConfig {
        domain: Domain::World,
        ..GenerateConfig::default()
    };
    assert_eq!(generate_batch(&cfg_w, 1).unwrap_err(), PackError::MissingSection);
    let cfg_r = GenerateConfig {
        domain: Domain::Rag,
        ..GenerateConfig::default()
    };
    assert_eq!(generate_batch(&cfg_r, 1).unwrap_err(), PackError::MissingSection);
    let cfg_l = GenerateConfig {
        domain: Domain::Ling,
        ..GenerateConfig::default()
    };
    assert_eq!(generate_batch(&cfg_l, 1).unwrap_err(), PackError::MissingSection);
}

#[test]
fn test_quota_tracker_auto_freeze_and_streaming() {
    let cfg = GenerateConfig {
        seed: 7,
        domain: Domain::Logic,
        ..GenerateConfig::default()
    };
    let sample = generate_batch(&cfg, 1).unwrap().into_iter().next().unwrap();
    let mut qt = QuotaTracker::new(1000, &[sample.family]);
    assert_eq!(qt.try_accept(&sample), RejectOutcome::Accepted);

    for _ in 0..AUTO_FREEZE_CONSECUTIVE_REJECTS {
        let _ = qt.try_accept(&sample);
    }
    assert_eq!(qt.check_stop_reason(), Some("all_families_frozen"));

    // Streaming .zst + manifest.json test
    let out_dir = std::env::temp_dir().join(format!("lexq_test_stream_{}", std::process::id()));
    let _ = fs::remove_dir_all(&out_dir);
    let stream_cfg = GenerateConfig {
        seed: 2026,
        shard_id: 0,
        domain: Domain::Mixed,
        format: OutputFormat::Jsonl,
        mode: GenMode::Pretrain,
        curriculum: CurriculumProfile::Balanced,
        compress: Compression::Zstd,
        out_dir: out_dir.clone(),
        target_tokens: 50_000,
        shard_tokens: 50_000,
        pack_path: None,
        ..GenerateConfig::default()
    };
    let manifest = generate_stream(&stream_cfg).unwrap();
    assert!(manifest.total_samples > 0);
    assert!(manifest.total_approx_tokens >= 50_000);
    assert_eq!(manifest.dedup_hash, "xxh3_64");
    assert!(out_dir.join("manifest.json").exists());
    assert!(out_dir.join(&manifest.shards[0]).exists());

    // Decompress zstd shard and confirm every JSONL line parses and has verified: true
    let zst_bytes = fs::read(out_dir.join(&manifest.shards[0])).unwrap();
    let decoded = zstd::stream::decode_all(&zst_bytes[..]).unwrap();
    let text = String::from_utf8(decoded).unwrap();
    assert!(text.lines().count() > 0);
    for line in text.lines() {
        let val = lexq_verify::parse_json_bytes(line.as_bytes()).unwrap();
        assert_eq!(val.get("verified").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(val.get("pillar").and_then(|v| v.as_str()), Some("P1"));
    }

    let _ = fs::remove_dir_all(&out_dir);
}

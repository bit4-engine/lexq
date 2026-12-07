use std::fs;
use std::path::PathBuf;

use lexq_core::pack::schema::ClaimRec;
use lexq_core::{
    Compression, CurriculumProfile, Domain, FamilyId, GenMode, KnowledgePack, OutputFormat,
    PackError, Pillar, has_forbidden_tag, is_valid_en_text,
};
use lexq_gen::p4::{has_age_or_duration_cue, has_not_mentioned_leak, mutate_unique_span};
use lexq_gen::{
    FilterConfig, GenerateConfig, filter_dataset, generate_batch_with_pack,
    generate_stream_with_pack,
};
use lexq_ingest::{IngestConfig, run_ingest};
use lexq_verify::{VerifyScratch, verify_with_steps};

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("tests/fixtures")
}

fn build_test_pack(tag: &str) -> (PathBuf, KnowledgePack) {
    let out = std::env::temp_dir().join(format!("lexq_m2_pack_{}_{}.bin", std::process::id(), tag));
    let cfg = IngestConfig {
        out_path: out.clone(),
        wikidata_path: Some(fixtures_dir().join("wikidata_mini.jsonl.zst")),
        wiki_leads_path: Some(fixtures_dir().join("wiki_leads_mini.jsonl.zst")),
        min_sitelinks: 3,
        ..IngestConfig::default()
    };
    run_ingest(&cfg).unwrap();
    let pack = KnowledgePack::open(&out).unwrap();
    (out, pack)
}

#[test]
fn test_p3_and_p4_generation_and_3pillar_mix() {
    let (pack_path, pack) = build_test_pack("gen_mix");

    // 1. Verify --domain ling still blocked in M2
    let ling_cfg = GenerateConfig {
        domain: Domain::Ling,
        ..GenerateConfig::default()
    };
    assert_eq!(
        generate_batch_with_pack(&ling_cfg, 5, Some(&pack)).unwrap_err(),
        PackError::UnsupportedInMilestone(3)
    );

    // 2. Generate 500 mixed samples across P1, P3, P4
    let cfg = GenerateConfig {
        seed: 2026,
        shard_id: 0,
        domain: Domain::Mixed,
        mode: GenMode::Rlvr,
        curriculum: CurriculumProfile::Balanced,
        ..GenerateConfig::default()
    };
    let samples = generate_batch_with_pack(&cfg, 500, Some(&pack)).unwrap();
    assert!(!samples.is_empty());

    let mut scratch = VerifyScratch::new();
    let mut p1_cnt = 0usize;
    let mut p3_cnt = 0usize;
    let mut p4_cnt = 0usize;
    let mut seen_p3_p4 = [false; 7];
    let p3_p4_fams = [
        FamilyId::WorldCleanSummary,
        FamilyId::WorldTemporalMath,
        FamilyId::WorldTwoHopGraph,
        FamilyId::WorldQuantCompare,
        FamilyId::RagClaimVerify,
        FamilyId::RagExtractiveQa,
        FamilyId::RagTwoDocConflict,
    ];

    for s in &samples {
        assert!(s.verified);
        assert!(!has_forbidden_tag(s.prompt.as_bytes()));
        assert!(!has_forbidden_tag(s.response.as_bytes()));
        assert!(is_valid_en_text(s.prompt.as_bytes()));
        assert!(is_valid_en_text(s.response.as_bytes()));

        match s.pillar {
            Pillar::Logic => p1_cnt += 1,
            Pillar::World => p3_cnt += 1,
            Pillar::Rag => p4_cnt += 1,
            Pillar::Ling => panic!("P2 should not appear in M2"),
        }
        if let Some(pos) = p3_p4_fams.iter().position(|&f| f == s.family) {
            seen_p3_p4[pos] = true;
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
        assert!(vr.outcome_ok && vr.format_ok, "failed on {:?}: {:?}", s.family, vr);
        if step_refs.len() >= 2 {
            assert!((vr.prm_score - 1.0).abs() < 1e-9);
        }
    }

    assert!(seen_p3_p4.iter().all(|&x| x), "missing some P3/P4 family: {:?}", seen_p3_p4);
    assert!(p1_cnt > 80 && p3_cnt > 100 && p4_cnt > 100);

    // 3. Stream 3-pillar .zst shard + manifest.json
    let stream_dir = std::env::temp_dir().join(format!("lexq_m2_stream_{}", std::process::id()));
    let _ = fs::remove_dir_all(&stream_dir);
    let scfg = GenerateConfig {
        seed: 77,
        domain: Domain::Mixed,
        format: OutputFormat::Jsonl,
        mode: GenMode::Pretrain,
        curriculum: CurriculumProfile::Balanced,
        compress: Compression::Zstd,
        out_dir: stream_dir.clone(),
        target_tokens: 40_000,
        shard_tokens: 40_000,
        pack_path: Some(pack_path.clone()),
        ..GenerateConfig::default()
    };
    let manifest = generate_stream_with_pack(&scfg, Some(&pack)).unwrap();
    assert!(manifest.pack_payload_xxh3_64.is_some());
    assert!(manifest.by_pillar.contains_key("P1"));
    assert!(manifest.by_pillar.contains_key("P3"));
    assert!(manifest.by_pillar.contains_key("P4"));

    let _ = fs::remove_dir_all(&stream_dir);
    let _ = fs::remove_file(&pack_path);
    let _ = fs::remove_file(pack_path.with_file_name("pack_stats.json"));
}

#[test]
fn test_p4_leak_checks_and_unique_mutations() {
    let (pack_path, pack) = build_test_pack("p4_guards");

    // 1. Demonym leak check (`France` vs `French`)
    let dummy_claim = ClaimRec {
        prop_pid: 17, // country (trigger: "country|nation|located in")
        val_kind: lexq_core::pack::schema::VAL_KIND_ENTITY_IDX,
        val_flags: 0,
        unit_id: 0,
        val_a: 0,
        val_b: 0,
        qual_str: lexq_core::PackedStr::EMPTY,
    };
    let (leaked_dem, _) = has_not_mentioned_leak(
        &pack,
        "She attended a French university.",
        &dummy_claim,
        "France",
        &[],
    );
    assert!(leaked_dem, "French must count as France leak");

    // 2. Trigger keyword leak check ("born" triggers P569)
    let birth_claim = ClaimRec {
        prop_pid: 569,
        val_kind: lexq_core::pack::schema::VAL_KIND_DATE_ISO,
        val_flags: 0,
        unit_id: 0,
        val_a: ClaimRec::pack_date_iso(1867, 11, 7),
        val_b: 0,
        qual_str: lexq_core::PackedStr::EMPTY,
    };
    let (leaked_kw, _) = has_not_mentioned_leak(
        &pack,
        "She was born in Poland.",
        &birth_claim,
        "1867",
        &[],
    );
    assert!(leaked_kw, "'born' trigger keyword must block NotMentioned");

    // 3. 5% numeric tolerance leak check
    let qty_claim = ClaimRec {
        prop_pid: 2048,
        val_kind: lexq_core::pack::schema::VAL_KIND_QTY,
        val_flags: 0,
        unit_id: 10, // m
        val_a: 1000,
        val_b: 1,
        qual_str: lexq_core::PackedStr::EMPTY,
    };
    let (leaked_num, _) = has_not_mentioned_leak(
        &pack,
        "The tower reaches roughly 960 meters.",
        &qty_claim,
        "1000 m",
        &[],
    );
    assert!(leaked_num, "within 5% numeric value must leak");

    // 4. Unique mutation + a/an agreement + age/duration cue
    assert!(mutate_unique_span("Paris and Paris.", "Paris", "Lyon").is_none());
    assert_eq!(
        mutate_unique_span("She visited a European city.", "European", "Austrian").unwrap(),
        "She visited an Austrian city."
    );
    assert_eq!(
        mutate_unique_span("He visited an Alpine village.", "Alpine", "British").unwrap(),
        "He visited a British village."
    );
    assert_eq!(
        mutate_unique_span("She lives in Rome. Later she moved.", "Rome", "Washington, D.C.").unwrap(),
        "She lives in Washington, D.C. Later she moved."
    );
    assert_eq!(
        mutate_unique_span("He moved to France in 1920.", "France", "United States").unwrap(),
        "He moved to the United States in 1920."
    );
    assert!(has_age_or_duration_cue("She died aged 66 in 1934."));
    assert!(has_age_or_duration_cue("He lived there for 12 years."));
    assert!(!has_age_or_duration_cue("Constructed in 1889 in Paris."));

    let _ = fs::remove_file(&pack_path);
    let _ = fs::remove_file(pack_path.with_file_name("pack_stats.json"));
}

#[test]
fn test_layer_b_filter_dataset() {
    let dir = std::env::temp_dir().join(format!("lexq_filter_test_{}", std::process::id()));
    let _ = fs::create_dir_all(&dir);
    let in_path = dir.join("in.jsonl");
    let pass_path = dir.join("pass.jsonl.zst");
    let rej_path = dir.join("rej.jsonl.zst");

    let rows = [
        // 1. Valid record with steps
        r#"{"prompt":"Order?","response":"Constraint: A < B\nConstraint: B < C\nFinal answer: A, B, C","steps":["Constraint: A < B","Constraint: B < C","State: A -> B -> C"],"verifier_spec":{"kind":"OrderedList","expected":["A","B","C"],"allow_alias_per_slot":[[],[],[]],"require_strict_order":true}}"#,
        // 2. Missing verifier_spec
        r#"{"prompt":"Hi","response":"Final answer: Yes"}"#,
        // 3. ForbiddenTag
        r#"{"prompt":"Hi","response":"<think>nope</think>Final answer: Yes","verifier_spec":{"kind":"ExactLabel","expected":"Yes","allowed_labels":["Yes","No"],"case_sensitive":false}}"#,
        // 4. NoProgress low PRM score (< 0.85)
        r#"{"prompt":"Order?","response":"Final answer: A, B, C","steps":["State: A < B","State: A < B"],"verifier_spec":{"kind":"OrderedList","expected":["A","B","C"],"allow_alias_per_slot":[[],[],[]],"require_strict_order":true}}"#,
    ];
    fs::write(&in_path, rows.join("\n")).unwrap();

    let cfg = FilterConfig {
        input_path: in_path.clone(),
        out_pass_path: pass_path.clone(),
        out_reject_path: Some(rej_path.clone()),
        min_prm: 0.85,
        reject_first_error: true,
        max_records: None,
        pack_path: None,
    };
    let report = filter_dataset(&cfg).unwrap();
    assert_eq!(report.total_records, 4);
    assert_eq!(report.passed_records, 1);
    assert_eq!(report.rejected_records, 3);
    assert_eq!(report.reject_reasons.get("MissingVerifierSpec"), Some(&1));
    assert_eq!(report.reject_reasons.get("ForbiddenTag"), Some(&1));
    assert_eq!(report.reject_reasons.get("LowPrmScore"), Some(&1));

    let pass_zst = fs::read(&pass_path).unwrap();
    let pass_txt = String::from_utf8(zstd::stream::decode_all(&pass_zst[..]).unwrap()).unwrap();
    assert!(pass_txt.contains("\"lexq_verified\":true"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_subtype_hygiene_and_natural_prompts() {
    let (pack_path, pack) = build_test_pack("subtype_hygiene");
    let cfg = GenerateConfig {
        seed: 777,
        shard_id: 0,
        domain: Domain::Rag,
        mode: GenMode::Rlvr,
        curriculum: CurriculumProfile::Balanced,
        ..GenerateConfig::default()
    };
    let samples = generate_batch_with_pack(&cfg, 300, Some(&pack)).unwrap();
    assert!(!samples.is_empty());

    let countries = ["France", "Poland", "United Kingdom", "Germany", "Austria"];
    let cities = ["Paris", "Lyon", "London", "Vienna"];

    for s in &samples {
        assert!(
            !s.prompt.contains("admin entity"),
            "stiff phrasing leaked into prompt: {}",
            s.prompt
        );
        assert!(
            !s.prompt.contains("earlier bay index"),
            "stiff phrasing leaked into prompt: {}",
            s.prompt
        );
        if s.family == FamilyId::RagTwoDocConflict {
            // If a country is replaced in Doc B, replacement must not be a bare city (and vice versa)
            if let lexq_verify::VerifierSpec::ConflictPairCheck { claim_a, claim_b, .. } =
                &s.verifier_spec
            {
                let a_is_country = countries.iter().any(|c| c == claim_a);
                let b_is_city = cities.iter().any(|c| c == claim_b);
                let a_is_city = cities.iter().any(|c| c == claim_a);
                let b_is_country = countries.iter().any(|c| c == claim_b);
                assert!(
                    !(a_is_country && b_is_city) && !(a_is_city && b_is_country),
                    "cross-subtype swap detected: {claim_a} vs {claim_b}"
                );
            }
        }
    }

    let _ = fs::remove_file(&pack_path);
    let _ = fs::remove_file(pack_path.with_file_name("pack_stats.json"));
}

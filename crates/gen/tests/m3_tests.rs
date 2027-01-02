use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;

use lexq_core::pack::schema::{
    ClaimRec, KAIKKI_ACTION_TRANSITIVE, KAIKKI_PHRASAL, KAIKKI_STATIVE, VAL_KIND_SCALED_DECIMAL,
    WN_FLAG_CONCRETE, WN_FLAG_MONOSEMOUS_DOMINANT,
};
use lexq_core::{
    Compression, CurriculumProfile, DifficultyTier, Domain, FamilyId, GenMode, KnowledgePack,
    OutputFormat, PackSplit, PackedStr, Pillar, count_words_bytes, has_forbidden_tag,
    is_valid_en_text, prompt_fingerprint,
};
use lexq_gen::index::PackGenIndex;
use lexq_gen::miner::{
    DrillConfig, MineConfig, generate_drill_with_index, mine_hard_examples_with_pack,
};
use lexq_gen::p2::shares_stem;
use lexq_gen::p3::format_claim_value;
use lexq_gen::p4::mutate_unique_span;
use lexq_gen::{
    AuditConfig, GenerateConfig, audit_dataset_with_mode, format_sample, generate_batch_with_pack,
    generate_stream_with_pack,
};
use lexq_ingest::{IngestConfig, run_ingest};
use lexq_verify::{
    NliLabel, VerifierSpec, VerifyScratch, compute_grpo_reward_for_spec, score_lexq_steps,
    verify_with_steps,
};

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("tests/fixtures")
}

fn build_m3_pack(tag: &str) -> (PathBuf, KnowledgePack) {
    let out = std::env::temp_dir().join(format!("lexq_m3_pack_{}_{}.bin", std::process::id(), tag));
    let cfg = IngestConfig {
        out_path: out.clone(),
        wikidata_path: Some(fixtures_dir().join("wikidata_mini.jsonl.zst")),
        wiki_leads_path: Some(fixtures_dir().join("wiki_leads_mini.jsonl.zst")),
        wordnet_dir: Some(fixtures_dir().join("wordnet_mini")),
        kaikki_path: Some(fixtures_dir().join("kaikki_mini.jsonl.zst")),
        conceptnet_path: Some(fixtures_dir().join("conceptnet_mini.csv.gz")),
        min_sitelinks: 3,
        ..IngestConfig::default()
    };
    run_ingest(&cfg).unwrap();
    let pack = KnowledgePack::open(&out).unwrap();
    (out, pack)
}

#[test]
fn test_p2_hygiene_and_stem_leak() {
    assert!(shares_stem("calibrate", "Adjust precision by calibration."));
    assert!(shares_stem("inspect", "Careful inspection prevents failure."));
    assert!(!shares_stem("compass", "Magnetic instrument indicating geographic north."));

    let (pack_path, pack) = build_m3_pack("hygiene");

    // Verify Kaikki action-transitive allowlist excludes stative and phrasal verbs
    let mut saw_inspect_action = false;
    let mut saw_resemble_stative = false;
    let mut saw_phrasal = false;
    for e in pack.kaikki_entries() {
        let w = pack.str_at(e.word);
        if w == "inspect" {
            assert_ne!(e.morph_flags & KAIKKI_ACTION_TRANSITIVE, 0);
            saw_inspect_action = true;
        } else if w == "resemble" {
            assert_eq!(e.morph_flags & KAIKKI_ACTION_TRANSITIVE, 0);
            assert_ne!(e.morph_flags & KAIKKI_STATIVE, 0);
            saw_resemble_stative = true;
        } else if w == "break down" {
            assert_eq!(e.morph_flags & KAIKKI_ACTION_TRANSITIVE, 0);
            assert_ne!(e.morph_flags & KAIKKI_PHRASAL, 0);
            saw_phrasal = true;
        }
    }
    assert!(saw_inspect_action && saw_resemble_stative && saw_phrasal);

    // Verify concrete monosemous/sense-dominant nouns flagged in WordNet
    let concrete_mono_count = pack
        .wn_synsets()
        .iter()
        .filter(|s| (s.flags & (WN_FLAG_CONCRETE | WN_FLAG_MONOSEMOUS_DOMINANT)) == (WN_FLAG_CONCRETE | WN_FLAG_MONOSEMOUS_DOMINANT))
        .count();
    assert!(concrete_mono_count >= 10);

    let _ = fs::remove_file(&pack_path);
    let _ = fs::remove_file(pack_path.with_file_name("pack_stats.json"));
}

#[test]
fn test_all_18_families_and_full_4pillar_mix() {
    let (pack_path, pack) = build_m3_pack("all18");

    let cfg = GenerateConfig {
        seed: 2026,
        shard_id: 0,
        domain: Domain::Mixed,
        mode: GenMode::Rlvr,
        curriculum: CurriculumProfile::Balanced,
        ..GenerateConfig::default()
    };
    let samples = generate_batch_with_pack(&cfg, 1_200, Some(&pack)).unwrap();
    assert!(!samples.is_empty());

    let mut scratch = VerifyScratch::new();
    let mut seen = [false; FamilyId::COUNT];
    let mut pillar_counts = [0usize; 4];

    for s in &samples {
        assert!(s.verified);
        assert!(!has_forbidden_tag(s.prompt.as_bytes()));
        assert!(!has_forbidden_tag(s.response.as_bytes()));
        assert!(is_valid_en_text(s.prompt.as_bytes()));
        assert!(is_valid_en_text(s.response.as_bytes()));

        seen[s.family.index()] = true;
        pillar_counts[s.pillar as usize] += 1;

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

    for f in FamilyId::ALL {
        assert!(seen[f.index()], "missing family {:?} in 4-pillar mixed run", f);
    }

    // Verify approximate 25 / 15 / 30 / 30 proportions across P1 / P2 / P3 / P4
    let total = samples.len() as f64;
    let p1 = (pillar_counts[Pillar::Logic as usize] as f64) / total;
    let p2 = (pillar_counts[Pillar::Ling as usize] as f64) / total;
    let p3 = (pillar_counts[Pillar::World as usize] as f64) / total;
    let p4 = (pillar_counts[Pillar::Rag as usize] as f64) / total;
    assert!((0.18..=0.32).contains(&p1), "p1={p1}");
    assert!((0.09..=0.22).contains(&p2), "p2={p2}");
    assert!((0.23..=0.37).contains(&p3), "p3={p3}");
    assert!((0.23..=0.37).contains(&p4), "p4={p4}");

    // Test mine_hard_examples routing across all 18 families
    let all_csv: Vec<&str> = FamilyId::ALL.iter().map(|f| f.as_str()).collect();
    let mine_cfg = MineConfig {
        seed: 9001,
        shard_id: 1,
        count: 128,
        failed_rules_csv: all_csv.join(","),
        failed_domains_csv: "logic,ling,world,rag".to_owned(),
        pack_path: Some(pack_path.clone()),
    };
    let hard = mine_hard_examples_with_pack(&mine_cfg, Some(&pack)).unwrap();
    assert!(!hard.is_empty());
    assert!(hard.iter().all(|s| s.verified));

    // Stream 4-pillar .zst shard
    let stream_dir = std::env::temp_dir().join(format!("lexq_m3_stream_{}", std::process::id()));
    let _ = fs::remove_dir_all(&stream_dir);
    let scfg = GenerateConfig {
        seed: 2026,
        domain: Domain::Mixed,
        format: OutputFormat::Textbook,
        mode: GenMode::Pretrain,
        curriculum: CurriculumProfile::Balanced,
        compress: Compression::Zstd,
        out_dir: stream_dir.clone(),
        target_tokens: 60_000,
        shard_tokens: 60_000,
        pack_path: Some(pack_path.clone()),
        ..GenerateConfig::default()
    };
    let manifest = generate_stream_with_pack(&scfg, Some(&pack)).unwrap();
    assert!(manifest.by_pillar.contains_key("P1"));
    assert!(manifest.by_pillar.contains_key("P2"));
    assert!(manifest.by_pillar.contains_key("P3"));
    assert!(manifest.by_pillar.contains_key("P4"));

    let _ = fs::remove_dir_all(&stream_dir);
    let _ = fs::remove_file(&pack_path);
    let _ = fs::remove_file(pack_path.with_file_name("pack_stats.json"));
}

#[test]
fn test_syntax_isomorphism_and_drt_hardening_hygiene() {
    let (pack_path, pack) = build_m3_pack("iso_hygiene");
    let cfg = GenerateConfig {
        seed: 888,
        shard_id: 0,
        domain: Domain::Ling,
        mode: GenMode::Rlvr,
        curriculum: CurriculumProfile::Balanced,
        ..GenerateConfig::default()
    };
    let samples = generate_batch_with_pack(&cfg, 300, Some(&pack)).unwrap();
    assert!(!samples.is_empty());

    let mut saw_iso = false;
    for s in &samples {
        if s.family == FamilyId::SyntaxIsomorphism {
            saw_iso = true;
            let low = s.prompt.to_ascii_lowercase();
            assert!(
                !low.contains("falcon") && !low.contains("apricot") && !low.contains("whale"),
                "non-human agent or edible patient leaked into syntax_isomorphism: {}",
                s.prompt
            );
        }
    }
    assert!(saw_iso);

    // Verify P1 drt_schedule_grid uses natural slot phrasing
    let p1_cfg = GenerateConfig {
        seed: 888,
        shard_id: 0,
        domain: Domain::Logic,
        mode: GenMode::Rlvr,
        curriculum: CurriculumProfile::Balanced,
        ..GenerateConfig::default()
    };
    let p1_samples = generate_batch_with_pack(&p1_cfg, 120, Some(&pack)).unwrap();
    for s in &p1_samples {
        assert!(
            !s.prompt.contains("earlier slot index")
                && !s.prompt.contains("earlier day index")
                && !s.prompt.contains("earlier bay index"),
            "stiff index wording in P1: {}",
            s.prompt
        );
    }

    let _ = fs::remove_file(&pack_path);
    let _ = fs::remove_file(pack_path.with_file_name("pack_stats.json"));
}

#[test]
fn test_conjugate_action_verb_coverage() {
    use lexq_gen::p2::conjugate_action_verb;
    use lexq_ingest::kaikki::ACTION_TRANSITIVE_VERBS;

    assert!(ACTION_TRANSITIVE_VERBS.contains(&"steer"));
    assert!(!ACTION_TRANSITIVE_VERBS.contains(&"steered"));

    for &v in ACTION_TRANSITIVE_VERBS {
        let (past, pp) = conjugate_action_verb(v);
        assert!(!past.is_empty() && !pp.is_empty(), "empty conjugation for {v}");
    }
    assert_eq!(conjugate_action_verb("steer"), ("steered".to_owned(), "steered".to_owned()));
    assert_eq!(conjugate_action_verb("map"), ("mapped".to_owned(), "mapped".to_owned()));
    assert_eq!(conjugate_action_verb("plan"), ("planned".to_owned(), "planned".to_owned()));
    assert_eq!(conjugate_action_verb("scan"), ("scanned".to_owned(), "scanned".to_owned()));
    assert_eq!(conjugate_action_verb("ship"), ("shipped".to_owned(), "shipped".to_owned()));
    assert_eq!(conjugate_action_verb("tag"), ("tagged".to_owned(), "tagged".to_owned()));
    assert_eq!(conjugate_action_verb("trim"), ("trimmed".to_owned(), "trimmed".to_owned()));
    assert_eq!(conjugate_action_verb("wrap"), ("wrapped".to_owned(), "wrapped".to_owned()));
    assert_eq!(conjugate_action_verb("log"), ("logged".to_owned(), "logged".to_owned()));
    assert_eq!(conjugate_action_verb("write"), ("wrote".to_owned(), "written".to_owned()));
}

#[test]
fn test_audit_dataset_on_jsonl_and_zst() {
    use lexq_gen::{AuditConfig, audit_dataset};

    let dir = std::env::temp_dir().join(format!("lexq_audit_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let scfg = GenerateConfig {
        seed: 4242,
        domain: Domain::Logic,
        format: OutputFormat::Jsonl,
        mode: GenMode::Rlvr,
        curriculum: CurriculumProfile::Balanced,
        compress: Compression::Zstd,
        out_dir: dir.clone(),
        target_tokens: 20_000,
        shard_tokens: 50_000,
        ..GenerateConfig::default()
    };
    let manifest = generate_stream_with_pack(&scfg, None).unwrap();
    assert!(!manifest.shards.is_empty());

    let rep = audit_dataset(&AuditConfig {
        input_path: dir.join(&manifest.shards[0]),
        max_records: None,
    })
    .unwrap();
    assert!(rep.total_records > 0);
    assert_eq!(rep.passed_records, rep.total_records);
    assert_eq!(rep.failed_records, 0);
    assert_eq!(rep.forbidden_tag_count, 0);
    assert_eq!(rep.non_en_count, 0);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_large_scale_50k_pack_o1_throughput() {
    use lexq_core::pack::schema::{
        AliasRec, CN_REL_NOT_USED_FOR, CN_REL_USED_FOR, ClaimRec, CnEdgeRec, DATE_FLAG_HAS_DAY,
        DATE_FLAG_HAS_MONTH, EntityRec, FLAG_CONCEPTNET, FLAG_KAIKKI, FLAG_WIKIDATA,
        FLAG_WIKIPEDIA_LEADS, FLAG_WORDNET, KAIKKI_ACTION_TRANSITIVE, KaikkiEntryRec,
        KaikkiSenseRec, PropertyMetaRec, SS_NOUN_ARTIFACT, SS_NOUN_FOOD, SS_NOUN_PERSON,
        SUBTYPE_CITY, SUBTYPE_COUNTRY, TYPE_PERSON, TYPE_PLACE, VAL_KIND_DATE_ISO,
        VAL_KIND_ENTITY_IDX, VAL_KIND_QTY, WN_FLAG_CONCRETE, WN_FLAG_MONOSEMOUS_DOMINANT,
        WN_POS_NOUN, WN_POS_VERB, WikiDocRec, WikiSentRec, WnHyperEdge, WnLemmaRec, WnSynsetRec,
    };
    use lexq_ingest::props::CURATED_PROPERTIES;
    use lexq_ingest::writer::{PackWriteData, StringArenaBuilder, write_pack_atomic};

    let out = std::env::temp_dir().join(format!("lexq_scale50k_{}.bin", std::process::id()));
    let _ = fs::remove_file(&out);

    let mut arena = StringArenaBuilder::new();
    let mut prop_meta = Vec::with_capacity(CURATED_PROPERTIES.len());
    for p in CURATED_PROPERTIES {
        prop_meta.push(PropertyMetaRec {
            pid: p.pid,
            domain_mask: p.domain_mask,
            label: arena.intern(p.label).unwrap(),
            trigger_keywords: arena.intern(p.trigger_keywords).unwrap(),
            range_kind: p.range_kind,
            is_functional: p.is_functional,
            is_temporal: p.is_temporal,
            _pad: [0; 5],
        });
    }

    // 50,000 entities: 0..2 Countries, 2..10002 Cities, 10002..50000 Persons
    let n_ents = 50_000usize;
    let mut entities = Vec::with_capacity(n_ents);
    let mut claims = Vec::with_capacity(n_ents * 2);
    let aliases: [AliasRec; 0] = [];
    let mut docs = Vec::with_capacity(5_000);
    let mut sents = Vec::with_capacity(10_000);

    let country_names = ["CountryAlpha", "CountryBeta"];
    for i in 0..n_ents {
        let claim_start = claims.len() as u32;
        if i < 2 {
            let lbl = arena.intern(country_names[i]).unwrap();
            claims.push(ClaimRec {
                prop_pid: 1082,
                val_kind: VAL_KIND_QTY,
                val_flags: 0,
                unit_id: 0,
                val_a: 10_000_000 + (i as i64) * 5_000_000,
                val_b: 1,
                qual_str: lexq_core::PackedStr::EMPTY,
            });
            claims.push(ClaimRec {
                prop_pid: 2046,
                val_kind: VAL_KIND_QTY,
                val_flags: 0,
                unit_id: 11, // km^2
                val_a: 100_000 + (i as i64) * 50_000,
                val_b: 1,
                qual_str: lexq_core::PackedStr::EMPTY,
            });
            entities.push(EntityRec {
                qid_num: (i + 1) as u64,
                label: lbl,
                alias_start: 0,
                alias_len: 0,
                claim_start,
                claim_len: 2,
                type_mask: TYPE_PLACE | SUBTYPE_COUNTRY,
                pop_score: 200,
            });
        } else if i < 10_002 {
            let name = format!("CityNode{i}");
            let lbl = arena.intern(&name).unwrap();
            let c_idx = (i % 2) as i64;
            claims.push(ClaimRec {
                prop_pid: 17,
                val_kind: VAL_KIND_ENTITY_IDX,
                val_flags: 0,
                unit_id: 0,
                val_a: c_idx,
                val_b: 0,
                qual_str: lexq_core::PackedStr::EMPTY,
            });
            claims.push(ClaimRec {
                prop_pid: 2046,
                val_kind: VAL_KIND_QTY,
                val_flags: 0,
                unit_id: 11,
                val_a: 100 + (i as i64),
                val_b: 1,
                qual_str: lexq_core::PackedStr::EMPTY,
            });
            entities.push(EntityRec {
                qid_num: (i + 1) as u64,
                label: lbl,
                alias_start: 0,
                alias_len: 0,
                claim_start,
                claim_len: 2,
                type_mask: TYPE_PLACE | SUBTYPE_CITY,
                pop_score: 80,
            });
        } else {
            let name = format!("PersonNode{i}");
            let lbl = arena.intern(&name).unwrap();
            let city_idx = 2 + (i % 100);
            claims.push(ClaimRec {
                prop_pid: 19,
                val_kind: VAL_KIND_ENTITY_IDX,
                val_flags: 0,
                unit_id: 0,
                val_a: city_idx as i64,
                val_b: 0,
                qual_str: lexq_core::PackedStr::EMPTY,
            });
            claims.push(ClaimRec {
                prop_pid: 569,
                val_kind: VAL_KIND_DATE_ISO,
                val_flags: DATE_FLAG_HAS_MONTH | DATE_FLAG_HAS_DAY,
                unit_id: 0,
                val_a: ClaimRec::pack_date_iso(1850 + (i as i32 % 140), 3, 15),
                val_b: 0,
                qual_str: lexq_core::PackedStr::EMPTY,
            });
            claims.push(ClaimRec {
                prop_pid: 2048,
                val_kind: VAL_KIND_QTY,
                val_flags: 0,
                unit_id: 10, // m
                val_a: 2 + (i as i64 % 50),
                val_b: 1,
                qual_str: lexq_core::PackedStr::EMPTY,
            });
            entities.push(EntityRec {
                qid_num: (i + 1) as u64,
                label: lbl,
                alias_start: 0,
                alias_len: 0,
                claim_start,
                claim_len: 3,
                type_mask: TYPE_PERSON,
                pop_score: 50,
            });
        }

        if (2..5_002).contains(&i) {
            let doc_idx = docs.len() as u32;
            let s_start = sents.len() as u32;
            let cname = country_names[i % 2];
            let s1 = format!("CityNode{i} is a major municipality situated in {cname}.");
            let s2 = format!("Surveyors recorded the municipal perimeter of CityNode{i} in 1924.");
            sents.push(WikiSentRec {
                text: arena.intern(&s1).unwrap(),
                doc_idx,
                sent_ord: 0,
                flags: 0,
            });
            sents.push(WikiSentRec {
                text: arena.intern(&s2).unwrap(),
                doc_idx,
                sent_ord: 1,
                flags: 0,
            });
            let dname = format!("CityNode{i}");
            docs.push(WikiDocRec {
                page_id: (i + 100) as u64,
                title: arena.intern(&dname).unwrap(),
                entity_idx: i as u32,
                sent_start: s_start,
                sent_len: 2,
                cat_mask: 1,
            });
        }
    }

    // 20,000 WordNet synsets (root animal/artifact + hyponyms + persons + foods)
    let mut wn_synsets = Vec::with_capacity(20_000);
    let mut wn_lemmas = Vec::with_capacity(20_000);
    let mut wn_hypers = Vec::with_capacity(20_000);
    let root_words = ["animal", "instrument", "curator", "apple"];
    let root_ss = [SS_NOUN_PERSON, SS_NOUN_ARTIFACT, SS_NOUN_PERSON, SS_NOUN_FOOD];
    for (idx, (&w, &ss)) in root_words.iter().zip(root_ss.iter()).enumerate() {
        let ls = wn_lemmas.len() as u32;
        wn_lemmas.push(WnLemmaRec {
            lemma: arena.intern(w).unwrap(),
            synset_idx: idx as u32,
            sense_rank: 1,
            sense_freq_pct: 95,
            starts_vowel_sound: 0,
            lemma_sense_count: 1,
        });
        wn_synsets.push(WnSynsetRec {
            synset_offset: (1000 + idx) as u32,
            pos: WN_POS_NOUN,
            supersense: ss,
            flags: WN_FLAG_CONCRETE | WN_FLAG_MONOSEMOUS_DOMINANT,
            hyper_len: 0,
            lemma_start: ls,
            lemma_len: 1,
            hyper_start: 0,
            antonym_synset_idx: u32::MAX,
        });
    }
    let person_terms = ["technician", "engineer", "curator", "chemist", "pilot"];
    let art_terms = ["compass", "lantern", "camera", "sensor", "microscope"];
    for idx in 4..20_000usize {
        let is_pers = idx % 2 == 0;
        let term = if is_pers {
            person_terms[idx % person_terms.len()]
        } else {
            art_terms[idx % art_terms.len()]
        };
        let parent_idx = if is_pers { 2 } else { 1 };
        let ls = wn_lemmas.len() as u32;
        wn_lemmas.push(WnLemmaRec {
            lemma: arena.intern(term).unwrap(),
            synset_idx: idx as u32,
            sense_rank: 1,
            sense_freq_pct: 95,
            starts_vowel_sound: 0,
            lemma_sense_count: 1,
        });
        let hs = wn_hypers.len() as u32;
        wn_hypers.push(WnHyperEdge {
            parent_synset_idx: parent_idx,
            rel_kind: 0,
        });
        wn_synsets.push(WnSynsetRec {
            synset_offset: (20_000 + idx) as u32,
            pos: WN_POS_NOUN,
            supersense: if is_pers { SS_NOUN_PERSON } else { SS_NOUN_ARTIFACT },
            flags: WN_FLAG_CONCRETE | WN_FLAG_MONOSEMOUS_DOMINANT,
            hyper_len: 1,
            lemma_start: ls,
            lemma_len: 1,
            hyper_start: hs,
            antonym_synset_idx: u32::MAX,
        });
    }

    // 10,000 Kaikki entries (clean action verbs + distinct nouns with non-leaking glosses)
    let mut kaikki_entries = Vec::with_capacity(10_000);
    let mut kaikki_senses = Vec::with_capacity(10_000);
    let k_nouns = [
        ("compass", "Magnetic navigation device indicating geographic north."),
        ("quartz", "Hard crystalline mineral used in precision clocks."),
        ("astrolabe", "Ancient astronomical handheld brass inclinometer."),
        ("barometer", "Scientific instrument measuring ambient atmospheric pressure."),
        ("lantern", "Portable protective glass housing for an illumination flame."),
    ];
    let k_verbs = ["inspect", "assemble", "calibrate", "archive", "steer"];
    for i in 0..10_000usize {
        let ss = kaikki_senses.len() as u32;
        if i % 5 == 0 {
            let v = k_verbs[i % k_verbs.len()];
            let gloss = arena.intern("Perform a careful deliberate physical operation on an object.").unwrap();
            kaikki_senses.push(KaikkiSenseRec {
                gloss,
                tags_mask: 0,
                wn_synset_idx: u32::MAX,
            });
            kaikki_entries.push(KaikkiEntryRec {
                word: arena.intern(v).unwrap(),
                sense_start: ss,
                sense_len: 1,
                morph_flags: KAIKKI_ACTION_TRANSITIVE,
                pos: WN_POS_VERB,
                is_en_only: 1,
                _pad: [0; 2],
            });
        } else {
            let (w, g) = k_nouns[i % k_nouns.len()];
            kaikki_senses.push(KaikkiSenseRec {
                gloss: arena.intern(g).unwrap(),
                tags_mask: 0,
                wn_synset_idx: u32::MAX,
            });
            kaikki_entries.push(KaikkiEntryRec {
                word: arena.intern(w).unwrap(),
                sense_start: ss,
                sense_len: 1,
                morph_flags: 0,
                pos: WN_POS_NOUN,
                is_en_only: 1,
                _pad: [0; 2],
            });
        }
    }

    // 10,000 ConceptNet edges
    let mut cn_edges = Vec::with_capacity(10_000);
    for i in 0..10_000usize {
        let is_pos = i % 2 == 0;
        cn_edges.push(CnEdgeRec {
            subj: arena.intern(if is_pos { "violin" } else { "hammer" }).unwrap(),
            obj: arena.intern(if is_pos { "music" } else { "swimming" }).unwrap(),
            subj_wn_synset: u32::MAX,
            obj_wn_synset: u32::MAX,
            rel: if is_pos { CN_REL_USED_FOR } else { CN_REL_NOT_USED_FOR },
            flags: 0,
            weight_q100: 300,
            edge_id_hash: i as u32,
        });
    }

    let pdata = PackWriteData {
        flags: FLAG_WIKIDATA | FLAG_WIKIPEDIA_LEADS | FLAG_WORDNET | FLAG_KAIKKI | FLAG_CONCEPTNET,
        entities: &entities,
        aliases: &aliases,
        claims: &claims,
        prop_meta: &prop_meta,
        wiki_docs: &docs,
        wiki_sents: &sents,
        wn_synsets: &wn_synsets,
        wn_lemmas: &wn_lemmas,
        wn_hypers: &wn_hypers,
        kaikki_entries: &kaikki_entries,
        kaikki_senses: &kaikki_senses,
        cn_edges: &cn_edges,
        arena: arena.bytes(),
    };
    write_pack_atomic(&out, &pdata).unwrap();

    let pack = KnowledgePack::open(&out).unwrap();
    assert_eq!(pack.entities().len(), 50_000);
    assert_eq!(pack.wn_synsets().len(), 20_000);

    let t0 = std::time::Instant::now();
    let cfg = GenerateConfig {
        seed: 9999,
        shard_id: 0,
        domain: Domain::Mixed,
        mode: GenMode::Rlvr,
        curriculum: CurriculumProfile::Balanced,
        ..GenerateConfig::default()
    };
    let samples = generate_batch_with_pack(&cfg, 1_000, Some(&pack)).unwrap();
    let elapsed = t0.elapsed();
    assert!(samples.len() >= 990);
    assert!(samples.iter().all(|s| s.verified));

    let mut seen_pillars = [false; 4];
    for s in &samples {
        seen_pillars[s.pillar as usize] = true;
    }
    assert!(seen_pillars.iter().all(|&x| x), "expected all 4 pillars at 50k scale");
    assert!(
        elapsed.as_secs_f64() < 10.0,
        "50k pack 1000-sample O(1) generation took unexpectedly long: {elapsed:?}"
    );

    let _ = fs::remove_file(&out);
}

#[test]
fn test_hard_tiers_zero_self_rejects_and_pretrain_human_prose() {
    use lexq_core::{DifficultyTier, SplitMix64};
    use lexq_gen::PackGenIndex;
    use lexq_gen::p1::generate_p1_sample;
    use lexq_gen::p2::generate_p2_sample;

    let (pack_path, pack) = build_m3_pack("pretrain_prose");
    let index = PackGenIndex::build(&pack);
    let mut scratch = VerifyScratch::new();

    // 1. Every Tier 1..=5 sample for drt_entity_state, drt_unsolvable_trap, constraint_numbered_list, syntax_isomorphism
    //    must pass verify_with_steps with prm_score == 1.0 (zero self-rejects!)
    let tiers = [
        DifficultyTier::Tier1,
        DifficultyTier::Tier2,
        DifficultyTier::Tier3,
        DifficultyTier::Tier4,
        DifficultyTier::Tier5,
    ];
    for (ti, &tier) in tiers.iter().enumerate() {
        for rep in 0..8u64 {
            let mut rng = SplitMix64::from_coords(777, ti as u32, rep, 0);
            for fam in [
                FamilyId::DrtEntityState,
                FamilyId::DrtUnsolvableTrap,
                FamilyId::ConstraintNumberedList,
            ] {
                let s = generate_p1_sample(rep, fam, tier, GenMode::Rlvr, Some(&pack), Some(&index), &mut rng);
                let step_refs: Vec<&str> = s.steps.iter().map(String::as_str).collect();
                let vr = verify_with_steps(
                    s.response.as_bytes(),
                    if step_refs.len() >= 2 { Some(&step_refs) } else { None },
                    &s.verifier_spec,
                    &mut scratch,
                );
                assert!(vr.outcome_ok && vr.format_ok, "{fam:?} {tier:?} failed: {vr:?}");
                if step_refs.len() >= 2 {
                    assert!(
                        (vr.prm_score - 1.0).abs() < 1e-9,
                        "{fam:?} {tier:?} PRM self-reject: {vr:?} steps={:?}",
                        s.steps
                    );
                }
            }

            let syn = generate_p2_sample(
                rep,
                FamilyId::SyntaxIsomorphism,
                tier,
                GenMode::Rlvr,
                &pack,
                &index,
                &mut rng,
            )
            .unwrap();
            let step_refs: Vec<&str> = syn.steps.iter().map(String::as_str).collect();
            let vr = verify_with_steps(syn.response.as_bytes(), Some(&step_refs), &syn.verifier_spec, &mut scratch);
            assert!(
                vr.outcome_ok && vr.format_ok && (vr.prm_score - 1.0).abs() < 1e-9,
                "SyntaxIsomorphism {tier:?} failed: {vr:?} steps={:?}",
                syn.steps
            );
        }
    }

    // 2. Pretrain world_clean_summary emits real `# <Title>\n<Wiki lead>` (never "Step 1: verify")
    //    and constraint_multi_rule emits real Wiki excerpts (never CFG slop "before inspection closes")
    let mut w_pre = [0u32; FamilyId::COUNT];
    w_pre[FamilyId::WorldCleanSummary.index()] = 500;
    w_pre[FamilyId::ConstraintMultiRule.index()] = 500;
    let pre_cfg = GenerateConfig {
        seed: 555,
        domain: Domain::Mixed,
        mode: GenMode::Pretrain,
        curriculum: CurriculumProfile::Hard,
        family_weights: w_pre,
        ..GenerateConfig::default()
    };
    let pre_samples = generate_batch_with_pack(&pre_cfg, 80, Some(&pack)).unwrap();
    let mut saw_wiki_lead = 0usize;
    let mut saw_multi_prose = 0usize;
    for s in &pre_samples {
        if s.family == FamilyId::WorldCleanSummary {
            saw_wiki_lead += 1;
            assert!(s.response.starts_with("# "), "expected markdown wiki lead, got: {}", s.response);
            assert!(!s.response.contains("Step 1: verify"));
        } else if s.family == FamilyId::ConstraintMultiRule {
            saw_multi_prose += 1;
            assert!(!s.response.contains("before inspection closes"), "CFG slop leaked in pretrain: {}", s.response);
        }
    }
    assert!(saw_wiki_lead >= 15 && saw_multi_prose >= 15);

    // 3. rag_claim_verify NotMentioned uses natural phrasing
    let mut w_rag = [0u32; FamilyId::COUNT];
    w_rag[FamilyId::RagClaimVerify.index()] = 100;
    let rag_cfg = GenerateConfig {
        seed: 556,
        domain: Domain::Rag,
        mode: GenMode::Rlvr,
        curriculum: CurriculumProfile::Balanced,
        family_weights: w_rag,
        ..GenerateConfig::default()
    };
    let rag_samples = generate_batch_with_pack(&rag_cfg, 80, Some(&pack)).unwrap();
    for s in &rag_samples {
        assert!(!s.prompt.contains("has date of birth"));
        assert!(!s.prompt.contains("has place of birth"));
    }

    let _ = fs::remove_file(&pack_path);
    let _ = fs::remove_file(pack_path.with_file_name("pack_stats.json"));
}

#[test]
fn test_generate_drill_exact_family_tier_and_dedup() {
    let (pack_path, pack) = build_m3_pack("drill_test");
    let index = PackGenIndex::build(&pack);
    let mut scratch = VerifyScratch::new();

    let targets = [
        (FamilyId::DrtEntityState, DifficultyTier::Tier4, 6usize),
        (FamilyId::SyntaxIsomorphism, DifficultyTier::Tier3, 6usize),
        (FamilyId::WorldQuantCompare, DifficultyTier::Tier3, 6usize),
        (FamilyId::RagClaimVerify, DifficultyTier::Tier2, 6usize),
        (FamilyId::RagExtractiveQa, DifficultyTier::Tier2, 4usize),
    ];

    for (idx, (family, tier, count)) in targets.iter().enumerate() {
        let first_batch = generate_drill_with_index(
            &DrillConfig {
                family: *family,
                tier: *tier,
                count: *count,
                seed: 700 + idx as u64,
                shard_id: 0,
                mode: GenMode::Rlvr,
                exclude_prompt_fps: Vec::new(),
                pack_path: None,
            },
            Some(&pack),
            Some(&index),
        )
        .unwrap();
        assert_eq!(first_batch.len(), *count, "family {family:?} should emit {count} drills");

        let mut seen_fps = HashSet::new();
        for s in &first_batch {
            assert_eq!(s.family, *family);
            assert_eq!(s.difficulty_tier, *tier);
            let fp = prompt_fingerprint(&s.prompt);
            assert!(seen_fps.insert(fp), "duplicate prompt in drill batch 1 for {family:?}");
            let vr = verify_with_steps(s.response.as_bytes(), None, &s.verifier_spec, &mut scratch);
            assert!(vr.outcome_ok && vr.format_ok, "drill sample failed verifier: {vr:?}");
        }

        let excluded: Vec<u64> = seen_fps.iter().copied().collect();
        let second_batch = generate_drill_with_index(
            &DrillConfig {
                family: *family,
                tier: *tier,
                count: *count,
                seed: 700 + idx as u64,
                shard_id: 0,
                mode: GenMode::Rlvr,
                exclude_prompt_fps: excluded,
                pack_path: None,
            },
            Some(&pack),
            Some(&index),
        )
        .unwrap();
        assert_eq!(second_batch.len(), *count, "family {family:?} should emit {count} unique batch-2 drills");
        for s in &second_batch {
            assert_eq!(s.family, *family);
            assert_eq!(s.difficulty_tier, *tier);
            let fp = prompt_fingerprint(&s.prompt);
            assert!(
                seen_fps.insert(fp),
                "drill batch 2 collided with excluded prompt fps for {family:?}"
            );
            let vr = verify_with_steps(s.response.as_bytes(), None, &s.verifier_spec, &mut scratch);
            assert!(vr.outcome_ok && vr.format_ok);
        }
    }

    let _ = fs::remove_file(&pack_path);
    let _ = fs::remove_file(pack_path.with_file_name("pack_stats.json"));
}

#[test]
fn test_shares_stem_utf8_char_boundary_safe() {
    use lexq_gen::p2::shares_stem;

    assert!(shares_stem("cafés", "The cafés opened early."));
    assert!(!shares_stem("fiancés", "The résumé was reviewed."));
}

fn build_wiki_only_realistic_pack(tag: &str) -> (PathBuf, KnowledgePack) {
    use lexq_core::pack::schema::{FLAG_WIKIPEDIA_LEADS, WikiDocRec, WikiSentRec};
    use lexq_ingest::props::CURATED_PROPERTIES;
    use lexq_ingest::writer::{PackWriteData, StringArenaBuilder, write_pack_atomic};

    let out = std::env::temp_dir().join(format!("lexq_wikionly_{tag}_{}.bin", std::process::id()));
    let _ = fs::remove_file(&out);

    let mut arena = StringArenaBuilder::new();
    let prop_meta: Vec<lexq_core::pack::schema::PropertyMetaRec> = CURATED_PROPERTIES
        .iter()
        .map(|p| lexq_core::pack::schema::PropertyMetaRec {
            pid: p.pid,
            domain_mask: p.domain_mask,
            label: arena.intern(p.label).unwrap(),
            trigger_keywords: arena.intern(p.trigger_keywords).unwrap(),
            range_kind: p.range_kind,
            is_functional: p.is_functional,
            is_temporal: p.is_temporal,
            _pad: [0; 5],
        })
        .collect();

    let articles = [
        (
            "Ada Lovelace",
            [
                "Ada Lovelace was born in 1815 in London and became famous for writing the first published algorithm intended for Charles Babbage's Analytical Engine despite widespread skepticism among nineteenth century engineers across Europe.",
                "In her extensive 1843 translation notes she explained how symbolic computing machines could compose music and manipulate general mathematical symbols beyond pure numerical calculation.",
            ],
        ),
        (
            "Grace Hopper",
            [
                "Grace Hopper completed her doctorate in mathematics at Yale University in 1934 and later pioneered machine independent programming languages including COBOL for naval and commercial computation across large institutional laboratories.",
                "Colleagues often recalled her famous demonstration with a 30 × 1 centimeter wire representing one nanosecond of signal travel time during crowded engineering lectures.",
            ],
        ),
        (
            "Alan Turing",
            [
                "Alan Turing introduced the theoretical computing model later called the Turing machine in 1936 while analyzing fundamental limits of mechanical decidability and formal mathematical logic at Cambridge.",
                "During World War Two his codebreaking group designed electromechanical Bombe machines that decrypted thousands of intercepted military messages each week at Bletchley Park.",
            ],
        ),
        (
            "Rosalind Franklin",
            [
                "Rosalind Franklin recorded X-ray diffraction Photo 51 at King's College London in 1952, providing crucial helical geometry measurements for nucleic acid structure analysis across structural biology research centers.",
                "Her later work on tobacco mosaic virus revealed how infectious ribonucleic acid strands sit protected inside precision spiral protein coats.",
            ],
        ),
    ];

    let mut wiki_docs = Vec::with_capacity(120);
    let mut wiki_sents = Vec::with_capacity(240);
    let fields = ["mathematics", "astronomy", "chemistry", "physics", "cartography", "botany"];
    let cities = ["London", "Cambridge", "Zurich", "Vienna", "Oxford", "Prague"];
    for i in 0..120usize {
        let base_idx = i % articles.len();
        let variant = i / articles.len();
        let (base_title, base_sents) = articles[base_idx];
        let title = if variant == 0 {
            base_title.to_owned()
        } else {
            format!("{base_title} Archive {variant}")
        };
        let year = 1810 + (i as i32 % 190);
        let field = fields[i % fields.len()];
        let city = cities[(i * 3 + 1) % cities.len()];
        let s1 = if variant == 0 {
            base_sents[0].to_owned()
        } else {
            format!(
                "{title} was established in {year} in {city} to advance experimental {field} instruments and long-term archival documentation across European scientific academies and regional observatories."
            )
        };
        let s2 = if variant == 0 {
            base_sents[1].to_owned()
        } else {
            format!(
                "Curators preserved calibration plates measuring 30 × 1 centimeters alongside annotated lecture manuscripts in the \"Classical Methods\" collection at {city}."
            )
        };

        let start = wiki_sents.len() as u32;
        for (ord, s) in [s1, s2].iter().enumerate() {
            wiki_sents.push(WikiSentRec {
                text: arena.intern(s).unwrap(),
                doc_idx: i as u32,
                sent_ord: ord as u16,
                flags: 0,
            });
        }
        wiki_docs.push(WikiDocRec {
            page_id: (10_000 + i) as u64,
            title: arena.intern(&title).unwrap(),
            entity_idx: u32::MAX,
            sent_start: start,
            sent_len: 2,
            cat_mask: 1,
        });
    }

    let data = PackWriteData {
        flags: FLAG_WIKIPEDIA_LEADS,
        entities: &[],
        aliases: &[],
        claims: &[],
        prop_meta: &prop_meta,
        wiki_docs: &wiki_docs,
        wiki_sents: &wiki_sents,
        wn_synsets: &[],
        wn_lemmas: &[],
        wn_hypers: &[],
        kaikki_entries: &[],
        kaikki_senses: &[],
        cn_edges: &[],
        arena: arena.bytes(),
    };
    write_pack_atomic(&out, &data).unwrap();
    let pack = KnowledgePack::open(&out).unwrap();
    (out, pack)
}

#[test]
fn test_real_wiki_pack_rag_extractive_qa_zero_freeze() {
    // 1. Realistic Wiki-only pack (long 30+ word sentences, UTF-8 '×', years, 0 Wikidata entities)
    let (wiki_path, wiki_pack) = build_wiki_only_realistic_pack("rag_qa_only");
    let wiki_out = std::env::temp_dir().join(format!("lexq_wikionly_stream_{}", std::process::id()));
    let _ = fs::remove_dir_all(&wiki_out);
    let mut w = [0u32; FamilyId::COUNT];
    w[FamilyId::RagClaimVerify.index()] = 100;
    w[FamilyId::RagExtractiveQa.index()] = 100;
    w[FamilyId::RagTwoDocConflict.index()] = 100;
    let cfg_wiki = GenerateConfig {
        seed: 707,
        shard_id: 0,
        domain: Domain::Rag,
        format: OutputFormat::Jsonl,
        mode: GenMode::Rlvr,
        curriculum: CurriculumProfile::Balanced,
        compress: Compression::None,
        out_dir: wiki_out.clone(),
        target_tokens: 40_000,
        shard_tokens: 40_000,
        pack_path: None,
        family_weights: w,
        ..GenerateConfig::default()
    };
    let man_wiki = generate_stream_with_pack(&cfg_wiki, Some(&wiki_pack)).unwrap();
    assert!(
        man_wiki.frozen_families.is_empty(),
        "wiki-only pack froze families: {:?}",
        man_wiki.frozen_families
    );
    let qa_cnt = *man_wiki.by_family.get("rag_extractive_qa").unwrap_or(&0);
    let qa_rej = *man_wiki.verify_rejects_by_family.get("rag_extractive_qa").unwrap_or(&0);
    assert!(qa_cnt >= 20, "expected >= 20 rag_extractive_qa samples, got {qa_cnt}");
    assert!(
        qa_cnt >= qa_rej,
        "expected >=50% acceptance for rag_extractive_qa, got ok={qa_cnt}, rej={qa_rej}"
    );
    assert!(*man_wiki.by_family.get("rag_claim_verify").unwrap_or(&0) >= 20);
    assert!(*man_wiki.by_family.get("rag_two_doc_conflict").unwrap_or(&0) >= 20);
    let _ = fs::remove_dir_all(&wiki_out);
    let _ = fs::remove_file(&wiki_path);

    // 2. Mixed Wikidata + Wiki pack (fixture pack with linked claims + Wiki leads)
    let (m3_path, m3_pack) = build_m3_pack("rag_qa_m3");
    let m3_out = std::env::temp_dir().join(format!("lexq_m3rag_stream_{}", std::process::id()));
    let _ = fs::remove_dir_all(&m3_out);
    let cfg_m3 = GenerateConfig {
        seed: 808,
        shard_id: 0,
        domain: Domain::Rag,
        format: OutputFormat::Jsonl,
        mode: GenMode::Rlvr,
        curriculum: CurriculumProfile::Balanced,
        compress: Compression::None,
        out_dir: m3_out.clone(),
        target_tokens: 40_000,
        shard_tokens: 40_000,
        pack_path: None,
        ..GenerateConfig::default()
    };
    let man_m3 = generate_stream_with_pack(&cfg_m3, Some(&m3_pack)).unwrap();
    assert!(
        man_m3.frozen_families.is_empty(),
        "m3 RAG froze families: {:?}",
        man_m3.frozen_families
    );
    let m3_qa_cnt = *man_m3.by_family.get("rag_extractive_qa").unwrap_or(&0);
    let m3_qa_rej = *man_m3.verify_rejects_by_family.get("rag_extractive_qa").unwrap_or(&0);
    assert!(m3_qa_cnt >= 20, "m3 rag_extractive_qa too low: {m3_qa_cnt}");
    assert!(
        m3_qa_cnt >= m3_qa_rej,
        "m3 rag_extractive_qa acceptance < 50%: ok={m3_qa_cnt}, rej={m3_qa_rej}"
    );
    let _ = fs::remove_dir_all(&m3_out);
    let _ = fs::remove_file(&m3_path);
    let _ = fs::remove_file(m3_path.with_file_name("pack_stats.json"));
}

#[test]
fn test_p1_and_p4_sft_rlvr_gold_verifier_100pct_parity() {
    let (pack_path, pack) = build_m3_pack("parity_p1_p4");
    let mut scratch = VerifyScratch::new();
    let target_families = [
        FamilyId::DrtTransitiveOrder,
        FamilyId::DrtEntityState,
        FamilyId::DrtScheduleGrid,
        FamilyId::DrtUnsolvableTrap,
        FamilyId::ConstraintNumberedList,
        FamilyId::ConstraintStrictJson,
        FamilyId::ConstraintMultiRule,
        FamilyId::RagClaimVerify,
        FamilyId::RagExtractiveQa,
        FamilyId::RagTwoDocConflict,
    ];

    for fam in target_families {
        for mode in [GenMode::Sft, GenMode::Rlvr] {
            let cfg = GenerateConfig {
                seed: 9001 + fam.index() as u64,
                shard_id: 0,
                domain: fam.domain(),
                mode,
                curriculum: CurriculumProfile::Balanced,
                families: vec![fam],
                ..GenerateConfig::default()
            };
            let pk_opt = if fam.pillar() == Pillar::Logic {
                None
            } else {
                Some(&pack)
            };
            let samples = generate_batch_with_pack(&cfg, 20, pk_opt).unwrap();
            assert_eq!(samples.len(), 20, "{fam:?} ({mode:?}) expected 20 samples");
            for s in &samples {
                let step_refs: Vec<&str> = s.steps.iter().map(String::as_str).collect();
                let steps_opt = (!step_refs.is_empty()).then_some(step_refs.as_slice());
                let vr = verify_with_steps(s.response.as_bytes(), steps_opt, &s.verifier_spec, &mut scratch);
                assert!(
                    vr.outcome_ok && vr.format_ok,
                    "{fam:?} ({mode:?}) failed verifier: {vr:?} resp={}",
                    s.response
                );
                let step_scores = if step_refs.len() >= 2 {
                    lexq_verify::score_lexq_steps(&step_refs, Some(&s.verifier_spec)).steps
                } else {
                    Vec::new()
                };
                let rew = compute_grpo_reward_for_spec(
                    &vr,
                    &s.verifier_spec,
                    &step_refs,
                    &step_scores,
                    vr.prm_score,
                );
                assert!(
                    rew >= 0.95 - 1e-9,
                    "{fam:?} ({mode:?}) GRPO reward {rew} < 0.95 (vr={vr:?})"
                );
            }
        }
    }

    let _ = fs::remove_file(&pack_path);
    let _ = fs::remove_file(pack_path.with_file_name("pack_stats.json"));
}

#[test]
fn test_curriculum_tiers_and_families_filters() {
    let easy_cfg = GenerateConfig {
        seed: 1234,
        shard_id: 0,
        domain: Domain::Logic,
        mode: GenMode::Rlvr,
        curriculum: CurriculumProfile::Easy,
        ..GenerateConfig::default()
    };
    let easy_samples = generate_batch_with_pack(&easy_cfg, 100, None).unwrap();
    let tier12 = easy_samples
        .iter()
        .filter(|s| matches!(s.difficulty_tier, DifficultyTier::Tier1 | DifficultyTier::Tier2))
        .count();
    assert!(tier12 >= 80, "Easy curriculum should heavily favor tier 1..2, got {tier12}/100");
    assert!(easy_samples.iter().all(|s| s.difficulty_tier <= DifficultyTier::Tier3));

    let tier_mask = CurriculumProfile::parse_tier_mask_csv("1,2").unwrap();
    let filtered_cfg = GenerateConfig {
        seed: 5678,
        shard_id: 0,
        domain: Domain::Logic,
        mode: GenMode::Rlvr,
        curriculum: CurriculumProfile::Hard,
        tier_mask,
        families: vec![FamilyId::ConstraintMultiRule, FamilyId::DrtEntityState],
        ..GenerateConfig::default()
    };
    let filtered = generate_batch_with_pack(&filtered_cfg, 40, None).unwrap();
    assert_eq!(filtered.len(), 40);
    for s in &filtered {
        assert!(matches!(s.difficulty_tier, DifficultyTier::Tier1 | DifficultyTier::Tier2));
        assert!(matches!(
            s.family,
            FamilyId::ConstraintMultiRule | FamilyId::DrtEntityState
        ));
    }
}

#[test]
fn test_surface_diversity_and_100pct_gold_parity() {
    use lexq_verify::{compute_grpo_reward_for_spec, score_lexq_steps};

    let (pack_path, pack) = build_m3_pack("diversity_100pct");
    let index = PackGenIndex::build(&pack);
    let mut scratch = VerifyScratch::new();

    let mut json_keys_seen: HashSet<String> = HashSet::new();
    let mut json_open_seen: HashSet<String> = HashSet::new();
    let mut order_open_seen: HashSet<String> = HashSet::new();
    let mut order_arrow_count = 0usize;
    let mut order_comma_count = 0usize;
    let mut state_open_seen: HashSet<String> = HashSet::new();
    let mut state_colon_count = 0usize;
    let mut state_eq_count = 0usize;
    let mut nli_fmt_seen: HashSet<u8> = HashSet::new();
    let mut nli_open_seen: HashSet<String> = HashSet::new();
    let mut abs_phrases_seen: HashSet<String> = HashSet::new();
    let mut conflict_fmt_seen: HashSet<u8> = HashSet::new();

    let all_fams = [
        FamilyId::DrtTransitiveOrder,
        FamilyId::DrtEntityState,
        FamilyId::DrtScheduleGrid,
        FamilyId::DrtUnsolvableTrap,
        FamilyId::ConstraintNumberedList,
        FamilyId::ConstraintStrictJson,
        FamilyId::ConstraintMultiRule,
        FamilyId::NatlogMonotonicity,
        FamilyId::SyntaxIsomorphism,
        FamilyId::LexSenseContrast,
        FamilyId::CommonsenseConflict,
        FamilyId::WorldCleanSummary,
        FamilyId::WorldTemporalMath,
        FamilyId::WorldTwoHopGraph,
        FamilyId::WorldQuantCompare,
        FamilyId::RagClaimVerify,
        FamilyId::RagExtractiveQa,
        FamilyId::RagTwoDocConflict,
    ];

    for fam in all_fams {
        let mut w = [0u32; FamilyId::COUNT];
        w[fam.index()] = 100;
        let count = if matches!(fam, FamilyId::ConstraintStrictJson | FamilyId::DrtTransitiveOrder | FamilyId::DrtEntityState | FamilyId::RagClaimVerify | FamilyId::RagExtractiveQa | FamilyId::RagTwoDocConflict) {
            48
        } else {
            16
        };
        let cfg = GenerateConfig {
            seed: 4242 + fam.index() as u64,
            shard_id: 0,
            domain: fam.pillar().domain(),
            mode: GenMode::Rlvr,
            curriculum: CurriculumProfile::Balanced,
            family_weights: w,
            ..GenerateConfig::default()
        };
        let samples = generate_batch_with_pack(&cfg, count, Some(&pack)).unwrap();
        assert!(!samples.is_empty(), "empty samples for {fam:?}");
        for s in &samples {
            let vr = verify_with_steps(s.response.as_bytes(), None, &s.verifier_spec, &mut scratch);
            assert!(
                vr.outcome_ok && vr.format_ok,
                "{fam:?} failed verifier: {:?} resp={} spec={:?}",
                vr.error_kind,
                s.response,
                s.verifier_spec
            );
            let step_refs: Vec<&str> = s.steps.iter().map(String::as_str).collect();
            let prm = if step_refs.is_empty() {
                None
            } else {
                Some(score_lexq_steps(&step_refs, Some(&s.verifier_spec)))
            };
            let step_scores = prm.as_ref().map_or(&[][..], |r| r.steps.as_slice());
            let rw = compute_grpo_reward_for_spec(
                &vr,
                &s.verifier_spec,
                &step_refs,
                step_scores,
                prm.as_ref().map(|r| r.overall_score).unwrap_or(0.0),
            );
            assert!(rw >= 0.95 - 1e-9, "{fam:?} reward {rw} < 0.95");

            let open_tok = s.prompt.split_whitespace().take(2).collect::<Vec<_>>().join(" ");
            match fam {
                FamilyId::ConstraintStrictJson => {
                    json_open_seen.insert(open_tok);
                    if let Some(first_key) = s.response.trim_start_matches('{').split(':').next() {
                        json_keys_seen.insert(first_key.to_owned());
                    }
                }
                FamilyId::DrtTransitiveOrder => {
                    order_open_seen.insert(open_tok);
                    let last = s.response.lines().last().unwrap_or("");
                    if last.contains(" -> ") {
                        order_arrow_count += 1;
                    } else if last.contains(", ") {
                        order_comma_count += 1;
                    }
                }
                FamilyId::DrtEntityState => {
                    state_open_seen.insert(open_tok);
                    let last = s.response.lines().last().unwrap_or("");
                    if last.contains("; ") {
                        state_colon_count += 1;
                    } else if last.contains('=') {
                        state_eq_count += 1;
                    }
                }
                FamilyId::RagClaimVerify => {
                    nli_open_seen.insert(open_tok);
                    let last = s.response.lines().last().unwrap_or("");
                    if s.response.contains(" | Span: ") {
                        nli_fmt_seen.insert(1);
                    } else if last.trim_start().starts_with('{') {
                        nli_fmt_seen.insert(2);
                    } else {
                        nli_fmt_seen.insert(0);
                    }
                }
                FamilyId::RagExtractiveQa => {
                    if let lexq_verify::VerifierSpec::AbstentionCheck { should_abstain: true, .. } = &s.verifier_spec {
                        abs_phrases_seen.insert(s.final_answer.clone());
                    }
                }
                FamilyId::RagTwoDocConflict => {
                    let last = s.response.lines().last().unwrap_or("");
                    if last.trim_start().starts_with('{') {
                        conflict_fmt_seen.insert(1);
                    } else {
                        conflict_fmt_seen.insert(0);
                    }
                }
                _ => {}
            }
        }
    }

    let _ = index;
    assert!(json_keys_seen.len() >= 4, "expected >=4 JSON schema profiles, got {json_keys_seen:?}");
    assert!(json_open_seen.len() >= 3, "expected >=3 JSON prompt openings, got {json_open_seen:?}");
    assert!(order_open_seen.len() >= 3, "expected >=3 order prompt openings, got {order_open_seen:?}");
    assert!(order_arrow_count > 0 && order_comma_count > 0, "expected arrow & comma order answers");
    assert!(state_open_seen.len() >= 3, "expected >=3 entity_state openings, got {state_open_seen:?}");
    assert!(state_colon_count > 0 && state_eq_count > 0, "expected colon & equals KV answers");
    assert!(nli_fmt_seen.len() >= 2, "expected >=2 NLI output formats, got {nli_fmt_seen:?}");
    assert!(nli_open_seen.len() >= 3, "expected >=3 NLI openings, got {nli_open_seen:?}");
    assert!(abs_phrases_seen.len() >= 3, "expected >=3 abstention phrases, got {abs_phrases_seen:?}");
    assert!(conflict_fmt_seen.len() >= 2, "expected >=2 conflict formats, got {conflict_fmt_seen:?}");

    let _ = fs::remove_file(&pack_path);
    let _ = fs::remove_file(pack_path.with_file_name("pack_stats.json"));
}

#[test]
fn test_phase2_drt_markovian_state_and_p1_p3_p4_quality() {
    let (pack_path, pack) = build_m3_pack("phase2_quality");
    let mut scratch = VerifyScratch::new();

    // 1. Markovian 0-KV state + <= 28-word steps across all tiers for DrtEntityState
    let state_cfg = GenerateConfig {
        seed: 20261,
        domain: Domain::Logic,
        mode: GenMode::Rlvr,
        families: vec![FamilyId::DrtEntityState],
        tier_mask: 0b0001_1111,
        ..GenerateConfig::default()
    };
    let state_samples = generate_batch_with_pack(&state_cfg, 30, None).unwrap();
    assert_eq!(state_samples.len(), 30);
    let mut saw_semi_state = false;
    for s in &state_samples {
        assert!(s.steps.len() >= 2);
        for st in &s.steps {
            assert!(
                count_words_bytes(st.as_bytes()) <= 28,
                "step exceeded 28 words: {st}"
            );
            if st.contains(';') && st.contains('=') {
                saw_semi_state = true;
            }
        }
        let step_refs: Vec<&str> = s.steps.iter().map(String::as_str).collect();
        let v = verify_with_steps(s.response.as_bytes(), Some(&step_refs), &s.verifier_spec, &mut scratch);
        assert!(v.outcome_ok && v.format_ok, "state sample failed verify: {v:?}");
        let prm = score_lexq_steps(&step_refs, Some(&s.verifier_spec));
        assert!(prm.overall_score >= 0.99, "state sample PRM {} < 0.99", prm.overall_score);
    }
    assert!(saw_semi_state, "expected Markovian semicolon KV state steps");

    // 2. VAL_KIND_SCALED_DECIMAL leading zero and sign preservation
    for (val_a, val_b, expected) in [
        (105_i64, 2_i64, "1.05"),
        (-5_i64, 2_i64, "-0.05"),
        (200_i64, 2_i64, "2"),
        (150_i64, 2_i64, "1.5"),
    ] {
        let rec = ClaimRec {
            prop_pid: 1,
            val_kind: VAL_KIND_SCALED_DECIMAL,
            val_flags: 0,
            unit_id: 0,
            val_a,
            val_b,
            qual_str: PackedStr::EMPTY,
        };
        let (s, _) = format_claim_value(&pack, &rec).unwrap();
        assert_eq!(s, expected);
    }

    // 3. WorldQuantCompare clean decimals + non-trivial conversion target (allow_equivalent_units == false)
    let qcfg = GenerateConfig {
        seed: 20262,
        domain: Domain::World,
        mode: GenMode::Rlvr,
        families: vec![FamilyId::WorldQuantCompare],
        tier_mask: 0b0001_1111,
        ..GenerateConfig::default()
    };
    let q_samples = generate_batch_with_pack(&qcfg, 24, Some(&pack)).unwrap();
    assert_eq!(q_samples.len(), 24);
    for s in &q_samples {
        assert!(
            !s.final_answer.contains('/'),
            "WorldQuantCompare emitted ugly fraction: {}",
            s.final_answer
        );
        let step_refs: Vec<&str> = s.steps.iter().map(String::as_str).collect();
        let v = verify_with_steps(s.response.as_bytes(), Some(&step_refs), &s.verifier_spec, &mut scratch);
        let prm = score_lexq_steps(&step_refs, Some(&s.verifier_spec));
        let rew = compute_grpo_reward_for_spec(&v, &s.verifier_spec, &step_refs, &prm.steps, prm.overall_score);
        assert!(rew >= 0.95, "WorldQuantCompare gold failed reward={rew}: {} / {v:?}", s.response);
    }

    // 4. P4 `the` stripping on mutate_unique_span & NLI class diversity + QA/Conflict pass
    assert_eq!(
        mutate_unique_span("He lived in the United Kingdom.", "United Kingdom", "France").as_deref(),
        Some("He lived in France.")
    );
    assert_eq!(
        mutate_unique_span("The Netherlands sits near sea level.", "Netherlands", "Belgium").as_deref(),
        Some("Belgium sits near sea level.")
    );
    assert_eq!(
        mutate_unique_span("Born in France.", "France", "United States").as_deref(),
        Some("Born in the United States.")
    );

    let rcfg = GenerateConfig {
        seed: 20263,
        domain: Domain::Rag,
        mode: GenMode::Rlvr,
        families: vec![
            FamilyId::RagClaimVerify,
            FamilyId::RagExtractiveQa,
            FamilyId::RagTwoDocConflict,
        ],
        tier_mask: 0b0001_1111,
        ..GenerateConfig::default()
    };
    let r_samples = generate_batch_with_pack(&rcfg, 48, Some(&pack)).unwrap();
    assert_eq!(r_samples.len(), 48);
    let mut saw_sup = false;
    let mut saw_ref = false;
    let mut saw_nm = false;
    for s in &r_samples {
        if let VerifierSpec::NliWithSpan { label, .. } = &s.verifier_spec {
            match label {
                NliLabel::Supported => saw_sup = true,
                NliLabel::Refuted => saw_ref = true,
                NliLabel::NotMentioned => saw_nm = true,
            }
        }
        let step_refs: Vec<&str> = s.steps.iter().map(String::as_str).collect();
        let v = verify_with_steps(s.response.as_bytes(), Some(&step_refs), &s.verifier_spec, &mut scratch);
        let prm = score_lexq_steps(&step_refs, Some(&s.verifier_spec));
        let rew = compute_grpo_reward_for_spec(&v, &s.verifier_spec, &step_refs, &prm.steps, prm.overall_score);
        assert!(rew >= 0.95, "P4 gold failed reward={rew}: {:?} / {:?}", s.family, v);
    }
    assert!(
        saw_sup && saw_ref && saw_nm,
        "expected all 3 NLI classes (sup={saw_sup}, ref={saw_ref}, nm={saw_nm})"
    );

    let _ = fs::remove_file(&pack_path);
    let _ = fs::remove_file(pack_path.with_file_name("pack_stats.json"));
}

#[test]
fn test_phase3_pure_pretrain_stages_split_and_audit() {
    let (pack_path, pack) = build_m3_pack("phase3_pretrain");

    // 1. P-Stage 0 vs P-Stage 3 stream + companion .verify.jsonl.zst + audit_dataset_with_mode
    let s0_dir = std::env::temp_dir().join(format!("lexq_p3_s0_{}", std::process::id()));
    let s3_dir = std::env::temp_dir().join(format!("lexq_p3_s3_{}", std::process::id()));
    let _ = fs::remove_dir_all(&s0_dir);
    let _ = fs::remove_dir_all(&s3_dir);

    let cfg_s0 = GenerateConfig {
        seed: 30301,
        domain: Domain::Mixed,
        format: OutputFormat::Textbook,
        mode: GenMode::Pretrain,
        curriculum: CurriculumProfile::Stage0,
        compress: Compression::Zstd,
        out_dir: s0_dir.clone(),
        target_tokens: 18_000,
        shard_tokens: 50_000,
        pack_path: Some(pack_path.clone()),
        split: PackSplit::Train,
        ..GenerateConfig::default()
    };
    let man0 = generate_stream_with_pack(&cfg_s0, Some(&pack)).unwrap();
    assert!(!man0.verify_shards.is_empty(), "Stage0 Textbook pretrain must emit companion verify shard");
    assert_eq!(man0.shards.len(), man0.verify_shards.len());
    // Stage 0 has 0% ST-4
    for st4_fam in ["drt_unsolvable_trap", "rag_claim_verify", "rag_extractive_qa", "rag_two_doc_conflict"] {
        assert_eq!(man0.by_family.get(st4_fam).copied().unwrap_or(0), 0, "Stage0 emitted ST-4 family {st4_fam}");
    }
    let t1_cnt = man0.by_tier.get("tier_1").copied().unwrap_or(0);
    assert!(t1_cnt * 100 >= man0.total_samples * 85, "Stage0 should be >=85% tier_1, got {t1_cnt}/{}", man0.total_samples);

    let audit0 = audit_dataset_with_mode(
        &AuditConfig {
            input_path: s0_dir.join(&man0.shards[0]),
            max_records: None,
        },
        Some(GenMode::Pretrain),
        None,
    )
    .unwrap();
    assert_eq!(audit0.failed_records, 0, "Stage0 audit failed: {audit0:?}");
    assert_eq!(audit0.forbidden_tag_count, 0);
    assert_eq!(audit0.non_en_count, 0);
    assert_eq!(audit0.duplicate_prompt_count, 0);
    assert_eq!(audit0.passed_records, man0.total_samples);

    let cfg_s3 = GenerateConfig {
        seed: 30302,
        domain: Domain::Mixed,
        format: OutputFormat::ChatMl,
        mode: GenMode::Pretrain,
        curriculum: CurriculumProfile::Stage3,
        compress: Compression::Zstd,
        out_dir: s3_dir.clone(),
        target_tokens: 18_000,
        shard_tokens: 50_000,
        pack_path: Some(pack_path.clone()),
        split: PackSplit::Train,
        ..GenerateConfig::default()
    };
    let man3 = generate_stream_with_pack(&cfg_s3, Some(&pack)).unwrap();
    assert!(!man3.verify_shards.is_empty());
    let audit3 = audit_dataset_with_mode(
        &AuditConfig {
            input_path: s3_dir.join(&man3.shards[0]),
            max_records: None,
        },
        Some(GenMode::Pretrain),
        None,
    )
    .unwrap();
    assert_eq!(audit3.failed_records, 0, "Stage3 audit failed: {audit3:?}");

    // Negative check: raw .txt containing <think> without verify manifest is rejected
    let bad_txt = s0_dir.join("tampered.txt");
    fs::write(&bad_txt, "Problem:\nTest\n\nSolution:\n<think>oops</think>Final answer: 1\n").unwrap();
    let bad_rep = audit_dataset_with_mode(
        &AuditConfig {
            input_path: bad_txt.clone(),
            max_records: None,
        },
        Some(GenMode::Pretrain),
        None,
    )
    .unwrap();
    assert!(bad_rep.failed_records > 0 && bad_rep.forbidden_tag_count > 0);

    // 2. PackSplit::Train vs PackSplit::Eval deterministic isolation (zero P1 skin overlap + clean World prose formatting)
    let tr_cfg = GenerateConfig {
        seed: 30303,
        domain: Domain::Logic,
        mode: GenMode::Pretrain,
        families: vec![
            FamilyId::DrtTransitiveOrder,
            FamilyId::DrtEntityState,
            FamilyId::DrtScheduleGrid,
            FamilyId::ConstraintStrictJson,
            FamilyId::ConstraintMultiRule,
        ],
        split: PackSplit::Train,
        ..GenerateConfig::default()
    };
    let ev_cfg = GenerateConfig {
        seed: 30304,
        domain: Domain::Logic,
        mode: GenMode::Rlvr,
        families: vec![
            FamilyId::DrtTransitiveOrder,
            FamilyId::DrtEntityState,
            FamilyId::DrtScheduleGrid,
            FamilyId::ConstraintStrictJson,
            FamilyId::ConstraintMultiRule,
        ],
        split: PackSplit::Eval,
        ..GenerateConfig::default()
    };
    let tr_batch = generate_batch_with_pack(&tr_cfg, 60, None).unwrap();
    let ev_batch = generate_batch_with_pack(&ev_cfg, 60, None).unwrap();
    let tr_skins: HashSet<u16> = tr_batch.iter().map(|s| s.template_id).collect();
    let ev_skins: HashSet<u16> = ev_batch.iter().map(|s| s.template_id).collect();
    assert!(
        tr_skins.is_disjoint(&ev_skins),
        "Train and Eval skins must be disjoint: {tr_skins:?} vs {ev_skins:?}"
    );

    // Check PackSplit entity/doc partition helpers on large-pack sizes
    for q in 0..50u64 {
        assert_ne!(
            PackSplit::Train.allows_entity_qid(q, 500),
            PackSplit::Eval.allows_entity_qid(q, 500)
        );
        assert_ne!(
            PackSplit::Train.allows_doc_id(q, 500),
            PackSplit::Eval.allows_doc_id(q, 500)
        );
    }

    // Check pretrain_prose textbook formatting emits clean article without Problem:/Solution: wrapper
    let w_cfg = GenerateConfig {
        seed: 30305,
        domain: Domain::World,
        mode: GenMode::Pretrain,
        families: vec![FamilyId::WorldCleanSummary],
        ..GenerateConfig::default()
    };
    let w_samples = generate_batch_with_pack(&w_cfg, 12, Some(&pack)).unwrap();
    let saw_raw_prose = w_samples.iter().any(|s| {
        s.rule_tags.contains(&"pretrain_prose") && !format_sample(s, OutputFormat::Textbook).starts_with("Problem:")
    });
    assert!(saw_raw_prose, "expected pure pretrain_prose formatting in WorldCleanSummary");

    let _ = fs::remove_dir_all(&s0_dir);
    let _ = fs::remove_dir_all(&s3_dir);
    let _ = fs::remove_file(&pack_path);
    let _ = fs::remove_file(pack_path.with_file_name("pack_stats.json"));
}

#[test]
fn test_item5_cross_topic_lessons_multi_paragraph_and_audit() {
    use lexq_gen::{
        LessonConfig, generate_lesson_batch_with_pack_and_index,
        generate_lesson_stream_with_pack_and_index,
    };

    let tmp_dir = std::env::temp_dir().join(format!("lexq_item5_lessons_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();

    // Build a multi-section XML doc matching an entity plus existing mini fixtures
    let xml_path = tmp_dir.join("multisec_wiki.xml");
    let xml_doc = concat!(
        "<mediawiki>\n",
        "  <page>\n",
        "    <title>Albert Einstein</title>\n",
        "    <ns>0</ns>\n",
        "    <id>5001</id>\n",
        "    <revision>\n",
        "      <text xml:space=\"preserve\">Albert Einstein was a German-born theoretical physicist who developed the theory of relativity and transformed modern physics during the twentieth century. His work also advanced quantum theory through the explanation of the photoelectric effect.\n\n",
        "== Academic work ==\n",
        "While working at the patent office in Bern he published four foundational papers in 1905 addressing Brownian motion, special relativity, and mass energy equivalence. These publications established new analytical frameworks across physics and applied mathematics.\n\n",
        "== Later years ==\n",
        "In his later decades he held a professorship at Princeton and continued studying unified field equations alongside international scientific diplomacy.\n\n",
        "== References ==\n",
        "IGNORED_REF_SENTENCE citation text that must not enter the pack.\n",
        "</text>\n",
        "    </revision>\n",
        "  </page>\n",
        "  <page>\n",
        "    <title>Marie Curie</title>\n",
        "    <ns>0</ns>\n",
        "    <id>5002</id>\n",
        "    <revision>\n",
        "      <text xml:space=\"preserve\">Marie Curie was a Polish and French physicist and chemist who pioneered quantitative research on radioactivity in Paris laboratories. She was the first person to receive Nobel Prizes in two distinct scientific fields.\n\n",
        "== Discoveries ==\n",
        "Her careful chemical separations of pitchblende ore revealed both polonium and radium while establishing precise radiation measurement standards used in medicine and physics.\n\n",
        "== See also ==\n",
        "IGNORED_SEE_ALSO link list.\n",
        "</text>\n",
        "    </revision>\n",
        "  </page>\n",
        "</mediawiki>\n"
    );
    fs::write(&xml_path, xml_doc.as_bytes()).unwrap();

    let pack_path = tmp_dir.join("pack.bin");
    let ing_cfg = IngestConfig {
        out_path: pack_path.clone(),
        wikidata_path: Some(fixtures_dir().join("wikidata_mini.jsonl.zst")),
        wiki_leads_path: Some(xml_path),
        wordnet_dir: Some(fixtures_dir().join("wordnet_mini")),
        kaikki_path: Some(fixtures_dir().join("kaikki_mini.jsonl.zst")),
        conceptnet_path: Some(fixtures_dir().join("conceptnet_mini.csv.gz")),
        min_sitelinks: 3,
        max_wiki_bytes: 4800,
        include_wiki_sections: true,
        ..IngestConfig::default()
    };
    run_ingest(&ing_cfg).unwrap();
    let pack = KnowledgePack::open(&pack_path).unwrap();

    // 1. Batch generation
    let lcfg = LessonConfig {
        seed: 4242,
        shard_id: 0,
        split: PackSplit::All,
        compress: Compression::Zstd,
        out_dir: tmp_dir.join("lessons_out"),
        target_tokens: 6000,
        shard_tokens: 50000,
        core_first: true,
        pack_path: Some(pack_path.clone()),
        ..LessonConfig::default()
    };
    let batch = generate_lesson_batch_with_pack_and_index(&lcfg, 6, &pack, None).unwrap();
    assert!(!batch.is_empty(), "expected cross-topic lessons");
    let mut scratch = VerifyScratch::new();
    for lesson in &batch {
        assert!(lesson.approx_tokens > 0);
        assert!(lesson.bridges.len() >= 2, "lesson bridges too narrow: {:?}", lesson.bridges);
        assert!(!lesson.checks.is_empty());
        for chk in &lesson.checks {
            let srefs: Vec<&str> = chk.steps.iter().map(String::as_str).collect();
            let vr = verify_with_steps(
                chk.response.as_bytes(),
                (!srefs.is_empty()).then_some(srefs.as_slice()),
                &chk.verifier_spec,
                &mut scratch,
            );
            assert!(vr.outcome_ok && vr.format_ok, "lesson check failed verify: {vr:?}");
        }
    }

    // 2. Streaming + audit_dataset_with_mode(..., Pretrain, None)
    let man = generate_lesson_stream_with_pack_and_index(&lcfg, &pack, None).unwrap();
    assert!(man.total_lessons > 0 && man.total_checks > 0);
    assert_eq!(man.shards.len(), man.verify_shards.len());
    let audit = audit_dataset_with_mode(
        &AuditConfig {
            input_path: lcfg.out_dir.join(&man.shards[0]),
            max_records: None,
        },
        Some(GenMode::Pretrain),
        None,
    )
    .unwrap();
    assert!(audit.total_records > 0);
    assert_eq!(audit.failed_records, 0, "lesson audit failed: {audit:?}");
    assert_eq!(audit.forbidden_tag_count, 0);
    assert_eq!(audit.non_en_count, 0);
    assert_eq!(audit.duplicate_prompt_count, 0);

    // 3. Train vs Eval anchor QID isolation on a >= 200-entity pack
    {
        use lexq_core::pack::schema::{EntityRec, FLAG_WIKIDATA};
        use lexq_ingest::props::CURATED_PROPERTIES;
        use lexq_ingest::writer::{PackWriteData, StringArenaBuilder, write_pack_atomic};

        let split_pack_path = tmp_dir.join("split_220.bin");
        let mut arena = StringArenaBuilder::new();
        let prop_meta: Vec<lexq_core::pack::schema::PropertyMetaRec> = CURATED_PROPERTIES
            .iter()
            .map(|p| lexq_core::pack::schema::PropertyMetaRec {
                pid: p.pid,
                domain_mask: p.domain_mask,
                label: arena.intern(p.label).unwrap(),
                trigger_keywords: arena.intern(p.trigger_keywords).unwrap(),
                range_kind: p.range_kind,
                is_functional: p.is_functional,
                is_temporal: p.is_temporal,
                _pad: [0; 5],
            })
            .collect();
        let mut entities = Vec::with_capacity(220);
        for q in 1u64..=220 {
            let lbl = arena.intern(&format!("Entity {q}")).unwrap();
            entities.push(EntityRec {
                qid_num: q,
                label: lbl,
                alias_start: 0,
                alias_len: 0,
                claim_start: 0,
                claim_len: 0,
                type_mask: 1,
                pop_score: (250 - q) as u32,
            });
        }
        let data = PackWriteData {
            flags: FLAG_WIKIDATA,
            entities: &entities,
            aliases: &[],
            claims: &[],
            prop_meta: &prop_meta,
            wiki_docs: &[],
            wiki_sents: &[],
            wn_synsets: &[],
            wn_lemmas: &[],
            wn_hypers: &[],
            kaikki_entries: &[],
            kaikki_senses: &[],
            cn_edges: &[],
            arena: arena.bytes(),
        };
        write_pack_atomic(&split_pack_path, &data).unwrap();
        let split_pack = KnowledgePack::open(&split_pack_path).unwrap();
        let tr_idx = PackGenIndex::build_with_split(&split_pack, PackSplit::Train);
        let ev_idx = PackGenIndex::build_with_split(&split_pack, PackSplit::Eval);
        let tr_set: HashSet<u64> = tr_idx
            .entities_by_sitelinks
            .iter()
            .map(|&i| split_pack.entities()[i as usize].qid_num)
            .collect();
        let ev_set: HashSet<u64> = ev_idx
            .entities_by_sitelinks
            .iter()
            .map(|&i| split_pack.entities()[i as usize].qid_num)
            .collect();
        assert!(!tr_set.is_empty() && !ev_set.is_empty());
        assert!(
            tr_set.is_disjoint(&ev_set),
            "train/eval QID overlap: {:?}",
            tr_set.intersection(&ev_set).collect::<Vec<_>>()
        );
    }

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_item6_tr_all_18_families_and_bilingual_bridge() {
    use lexq_core::{Lang, SplitMix64};
    use lexq_gen::{
        LessonConfig, audit_dataset_with_mode_lang, generate_lesson_batch_with_packs,
        generate_lesson_stream_with_packs, generate_tr_sample,
    };
    use lexq_verify::verify_with_steps_lang;

    let tmp_dir = std::env::temp_dir().join(format!("lexq_item6_tr_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();

    // 1. Build a rich 4-source TR pack (Wikidata TR + multi-section trwiki + Kaikki TR + ConceptNet /c/tr/)
    let wd_tr = tmp_dir.join("wd_tr.jsonl");
    fs::write(
        &wd_tr,
        concat!(
            r#"{"id":"Q43","labels":{"tr":{"value":"Türkiye"}},"sitelinks":{"trwiki":{"title":"Türkiye"}},"sitelinks_count":200,"claims":{"P31":[{"mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q6256"}}}}],"P36":[{"mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q404"}}}}],"P30":[{"mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q48"}}}}],"P571":[{"mainsnak":{"datavalue":{"type":"time","value":{"time":"+1923-10-29T00:00:00Z","precision":11}}}}],"P2046":[{"mainsnak":{"datavalue":{"type":"quantity","value":{"amount":"+783562","unit":"http://www.wikidata.org/entity/Q712226"}}}}]}}"#,
            "\n",
            r#"{"id":"Q404","labels":{"tr":{"value":"Ankara"}},"aliases":{"tr":[{"value":"Angora"}]},"sitelinks":{"trwiki":{"title":"Ankara"}},"sitelinks_count":120,"claims":{"P31":[{"mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q515"}}}}],"P17":[{"mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q43"}}}}],"P571":[{"mainsnak":{"datavalue":{"type":"time","value":{"time":"+1923-10-13T00:00:00Z","precision":11}}}}],"P2046":[{"mainsnak":{"datavalue":{"type":"quantity","value":{"amount":"+25632","unit":"http://www.wikidata.org/entity/Q712226"}}}}]}}"#,
            "\n",
            r#"{"id":"Q406","labels":{"tr":{"value":"İstanbul"}},"sitelinks":{"trwiki":{"title":"İstanbul"}},"sitelinks_count":160,"claims":{"P31":[{"mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q515"}}}}],"P17":[{"mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q43"}}}}],"P571":[{"mainsnak":{"datavalue":{"type":"time","value":{"time":"+1453-05-29T00:00:00Z","precision":11}}}}],"P2046":[{"mainsnak":{"datavalue":{"type":"quantity","value":{"amount":"+5461","unit":"http://www.wikidata.org/entity/Q712226"}}}}]}}"#,
            "\n",
            r#"{"id":"Q48","labels":{"tr":{"value":"Asya"}},"sitelinks":{"trwiki":{"title":"Asya"}},"sitelinks_count":180,"claims":{"P31":[{"mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q5107"}}}}],"P2046":[{"mainsnak":{"datavalue":{"type":"quantity","value":{"amount":"+44579000","unit":"http://www.wikidata.org/entity/Q712226"}}}}]}}"#,
            "\n"
        ),
    )
    .unwrap();

    let wiki_tr = tmp_dir.join("trwiki.jsonl");
    fs::write(
        &wiki_tr,
        concat!(
            r#"{"title":"Ankara","page_id":101,"qid":"Q404","text":"Ankara, Türkiye'nin başkentidir ve 1923 yılında başkent ilan edilmiştir. Anadolu'nun merkezinde bulunan şehir tarihi müzeleri ve üniversiteleriyle tanınır.\n\n== Tarihçe ==\nAnkara tarih boyunca önemli ticaret yollarının kesişiminde yer almıştır ve Cumhuriyet döneminde modern bir kent olarak gelişmiştir.\n\n== Kaynakça ==\nYOKSAYILACAK_KAYNAK"}"#,
            "\n",
            r#"{"title":"İstanbul","page_id":102,"qid":"Q406","text":"İstanbul, Türkiye'nin en kalabalık şehridir ve 1453 yılında önemli bir dönüm noktası yaşamıştır. Boğaz iki kıtayı birbirine bağlar.\n\n== Coğrafya ==\nŞehir hem Avrupa hem de Asya yakasında uzanan eşsiz bir konuma sahiptir."}"#,
            "\n"
        ),
    )
    .unwrap();

    let kk_tr = tmp_dir.join("kk_tr.jsonl");
    fs::write(
        &kk_tr,
        concat!(
            r#"{"lang_code":"tr","word":"hazırla","pos":"verb","senses":[{"glosses":["Bir şeyi kullanıma veya sunuma uygun duruma getirmek."]}]}"#,
            "\n",
            r#"{"lang_code":"tr","word":"pusula","pos":"noun","senses":[{"glosses":["Manyetik iğnesiyle yön bulmaya yarayan araç."]}]}"#,
            "\n",
            r#"{"lang_code":"tr","word":"harita","pos":"noun","senses":[{"glosses":["Yeryüzünün belirli bir bölümünün ölçekli çizimi."]}]}"#,
            "\n"
        ),
    )
    .unwrap();

    let cn_tr = tmp_dir.join("cn_tr.tsv");
    fs::write(
        &cn_tr,
        concat!(
            "/a/1\t/r/UsedFor\t/c/tr/pusula\t/c/tr/yön bulma\t{\"weight\":2.0}\n",
            "/a/2\t/r/NotCapableOf\t/c/tr/taş\t/c/tr/uçmak\t{\"weight\":2.0}\n"
        ),
    )
    .unwrap();

    let tr_pack_path = tmp_dir.join("pack_tr.bin");
    run_ingest(&IngestConfig {
        out_path: tr_pack_path.clone(),
        wikidata_path: Some(wd_tr),
        wiki_leads_path: Some(wiki_tr),
        kaikki_path: Some(kk_tr),
        conceptnet_path: Some(cn_tr),
        min_sitelinks: 3,
        max_wiki_bytes: 4800,
        include_wiki_sections: true,
        lang: Lang::Tr,
        ..IngestConfig::default()
    })
    .unwrap();
    let tr_pack = KnowledgePack::open(&tr_pack_path).unwrap();
    let tr_idx = PackGenIndex::build(&tr_pack);
    assert_eq!(tr_pack.pack_lang(), Lang::Tr);

    // 2. Verify 100.0% gold->verifier parity across ALL 18 Turkish families (P1+P2+P3+P4)
    let mut scratch = VerifyScratch::new();
    for fam in FamilyId::ALL {
        let mut passed = 0usize;
        for attempt in 0..8u64 {
            let mut rng = SplitMix64::from_coords(6060, 0, fam.index() as u64, attempt as u32);
            if let Some(s) = generate_tr_sample(
                attempt,
                fam,
                DifficultyTier::Tier2,
                GenMode::Rlvr,
                PackSplit::All,
                Some(&tr_pack),
                Some(&tr_idx),
                &mut rng,
            ) {
                let srefs: Vec<&str> = s.steps.iter().map(String::as_str).collect();
                let vr = verify_with_steps_lang(
                    s.response.as_bytes(),
                    (!srefs.is_empty()).then_some(srefs.as_slice()),
                    &s.verifier_spec,
                    Lang::Tr,
                    &mut scratch,
                );
                assert!(
                    vr.outcome_ok
                        && vr.format_ok
                        && (srefs.len() < 2 || vr.prm_score >= 1.0 - 1e-9),
                    "TR family {:?} failed verifier: {:?}\nresp={}\nsteps={:?}",
                    fam,
                    vr,
                    s.response,
                    s.steps
                );
                passed += 1;
                break;
            }
        }
        assert!(passed == 1, "TR family {:?} failed to generate any verified sample", fam);
    }

    // 3. Build an EN bridge pack sharing Q43 & Q404 & Q406 and verify EN<->TR QID lesson bridge + stream audit
    let wd_en = tmp_dir.join("wd_en.jsonl");
    fs::write(
        &wd_en,
        concat!(
            r#"{"id":"Q43","labels":{"en":{"value":"Turkey"}},"aliases":{"en":[{"value":"Republic of Turkey"}]},"sitelinks":{"enwiki":{"title":"Turkey"}},"sitelinks_count":200,"claims":{"P31":[{"mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q6256"}}}}]}}"#,
            "\n",
            r#"{"id":"Q404","labels":{"en":{"value":"Ankara"}},"sitelinks":{"enwiki":{"title":"Ankara"}},"sitelinks_count":120,"claims":{"P31":[{"mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q515"}}}}]}}"#,
            "\n",
            r#"{"id":"Q406","labels":{"en":{"value":"Istanbul"}},"sitelinks":{"enwiki":{"title":"Istanbul"}},"sitelinks_count":160,"claims":{"P31":[{"mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q515"}}}}]}}"#,
            "\n"
        ),
    )
    .unwrap();
    let en_pack_path = tmp_dir.join("pack_en.bin");
    run_ingest(&IngestConfig {
        out_path: en_pack_path.clone(),
        wikidata_path: Some(wd_en),
        min_sitelinks: 3,
        lang: Lang::En,
        ..IngestConfig::default()
    })
    .unwrap();
    let en_pack = KnowledgePack::open(&en_pack_path).unwrap();

    // TR stream + audit
    let tr_stream_dir = tmp_dir.join("tr_stream");
    let tr_man = generate_stream_with_pack(
        &GenerateConfig {
            seed: 88,
            domain: Domain::Mixed,
            format: OutputFormat::Textbook,
            mode: GenMode::Pretrain,
            curriculum: CurriculumProfile::Balanced,
            out_dir: tr_stream_dir.clone(),
            target_tokens: 6000,
            shard_tokens: 50000,
            lang: Lang::Tr,
            pack_path: Some(tr_pack_path.clone()),
            ..GenerateConfig::default()
        },
        Some(&tr_pack),
    )
    .unwrap();
    let tr_audit = audit_dataset_with_mode_lang(
        &AuditConfig {
            input_path: tr_stream_dir.join(&tr_man.shards[0]),
            max_records: None,
        },
        Some(GenMode::Pretrain),
        None,
        Lang::Tr,
    )
    .unwrap();
    assert_eq!(tr_audit.failed_records, 0, "TR stream audit failed: {tr_audit:?}");
    assert_eq!(tr_audit.forbidden_tag_count, 0);
    assert_eq!(tr_audit.non_en_count, 0);

    // TR lessons with EN QID bridge
    let lcfg = LessonConfig {
        seed: 99,
        shard_id: 0,
        split: PackSplit::All,
        lang: Lang::Tr,
        compress: Compression::Zstd,
        out_dir: tmp_dir.join("tr_lessons"),
        target_tokens: 4000,
        shard_tokens: 50000,
        core_first: true,
        pack_path: Some(tr_pack_path),
        bridge_pack_path: Some(en_pack_path),
    };
    let lessons =
        generate_lesson_batch_with_packs(&lcfg, 3, &tr_pack, Some(&tr_idx), Some(&en_pack)).unwrap();
    assert!(
        lessons
            .iter()
            .any(|l| l.bridges.contains(&"cross_lingual_qid_bridge")),
        "expected cross_lingual_qid_bridge in bilingual TR<->EN lessons"
    );
    let lman =
        generate_lesson_stream_with_packs(&lcfg, &tr_pack, Some(&tr_idx), Some(&en_pack)).unwrap();
    assert!(lman.by_bridge.contains_key("cross_lingual_qid_bridge"));
    let laudit = audit_dataset_with_mode_lang(
        &AuditConfig {
            input_path: lcfg.out_dir.join(&lman.shards[0]),
            max_records: None,
        },
        Some(GenMode::Pretrain),
        None,
        Lang::Tr,
    )
    .unwrap();
    assert_eq!(laudit.failed_records, 0, "bilingual lesson audit failed: {laudit:?}");
    assert_eq!(laudit.duplicate_prompt_count, 0);

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_filter_dataset_lang_tr_and_pack_path_validation() {
    use lexq_core::{Lang, PackError};
    use lexq_gen::FilterConfig;
    use lexq_gen::filter::filter_dataset_lang;

    let tmp_dir = std::env::temp_dir().join(format!("lexq_m2_filter_tr_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();

    // 1. Missing pack_path must return Err without creating pass/reject files
    let input_path = tmp_dir.join("tr_in.jsonl");
    let pass_path = tmp_dir.join("tr_pass.jsonl");
    let rej_path = tmp_dir.join("tr_reject.jsonl");
    fs::write(&input_path, b"").unwrap();

    let missing_cfg = FilterConfig {
        input_path: input_path.clone(),
        out_pass_path: pass_path.clone(),
        out_reject_path: Some(rej_path.clone()),
        min_prm: 0.90,
        reject_first_error: true,
        max_records: None,
        pack_path: Some(tmp_dir.join("does_not_exist.pack")),
    };
    let err = filter_dataset_lang(&missing_cfg, Lang::Tr).unwrap_err();
    assert!(matches!(err, PackError::Io(_)), "expected Io error, got {err:?}");
    assert!(!pass_path.exists(), "missing pack must fail before creating output files");

    // 2. Corrupt pack_path must return Err
    let corrupt_pack = tmp_dir.join("corrupt.pack");
    fs::write(&corrupt_pack, b"NOT_A_VALID_PACK").unwrap();
    let corrupt_cfg = FilterConfig {
        pack_path: Some(corrupt_pack),
        ..missing_cfg.clone()
    };
    assert!(filter_dataset_lang(&corrupt_cfg, Lang::Tr).is_err());

    // 3. Valid TR samples + invalid TR samples filtered with Lang::Tr and valid pack_path
    let (pack_path, _pack) = build_m3_pack("filter_tr_valid_pack");
    let gen_cfg = GenerateConfig {
        seed: 7711,
        domain: Domain::Logic,
        mode: GenMode::Rlvr,
        lang: Lang::Tr,
        families: vec![
            FamilyId::DrtTransitiveOrder,
            FamilyId::ConstraintStrictJson,
        ],
        ..GenerateConfig::default()
    };
    let tr_samples = generate_batch_with_pack(&gen_cfg, 8, None).unwrap();
    assert_eq!(tr_samples.len(), 8);

    let mut jsonl_lines: Vec<String> = tr_samples.iter().map(|s| s.to_jsonl_line()).collect();
    // Add 1 forbidden-tag reject record and 1 wrong-answer reject record
    let mut bad_tag_sample = tr_samples[0].clone();
    bad_tag_sample.response = format!("<think>gizli</think>\n{}", tr_samples[0].response);
    jsonl_lines.push(bad_tag_sample.to_jsonl_line());
    let mut bad_ans_sample = tr_samples[0].clone();
    bad_ans_sample.response = "Kural: test.\nDurum: bitti.\nSon cevap: YANLIS_CEVAP".to_owned();
    jsonl_lines.push(bad_ans_sample.to_jsonl_line());
    fs::write(&input_path, format!("{}\n", jsonl_lines.join("\n"))).unwrap();

    let valid_cfg = FilterConfig {
        input_path: input_path.clone(),
        out_pass_path: pass_path.clone(),
        out_reject_path: Some(rej_path.clone()),
        min_prm: 0.90,
        reject_first_error: true,
        max_records: None,
        pack_path: Some(pack_path.clone()),
    };
    let report = filter_dataset_lang(&valid_cfg, Lang::Tr).unwrap();
    assert_eq!(report.total_records, 10);
    assert_eq!(report.passed_records, 8);
    assert_eq!(report.rejected_records, 2);
    assert!(report.reject_reasons.get("ForbiddenTag").copied().unwrap_or(0) >= 1);

    let pass_text = fs::read_to_string(&pass_path).unwrap();
    assert_eq!(pass_text.lines().count(), 8);
    assert!(pass_text.lines().all(|l| l.contains("\"lexq_verified\":true")));

    let rej_text = fs::read_to_string(&rej_path).unwrap();
    assert_eq!(rej_text.lines().count(), 2);
    assert!(rej_text.lines().all(|l| l.contains("\"reject_reason\":")));

    let _ = fs::remove_file(&pack_path);
    let _ = fs::remove_file(pack_path.with_file_name("pack_stats.json"));
    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_mine_hard_examples_and_generate_drill_lang_tr() {
    use lexq_core::{Lang, PackError, is_valid_text};
    use lexq_gen::miner::{
        generate_drill_with_index_lang, mine_hard_examples_lang,
        mine_hard_examples_with_pack_lang,
    };
    use lexq_ingest::IngestConfig;
    use lexq_verify::verify_with_steps_lang;

    let tmp_dir = std::env::temp_dir().join(format!("lexq_m2_miner_tr_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();

    let mut scratch = VerifyScratch::new();

    // 1. Packless TR mining across P1 + P2 rules
    let no_pack_cfg = MineConfig {
        seed: 5511,
        shard_id: 0,
        count: 24,
        failed_rules_csv: "drt_entity_state,natlog_monotonicity,syntax_isomorphism".to_owned(),
        failed_domains_csv: "logic,ling".to_owned(),
        pack_path: None,
    };
    let mined_no_pack = mine_hard_examples_lang(&no_pack_cfg, Lang::Tr).unwrap();
    assert_eq!(mined_no_pack.len(), 24);
    assert!(
        mined_no_pack.iter().any(|s| s.pillar == Pillar::Ling),
        "expected TR P2 samples mined without a pack"
    );
    for s in &mined_no_pack {
        assert!(s.verified);
        assert!(is_valid_text(s.prompt.as_bytes(), Lang::Tr));
        assert!(is_valid_text(s.response.as_bytes(), Lang::Tr));
        let srefs: Vec<&str> = s.steps.iter().map(String::as_str).collect();
        let vr = verify_with_steps_lang(
            s.response.as_bytes(),
            (!srefs.is_empty()).then_some(srefs.as_slice()),
            &s.verifier_spec,
            Lang::Tr,
            &mut scratch,
        );
        assert!(vr.outcome_ok && vr.format_ok, "TR mined sample failed: {vr:?}");
    }

    // 2. Packless TR drills: P1 + P2 succeed, P3 requires pack
    let p2_drill = generate_drill_with_index_lang(
        &DrillConfig {
            family: FamilyId::NatlogMonotonicity,
            tier: DifficultyTier::Tier2,
            count: 3,
            seed: 44,
            shard_id: 0,
            mode: GenMode::Rlvr,
            exclude_prompt_fps: Vec::new(),
            pack_path: None,
        },
        None,
        None,
        Lang::Tr,
    )
    .unwrap();
    assert_eq!(p2_drill.len(), 3);
    for s in &p2_drill {
        let srefs: Vec<&str> = s.steps.iter().map(String::as_str).collect();
        let vr = verify_with_steps_lang(
            s.response.as_bytes(),
            Some(&srefs),
            &s.verifier_spec,
            Lang::Tr,
            &mut scratch,
        );
        assert!(vr.outcome_ok && vr.format_ok && vr.prm_score >= 1.0 - 1e-9);
    }

    let p3_missing = generate_drill_with_index_lang(
        &DrillConfig {
            family: FamilyId::WorldTemporalMath,
            tier: DifficultyTier::Tier2,
            count: 2,
            seed: 44,
            shard_id: 0,
            mode: GenMode::Rlvr,
            exclude_prompt_fps: Vec::new(),
            pack_path: None,
        },
        None,
        None,
        Lang::Tr,
    );
    assert!(matches!(p3_missing, Err(PackError::MissingSection)));

    // 3. Full TR pack mining + P3/P4 drill deduplication
    let wd_tr = tmp_dir.join("wd_tr.jsonl");
    fs::write(
        &wd_tr,
        concat!(
            r#"{"id":"Q43","labels":{"tr":{"value":"Türkiye"}},"sitelinks":{"trwiki":{"title":"Türkiye"}},"sitelinks_count":200,"claims":{"P31":[{"mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q6256"}}}}],"P36":[{"mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q404"}}}}],"P571":[{"mainsnak":{"datavalue":{"type":"time","value":{"time":"+1923-10-29T00:00:00Z","precision":11}}}}],"P2046":[{"mainsnak":{"datavalue":{"type":"quantity","value":{"amount":"+783562","unit":"http://www.wikidata.org/entity/Q712226"}}}}]}}"#,
            "\n",
            r#"{"id":"Q404","labels":{"tr":{"value":"Ankara"}},"sitelinks":{"trwiki":{"title":"Ankara"}},"sitelinks_count":120,"claims":{"P31":[{"mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q515"}}}}],"P17":[{"mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q43"}}}}],"P571":[{"mainsnak":{"datavalue":{"type":"time","value":{"time":"+1923-10-13T00:00:00Z","precision":11}}}}],"P2046":[{"mainsnak":{"datavalue":{"type":"quantity","value":{"amount":"+25632","unit":"http://www.wikidata.org/entity/Q712226"}}}}]}}"#,
            "\n"
        ),
    )
    .unwrap();
    let wiki_tr = tmp_dir.join("trwiki.jsonl");
    fs::write(
        &wiki_tr,
        concat!(
            r#"{"title":"Ankara","page_id":101,"qid":"Q404","text":"Ankara, Türkiye'nin başkentidir ve 1923 yılında başkent ilan edilmiştir. Şehir tarihi müzeleri ve üniversiteleriyle tanınır."}"#,
            "\n",
            r#"{"title":"Türkiye","page_id":102,"qid":"Q43","text":"Türkiye, Anadolu ve Trakya yarımadalarında yer alan ve 1923 yılında kurulan bir ülkedir. Başkenti Ankara şehridir."}"#,
            "\n"
        ),
    )
    .unwrap();
    let tr_pack_path = tmp_dir.join("pack_tr.bin");
    run_ingest(&IngestConfig {
        out_path: tr_pack_path.clone(),
        wikidata_path: Some(wd_tr),
        wiki_leads_path: Some(wiki_tr),
        min_sitelinks: 3,
        lang: Lang::Tr,
        ..IngestConfig::default()
    })
    .unwrap();
    let tr_pack = KnowledgePack::open(&tr_pack_path).unwrap();
    let tr_idx = PackGenIndex::build(&tr_pack);

    let mined_pack = mine_hard_examples_with_pack_lang(
        &MineConfig {
            seed: 9988,
            shard_id: 0,
            count: 20,
            failed_rules_csv: "temporal_bce,nli_span,two_doc_conflict".to_owned(),
            failed_domains_csv: "world,rag".to_owned(),
            pack_path: None,
        },
        Some(&tr_pack),
        Lang::Tr,
    )
    .unwrap();
    assert_eq!(mined_pack.len(), 20);
    for s in &mined_pack {
        let srefs: Vec<&str> = s.steps.iter().map(String::as_str).collect();
        let vr = verify_with_steps_lang(
            s.response.as_bytes(),
            (!srefs.is_empty()).then_some(srefs.as_slice()),
            &s.verifier_spec,
            Lang::Tr,
            &mut scratch,
        );
        assert!(vr.outcome_ok && vr.format_ok);
    }

    let drill_1 = generate_drill_with_index_lang(
        &DrillConfig {
            family: FamilyId::WorldTemporalMath,
            tier: DifficultyTier::Tier2,
            count: 2,
            seed: 123,
            shard_id: 0,
            mode: GenMode::Rlvr,
            exclude_prompt_fps: Vec::new(),
            pack_path: None,
        },
        Some(&tr_pack),
        Some(&tr_idx),
        Lang::Tr,
    )
    .unwrap();
    assert_eq!(drill_1.len(), 2);
    let excluded: Vec<u64> = drill_1
        .iter()
        .map(|s| prompt_fingerprint(&s.prompt))
        .collect();
    let drill_2 = generate_drill_with_index_lang(
        &DrillConfig {
            family: FamilyId::WorldTemporalMath,
            tier: DifficultyTier::Tier2,
            count: 2,
            seed: 123,
            shard_id: 0,
            mode: GenMode::Rlvr,
            exclude_prompt_fps: excluded.clone(),
            pack_path: None,
        },
        Some(&tr_pack),
        Some(&tr_idx),
        Lang::Tr,
    )
    .unwrap();
    for s in &drill_2 {
        assert!(!excluded.contains(&prompt_fingerprint(&s.prompt)));
        let srefs: Vec<&str> = s.steps.iter().map(String::as_str).collect();
        let vr = verify_with_steps_lang(
            s.response.as_bytes(),
            (!srefs.is_empty()).then_some(srefs.as_slice()),
            &s.verifier_spec,
            Lang::Tr,
            &mut scratch,
        );
        assert!(vr.outcome_ok && vr.format_ok);
    }

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_pack_gen_index_summary_entities_equivalence() {
    use lexq_core::pack::schema::{
        EntityRec, FLAG_WIKIDATA, VAL_KIND_DATE_ISO, VAL_KIND_ENTITY_IDX, VAL_KIND_INT,
        VAL_KIND_QTY, VAL_KIND_STR,
    };
    use lexq_ingest::props::CURATED_PROPERTIES;
    use lexq_ingest::writer::{PackWriteData, StringArenaBuilder, write_pack_atomic};

    let out = std::env::temp_dir().join(format!("lexq_idx_equiv_{}.bin", std::process::id()));
    let _ = fs::remove_file(&out);

    let mut arena = StringArenaBuilder::new();
    let prop_meta: Vec<lexq_core::pack::schema::PropertyMetaRec> = CURATED_PROPERTIES
        .iter()
        .map(|p| lexq_core::pack::schema::PropertyMetaRec {
            pid: p.pid,
            domain_mask: p.domain_mask,
            label: arena.intern(p.label).unwrap(),
            trigger_keywords: arena.intern(p.trigger_keywords).unwrap(),
            range_kind: p.range_kind,
            is_functional: p.is_functional,
            is_temporal: p.is_temporal,
            _pad: [0; 5],
        })
        .collect();

    let empty_s = arena.intern("").unwrap();
    let ok_s = arena.intern("ValidValue").unwrap();

    // Entity 0: 2 claims with SAME pid -> only 1 distinct PID -> excluded from summary_entities
    // Entity 1: 1 valid claim + 4 unformattable claims (unknown val_kind, year=0 date, empty str, invalid unit, overflow scaled dec) -> only 1 distinct PID -> excluded
    // Entity 2: duplicate valid PID 1 + distinct valid PID 2 -> included in summary_entities
    let claims = vec![
        // E0: 2 claims same pid=1
        ClaimRec { prop_pid: 1, val_kind: VAL_KIND_INT, val_flags: 0, unit_id: 0, val_a: 10, val_b: 0, qual_str: PackedStr::EMPTY },
        ClaimRec { prop_pid: 1, val_kind: VAL_KIND_INT, val_flags: 0, unit_id: 0, val_a: 20, val_b: 0, qual_str: PackedStr::EMPTY },
        // E1: 1 valid + 5 unformattable claims
        ClaimRec { prop_pid: 1, val_kind: VAL_KIND_STR, val_flags: 0, unit_id: 0, val_a: ok_s.0 as i64, val_b: 0, qual_str: PackedStr::EMPTY },
        ClaimRec { prop_pid: 2, val_kind: 99, val_flags: 0, unit_id: 0, val_a: 0, val_b: 0, qual_str: PackedStr::EMPTY },
        ClaimRec { prop_pid: 3, val_kind: VAL_KIND_DATE_ISO, val_flags: 0, unit_id: 0, val_a: ClaimRec::pack_date_iso(0, 1, 1), val_b: 0, qual_str: PackedStr::EMPTY },
        ClaimRec { prop_pid: 4, val_kind: VAL_KIND_STR, val_flags: 0, unit_id: 0, val_a: empty_s.0 as i64, val_b: 0, qual_str: PackedStr::EMPTY },
        ClaimRec { prop_pid: 5, val_kind: VAL_KIND_QTY, val_flags: 0, unit_id: 9999, val_a: 1, val_b: 1, qual_str: PackedStr::EMPTY },
        ClaimRec { prop_pid: 6, val_kind: VAL_KIND_SCALED_DECIMAL, val_flags: 0, unit_id: 0, val_a: 1, val_b: 99, qual_str: PackedStr::EMPTY },
        // E2: dup pid=1 + valid pid=2 (entity 0)
        ClaimRec { prop_pid: 1, val_kind: VAL_KIND_SCALED_DECIMAL, val_flags: 0, unit_id: 0, val_a: 125, val_b: 2, qual_str: PackedStr::EMPTY },
        ClaimRec { prop_pid: 1, val_kind: VAL_KIND_INT, val_flags: 0, unit_id: 0, val_a: 7, val_b: 0, qual_str: PackedStr::EMPTY },
        ClaimRec { prop_pid: 2, val_kind: VAL_KIND_ENTITY_IDX, val_flags: 0, unit_id: 0, val_a: 0, val_b: 0, qual_str: PackedStr::EMPTY },
    ];
    let entities = vec![
        EntityRec { qid_num: 1, label: arena.intern("E0").unwrap(), alias_start: 0, alias_len: 0, claim_start: 0, claim_len: 2, type_mask: 1, pop_score: 10 },
        EntityRec { qid_num: 2, label: arena.intern("E1").unwrap(), alias_start: 0, alias_len: 0, claim_start: 2, claim_len: 6, type_mask: 1, pop_score: 20 },
        EntityRec { qid_num: 3, label: arena.intern("E2").unwrap(), alias_start: 0, alias_len: 0, claim_start: 8, claim_len: 3, type_mask: 1, pop_score: 30 },
    ];
    let pdata = PackWriteData {
        flags: FLAG_WIKIDATA,
        entities: &entities,
        aliases: &[],
        claims: &claims,
        prop_meta: &prop_meta,
        wiki_docs: &[],
        wiki_sents: &[],
        wn_synsets: &[],
        wn_lemmas: &[],
        wn_hypers: &[],
        kaikki_entries: &[],
        kaikki_senses: &[],
        cn_edges: &[],
        arena: arena.bytes(),
    };
    write_pack_atomic(&out, &pdata).unwrap();
    let pack = KnowledgePack::open(&out).unwrap();
    let idx = PackGenIndex::build_with_split(&pack, PackSplit::All);

    let mut expected = Vec::new();
    for (ei, ent) in pack.entities().iter().enumerate() {
        let mut seen = Vec::new();
        for c in pack.entity_claims(ent) {
            if !seen.contains(&c.prop_pid) && format_claim_value(&pack, c).is_some() {
                seen.push(c.prop_pid);
            }
        }
        if seen.len() >= 2 {
            expected.push(ei as u32);
        }
    }
    assert_eq!(idx.summary_entities, expected);
    assert_eq!(idx.summary_entities, vec![2]);

    let _ = fs::remove_file(&out);
}

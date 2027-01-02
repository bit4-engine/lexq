#![forbid(unsafe_code)]

use core::fmt::Write as _;
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::{BufWriter, Write as _};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use rayon::prelude::*;

use lexq_core::{
    Compression, ContrastKind, CurriculumProfile, Domain, EpisodeSplitMode, EpisodeViewMask,
    FamilyId, GenMode, KnowledgePack, Lang, LxepShardRef, OutputFormat, PackError, PackSplit,
    QueryKind, SplitMix64, WorldEpisode, approx_tokens, fold_latin_to_ascii_lower,
    prompt_fingerprint, tr_to_lowercase, write_lxep_file,
};
use lexq_gen::filter::filter_dataset_lang;
use lexq_gen::{
    AuditConfig, EpisodeFamily, EpisodeGenConfig, FilterConfig, GenerateConfig, LessonConfig,
    PackGenIndex, audit_dataset_with_mode_lang, collect_prompt_fingerprints, format_sample,
    generate_batch_with_pack, generate_batch_with_pack_and_index, generate_compound_ood_split,
    generate_episode_batch, generate_episode_batch_parallel, generate_episode_stream,
    generate_lesson_batch_with_pack_and_index, generate_lesson_stream_with_pack_and_index,
    generate_stream_with_pack, read_episodes_file, write_episodes_jsonl_file,
};
use lexq_gen::curriculum::{
    CurriculumMixRatios, CurriculumSpec, SyntacticStyle, TopologyKind, VarianceControls,
    build_dag_first_world_group, generate_curriculum_episodes, verify_plan_minimality,
};
use lexq_ingest::{IngestConfig, run_ingest};
use lexq_verify::{
    LexqErrorKind, NliLabel, SemanticIsoOptions, VariantEval, VerifierSpec, VerifyScratch,
    audit_world_episode, compute_grpo_reward_for_spec, diagnose_and_coach_lang, parse_json_bytes,
    run_adversarial_verifier_matrix, score_lexq_steps_lang, score_twin_probe, verify_bytes,
    verify_bytes_lang, verify_episode_state_isomorphic, verify_semantic_state_isomorphic,
    verify_with_steps_lang, write_json_str,
};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print_usage();
        return ExitCode::from(0);
    }

    match args[0].as_str() {
        "gen" | "generate" => cmd_gen(&args[1..]),
        "lesson-gen" => cmd_lesson_gen(&args[1..]),
        "verify" => cmd_verify(&args[1..]),
        "prm" => cmd_prm(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        "ingest" => cmd_ingest(&args[1..]),
        "pack-info" => cmd_pack_info(&args[1..]),
        "filter" => cmd_filter(&args[1..]),
        "audit" => cmd_audit(&args[1..]),
        "coach" => cmd_coach(&args[1..]),
        "eval-set" => cmd_eval_set(&args[1..]),
        "eval-score" => cmd_eval_score(&args[1..]),
        "episode-gen" => cmd_episode_gen(&args[1..]),
        "episode-audit" => cmd_episode_audit(&args[1..]),
        "episode-eval" => cmd_episode_eval(&args[1..]),
        "episode-bench" => cmd_episode_bench(&args[1..]),
        "episode-depth-bench" => cmd_episode_depth_bench(&args[1..]),
        "episode-curriculum" => cmd_episode_curriculum(&args[1..]),
        "episode-fixture-pack" => cmd_episode_fixture_pack(&args[1..]),
        other => {
            eprintln!("unknown subcommand: {other}");
            print_usage();
            ExitCode::from(2)
        }
    }
}

fn print_usage() {
    eprintln!(
        "lexq-cli 0.1.0\n\
         Subcommands:\n  \
           gen|generate  Generate verified samples (stdout --count or streaming --out-dir)\n  \
                         Supports --curriculum easy|pretrain|balanced|hard|stage0..stage4, --tiers 1..5, --families f1,f2, --split all|train|eval, --lang en|tr, --verify-manifest, --audit\n  \
           lesson-gen    Compile cross-topic 512-1024-token curriculum lessons (batch or streaming; --lang en|tr, --bridge-pack, --split)\n  \
           verify        Verify response against VerifierSpec JSON (with optional --steps, --lang en|tr) or --jsonl batch\n  \
           prm           Score multi-step reasoning checkpoints ('step1 || step2 || ...', --lang en|tr)\n  \
           bench         Benchmark lexq-verify (>=5M tok/s) and streaming throughput\n  \
           ingest        Compile Wikidata + Wikipedia Leads into lexq_pack.bin (--lang en|tr)\n  \
           pack-info     Inspect lexq_pack.bin header, xxh3_64 checksum, and section counts\n  \
           filter        Layer-B verify/filter external JSONL or JSONL.zst datasets (--lang en|tr)\n  \
           audit         Audit generated JSONL or JSONL.zst shard integrity, dedup, and verification (--mode, --verify-manifest, --lang en|tr)\n  \
           coach         Run zero-token-leak Diagnostic Tutor on a response + VerifierSpec (--steps, --lang en|tr)\n  \
           eval-set      Generate a fixed held-out JSONL benchmark suite across families (--lang en|tr, --split)\n  \
           eval-score    Score model predictions JSONL against an eval-set and print OOD breakdown (--lang en|tr)\n  \
           episode-gen   Generate architecture-agnostic WorldEpisode records (JSONL / .lxep)\n  \
           episode-audit Audit WorldEpisode .jsonl, .jsonl.zst, or .lxep integrity\n  \
           episode-eval  Evaluate semantic state predictions via anchored isomorphism & Twin Probe\n  \
           episode-bench Stress-test WorldEpisode throughput, size, mmap, verify & adversarial matrix\n  \
           episode-depth-bench Benchmark DAG-first controlled depths (2,4,8,16,32) & minimality verifier\n  \
           episode-curriculum  Generate failure-driven targeted/exploration/replay curriculum episodes (Stage 2D v2 variance flags)\n  \
           episode-fixture-pack Generate deterministic CompoundOOD & integration fixture pack"
    );
}

fn pack_err_exit(err: PackError) -> ExitCode {
    match err {
        PackError::UnsupportedInMilestone(m) => {
            println!("{{\"error\":\"UnsupportedInMilestone\",\"milestone_required\":{m}}}");
            ExitCode::from(2)
        }
        other => {
            eprintln!("error: {other}");
            ExitCode::from(3)
        }
    }
}

fn has_help_flag(args: &[String]) -> bool {
    args.iter().any(|a| a == "-h" || a == "--help")
}

fn check_subcommand_help(args: &[String], usage: &str) -> Option<ExitCode> {
    if has_help_flag(args) {
        eprintln!("{usage}");
        Some(ExitCode::from(0))
    } else {
        None
    }
}

fn parse_depths_csv(raw: &str) -> Result<Vec<usize>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("invalid --depths: empty depth list".to_owned());
    }
    let mut out = Vec::new();
    for tok in trimmed.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            return Err(format!("invalid --depths '{raw}': empty token"));
        }
        let d = t
            .parse::<usize>()
            .map_err(|_| format!("invalid --depths '{raw}': '{t}' is not a valid integer"))?;
        if !(1..=48).contains(&d) {
            return Err(format!(
                "invalid --depths '{raw}': depth {d} out of supported range 1..=48"
            ));
        }
        out.push(d);
    }
    if out.is_empty() {
        return Err("invalid --depths: empty depth list".to_owned());
    }
    Ok(out)
}

fn cmd_gen(args: &[String]) -> ExitCode {
    if let Some(rc) = check_subcommand_help(
        args,
        "Usage: lexq-cli gen [--count N] [--out-dir DIR] [--domain logic|ling|world|rag|mixed] [--mode sft|rlvr|pretrain] [--curriculum easy|pretrain|balanced|hard|stage0..stage4] [--tiers 1,2,...] [--families f1,f2] [--split all|train|eval] [--format jsonl|chatml|textbook] [--compress zstd|none] [--pack PATH] [--lang en|tr] [--verify-manifest] [--audit] [--seed N] [--shard N] [--target-tokens N] [--shard-tokens N]",
    ) {
        return rc;
    }
    let mut count: Option<usize> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut cfg = GenerateConfig::default();
    let mut audit = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--count" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                    eprintln!("invalid --count");
                    return ExitCode::from(2);
                };
                count = Some(v);
                i += 2;
            }
            "--seed" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) else {
                    eprintln!("invalid --seed");
                    return ExitCode::from(2);
                };
                cfg.seed = v;
                i += 2;
            }
            "--shard" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u32>().ok()) else {
                    eprintln!("invalid --shard");
                    return ExitCode::from(2);
                };
                cfg.shard_id = v;
                i += 2;
            }
            "--domain" | "--pillar" => {
                let Some(d) = args.get(i + 1).and_then(|s| Domain::parse(s)) else {
                    eprintln!("invalid --domain");
                    return ExitCode::from(2);
                };
                cfg.domain = d;
                i += 2;
            }
            "--format" => {
                let Some(f) = args.get(i + 1).and_then(|s| OutputFormat::parse(s)) else {
                    eprintln!("invalid --format");
                    return ExitCode::from(2);
                };
                cfg.format = f;
                i += 2;
            }
            "--mode" => {
                let Some(m) = args.get(i + 1).and_then(|s| GenMode::parse(s)) else {
                    eprintln!("invalid --mode");
                    return ExitCode::from(2);
                };
                cfg.mode = m;
                i += 2;
            }
            "--curriculum" => {
                let Some(c) = args.get(i + 1).and_then(|s| CurriculumProfile::parse(s)) else {
                    eprintln!("invalid --curriculum (expected easy|pretrain|balanced|hard|stage0..stage4)");
                    return ExitCode::from(2);
                };
                cfg.curriculum = c;
                i += 2;
            }
            "--split" => {
                let Some(sp) = args.get(i + 1).and_then(|s| PackSplit::parse(s)) else {
                    eprintln!("invalid --split (expected all|train|eval)");
                    return ExitCode::from(2);
                };
                cfg.split = sp;
                i += 2;
            }
            "--verify-manifest" => {
                cfg.emit_verify_manifest = true;
                i += 1;
            }
            "--tiers" => {
                let Some(raw) = args.get(i + 1) else {
                    eprintln!("missing --tiers");
                    return ExitCode::from(2);
                };
                match CurriculumProfile::parse_tier_mask_csv(raw) {
                    Ok(mask) => cfg.tier_mask = mask,
                    Err(e) => {
                        eprintln!("invalid --tiers ({e})");
                        return ExitCode::from(2);
                    }
                }
                i += 2;
            }
            "--families" => {
                let Some(raw) = args.get(i + 1) else {
                    eprintln!("missing --families");
                    return ExitCode::from(2);
                };
                for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    let Some(fam) = FamilyId::parse(tok) else {
                        eprintln!("invalid family in --families: {tok}");
                        return ExitCode::from(2);
                    };
                    if !cfg.families.contains(&fam) {
                        cfg.families.push(fam);
                    }
                }
                i += 2;
            }
            "--compress" => {
                let Some(c) = args.get(i + 1).and_then(|s| Compression::parse(s)) else {
                    eprintln!("invalid --compress");
                    return ExitCode::from(2);
                };
                cfg.compress = c;
                i += 2;
            }
            "--out-dir" => {
                let Some(p) = args.get(i + 1) else {
                    eprintln!("missing --out-dir");
                    return ExitCode::from(2);
                };
                out_dir = Some(PathBuf::from(p));
                i += 2;
            }
            "--target-tokens" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) else {
                    eprintln!("invalid --target-tokens");
                    return ExitCode::from(2);
                };
                cfg.target_tokens = v;
                i += 2;
            }
            "--shard-tokens" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) else {
                    eprintln!("invalid --shard-tokens");
                    return ExitCode::from(2);
                };
                cfg.shard_tokens = v;
                i += 2;
            }
            "--pack" => {
                let Some(p) = args.get(i + 1) else {
                    eprintln!("missing --pack");
                    return ExitCode::from(2);
                };
                cfg.pack_path = Some(PathBuf::from(p));
                i += 2;
            }
            "--lang" => {
                let Some(l) = args.get(i + 1).and_then(|s| Lang::parse(s)) else {
                    eprintln!("invalid --lang (expected en|tr)");
                    return ExitCode::from(2);
                };
                cfg.lang = l;
                i += 2;
            }
            "--audit" => {
                audit = true;
                i += 1;
            }
            other => {
                eprintln!("unknown flag for gen: {other}");
                return ExitCode::from(2);
            }
        }
    }

    let pack = match &cfg.pack_path {
        Some(p) => match KnowledgePack::open(p) {
            Ok(pk) => Some(pk),
            Err(e) => return pack_err_exit(e),
        },
        None => None,
    };

    if let Some(dir) = out_dir {
        cfg.out_dir = dir;
        match generate_stream_with_pack(&cfg, pack.as_ref()) {
            Ok(manifest) => {
                println!("{}", manifest.to_json_string());
                if audit {
                    let mut any_audit_fail = false;
                    for (idx, shard_name) in manifest.shards.iter().enumerate() {
                        let shard_path = cfg.out_dir.join(shard_name);
                        let verify_manifest_path = manifest
                            .verify_shards
                            .get(idx)
                            .map(|vf| cfg.out_dir.join(vf));
                        let acfg = AuditConfig {
                            input_path: shard_path.clone(),
                            max_records: None,
                        };
                        match audit_dataset_with_mode_lang(
                            &acfg,
                            Some(cfg.mode),
                            verify_manifest_path.as_deref(),
                            cfg.lang,
                        ) {
                            Ok(report) => {
                                eprintln!("audit {}: {}", shard_name, report.to_json_string());
                                if report.failed_records > 0 {
                                    any_audit_fail = true;
                                    eprintln!(
                                        "audit failed for {}: failed_records={} reasons={:?}",
                                        shard_path.display(),
                                        report.failed_records,
                                        report.failure_reasons
                                    );
                                }
                            }
                            Err(e) => return pack_err_exit(e),
                        }
                    }
                    if any_audit_fail {
                        return ExitCode::from(1);
                    }
                }
                ExitCode::from(0)
            }
            Err(err) => pack_err_exit(err),
        }
    } else {
        let n = count.unwrap_or(10);
        match generate_batch_with_pack(&cfg, n, pack.as_ref()) {
            Ok(samples) => {
                let is_jsonl = cfg.format == OutputFormat::Jsonl;
                let mut any_audit_fail = false;
                let mut scratch = VerifyScratch::new();
                for (idx, s) in samples.iter().enumerate() {
                    if idx > 0 && !is_jsonl {
                        println!();
                    }
                    println!("{}", format_sample(s, cfg.format));
                    if audit {
                        let step_refs: Vec<&str> = s.steps.iter().map(String::as_str).collect();
                        let step_opt = if step_refs.is_empty() {
                            None
                        } else {
                            Some(step_refs.as_slice())
                        };
                        let vr = verify_with_steps_lang(
                            s.response.as_bytes(),
                            step_opt,
                            &s.verifier_spec,
                            cfg.lang,
                            &mut scratch,
                        );
                        if !(vr.outcome_ok && vr.format_ok) {
                            any_audit_fail = true;
                            eprintln!(
                                "audit failed for sample {}: {:?}",
                                s.id, vr.error_kind
                            );
                        }
                    }
                }
                if any_audit_fail {
                    ExitCode::from(1)
                } else {
                    ExitCode::from(0)
                }
            }
            Err(err) => pack_err_exit(err),
        }
    }
}

fn cmd_verify(args: &[String]) -> ExitCode {
    if let Some(rc) = check_subcommand_help(
        args,
        "Usage: lexq-cli verify --spec-json JSON --response TEXT [--steps 's1 || s2'] [--lang en|tr] | --jsonl PATH [--lang en|tr]",
    ) {
        return rc;
    }
    let mut spec_json: Option<String> = None;
    let mut response: Option<String> = None;
    let mut jsonl_path: Option<PathBuf> = None;
    let mut steps_raw: Option<String> = None;
    let mut lang = Lang::En;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--spec-json" => {
                let Some(s) = args.get(i + 1) else {
                    eprintln!("missing --spec-json");
                    return ExitCode::from(2);
                };
                spec_json = Some(s.clone());
                i += 2;
            }
            "--response" => {
                let Some(r) = args.get(i + 1) else {
                    eprintln!("missing --response");
                    return ExitCode::from(2);
                };
                response = Some(r.clone());
                i += 2;
            }
            "--jsonl" => {
                let Some(p) = args.get(i + 1) else {
                    eprintln!("missing --jsonl");
                    return ExitCode::from(2);
                };
                jsonl_path = Some(PathBuf::from(p));
                i += 2;
            }
            "--steps" => {
                let Some(s) = args.get(i + 1) else {
                    eprintln!("missing --steps");
                    return ExitCode::from(2);
                };
                steps_raw = Some(s.clone());
                i += 2;
            }
            "--lang" => {
                let Some(l) = args.get(i + 1).and_then(|s| Lang::parse(s)) else {
                    eprintln!("invalid --lang (expected en|tr)");
                    return ExitCode::from(2);
                };
                lang = l;
                i += 2;
            }
            other => {
                eprintln!("unknown flag for verify: {other}");
                return ExitCode::from(2);
            }
        }
    }

    if let Some(path) = jsonl_path {
        let Ok(data) = fs::read_to_string(&path) else {
            eprintln!("failed to read {}", path.display());
            return ExitCode::from(3);
        };
        let mut all_ok = true;
        let mut scratch = VerifyScratch::new();
        for (line_no, line) in data.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(val) = parse_json_bytes(trimmed.as_bytes()) else {
                eprintln!("invalid JSON on line {}", line_no + 1);
                return ExitCode::from(2);
            };
            let Some(resp) = val.get("response").and_then(|v| v.as_str()) else {
                eprintln!("missing response on line {}", line_no + 1);
                return ExitCode::from(2);
            };
            let Some(spec_val) = val.get("verifier_spec") else {
                eprintln!("missing verifier_spec on line {}", line_no + 1);
                return ExitCode::from(2);
            };
            let Ok(spec) = VerifierSpec::from_json_val(spec_val) else {
                eprintln!("invalid verifier_spec on line {}", line_no + 1);
                return ExitCode::from(2);
            };
            let steps: Option<Vec<&str>> = val
                .get("steps")
                .and_then(|v| v.as_array())
                .map(|arr| arr.iter().filter_map(|x| x.as_str()).collect());
            let vr = verify_with_steps_lang(
                resp.as_bytes(),
                steps.as_deref(),
                &spec,
                lang,
                &mut scratch,
            );
            if !(vr.outcome_ok && vr.format_ok) {
                all_ok = false;
            }
            println!("{}", vr.to_json_string());
        }
        return if all_ok {
            ExitCode::from(0)
        } else {
            ExitCode::from(1)
        };
    }

    let (Some(sj), Some(resp)) = (spec_json, response) else {
        eprintln!("verify requires --spec-json and --response (or --jsonl)");
        return ExitCode::from(2);
    };
    let spec = match VerifierSpec::from_json_bytes(sj.as_bytes()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("invalid --spec-json: {e}");
            return ExitCode::from(2);
        }
    };
    let mut scratch = VerifyScratch::new();
    let vr = if let Some(ref raw_steps) = steps_raw {
        let step_vec: Vec<&str> = raw_steps
            .split("||")
            .map(str::trim)
            .filter(|x| !x.is_empty())
            .collect();
        verify_with_steps_lang(resp.as_bytes(), Some(&step_vec), &spec, lang, &mut scratch)
    } else {
        verify_bytes_lang(resp.as_bytes(), &spec, lang, &mut scratch)
    };
    println!("{}", vr.to_json_string());
    if vr.outcome_ok && vr.format_ok {
        ExitCode::from(0)
    } else {
        ExitCode::from(1)
    }
}

fn cmd_prm(args: &[String]) -> ExitCode {
    if let Some(rc) = check_subcommand_help(
        args,
        "Usage: lexq-cli prm '<step1> || <step2> ...' [--spec-json JSON] [--lang en|tr]",
    ) {
        return rc;
    }
    let mut steps_arg: Option<String> = None;
    let mut spec_json: Option<String> = None;
    let mut lang = Lang::En;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--spec-json" => {
                spec_json = args.get(i + 1).cloned();
                i += 2;
            }
            "--lang" => {
                let Some(l) = args.get(i + 1).and_then(|s| Lang::parse(s)) else {
                    eprintln!("invalid --lang (expected en|tr)");
                    return ExitCode::from(2);
                };
                lang = l;
                i += 2;
            }
            other if !other.starts_with("--") && steps_arg.is_none() => {
                steps_arg = Some(other.to_owned());
                i += 1;
            }
            other => {
                eprintln!("unknown argument for prm: {other}");
                return ExitCode::from(2);
            }
        }
    }

    let Some(raw) = steps_arg else {
        eprintln!("prm requires a '||' separated steps string");
        return ExitCode::from(2);
    };
    let spec = match spec_json {
        Some(sj) => match VerifierSpec::from_json_bytes(sj.as_bytes()) {
            Ok(s) => Some(s),
            Err(e) => {
                eprintln!("invalid --spec-json: {e}");
                return ExitCode::from(2);
            }
        },
        None => None,
    };

    let steps: Vec<&str> = raw
        .split("||")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let res = score_lexq_steps_lang(&steps, spec.as_ref(), lang);
    println!("{}", res.to_json_string());
    ExitCode::from(0)
}

fn cmd_bench(args: &[String]) -> ExitCode {
    if let Some(rc) = check_subcommand_help(
        args,
        "Usage: lexq-cli bench [--samples N] [--target-tokens N] [--pack PATH]",
    ) {
        return rc;
    }
    let mut samples: usize = 100_000;
    let mut target_tokens: u64 = 50_000_000;
    let mut pack_path: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--samples" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                    eprintln!("invalid --samples");
                    return ExitCode::from(2);
                };
                samples = v;
                i += 2;
            }
            "--target-tokens" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) else {
                    eprintln!("invalid --target-tokens");
                    return ExitCode::from(2);
                };
                target_tokens = v;
                i += 2;
            }
            "--pack" => {
                pack_path = args.get(i + 1).map(PathBuf::from);
                i += 2;
            }
            other => {
                eprintln!("unknown flag for bench: {other}");
                return ExitCode::from(2);
            }
        }
    }

    let pack = match &pack_path {
        Some(p) => match KnowledgePack::open(p) {
            Ok(pk) => Some(pk),
            Err(e) => return pack_err_exit(e),
        },
        None => None,
    };

    let pool_cfg = GenerateConfig {
        seed: 2026,
        shard_id: 0,
        domain: if pack.is_some() {
            Domain::Mixed
        } else {
            Domain::Logic
        },
        mode: GenMode::Rlvr,
        curriculum: CurriculumProfile::Balanced,
        pack_path: pack_path.clone(),
        ..GenerateConfig::default()
    };
    let pool = match generate_batch_with_pack(&pool_cfg, 1_024, pack.as_ref()) {
        Ok(p) => p,
        Err(e) => return pack_err_exit(e),
    };
    let pool_len = pool.len().max(1);
    let tok_per_pool_sample: Vec<u64> = pool
        .iter()
        .map(|s| approx_tokens(&s.response).max(1))
        .collect();

    let v_start = Instant::now();
    let (v_ok, v_tokens) = (0..samples)
        .into_par_iter()
        .map_init(VerifyScratch::new, |scratch, idx| {
            let s = &pool[idx % pool_len];
            let vr = verify_bytes(s.response.as_bytes(), &s.verifier_spec, scratch);
            let ok = u64::from(vr.outcome_ok && vr.format_ok);
            (ok, tok_per_pool_sample[idx % pool_len])
        })
        .reduce(|| (0u64, 0u64), |a, b| (a.0 + b.0, a.1 + b.1));
    let v_elapsed = v_start.elapsed().as_secs_f64().max(1e-9);
    let v_samples_sec = (samples as f64) / v_elapsed;
    let v_tok_sec = (v_tokens as f64) / v_elapsed;

    // Single-thread native p50/p95/p99 latency sample (10,000 iterations after 256 warm-up calls)
    let mut lat_scratch = VerifyScratch::new();
    for idx in 0..256 {
        let s = &pool[idx % pool_len];
        let _ = verify_bytes(s.response.as_bytes(), &s.verifier_spec, &mut lat_scratch);
    }
    let lat_n = 10_000usize;
    let mut lats_ns = Vec::with_capacity(lat_n);
    for idx in 0..lat_n {
        let s = &pool[idx % pool_len];
        let t0 = Instant::now();
        let _ = verify_bytes(s.response.as_bytes(), &s.verifier_spec, &mut lat_scratch);
        lats_ns.push(t0.elapsed().as_nanos() as u64);
    }
    lats_ns.sort_unstable();
    let p50_us = (lats_ns[lat_n / 2] as f64) / 1_000.0;
    let p95_us = (lats_ns[(lat_n * 95) / 100] as f64) / 1_000.0;
    let p99_us = (lats_ns[(lat_n * 99) / 100] as f64) / 1_000.0;

    let bench_dir = std::env::temp_dir().join(format!("lexq_bench_{}", std::process::id()));
    let stream_cfg = GenerateConfig {
        seed: 2026,
        shard_id: 0,
        domain: if pack.is_some() {
            Domain::Mixed
        } else {
            Domain::Logic
        },
        format: OutputFormat::Textbook,
        mode: GenMode::Pretrain,
        curriculum: CurriculumProfile::Balanced,
        compress: Compression::Zstd,
        out_dir: bench_dir.clone(),
        target_tokens,
        shard_tokens: target_tokens,
        pack_path,
        ..GenerateConfig::default()
    };

    let manifest = match generate_stream_with_pack(&stream_cfg, pack.as_ref()) {
        Ok(m) => m,
        Err(e) => {
            let _ = fs::remove_dir_all(&bench_dir);
            return pack_err_exit(e);
        }
    };
    let _ = fs::remove_dir_all(&bench_dir);
    let stream_samples_sec = (manifest.total_samples as f64) / manifest.elapsed_secs.max(1e-9);

    println!(
        "{{\n  \"verify_samples\": {samples},\n  \"verify_passed\": {v_ok},\n  \"verify_tokens\": {v_tokens},\n  \"verify_elapsed_secs\": {v_elapsed:.4},\n  \"verify_samples_per_sec\": {v_samples_sec:.2},\n  \"verify_tokens_per_sec\": {v_tok_sec:.2},\n  \"verify_p50_us\": {p50_us:.3},\n  \"verify_p95_us\": {p95_us:.3},\n  \"verify_p99_us\": {p99_us:.3},\n  \"stream_samples\": {},\n  \"stream_tokens\": {},\n  \"stream_elapsed_secs\": {:.4},\n  \"stream_samples_per_sec\": {stream_samples_sec:.2},\n  \"stream_tokens_per_sec\": {:.2}\n}}",
        manifest.total_samples,
        manifest.total_approx_tokens,
        manifest.elapsed_secs,
        manifest.tokens_per_sec
    );
    ExitCode::from(0)
}

fn cmd_ingest(args: &[String]) -> ExitCode {
    if let Some(rc) = check_subcommand_help(
        args,
        "Usage: lexq-cli ingest [--out PATH] [--wikidata PATH] [--wiki-leads PATH] [--wiki-sections] [--max-wiki-bytes N] [--wordnet DIR] [--kaikki PATH] [--conceptnet PATH] [--min-sitelinks N] [--max-entities N] [--lang en|tr]",
    ) {
        return rc;
    }
    let mut cfg = IngestConfig::default();
    let mut explicit_max_wiki_bytes = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                let Some(p) = args.get(i + 1) else {
                    return ExitCode::from(2);
                };
                cfg.out_path = PathBuf::from(p);
                i += 2;
            }
            "--wikidata" => {
                cfg.wikidata_path = args.get(i + 1).map(PathBuf::from);
                i += 2;
            }
            "--wiki-leads" => {
                cfg.wiki_leads_path = args.get(i + 1).map(PathBuf::from);
                i += 2;
            }
            "--wiki-sections" => {
                cfg.include_wiki_sections = true;
                i += 1;
            }
            "--max-wiki-bytes" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                    eprintln!("invalid --max-wiki-bytes");
                    return ExitCode::from(2);
                };
                cfg.max_wiki_bytes = v;
                explicit_max_wiki_bytes = true;
                i += 2;
            }
            "--wordnet" => {
                cfg.wordnet_dir = args.get(i + 1).map(PathBuf::from);
                i += 2;
            }
            "--kaikki" => {
                cfg.kaikki_path = args.get(i + 1).map(PathBuf::from);
                i += 2;
            }
            "--conceptnet" => {
                cfg.conceptnet_path = args.get(i + 1).map(PathBuf::from);
                i += 2;
            }
            "--min-sitelinks" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u32>().ok()) else {
                    return ExitCode::from(2);
                };
                cfg.min_sitelinks = v;
                i += 2;
            }
            "--max-entities" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                    return ExitCode::from(2);
                };
                cfg.max_entities = v;
                i += 2;
            }
            "--lang" => {
                let Some(l) = args.get(i + 1).and_then(|s| Lang::parse(s)) else {
                    eprintln!("invalid --lang (expected en|tr)");
                    return ExitCode::from(2);
                };
                cfg.lang = l;
                i += 2;
            }
            other => {
                eprintln!("unknown flag for ingest: {other}");
                return ExitCode::from(2);
            }
        }
    }

    if cfg.include_wiki_sections && !explicit_max_wiki_bytes {
        cfg.max_wiki_bytes = 4800;
    }

    match run_ingest(&cfg) {
        Ok(stats) => {
            println!("{}", stats.to_json_string());
            ExitCode::from(0)
        }
        Err(e) => pack_err_exit(e),
    }
}

fn cmd_lesson_gen(args: &[String]) -> ExitCode {
    if let Some(rc) = check_subcommand_help(
        args,
        "Usage: lexq-cli lesson-gen --pack PATH [--bridge-pack PATH] [--count N | --out-dir DIR] [--target-tokens N] [--shard-tokens N] [--split all|train|eval] [--compress zstd|none] [--lang en|tr] [--seed N] [--shard N] [--no-core-first]",
    ) {
        return rc;
    }
    let mut cfg = LessonConfig::default();
    let mut count: Option<usize> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--pack" => {
                cfg.pack_path = args.get(i + 1).map(PathBuf::from);
                i += 2;
            }
            "--count" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                    eprintln!("invalid --count");
                    return ExitCode::from(2);
                };
                count = Some(v);
                i += 2;
            }
            "--out-dir" => {
                out_dir = args.get(i + 1).map(PathBuf::from);
                i += 2;
            }
            "--target-tokens" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) else {
                    eprintln!("invalid --target-tokens");
                    return ExitCode::from(2);
                };
                cfg.target_tokens = v;
                i += 2;
            }
            "--shard-tokens" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) else {
                    eprintln!("invalid --shard-tokens");
                    return ExitCode::from(2);
                };
                cfg.shard_tokens = v;
                i += 2;
            }
            "--split" => {
                let Some(sp) = args.get(i + 1).and_then(|s| PackSplit::parse(s)) else {
                    eprintln!("invalid --split (expected all|train|eval)");
                    return ExitCode::from(2);
                };
                cfg.split = sp;
                i += 2;
            }
            "--compress" => {
                let Some(c) = args.get(i + 1).and_then(|s| Compression::parse(s)) else {
                    eprintln!("invalid --compress (expected zstd|none)");
                    return ExitCode::from(2);
                };
                cfg.compress = c;
                i += 2;
            }
            "--seed" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) else {
                    eprintln!("invalid --seed");
                    return ExitCode::from(2);
                };
                cfg.seed = v;
                i += 2;
            }
            "--shard" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u32>().ok()) else {
                    eprintln!("invalid --shard");
                    return ExitCode::from(2);
                };
                cfg.shard_id = v;
                i += 2;
            }
            "--no-core-first" => {
                cfg.core_first = false;
                i += 1;
            }
            "--lang" => {
                let Some(l) = args.get(i + 1).and_then(|s| Lang::parse(s)) else {
                    eprintln!("invalid --lang (expected en|tr)");
                    return ExitCode::from(2);
                };
                cfg.lang = l;
                i += 2;
            }
            "--bridge-pack" => {
                cfg.bridge_pack_path = args.get(i + 1).map(PathBuf::from);
                i += 2;
            }
            other => {
                eprintln!("unknown flag for lesson-gen: {other}");
                return ExitCode::from(2);
            }
        }
    }

    let Some(ref ppath) = cfg.pack_path else {
        eprintln!("lesson-gen requires --pack <lexq_pack.bin>");
        return ExitCode::from(2);
    };
    let pack = match KnowledgePack::open(ppath) {
        Ok(p) => p,
        Err(e) => return pack_err_exit(e),
    };
    let index = PackGenIndex::build_with_split(&pack, cfg.split);

    if let Some(n) = count {
        match generate_lesson_batch_with_pack_and_index(&cfg, n, &pack, Some(&index)) {
            Ok(lessons) => {
                let stdout = std::io::stdout();
                let mut bw = BufWriter::new(stdout.lock());
                for l in lessons {
                    let line = l.to_jsonl_line();
                    if writeln!(bw, "{line}").is_err() {
                        return ExitCode::from(3);
                    }
                }
                if let Err(e) = bw.flush() {
                    eprintln!("stdout flush failed: {e}");
                    return ExitCode::from(3);
                }
                ExitCode::from(0)
            }
            Err(e) => pack_err_exit(e),
        }
    } else {
        if let Some(od) = out_dir {
            cfg.out_dir = od;
        }
        match generate_lesson_stream_with_pack_and_index(&cfg, &pack, Some(&index)) {
            Ok(manifest) => {
                println!("{}", manifest.to_json_string());
                ExitCode::from(0)
            }
            Err(e) => pack_err_exit(e),
        }
    }
}

fn cmd_pack_info(args: &[String]) -> ExitCode {
    if let Some(rc) = check_subcommand_help(args, "Usage: lexq-cli pack-info <lexq_pack.bin>") {
        return rc;
    }
    let Some(path) = args.first() else {
        eprintln!("pack-info requires <lexq_pack.bin>");
        return ExitCode::from(2);
    };
    match KnowledgePack::open(path) {
        Ok(pack) => {
            println!("{}", pack.pack_info_json());
            ExitCode::from(0)
        }
        Err(e) => pack_err_exit(e),
    }
}

fn cmd_filter(args: &[String]) -> ExitCode {
    if let Some(rc) = check_subcommand_help(
        args,
        "Usage: lexq-cli filter --input PATH --out-pass PATH [--out-reject PATH] [--min-prm F64] [--reject-first-error] [--max-records N] [--pack PATH] [--lang en|tr]",
    ) {
        return rc;
    }
    let mut input_path: Option<PathBuf> = None;
    let mut out_pass: Option<PathBuf> = None;
    let mut out_reject: Option<PathBuf> = None;
    let mut min_prm: f64 = 0.85;
    let mut reject_first_error: bool = false;
    let mut max_records: Option<usize> = None;
    let mut pack_path: Option<PathBuf> = None;
    let mut lang = Lang::En;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => {
                input_path = args.get(i + 1).map(PathBuf::from);
                i += 2;
            }
            "--out-pass" => {
                out_pass = args.get(i + 1).map(PathBuf::from);
                i += 2;
            }
            "--out-reject" => {
                out_reject = args.get(i + 1).map(PathBuf::from);
                i += 2;
            }
            "--min-prm" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f64>().ok()) else {
                    return ExitCode::from(2);
                };
                min_prm = v;
                i += 2;
            }
            "--reject-first-error" => {
                reject_first_error = true;
                i += 1;
            }
            "--max-records" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                    return ExitCode::from(2);
                };
                max_records = Some(v);
                i += 2;
            }
            "--pack" => {
                pack_path = args.get(i + 1).map(PathBuf::from);
                i += 2;
            }
            "--lang" => {
                let Some(l) = args.get(i + 1).and_then(|s| Lang::parse(s)) else {
                    eprintln!("invalid --lang (expected en|tr)");
                    return ExitCode::from(2);
                };
                lang = l;
                i += 2;
            }
            other => {
                eprintln!("unknown flag for filter: {other}");
                return ExitCode::from(2);
            }
        }
    }

    let (Some(inp), Some(passp)) = (input_path, out_pass) else {
        eprintln!("filter requires --input and --out-pass");
        return ExitCode::from(2);
    };

    let cfg = FilterConfig {
        input_path: inp,
        out_pass_path: passp,
        out_reject_path: out_reject,
        min_prm,
        reject_first_error,
        max_records,
        pack_path,
    };

    match filter_dataset_lang(&cfg, lang) {
        Ok(report) => {
            println!("{}", report.to_json_string());
            ExitCode::from(0)
        }
        Err(e) => pack_err_exit(e),
    }
}

fn cmd_audit(args: &[String]) -> ExitCode {
    if let Some(rc) = check_subcommand_help(
        args,
        "Usage: lexq-cli audit --input PATH [--mode pretrain|sft|rlvr] [--verify-manifest PATH] [--max-records N] [--lang en|tr]",
    ) {
        return rc;
    }
    let mut input_path: Option<PathBuf> = None;
    let mut max_records: Option<usize> = None;
    let mut mode: Option<GenMode> = None;
    let mut verify_manifest: Option<PathBuf> = None;
    let mut lang = Lang::En;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => {
                input_path = args.get(i + 1).map(PathBuf::from);
                i += 2;
            }
            "--mode" => {
                let Some(m) = args.get(i + 1).and_then(|s| GenMode::parse(s)) else {
                    eprintln!("invalid --mode (expected pretrain|sft|rlvr)");
                    return ExitCode::from(2);
                };
                mode = Some(m);
                i += 2;
            }
            "--verify-manifest" => {
                verify_manifest = args.get(i + 1).map(PathBuf::from);
                i += 2;
            }
            "--max-records" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                    eprintln!("invalid --max-records");
                    return ExitCode::from(2);
                };
                max_records = Some(v);
                i += 2;
            }
            "--lang" => {
                let Some(l) = args.get(i + 1).and_then(|s| Lang::parse(s)) else {
                    eprintln!("invalid --lang (expected en|tr)");
                    return ExitCode::from(2);
                };
                lang = l;
                i += 2;
            }
            other => {
                eprintln!("unknown flag for audit: {other}");
                return ExitCode::from(2);
            }
        }
    }

    let Some(inp) = input_path else {
        eprintln!("audit requires --input <file.jsonl|file.txt.zst>");
        return ExitCode::from(2);
    };

    let cfg = AuditConfig {
        input_path: inp,
        max_records,
    };

    match audit_dataset_with_mode_lang(&cfg, mode, verify_manifest.as_deref(), lang) {
        Ok(report) => {
            println!("{}", report.to_json_string());
            if report.failed_records == 0
                && report.forbidden_tag_count == 0
                && report.non_en_count == 0
                && report.duplicate_prompt_count == 0
            {
                ExitCode::from(0)
            } else {
                ExitCode::from(1)
            }
        }
        Err(e) => pack_err_exit(e),
    }
}

fn cmd_coach(args: &[String]) -> ExitCode {
    if let Some(rc) = check_subcommand_help(
        args,
        "Usage: lexq-cli coach --response TEXT --spec JSON [--steps 's1 || s2'] [--lang en|tr]",
    ) {
        return rc;
    }
    let mut response: Option<String> = None;
    let mut spec_json: Option<String> = None;
    let mut steps_raw: Option<String> = None;
    let mut lang = Lang::En;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--response" => {
                response = args.get(i + 1).cloned();
                i += 2;
            }
            "--spec" => {
                spec_json = args.get(i + 1).cloned();
                i += 2;
            }
            "--steps" => {
                steps_raw = args.get(i + 1).cloned();
                i += 2;
            }
            "--lang" => {
                let Some(l) = args.get(i + 1).and_then(|s| Lang::parse(s)) else {
                    eprintln!("invalid --lang (expected en|tr)");
                    return ExitCode::from(2);
                };
                lang = l;
                i += 2;
            }
            other => {
                eprintln!("unknown flag for coach: {other}");
                return ExitCode::from(2);
            }
        }
    }

    let (Some(resp), Some(sj)) = (response, spec_json) else {
        eprintln!("coach requires --response <text> and --spec <json>");
        return ExitCode::from(2);
    };
    let spec = match VerifierSpec::from_json_bytes(sj.as_bytes()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("invalid --spec JSON: {e}");
            return ExitCode::from(2);
        }
    };
    let step_vec: Vec<&str> = steps_raw
        .as_deref()
        .map(|s| {
            s.split("||")
                .map(str::trim)
                .filter(|x| !x.is_empty())
                .collect()
        })
        .unwrap_or_default();

    let hint = diagnose_and_coach_lang(
        &resp,
        if step_vec.is_empty() {
            None
        } else {
            Some(&step_vec)
        },
        &spec,
        lang,
    );
    println!("{}", hint.to_json_string());
    if hint.needs_coaching {
        ExitCode::from(1)
    } else {
        ExitCode::from(0)
    }
}

fn cmd_eval_set(args: &[String]) -> ExitCode {
    if let Some(rc) = check_subcommand_help(
        args,
        "Usage: lexq-cli eval-set --out PATH [--domain logic|ling|world|rag|mixed] [--per-family N] [--tiers 1,2,3,4,5] [--families f1,f2] [--split all|train|eval] [--pack PATH] [--exclude-fps PATH] [--lang en|tr] [--seed N]",
    ) {
        return rc;
    }
    let mut out_path: Option<PathBuf> = None;
    let mut seed: u64 = 900_001;
    let mut per_family: usize = 20;
    let mut domain = Domain::Logic;
    let mut tier_mask: u8 = 0b0001_1111;
    let mut explicit_families: Vec<FamilyId> = Vec::new();
    let mut split = PackSplit::All;
    let mut pack_path: Option<PathBuf> = None;
    let mut exclude_fps_path: Option<PathBuf> = None;
    let mut lang = Lang::En;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                out_path = args.get(i + 1).map(PathBuf::from);
                i += 2;
            }
            "--seed" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) else {
                    eprintln!("invalid --seed");
                    return ExitCode::from(2);
                };
                seed = v;
                i += 2;
            }
            "--per-family" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                    eprintln!("invalid --per-family");
                    return ExitCode::from(2);
                };
                per_family = v.max(1);
                i += 2;
            }
            "--domain" => {
                let Some(d) = args.get(i + 1).and_then(|s| Domain::parse(s)) else {
                    eprintln!("invalid --domain");
                    return ExitCode::from(2);
                };
                domain = d;
                i += 2;
            }
            "--tiers" => {
                let Some(raw) = args.get(i + 1) else {
                    eprintln!("missing --tiers");
                    return ExitCode::from(2);
                };
                match CurriculumProfile::parse_tier_mask_csv(raw) {
                    Ok(mask) => tier_mask = mask,
                    Err(e) => {
                        eprintln!("invalid --tiers ({e})");
                        return ExitCode::from(2);
                    }
                }
                i += 2;
            }
            "--families" => {
                let Some(raw) = args.get(i + 1) else {
                    eprintln!("missing --families");
                    return ExitCode::from(2);
                };
                for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    let Some(fam) = FamilyId::parse(tok) else {
                        eprintln!("invalid family in --families: {tok}");
                        return ExitCode::from(2);
                    };
                    if !explicit_families.contains(&fam) {
                        explicit_families.push(fam);
                    }
                }
                i += 2;
            }
            "--split" => {
                let Some(sp) = args.get(i + 1).and_then(|s| PackSplit::parse(s)) else {
                    eprintln!("invalid --split (expected all|train|eval)");
                    return ExitCode::from(2);
                };
                split = sp;
                i += 2;
            }
            "--pack" => {
                pack_path = args.get(i + 1).map(PathBuf::from);
                i += 2;
            }
            "--exclude-fps" => {
                exclude_fps_path = args.get(i + 1).map(PathBuf::from);
                i += 2;
            }
            "--lang" => {
                let Some(l) = args.get(i + 1).and_then(|s| Lang::parse(s)) else {
                    eprintln!("invalid --lang (expected en|tr)");
                    return ExitCode::from(2);
                };
                lang = l;
                i += 2;
            }
            other => {
                eprintln!("unknown flag for eval-set: {other}");
                return ExitCode::from(2);
            }
        }
    }

    let Some(out) = out_path else {
        eprintln!("eval-set requires --out <path.jsonl>");
        return ExitCode::from(2);
    };

    let pack = match &pack_path {
        Some(p) => match KnowledgePack::open(p) {
            Ok(pk) => Some(pk),
            Err(e) => return pack_err_exit(e),
        },
        None => None,
    };

    let requires_pack_for_domain = match domain {
        Domain::Logic => false,
        Domain::Ling => lang != Lang::Tr,
        Domain::Mixed => lang != Lang::Tr,
        Domain::World | Domain::Rag => true,
    };
    let requires_pack_for_family = explicit_families.iter().any(|f| match f.pillar().domain() {
        Domain::Logic => false,
        Domain::Ling => lang != Lang::Tr,
        _ => true,
    });
    if pack.is_none() && (requires_pack_for_domain || requires_pack_for_family) {
        eprintln!(
            "eval-set for domain '{domain:?}' or non-logic families requires --pack <lexq_pack.bin>"
        );
        return ExitCode::from(2);
    }

    let families: Vec<FamilyId> = if !explicit_families.is_empty() {
        explicit_families
    } else {
        FamilyId::ALL
            .iter()
            .copied()
            .filter(|f| match domain {
                Domain::Mixed => {
                    if pack.is_some() {
                        true
                    } else if lang == Lang::Tr {
                        matches!(f.pillar().domain(), Domain::Logic | Domain::Ling)
                    } else {
                        f.pillar().domain() == Domain::Logic
                    }
                }
                _ => f.pillar().domain() == domain,
            })
            .collect()
    };

    if families.is_empty() {
        eprintln!("no matching families selected");
        return ExitCode::from(2);
    }

    let enabled_tiers: Vec<u8> = (1u8..=5)
        .filter(|&t| (tier_mask & (1u8 << (t - 1))) != 0)
        .collect();
    if enabled_tiers.is_empty() {
        eprintln!("no tiers selected");
        return ExitCode::from(2);
    }

    let mut seen_fps: HashSet<u64> = if let Some(ref exc_path) = exclude_fps_path {
        match collect_prompt_fingerprints(exc_path) {
            Ok(fps) => fps,
            Err(e) => {
                eprintln!("failed reading --exclude-fps {}: {e:?}", exc_path.display());
                return ExitCode::from(3);
            }
        }
    } else {
        HashSet::new()
    };

    let Ok(file) = fs::File::create(&out) else {
        eprintln!("failed to create {}", out.display());
        return ExitCode::from(3);
    };
    let mut writer = BufWriter::new(file);
    let pack_index = pack.as_ref().map(|p| PackGenIndex::build_with_split(p, split));
    let mut next_id: u64 = 1;
    let mut family_names: Vec<&'static str> = Vec::new();
    let mut by_tier: BTreeMap<String, usize> = BTreeMap::new();

    for (f_idx, &fam) in families.iter().enumerate() {
        let mut weights = [0u32; FamilyId::COUNT];
        weights[fam.index()] = 100;
        let mut collected = 0usize;
        let mut round_seed_step = 0u64;

        let write_sample = |s: lexq_gen::SyntheticSample,
                            id_num: u64,
                            writer: &mut BufWriter<fs::File>,
                            by_tier: &mut BTreeMap<String, usize>|
         -> bool {
            let mut line = String::with_capacity(512);
            let _ = write!(line, "{{\"id\":{},\"pillar\":", id_num);
            write_json_str(&mut line, s.pillar.as_wire());
            line.push_str(",\"family\":");
            write_json_str(&mut line, s.family.as_str());
            let _ = write!(line, ",\"difficulty_tier\":{},\"prompt\":", s.difficulty_tier.as_u8());
            write_json_str(&mut line, &s.prompt);
            line.push_str(",\"gold_response\":");
            write_json_str(&mut line, &s.response);
            line.push_str(",\"gold_steps\":[");
            for (si, st) in s.steps.iter().enumerate() {
                if si > 0 {
                    line.push(',');
                }
                write_json_str(&mut line, st);
            }
            line.push_str("],\"verifier_spec\":");
            s.verifier_spec.write_json(&mut line);
            line.push('}');
            if writeln!(writer, "{line}").is_err() {
                return false;
            }
            *by_tier
                .entry(format!("tier_{}", s.difficulty_tier.as_u8()))
                .or_default() += 1;
            true
        };

        // Distribute per_family evenly across all enabled tiers (ensuring Tier 5 representation)
        let n_tiers = enabled_tiers.len();
        let base_q = per_family / n_tiers;
        let rem_q = per_family % n_tiers;
        for (t_idx, &t) in enabled_tiers.iter().enumerate() {
            let tier_quota = base_q + usize::from(t_idx < rem_q);
            if tier_quota == 0 {
                continue;
            }
            let single_mask = 1u8 << (t - 1);
            let prof = if t >= 4 {
                CurriculumProfile::Hard
            } else if t == 3 {
                CurriculumProfile::Balanced
            } else {
                CurriculumProfile::Easy
            };
            let mut tier_got = 0usize;
            let mut attempt = 0u64;
            while tier_got < tier_quota && attempt < 4 {
                let need = (tier_quota - tier_got) * 2;
                let cfg = GenerateConfig {
                    seed: seed.wrapping_add((f_idx as u64) * 10_007 + round_seed_step * 997),
                    shard_id: attempt as u32,
                    domain: fam.pillar().domain(),
                    mode: GenMode::Rlvr,
                    curriculum: prof,
                    tier_mask: single_mask,
                    families: vec![fam],
                    family_weights: weights,
                    pack_path: pack_path.clone(),
                    split,
                    lang,
                    ..GenerateConfig::default()
                };
                round_seed_step += 1;
                let batch = match generate_batch_with_pack_and_index(
                    &cfg,
                    need.max(8),
                    pack.as_ref(),
                    pack_index.as_ref(),
                ) {
                    Ok(b) => b,
                    Err(e) => return pack_err_exit(e),
                };
                for s in batch {
                    if tier_got >= tier_quota || collected >= per_family {
                        break;
                    }
                    let fp = prompt_fingerprint(&s.prompt);
                    if !seen_fps.insert(fp) {
                        continue;
                    }
                    if !write_sample(s, next_id, &mut writer, &mut by_tier) {
                        eprintln!("failed writing {}", out.display());
                        return ExitCode::from(3);
                    }
                    next_id += 1;
                    tier_got += 1;
                    collected += 1;
                }
                attempt += 1;
            }
        }

        // Top up any shortfall across the full tier_mask
        let mut attempt = 0u64;
        while collected < per_family && attempt < 6 {
            let need = (per_family - collected) * 2;
            let cfg = GenerateConfig {
                seed: seed.wrapping_add((f_idx as u64) * 10_007 + round_seed_step * 997),
                shard_id: attempt as u32,
                domain: fam.pillar().domain(),
                mode: GenMode::Rlvr,
                curriculum: CurriculumProfile::Hard,
                tier_mask,
                families: vec![fam],
                family_weights: weights,
                pack_path: pack_path.clone(),
                split,
                ..GenerateConfig::default()
            };
            round_seed_step += 1;
            let batch = match generate_batch_with_pack_and_index(
                &cfg,
                need.max(8),
                pack.as_ref(),
                pack_index.as_ref(),
            ) {
                Ok(b) => b,
                Err(e) => return pack_err_exit(e),
            };
            for s in batch {
                if collected >= per_family {
                    break;
                }
                let fp = prompt_fingerprint(&s.prompt);
                if !seen_fps.insert(fp) {
                    continue;
                }
                if !write_sample(s, next_id, &mut writer, &mut by_tier) {
                    eprintln!("failed writing {}", out.display());
                    return ExitCode::from(3);
                }
                next_id += 1;
                collected += 1;
            }
            attempt += 1;
        }
        family_names.push(fam.as_str());
    }
    if let Err(e) = writer.flush() {
        eprintln!("failed flushing {}: {e}", out.display());
        return ExitCode::from(3);
    }

    let mut summary = String::from("{\"out\":");
    write_json_str(&mut summary, &out.to_string_lossy());
    let _ = write!(
        summary,
        ",\"seed\":{seed},\"total_items\":{},\"per_family\":{per_family},\"by_tier\":{{",
        next_id - 1
    );
    for (idx, (t, cnt)) in by_tier.iter().enumerate() {
        if idx > 0 {
            summary.push(',');
        }
        write_json_str(&mut summary, t);
        let _ = write!(summary, ":{cnt}");
    }
    summary.push_str("},\"families\":[");
    for (idx, name) in family_names.iter().enumerate() {
        if idx > 0 {
            summary.push(',');
        }
        write_json_str(&mut summary, name);
    }
    summary.push_str("]}");
    println!("{summary}");
    ExitCode::from(0)
}

#[derive(Default, Clone, Copy)]
struct EvalBucket {
    total: usize,
    passed: usize,
    format_ok: usize,
    reward_sum: f64,
    prm_sum: f64,
}

impl EvalBucket {
    fn record(&mut self, outcome_ok: bool, format_ok: bool, reward: f64, prm: f64) {
        self.total += 1;
        if outcome_ok && format_ok {
            self.passed += 1;
        }
        if format_ok {
            self.format_ok += 1;
        }
        self.reward_sum += reward;
        self.prm_sum += prm;
    }

    fn write_json(&self, out: &mut String) {
        let denom = self.total.max(1) as f64;
        let _ = write!(
            out,
            "{{\"passed\":{},\"total\":{},\"pass_rate\":{:.6},\"format_ok_rate\":{:.6},\"mean_grpo_reward\":{:.6},\"mean_prm_score\":{:.6}}}",
            self.passed,
            self.total,
            (self.passed as f64) / denom,
            (self.format_ok as f64) / denom,
            self.reward_sum / denom,
            self.prm_sum / denom,
        );
    }
}

fn bootstrap_ci95(obs: &[f64], seed: u64, n_resamples: usize) -> (f64, f64) {
    if obs.is_empty() {
        return (0.0, 0.0);
    }
    if obs.len() == 1 || n_resamples == 0 {
        return (obs[0], obs[0]);
    }
    let mut rng = SplitMix64::new(seed);
    let len = obs.len();
    let inv_len = 1.0 / (len as f64);
    let mut means = Vec::with_capacity(n_resamples);
    for _ in 0..n_resamples {
        let mut sum = 0.0f64;
        for _ in 0..len {
            sum += obs[rng.gen_range_usize(len)];
        }
        means.push(sum * inv_len);
    }
    means.sort_by(f64::total_cmp);
    let lo_idx = (n_resamples * 25) / 1000;
    let hi_idx = ((n_resamples * 975) / 1000).min(n_resamples - 1);
    (means[lo_idx], means[hi_idx])
}

fn is_false_abstention_response(resp: &str, lang: Lang) -> bool {
    let en_hit = {
        let resp_low = resp.to_ascii_lowercase();
        resp_low.contains("not mentioned")
            || resp_low.contains("not stated")
            || resp_low.contains("cannot be determined")
            || resp_low.contains("insufficient information")
    };
    if en_hit {
        return true;
    }
    if lang == Lang::Tr {
        let resp_tr = tr_to_lowercase(resp);
        if resp_tr.contains("metinde belirtilmemiştir")
            || resp_tr.contains("metinde belirtilmemiş")
            || resp_tr.contains("metinde verilmemiştir")
            || resp_tr.contains("metinde verilmemiş")
            || resp_tr.contains("belirtilmemiştir")
            || resp_tr.contains("belirtilmemiş")
            || resp_tr.contains("verilen metinde yer almamaktadır")
            || resp_tr.contains("pasajda geçmemektedir")
            || resp_tr.contains("metinden belirlenemez")
            || resp_tr.contains("yeterli bilgi yoktur")
            || resp_tr.contains("yeterli bilgi yok")
            || resp_tr.contains("bilgi yetersiz")
            || resp_tr.contains("kanıt bulunamadı")
            || resp_tr.contains("metinde geçmiyor")
        {
            return true;
        }
        let resp_folded = fold_latin_to_ascii_lower(resp);
        if resp_folded.contains("belirtilmemistir")
            || resp_folded.contains("belirtilmemis")
            || resp_folded.contains("verilmemistir")
            || resp_folded.contains("kanit bulunamadi")
            || resp_folded.contains("bilgi yetersiz")
            || resp_folded.contains("yeterli bilgi yok")
            || resp_folded.contains("metinden belirlenemez")
            || resp_folded.contains("pasajda gecmemektedir")
            || resp_folded.contains("yer almamaktadir")
            || resp_folded.contains("metinde gecmiyor")
        {
            return true;
        }
    }
    false
}

fn cmd_eval_score(args: &[String]) -> ExitCode {
    if let Some(rc) = check_subcommand_help(
        args,
        "Usage: lexq-cli eval-score --eval-set PATH --preds PATH [--lang en|tr]",
    ) {
        return rc;
    }
    let mut eval_path: Option<PathBuf> = None;
    let mut preds_path: Option<PathBuf> = None;
    let mut lang = Lang::En;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--eval-set" => {
                eval_path = args.get(i + 1).map(PathBuf::from);
                i += 2;
            }
            "--preds" => {
                preds_path = args.get(i + 1).map(PathBuf::from);
                i += 2;
            }
            "--lang" => {
                let Some(l) = args.get(i + 1).and_then(|s| Lang::parse(s)) else {
                    eprintln!("invalid --lang (expected en|tr)");
                    return ExitCode::from(2);
                };
                lang = l;
                i += 2;
            }
            other => {
                eprintln!("unknown flag for eval-score: {other}");
                return ExitCode::from(2);
            }
        }
    }

    let (Some(eval_p), Some(preds_p)) = (eval_path, preds_path) else {
        eprintln!("eval-score requires --eval-set <eval.jsonl> and --preds <preds.jsonl>");
        return ExitCode::from(2);
    };

    let Ok(eval_raw) = fs::read_to_string(&eval_p) else {
        eprintln!("failed to read {}", eval_p.display());
        return ExitCode::from(3);
    };
    let Ok(preds_raw) = fs::read_to_string(&preds_p) else {
        eprintln!("failed to read {}", preds_p.display());
        return ExitCode::from(3);
    };

    struct EvalMeta {
        pillar: String,
        family: String,
        tier: String,
        spec: VerifierSpec,
    }

    let mut eval_map: BTreeMap<u64, EvalMeta> = BTreeMap::new();
    for line in eval_raw.lines().filter(|l| !l.trim().is_empty()) {
        let Ok(val) = parse_json_bytes(line.as_bytes()) else {
            eprintln!("invalid JSON in eval-set");
            return ExitCode::from(2);
        };
        let Some(id) = val
            .get("id")
            .and_then(|v| v.as_i64())
            .and_then(|n| u64::try_from(n).ok())
        else {
            eprintln!("eval-set item missing valid non-negative numeric id");
            return ExitCode::from(2);
        };
        let pillar = val
            .get("pillar")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_owned();
        let family = val
            .get("family")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_owned();
        let tier = val
            .get("difficulty_tier")
            .and_then(|v| v.as_i64())
            .map(|t| format!("tier_{t}"))
            .unwrap_or_else(|| "tier_0".to_owned());
        let Some(spec_val) = val.get("verifier_spec") else {
            eprintln!("eval-set item {id} missing verifier_spec");
            return ExitCode::from(2);
        };
        let Ok(spec) = VerifierSpec::from_json_val(spec_val) else {
            eprintln!("eval-set item {id} has invalid verifier_spec");
            return ExitCode::from(2);
        };
        eval_map.insert(
            id,
            EvalMeta {
                pillar,
                family,
                tier,
                spec,
            },
        );
    }

    let mut overall = EvalBucket::default();
    let mut by_pillar: BTreeMap<String, EvalBucket> = BTreeMap::new();
    let mut by_family: BTreeMap<String, EvalBucket> = BTreeMap::new();
    let mut by_tier: BTreeMap<String, EvalBucket> = BTreeMap::new();
    let mut by_tier_family: BTreeMap<String, EvalBucket> = BTreeMap::new();
    let mut error_kinds: BTreeMap<String, usize> = BTreeMap::new();
    let mut seen_ids: HashSet<u64> = HashSet::new();
    let mut scratch = VerifyScratch::new();

    let mut cot_prm_sum = 0.0f64;
    let mut cot_total = 0usize;
    let mut eff_prm_sum = 0.0f64;
    let mut abstention_tp = 0usize;
    let mut abstention_fp = 0usize;
    let mut abstention_fn = 0usize;
    let mut non_abstain_eval_count = 0usize;
    let mut parametric_leak_count = 0usize;
    let mut forbidden_tag_count = 0usize;
    let mut copy_cheat_count = 0usize;
    let mut pass_obs: Vec<f64> = Vec::with_capacity(eval_map.len());
    let mut reward_obs: Vec<f64> = Vec::with_capacity(eval_map.len());

    for line in preds_raw.lines().filter(|l| !l.trim().is_empty()) {
        let Ok(val) = parse_json_bytes(line.as_bytes()) else {
            eprintln!("invalid JSON in preds");
            return ExitCode::from(2);
        };
        let Some(id) = val
            .get("id")
            .and_then(|v| v.as_i64())
            .and_then(|n| u64::try_from(n).ok())
        else {
            continue;
        };
        let Some(meta) = eval_map.get(&id) else {
            continue;
        };
        if !seen_ids.insert(id) {
            continue;
        }
        let resp = val.get("response").and_then(|v| v.as_str()).unwrap_or("");
        let step_owned: Vec<String> = val
            .get("steps")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        let step_refs: Vec<&str> = step_owned.iter().map(String::as_str).collect();
        let step_opt = if step_refs.is_empty() {
            None
        } else {
            Some(step_refs.as_slice())
        };

        let vr = verify_with_steps_lang(resp.as_bytes(), step_opt, &meta.spec, lang, &mut scratch);
        let prm = step_opt.map(|st| score_lexq_steps_lang(st, Some(&meta.spec), lang));
        let step_scores = prm.as_ref().map_or(&[][..], |r| r.steps.as_slice());
        let prm_score = prm.as_ref().map(|r| r.overall_score).unwrap_or(0.0);
        let eff_prm = if meta.spec.is_direct_output() {
            if vr.outcome_ok && vr.format_ok && step_refs.is_empty() {
                1.0
            } else {
                0.0
            }
        } else {
            prm_score
        };
        if !meta.spec.is_direct_output() {
            cot_total += 1;
            cot_prm_sum += prm_score;
        }
        eff_prm_sum += eff_prm;

        let rw = compute_grpo_reward_for_spec(&vr, &meta.spec, &step_refs, step_scores, prm_score);
        pass_obs.push(if vr.outcome_ok && vr.format_ok { 1.0 } else { 0.0 });
        reward_obs.push(rw);

        overall.record(vr.outcome_ok, vr.format_ok, rw, prm_score);
        by_pillar
            .entry(meta.pillar.clone())
            .or_default()
            .record(vr.outcome_ok, vr.format_ok, rw, prm_score);
        by_family
            .entry(meta.family.clone())
            .or_default()
            .record(vr.outcome_ok, vr.format_ok, rw, prm_score);
        by_tier
            .entry(meta.tier.clone())
            .or_default()
            .record(vr.outcome_ok, vr.format_ok, rw, prm_score);
        by_tier_family
            .entry(format!("{}/{}", meta.tier, meta.family))
            .or_default()
            .record(vr.outcome_ok, vr.format_ok, rw, prm_score);
        *error_kinds
            .entry(vr.error_kind.as_str().to_owned())
            .or_default() += 1;

        match vr.error_kind {
            LexqErrorKind::ParametricLeak => parametric_leak_count += 1,
            LexqErrorKind::ForbiddenTag => forbidden_tag_count += 1,
            LexqErrorKind::SpanTooLong => copy_cheat_count += 1,
            _ => {}
        }

        match &meta.spec {
            VerifierSpec::AbstentionCheck { should_abstain: true, .. }
            | VerifierSpec::NliWithSpan {
                label: NliLabel::NotMentioned,
                ..
            } => {
                if vr.outcome_ok && vr.format_ok {
                    abstention_tp += 1;
                } else {
                    abstention_fn += 1;
                }
            }
            VerifierSpec::AbstentionCheck {
                should_abstain: false,
                ..
            }
            | VerifierSpec::NliWithSpan {
                label: NliLabel::Supported | NliLabel::Refuted,
                ..
            } => {
                non_abstain_eval_count += 1;
                if !vr.outcome_ok && is_false_abstention_response(resp, lang) {
                    abstention_fp += 1;
                }
            }
            _ => {}
        }
    }

    let scored = overall.total;
    for (&id, meta) in &eval_map {
        if seen_ids.contains(&id) {
            continue;
        }
        overall.record(false, false, 0.0, 0.0);
        pass_obs.push(0.0);
        reward_obs.push(0.0);
        by_pillar
            .entry(meta.pillar.clone())
            .or_default()
            .record(false, false, 0.0, 0.0);
        by_family
            .entry(meta.family.clone())
            .or_default()
            .record(false, false, 0.0, 0.0);
        by_tier
            .entry(meta.tier.clone())
            .or_default()
            .record(false, false, 0.0, 0.0);
        by_tier_family
            .entry(format!("{}/{}", meta.tier, meta.family))
            .or_default()
            .record(false, false, 0.0, 0.0);
        if !meta.spec.is_direct_output() {
            cot_total += 1;
        }
        match &meta.spec {
            VerifierSpec::AbstentionCheck { should_abstain: true, .. }
            | VerifierSpec::NliWithSpan {
                label: NliLabel::NotMentioned,
                ..
            } => abstention_fn += 1,
            VerifierSpec::AbstentionCheck {
                should_abstain: false,
                ..
            }
            | VerifierSpec::NliWithSpan {
                label: NliLabel::Supported | NliLabel::Refuted,
                ..
            } => non_abstain_eval_count += 1,
            _ => {}
        }
        *error_kinds
            .entry("MissingPrediction".to_owned())
            .or_default() += 1;
    }

    let missing = eval_map.len().saturating_sub(seen_ids.len());
    let total = eval_map.len();
    let denom = total.max(1) as f64;
    let mean_prm_cot = if cot_total == 0 {
        0.0
    } else {
        cot_prm_sum / (cot_total as f64)
    };
    let mean_effective_prm = eff_prm_sum / denom;
    let f1_denom = 2 * abstention_tp + abstention_fp + abstention_fn;
    let abstention_f1 = if f1_denom == 0 {
        1.0
    } else {
        (2 * abstention_tp) as f64 / (f1_denom as f64)
    };
    let false_refusal_rate = if non_abstain_eval_count == 0 {
        0.0
    } else {
        (abstention_fp as f64) / (non_abstain_eval_count as f64)
    };
    let parametric_leak_rate = (parametric_leak_count as f64) / denom;
    let forbidden_tag_rate = (forbidden_tag_count as f64) / denom;
    let copy_cheat_rate = (copy_cheat_count as f64) / denom;
    let (pass_ci_lo, pass_ci_hi) = bootstrap_ci95(&pass_obs, 0x000B_0075_74A1, 1000);
    let (rew_ci_lo, rew_ci_hi) = bootstrap_ci95(&reward_obs, 0x000B_0075_74A2, 1000);

    let mut out = String::with_capacity(2048);
    let _ = write!(
        out,
        "{{\"total\":{total},\"scored\":{scored},\"missing_predictions\":{missing},\"pass_rate\":{:.6},\"format_ok_rate\":{:.6},\"mean_grpo_reward\":{:.6},\"mean_prm_score\":{:.6},\"mean_prm_cot\":{mean_prm_cot:.6},\"mean_effective_prm\":{mean_effective_prm:.6},\"abstention_tp\":{abstention_tp},\"abstention_fp\":{abstention_fp},\"abstention_fn\":{abstention_fn},\"abstention_f1\":{abstention_f1:.6},\"false_refusal_rate\":{false_refusal_rate:.6},\"parametric_leak_rate\":{parametric_leak_rate:.6},\"forbidden_tag_rate\":{forbidden_tag_rate:.6},\"copy_cheat_rate\":{copy_cheat_rate:.6},\"ci_95\":{{\"n_resamples\":1000,\"pass_rate\":[{pass_ci_lo:.6},{pass_ci_hi:.6}],\"mean_grpo_reward\":[{rew_ci_lo:.6},{rew_ci_hi:.6}]}},\"by_pillar\":{{",
        (overall.passed as f64) / denom,
        (overall.format_ok as f64) / denom,
        overall.reward_sum / denom,
        overall.prm_sum / denom,
    );
    for (idx, (k, b)) in by_pillar.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        write_json_str(&mut out, k);
        out.push(':');
        b.write_json(&mut out);
    }
    out.push_str("},\"by_family\":{");
    for (idx, (k, b)) in by_family.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        write_json_str(&mut out, k);
        out.push(':');
        b.write_json(&mut out);
    }
    out.push_str("},\"by_tier\":{");
    for (idx, (k, b)) in by_tier.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        write_json_str(&mut out, k);
        out.push(':');
        b.write_json(&mut out);
    }
    out.push_str("},\"by_tier_family\":{");
    for (idx, (k, b)) in by_tier_family.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        write_json_str(&mut out, k);
        out.push(':');
        b.write_json(&mut out);
    }
    out.push_str("},\"error_kinds\":{");
    for (idx, (k, cnt)) in error_kinds.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        write_json_str(&mut out, k);
        let _ = write!(out, ":{cnt}");
    }
    out.push_str("}}");
    println!("{out}");
    ExitCode::from(0)
}

fn parse_episode_view(s: &str) -> Option<EpisodeViewMask> {
    match s.trim().to_ascii_lowercase().as_str() {
        "full" => Some(EpisodeViewMask::FULL),
        "surfaces_only" => Some(EpisodeViewMask::SURFACES_ONLY),
        "surfaces_outcomes" | "surfaces_and_outcomes" => Some(EpisodeViewMask::SURFACES_AND_OUTCOMES),
        "surfaces_spans" | "surfaces_and_spans" => Some(EpisodeViewMask::SURFACES_AND_SPANS),
        "hide_events" | "surfaces_and_states_hide_events" => {
            Some(EpisodeViewMask::SURFACES_AND_STATES_HIDE_EVENTS)
        }
        _ => None,
    }
}

fn parse_episode_split_mode(s: &str) -> Option<EpisodeSplitMode> {
    match s.trim().to_ascii_lowercase().as_str() {
        "group" | "group_random" => Some(EpisodeSplitMode::GroupRandom),
        "compound_ood" | "mcd" => Some(EpisodeSplitMode::CompoundOod),
        _ => None,
    }
}

fn load_episodes_from_path(path: &std::path::Path) -> Result<Vec<WorldEpisode>, String> {
    read_episodes_file(path)
}

fn cmd_episode_gen(args: &[String]) -> ExitCode {
    if let Some(rc) = check_subcommand_help(
        args,
        "Usage: lexq-cli episode-gen [--count N] [--out-dir DIR] [--format jsonl|lxep|both] [--compress zstd|none] [--families f1,f2] [--min-steps N] [--max-steps N] [--split all|train|eval] [--split-mode group|compound_ood] [--view full|surfaces_only|surfaces_outcomes|surfaces_spans|hide_events] [--no-contrasts] [--pack PATH] [--seed N] [--shard N]",
    ) {
        return rc;
    }
    let mut cfg = EpisodeGenConfig::default();
    let mut out_dir: Option<PathBuf> = None;
    let mut format = String::new();
    let mut compress = Compression::None;
    let mut pack_path: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--count" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                    eprintln!("invalid --count");
                    return ExitCode::from(2);
                };
                cfg.count = v;
                i += 2;
            }
            "--seed" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) else {
                    eprintln!("invalid --seed");
                    return ExitCode::from(2);
                };
                cfg.seed = v;
                i += 2;
            }
            "--shard" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u32>().ok()) else {
                    eprintln!("invalid --shard");
                    return ExitCode::from(2);
                };
                cfg.shard_id = v;
                i += 2;
            }
            "--out-dir" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("missing --out-dir");
                    return ExitCode::from(2);
                };
                out_dir = Some(PathBuf::from(v));
                i += 2;
            }
            "--format" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("missing --format");
                    return ExitCode::from(2);
                };
                format = v.to_ascii_lowercase();
                i += 2;
            }
            "--compress" => {
                let Some(v) = args.get(i + 1).and_then(|s| Compression::parse(s)) else {
                    eprintln!("invalid --compress (expected zstd|none)");
                    return ExitCode::from(2);
                };
                compress = v;
                i += 2;
            }
            "--families" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("missing --families");
                    return ExitCode::from(2);
                };
                match EpisodeFamily::parse_csv(v) {
                    Ok(fams) => cfg.families = fams,
                    Err(e) => {
                        eprintln!("{e}");
                        return ExitCode::from(2);
                    }
                }
                i += 2;
            }
            "--split" => {
                let Some(v) = args.get(i + 1).and_then(|s| PackSplit::parse(s)) else {
                    eprintln!("invalid --split (expected all|train|eval)");
                    return ExitCode::from(2);
                };
                cfg.split = v;
                i += 2;
            }
            "--split-mode" => {
                let Some(v) = args.get(i + 1).and_then(|s| parse_episode_split_mode(s)) else {
                    eprintln!("invalid --split-mode (expected group|compound_ood)");
                    return ExitCode::from(2);
                };
                cfg.split_mode = v;
                i += 2;
            }
            "--view" => {
                let Some(v) = args.get(i + 1).and_then(|s| parse_episode_view(s)) else {
                    eprintln!("invalid --view");
                    return ExitCode::from(2);
                };
                cfg.view_mask = v;
                i += 2;
            }
            "--no-contrasts" => {
                cfg.include_contrasts = false;
                i += 1;
            }
            "--min-steps" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                    eprintln!("invalid --min-steps");
                    return ExitCode::from(2);
                };
                cfg.min_steps = Some(v);
                i += 2;
            }
            "--max-steps" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                    eprintln!("invalid --max-steps");
                    return ExitCode::from(2);
                };
                cfg.max_steps = Some(v);
                i += 2;
            }
            "--pack" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("missing --pack");
                    return ExitCode::from(2);
                };
                pack_path = Some(PathBuf::from(v));
                i += 2;
            }
            other => {
                eprintln!("unknown episode-gen flag: {other}");
                return ExitCode::from(2);
            }
        }
    }

    let loaded_pack = if let Some(pp) = pack_path {
        match KnowledgePack::open(&pp) {
            Ok(p) => {
                let idx = PackGenIndex::build_with_split(&p, cfg.split);
                Some((p, idx))
            }
            Err(e) => return pack_err_exit(e),
        }
    } else {
        None
    };
    let pack_ref = loaded_pack.as_ref().map(|(p, _)| p);
    let idx_ref = loaded_pack.as_ref().map(|(_, idx)| idx);

    if let Some(od) = out_dir {
        let fmt = if format.is_empty() { "both" } else { format.as_str() };
        let (emit_jsonl, emit_lxep) = match fmt {
            "jsonl" => (true, false),
            "lxep" => (false, true),
            "both" => (true, true),
            _ => {
                eprintln!("invalid --format (expected jsonl|lxep|both)");
                return ExitCode::from(2);
            }
        };
        match generate_episode_stream(&cfg, &od, emit_jsonl, emit_lxep, compress, pack_ref, idx_ref)
        {
            Ok(man) => {
                print!("{}", man.to_json_string());
                ExitCode::from(0)
            }
            Err(e) => pack_err_exit(e),
        }
    } else {
        let eps = generate_episode_batch(&cfg, pack_ref, idx_ref);
        let stdout = std::io::stdout();
        let mut bw = BufWriter::new(stdout.lock());
        for ep in &eps {
            if let Err(e) = writeln!(bw, "{}", ep.to_jsonl_line()) {
                eprintln!("stdout write failed: {e}");
                return ExitCode::from(3);
            }
        }
        if let Err(e) = bw.flush() {
            eprintln!("stdout flush failed: {e}");
            return ExitCode::from(3);
        }
        ExitCode::from(0)
    }
}

fn cmd_episode_audit(args: &[String]) -> ExitCode {
    if let Some(rc) = check_subcommand_help(args, "Usage: lexq-cli episode-audit <PATH>") {
        return rc;
    }
    let Some(path_s) = args.first() else {
        eprintln!("Usage: lexq-cli episode-audit <PATH>");
        return ExitCode::from(2);
    };
    let episodes = match load_episodes_from_path(std::path::Path::new(path_s)) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(3);
        }
    };
    let mut passed = 0u64;
    let mut failed = 0u64;
    let mut episodes_with_info_trace = 0u64;
    let mut total_info_steps = 0u64;
    let mut by_domain: BTreeMap<String, u64> = BTreeMap::new();
    let mut by_precision: BTreeMap<&'static str, u64> = BTreeMap::new();
    let mut sample_errors: Vec<String> = Vec::new();

    for ep in &episodes {
        *by_domain.entry(ep.domain_id.clone()).or_default() += 1;
        if !ep.info_trace.is_empty() {
            episodes_with_info_trace += 1;
            total_info_steps += ep.info_trace.len() as u64;
        }
        for step in &ep.info_trace {
            *by_precision.entry(step.precision.as_str()).or_default() += 1;
        }
        let res = audit_world_episode(ep);
        if res.ok {
            passed += 1;
        } else {
            failed += 1;
            if sample_errors.len() < 10 {
                sample_errors.push(format!("ep {}: {}", ep.episode_id, res.errors.join("; ")));
            }
        }
    }

    let mut out = String::with_capacity(256);
    let _ = write!(
        out,
        "{{\"total\":{},\"passed\":{passed},\"failed\":{failed},\"episodes_with_info_trace\":{episodes_with_info_trace},\"total_info_steps\":{total_info_steps},\"by_domain\":{{",
        episodes.len()
    );
    for (i, (k, v)) in by_domain.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_json_str(&mut out, k);
        let _ = write!(out, ":{v}");
    }
    out.push_str("},\"by_precision\":{");
    for (i, (k, v)) in by_precision.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_json_str(&mut out, k);
        let _ = write!(out, ":{v}");
    }
    out.push_str("},\"sample_errors\":[");
    for (i, e) in sample_errors.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_json_str(&mut out, e);
    }
    out.push_str("]}");
    println!("{out}");
    if failed == 0 {
        ExitCode::from(0)
    } else {
        ExitCode::from(1)
    }
}

fn parse_entities_facts_json(raw: &str, key_ent: &str, key_facts: &str) -> Result<WorldEpisode, String> {
    let val = parse_json_bytes(raw.as_bytes()).map_err(|e| e.to_owned())?;
    let ent_val = val.get(key_ent).ok_or_else(|| format!("missing '{key_ent}'"))?;
    let facts_val = val
        .get(key_facts)
        .ok_or_else(|| format!("missing '{key_facts}'"))?;
    let mut wrapped = String::from(
        "{\"schema_version\":1,\"episode_id\":\"0\",\"episode_group_id\":\"1\",\"producer\":\"eval\",\"domain_id\":\"eval\",\"compound_tags\":[],\"entities\":",
    );
    lexq_core::write_json_val(&mut wrapped, ent_val);
    wrapped.push_str(",\"facts\":");
    lexq_core::write_json_val(&mut wrapped, facts_val);
    wrapped.push_str(
        ",\"events\":[],\"observations\":[],\"beliefs\":[],\"info_trace\":[],\"surfaces\":[],\"queries\":[],\"contrasts\":[],\"descriptive_hints\":null,\"domain_ext\":null}",
    );
    WorldEpisode::from_jsonl_line(&wrapped)
}

fn cmd_episode_eval(args: &[String]) -> ExitCode {
    if let Some(rc) = check_subcommand_help(
        args,
        "Usage: lexq-cli episode-eval <GOLD_PATH> <PRED_JSONL>",
    ) {
        return rc;
    }
    if args.len() < 2 {
        eprintln!("Usage: lexq-cli episode-eval <GOLD_PATH> <PRED_JSONL>");
        return ExitCode::from(2);
    }
    let gold_eps = match load_episodes_from_path(std::path::Path::new(&args[0])) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("error loading gold: {e}");
            return ExitCode::from(3);
        }
    };
    let pred_text = match fs::read_to_string(&args[1]) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error reading preds: {e}");
            return ExitCode::from(3);
        }
    };

    let mut pred_map: BTreeMap<u64, WorldEpisode> = BTreeMap::new();
    for (idx, line) in pred_text.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let val = match parse_json_bytes(t.as_bytes()) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("invalid pred line {}: {e}", idx + 1);
                return ExitCode::from(2);
            }
        };
        let ep_id = match val.get("episode_id") {
            Some(lexq_verify::JsonVal::Str(s)) => s.parse::<u64>().ok(),
            Some(lexq_verify::JsonVal::Int(n)) if *n >= 0 => Some(*n as u64),
            _ => None,
        };
        let Some(id) = ep_id else {
            eprintln!("pred line {} missing valid episode_id", idx + 1);
            return ExitCode::from(2);
        };
        match parse_entities_facts_json(t, "entities", "facts") {
            Ok(ep) => {
                pred_map.insert(id, ep);
            }
            Err(e) => {
                eprintln!("pred line {} parse error: {e}", idx + 1);
                return ExitCode::from(2);
            }
        }
    }

    let opts = SemanticIsoOptions::default();
    let mut exact_iso_pass = 0u64;
    let mut by_domain: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    let mut by_group: BTreeMap<u64, Vec<&WorldEpisode>> = BTreeMap::new();

    fn gold_facts_for(ep: &WorldEpisode) -> &[lexq_core::FactRec] {
        for q in &ep.queries {
            if matches!(q.kind, QueryKind::FinalState | QueryKind::BitemporalAsOf { .. })
                && !q.expected_facts.is_empty()
            {
                return &q.expected_facts;
            }
        }
        &ep.facts
    }

    let mut ep_ok: BTreeMap<u64, bool> = BTreeMap::new();
    for ep in &gold_eps {
        by_group.entry(ep.episode_group_id).or_default().push(ep);
        let gold_f = gold_facts_for(ep);
        let matched = pred_map.get(&ep.episode_id).is_some_and(|pred| {
            verify_semantic_state_isomorphic(&ep.entities, gold_f, &pred.entities, &pred.facts, opts)
                .matched
        });
        ep_ok.insert(ep.episode_id, matched);
        let entry = by_domain.entry(ep.domain_id.clone()).or_default();
        entry.0 += 1;
        if matched {
            exact_iso_pass += 1;
            entry.1 += 1;
        }
    }

    let mut twin_passed = 0u64;
    let mut twin_total = 0u64;
    let gold_by_id: BTreeMap<u64, &WorldEpisode> =
        gold_eps.iter().map(|e| (e.episode_id, e)).collect();
    for group in by_group.values() {
        let Some(root) = group.iter().find(|e| !e.contrasts.is_empty()) else {
            continue;
        };
        let mut variants = Vec::new();
        for link in &root.contrasts {
            let Some(&sib) = gold_by_id.get(&link.target_episode_id) else {
                continue;
            };
            let matched_own = ep_ok.get(&sib.episode_id).copied().unwrap_or(false);
            let matched_orig = pred_map.get(&sib.episode_id).is_some_and(|pred| {
                verify_semantic_state_isomorphic(
                    &root.entities,
                    gold_facts_for(root),
                    &pred.entities,
                    &pred.facts,
                    opts,
                )
                .matched
            });
            variants.push(VariantEval {
                episode_id: sib.episode_id,
                kind: link.kind,
                matched_own_gold: matched_own,
                matched_orig_gold: matched_orig,
            });
        }
        if !variants.is_empty() {
            twin_total += 1;
            let root_ok = ep_ok.get(&root.episode_id).copied().unwrap_or(false);
            if score_twin_probe(root_ok, &variants).strict_twin_pass {
                twin_passed += 1;
            }
        }
    }

    let mut out = String::with_capacity(256);
    let _ = write!(
        out,
        "{{\"total_episodes\":{},\"exact_iso_pass\":{exact_iso_pass},\"strict_twin_groups_passed\":{twin_passed},\"strict_twin_groups_total\":{twin_total},\"by_domain\":{{",
        gold_eps.len()
    );
    for (i, (k, (tot, ok))) in by_domain.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_json_str(&mut out, k);
        let _ = write!(out, ":{{\"total\":{tot},\"passed\":{ok}}}");
    }
    out.push_str("}}");
    println!("{out}");
    let _ = ContrastKind::Paraphrase;
    ExitCode::from(0)
}

fn percentile_us(samples: &mut [f64], p: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
    let idx = (((samples.len() - 1) as f64) * p).round() as usize;
    samples[idx.min(samples.len() - 1)]
}

fn cmd_episode_bench(args: &[String]) -> ExitCode {
    if let Some(rc) = check_subcommand_help(
        args,
        "Usage: lexq-cli episode-bench [--count N] [--shards S] [--out-dir DIR] [--families f1,f2] [--min-steps N] [--max-steps N] [--pack PATH] [--novelty-curve] [--adversarial] [--seed N] [--no-contrasts]",
    ) {
        return rc;
    }
    let mut count: usize = 100_000;
    let mut shards: u32 = 1;
    let mut out_dir = PathBuf::from("./tmp_ep_bench");
    let mut run_adv = false;
    let mut novelty_curve = false;
    let mut families: Vec<EpisodeFamily> = Vec::new();
    let mut min_steps: Option<usize> = None;
    let mut max_steps: Option<usize> = None;
    let mut pack_path: Option<PathBuf> = None;
    let mut seed: u64 = 2026;
    let mut include_contrasts = true;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--count" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                    eprintln!("invalid --count");
                    return ExitCode::from(2);
                };
                count = v;
                i += 2;
            }
            "--shards" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u32>().ok()) else {
                    eprintln!("invalid --shards");
                    return ExitCode::from(2);
                };
                shards = v.max(1);
                i += 2;
            }
            "--out-dir" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("missing --out-dir");
                    return ExitCode::from(2);
                };
                out_dir = PathBuf::from(v);
                i += 2;
            }
            "--families" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("missing --families");
                    return ExitCode::from(2);
                };
                match EpisodeFamily::parse_csv(v) {
                    Ok(f) => families = f,
                    Err(e) => {
                        eprintln!("{e}");
                        return ExitCode::from(2);
                    }
                }
                i += 2;
            }
            "--pack" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("missing --pack");
                    return ExitCode::from(2);
                };
                pack_path = Some(PathBuf::from(v));
                i += 2;
            }
            "--seed" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) else {
                    eprintln!("invalid --seed");
                    return ExitCode::from(2);
                };
                seed = v;
                i += 2;
            }
            "--novelty-curve" => {
                novelty_curve = true;
                i += 1;
            }
            "--adversarial" => {
                run_adv = true;
                i += 1;
            }
            "--no-contrasts" => {
                include_contrasts = false;
                i += 1;
            }
            "--min-steps" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                    eprintln!("invalid --min-steps");
                    return ExitCode::from(2);
                };
                min_steps = Some(v);
                i += 2;
            }
            "--max-steps" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                    eprintln!("invalid --max-steps");
                    return ExitCode::from(2);
                };
                max_steps = Some(v);
                i += 2;
            }
            other => {
                eprintln!("unknown episode-bench flag: {other}");
                return ExitCode::from(2);
            }
        }
    }

    if let Err(e) = fs::create_dir_all(&out_dir) {
        eprintln!("mkdir failed: {e}");
        return ExitCode::from(3);
    }

    let loaded_pack = if let Some(pp) = pack_path {
        match KnowledgePack::open(&pp) {
            Ok(p) => {
                let idx = PackGenIndex::build(&p);
                Some((p, idx))
            }
            Err(e) => return pack_err_exit(e),
        }
    } else {
        None
    };
    let pack_ref = loaded_pack.as_ref().map(|(p, _)| p);
    let idx_ref = loaded_pack.as_ref().map(|(_, idx)| idx);

    let mut total_episodes = 0u64;
    let mut gen_secs = 0.0f64;
    let mut lxep_write_secs = 0.0f64;
    let mut lxep_total_bytes = 0u64;
    let mut jsonl_bytes = 0u64;
    let mut jsonl_zst_bytes = 0u64;
    let mut shard0_count = 0usize;

    let mut unique_surfaces: HashSet<u64> = HashSet::new();
    let mut total_surfaces = 0u64;
    let mut unique_compound_sigs: HashSet<u64> = HashSet::new();
    let mut unique_groups: HashSet<u64> = HashSet::new();
    let mut unique_entities: HashSet<String> = HashSet::new();
    let mut unique_event_graphs: HashSet<u64> = HashSet::new();
    let mut unique_state_trans: HashSet<u64> = HashSet::new();
    let mut unique_causal_chains: HashSet<u64> = HashSet::new();
    let mut unique_epistemic_cfgs: HashSet<u64> = HashSet::new();
    let mut unique_full_struct: HashSet<u64> = HashSet::new();
    let mut unique_min_dep_graphs: HashSet<u64> = HashSet::new();
    let mut unique_min_support_facts: HashSet<u64> = HashSet::new();
    let mut unique_solution_strategies: HashSet<u64> = HashSet::new();
    let mut unique_ordered_strategies: HashSet<u64> = HashSet::new();
    let mut sum_total_events = 0u64;
    let mut sum_minimal_events = 0u64;
    let mut sum_irrelevant_events = 0u64;
    let mut sum_total_facts = 0u64;
    let mut sum_minimal_facts = 0u64;
    let mut sum_minimal_support_facts = 0u64;
    let mut sum_causal_depth = 0u64;
    let mut max_causal_depth = 0u32;
    let mut pq_total_queries = 0u64;
    let mut pq_sum_total_events = 0u64;
    let mut pq_sum_min_events = 0u64;
    let mut pq_sum_irrel_events = 0u64;
    let mut pq_sum_depth = 0u64;
    let mut pq_sum_width = 0u64;
    let mut pq_sum_nec_facts = 0u64;
    let mut pq_sum_paths = 0u64;
    let mut pq_multi_path_queries = 0u64;
    let mut by_domain: BTreeMap<String, u64> = BTreeMap::new();

    struct CurvePoint {
        episodes: u64,
        unique_event_graphs: usize,
        unique_state_transitions: usize,
        unique_causal_chains: usize,
        unique_epistemic_configs: usize,
        unique_full_structural: usize,
        unique_compound_sigs: usize,
        unique_surfaces: usize,
        unique_min_dep_graphs: usize,
        unique_min_support_facts: usize,
        unique_solution_strategies: usize,
        unique_ordered_strategies: usize,
        marginal_structural_novelty: f64,
        marginal_min_dep_novelty: f64,
    }
    let checkpoints: &[u64] = &[1_000, 10_000, 100_000, 1_000_000];
    let mut next_cp_idx = 0usize;
    let mut curve_points: Vec<CurvePoint> = Vec::new();
    let mut prev_cp_eps = 0u64;
    let mut prev_cp_full = 0usize;
    let mut prev_cp_min_dg = 0usize;

    let mut audit_times = Vec::new();
    let mut iso_times = Vec::new();
    let mut audit_eps_per_sec = 0.0f64;
    let mut iso_eps_per_sec = 0.0f64;
    let mut mmap_idx_eps_per_sec = 0.0f64;
    let mut bin_decode_eps_per_sec = 0.0f64;
    let mut audit_failed = 0u64;

    for s in 0..shards {
        let cfg = EpisodeGenConfig {
            seed,
            shard_id: s,
            count,
            split: PackSplit::All,
            split_mode: EpisodeSplitMode::GroupRandom,
            families: families.clone(),
            view_mask: EpisodeViewMask::FULL,
            include_contrasts,
            min_steps,
            max_steps,
        };
        let t0 = Instant::now();
        let eps = generate_episode_batch_parallel(&cfg, false, pack_ref, idx_ref);
        gen_secs += t0.elapsed().as_secs_f64();

        for ep in &eps {
            total_episodes += 1;
            *by_domain.entry(ep.domain_id.clone()).or_default() += 1;
            unique_compound_sigs.insert(ep.compound_signature());
            unique_groups.insert(ep.episode_group_id);
            let fp = ep.structural_fingerprints();
            unique_event_graphs.insert(fp.event_graph_hash);
            unique_state_trans.insert(fp.state_transition_hash);
            unique_causal_chains.insert(fp.causal_chain_hash);
            unique_epistemic_cfgs.insert(fp.epistemic_config_hash);
            unique_full_struct.insert(fp.full_structural_hash);
            let mr = ep.minimal_reasoning_fingerprints();
            unique_min_dep_graphs.insert(mr.minimal_dep_graph_hash);
            unique_min_support_facts.insert(mr.minimal_supporting_facts_hash);
            unique_solution_strategies.insert(mr.solution_strategy_hash);
            unique_ordered_strategies.insert(mr.ordered_strategy_hash);
            sum_total_events += mr.total_events as u64;
            sum_minimal_events += mr.minimal_events as u64;
            sum_irrelevant_events += mr.irrelevant_events as u64;
            sum_total_facts += mr.total_facts as u64;
            sum_minimal_facts += mr.minimal_facts as u64;
            sum_minimal_support_facts += mr.minimal_supporting_facts as u64;
            sum_causal_depth += mr.causal_depth as u64;
            if mr.causal_depth > max_causal_depth {
                max_causal_depth = mr.causal_depth;
            }
            for pq in ep.per_query_reasoning_metrics() {
                pq_total_queries += 1;
                pq_sum_total_events += pq.total_events as u64;
                pq_sum_min_events += pq.query_minimal_events as u64;
                pq_sum_irrel_events += pq.query_irrelevant_events as u64;
                pq_sum_depth += pq.query_causal_depth as u64;
                pq_sum_width += pq.parallel_width as u64;
                pq_sum_nec_facts += pq.necessary_evidence_facts as u64;
                pq_sum_paths += pq.derivation_path_count as u64;
                if pq.derivation_path_count >= 2 {
                    pq_multi_path_queries += 1;
                }
            }
            for surf in &ep.surfaces {
                total_surfaces += 1;
                unique_surfaces.insert(prompt_fingerprint(&surf.text));
            }
            for ent in &ep.entities {
                if unique_entities.len() < 10_000 {
                    unique_entities.insert(ent.canonical.clone());
                }
            }
            if novelty_curve
                && next_cp_idx < checkpoints.len()
                && total_episodes == checkpoints[next_cp_idx]
            {
                let d_ep = (total_episodes - prev_cp_eps).max(1) as f64;
                let d_full = (unique_full_struct.len().saturating_sub(prev_cp_full)) as f64;
                let d_min_dg = (unique_min_dep_graphs.len().saturating_sub(prev_cp_min_dg)) as f64;
                curve_points.push(CurvePoint {
                    episodes: total_episodes,
                    unique_event_graphs: unique_event_graphs.len(),
                    unique_state_transitions: unique_state_trans.len(),
                    unique_causal_chains: unique_causal_chains.len(),
                    unique_epistemic_configs: unique_epistemic_cfgs.len(),
                    unique_full_structural: unique_full_struct.len(),
                    unique_compound_sigs: unique_compound_sigs.len(),
                    unique_surfaces: unique_surfaces.len(),
                    unique_min_dep_graphs: unique_min_dep_graphs.len(),
                    unique_min_support_facts: unique_min_support_facts.len(),
                    unique_solution_strategies: unique_solution_strategies.len(),
                    unique_ordered_strategies: unique_ordered_strategies.len(),
                    marginal_structural_novelty: d_full / d_ep,
                    marginal_min_dep_novelty: d_min_dg / d_ep,
                });
                prev_cp_eps = total_episodes;
                prev_cp_full = unique_full_struct.len();
                prev_cp_min_dg = unique_min_dep_graphs.len();
                next_cp_idx += 1;
            }
        }

        let lxep_path = out_dir.join(format!("bench_shard_{s:04}.lxep"));
        let tw = Instant::now();
        if let Err(e) = write_lxep_file(&lxep_path, &eps) {
            eprintln!("write_lxep_file failed: {e}");
            return ExitCode::from(3);
        }
        lxep_write_secs += tw.elapsed().as_secs_f64();
        match fs::metadata(&lxep_path) {
            Ok(m) => lxep_total_bytes += m.len(),
            Err(e) => {
                eprintln!("stat {} failed: {e}", lxep_path.display());
                return ExitCode::from(3);
            }
        }

        if s == 0 {
            shard0_count = eps.len();
            let j_path = out_dir.join("bench_shard_0000.jsonl");
            let jz_path = out_dir.join("bench_shard_0000.jsonl.zst");
            jsonl_bytes = match write_episodes_jsonl_file(&j_path, &eps, Compression::None) {
                Ok(n) => n,
                Err(e) => {
                    eprintln!("write {} failed: {e}", j_path.display());
                    return ExitCode::from(3);
                }
            };
            jsonl_zst_bytes = match write_episodes_jsonl_file(&jz_path, &eps, Compression::Zstd) {
                Ok(n) => n,
                Err(e) => {
                    eprintln!("write {} failed: {e}", jz_path.display());
                    return ExitCode::from(3);
                }
            };

            // Benchmark audit & belief-aware anchored iso verifier on up to 2,000 episodes
            let sample_n = eps.len().min(2000);
            let ta = Instant::now();
            for ep in &eps[..sample_n] {
                let ts = Instant::now();
                if !audit_world_episode(ep).ok {
                    audit_failed += 1;
                }
                audit_times.push(ts.elapsed().as_secs_f64() * 1_000_000.0);
            }
            let a_secs = ta.elapsed().as_secs_f64();
            if a_secs > 0.0 {
                audit_eps_per_sec = (sample_n as f64) / a_secs;
            }

            let opts = SemanticIsoOptions::default();
            let ti = Instant::now();
            for ep in &eps[..sample_n] {
                let ts = Instant::now();
                let _ = verify_episode_state_isomorphic(
                    &ep.entities,
                    &ep.facts,
                    &ep.beliefs,
                    &ep.entities,
                    &ep.facts,
                    &ep.beliefs,
                    opts,
                );
                iso_times.push(ts.elapsed().as_secs_f64() * 1_000_000.0);
            }
            let i_secs = ti.elapsed().as_secs_f64();
            if i_secs > 0.0 {
                iso_eps_per_sec = (sample_n as f64) / i_secs;
            }

            // Benchmark zero-copy LxepShardRef index scan & random record decode
            if let Ok(raw) = fs::read(&lxep_path)
                && let Ok(shard_ref) = LxepShardRef::from_slice(&raw)
            {
                let ts_idx = Instant::now();
                let mut sink = 0u64;
                for idx in 0..shard_ref.len() {
                    if let Some(e) = shard_ref.index_entry(idx) {
                        sink = sink.wrapping_add(e.episode_group_id);
                    }
                }
                let idx_secs = ts_idx.elapsed().as_secs_f64();
                if idx_secs > 0.0 {
                    mmap_idx_eps_per_sec = (shard_ref.len() as f64) / idx_secs;
                }
                let _ = sink;

                let dec_n = shard_ref.len().min(10_000);
                let mut rng = SplitMix64::from_coords(seed, 99, 0, 0);
                let ts_dec = Instant::now();
                let mut dec_sink = 0usize;
                for _ in 0..dec_n {
                    let idx = rng.gen_range_usize(shard_ref.len());
                    if let Ok(ep) = shard_ref.get(idx) {
                        dec_sink += ep.entities.len();
                    }
                }
                let dec_secs = ts_dec.elapsed().as_secs_f64();
                if dec_secs > 0.0 {
                    bin_decode_eps_per_sec = (dec_n as f64) / dec_secs;
                }
                let _ = dec_sink;
            }
        }
    }

    let tot_f = (total_episodes.max(1)) as f64;
    let s0_f = (shard0_count.max(1)) as f64;
    let gen_eps_per_sec = if gen_secs > 0.0 { tot_f / gen_secs } else { 0.0 };
    let uniq_ratio = if total_surfaces > 0 {
        (unique_surfaces.len() as f64) / (total_surfaces as f64)
    } else {
        0.0
    };

    let mut out = String::with_capacity(1024);
    let _ = write!(
        out,
        "{{\n  \"total_episodes\": {total_episodes},\n  \"shards\": {shards},\n  \"gen_secs\": {gen_secs:.4},\n  \"gen_eps_per_sec\": {gen_eps_per_sec:.2},\n  \"lxep_total_bytes\": {lxep_total_bytes},\n  \"lxep_bytes_per_ep\": {:.2},\n  \"lxep_write_secs\": {lxep_write_secs:.4},\n  \"jsonl_bytes_shard0\": {jsonl_bytes},\n  \"jsonl_bytes_per_ep\": {:.2},\n  \"jsonl_zst_bytes_shard0\": {jsonl_zst_bytes},\n  \"jsonl_zst_bytes_per_ep\": {:.2},\n  \"slice_index_scan_eps_per_sec\": {mmap_idx_eps_per_sec:.2},\n  \"bin_random_decode_eps_per_sec\": {bin_decode_eps_per_sec:.2},\n  \"audit_failed_in_sample\": {audit_failed},\n  \"audit_p50_us\": {:.3},\n  \"audit_p99_us\": {:.3},\n  \"audit_eps_per_sec\": {audit_eps_per_sec:.2},\n  \"iso_verify_p50_us\": {:.3},\n  \"iso_verify_p99_us\": {:.3},\n  \"iso_verify_eps_per_sec\": {iso_eps_per_sec:.2},\n  \"semantic_diversity\": {{\n    \"unique_surface_texts\": {},\n    \"total_surface_texts\": {total_surfaces},\n    \"surface_uniqueness_ratio\": {uniq_ratio:.4},\n    \"unique_compound_sigs\": {},\n    \"unique_groups\": {},\n    \"unique_entity_canonicals\": {},\n    \"by_domain\": {{",
        (lxep_total_bytes as f64) / tot_f,
        (jsonl_bytes as f64) / s0_f,
        (jsonl_zst_bytes as f64) / s0_f,
        percentile_us(&mut audit_times, 0.50),
        percentile_us(&mut audit_times, 0.99),
        percentile_us(&mut iso_times, 0.50),
        percentile_us(&mut iso_times, 0.99),
        unique_surfaces.len(),
        unique_compound_sigs.len(),
        unique_groups.len(),
        unique_entities.len(),
    );
    for (idx, (k, v)) in by_domain.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        write_json_str(&mut out, k);
        let _ = write!(out, ": {v}");
    }
    out.push_str("}\n  }");
    let rel_ev_ratio = if sum_total_events > 0 {
        (sum_minimal_events as f64) / (sum_total_events as f64)
    } else {
        0.0
    };
    let pq_f = pq_total_queries.max(1) as f64;
    let pq_rel_ratio = if pq_sum_total_events > 0 {
        (pq_sum_min_events as f64) / (pq_sum_total_events as f64)
    } else {
        0.0
    };
    let _ = write!(
        out,
        ",\n  \"structural_diversity\": {{\n    \"unique_event_graphs\": {},\n    \"unique_state_transitions\": {},\n    \"unique_causal_chains\": {},\n    \"unique_epistemic_configs\": {},\n    \"unique_full_structural\": {}\n  }},\n  \"reasoning_diversity\": {{\n    \"unique_minimal_dep_graphs\": {},\n    \"unique_minimal_supporting_facts\": {},\n    \"unique_solution_strategies\": {},\n    \"unique_ordered_strategies\": {},\n    \"avg_total_events\": {:.3},\n    \"avg_minimal_events\": {:.3},\n    \"avg_irrelevant_events\": {:.3},\n    \"relevant_event_ratio\": {:.4},\n    \"avg_total_facts\": {:.3},\n    \"avg_minimal_facts\": {:.3},\n    \"avg_minimal_supporting_facts\": {:.3},\n    \"avg_causal_depth\": {:.3},\n    \"max_causal_depth\": {}\n  }},\n  \"per_query_diversity\": {{\n    \"total_queries\": {pq_total_queries},\n    \"avg_per_query_minimal_events\": {:.3},\n    \"avg_per_query_irrelevant_events\": {:.3},\n    \"per_query_relevant_event_ratio\": {:.4},\n    \"avg_per_query_causal_depth\": {:.3},\n    \"avg_parallel_width\": {:.3},\n    \"avg_necessary_evidence_facts\": {:.3},\n    \"avg_derivation_paths\": {:.3},\n    \"multi_path_query_ratio\": {:.4}\n  }}",
        unique_event_graphs.len(),
        unique_state_trans.len(),
        unique_causal_chains.len(),
        unique_epistemic_cfgs.len(),
        unique_full_struct.len(),
        unique_min_dep_graphs.len(),
        unique_min_support_facts.len(),
        unique_solution_strategies.len(),
        unique_ordered_strategies.len(),
        (sum_total_events as f64) / tot_f,
        (sum_minimal_events as f64) / tot_f,
        (sum_irrelevant_events as f64) / tot_f,
        rel_ev_ratio,
        (sum_total_facts as f64) / tot_f,
        (sum_minimal_facts as f64) / tot_f,
        (sum_minimal_support_facts as f64) / tot_f,
        (sum_causal_depth as f64) / tot_f,
        max_causal_depth,
        (pq_sum_min_events as f64) / pq_f,
        (pq_sum_irrel_events as f64) / pq_f,
        pq_rel_ratio,
        (pq_sum_depth as f64) / pq_f,
        (pq_sum_width as f64) / pq_f,
        (pq_sum_nec_facts as f64) / pq_f,
        (pq_sum_paths as f64) / pq_f,
        (pq_multi_path_queries as f64) / pq_f,
    );
    if novelty_curve {
        out.push_str(",\n  \"novelty_curve\": [");
        for (idx, cp) in curve_points.iter().enumerate() {
            if idx > 0 {
                out.push_str(", ");
            }
            let _ = write!(
                out,
                "{{\"episodes\":{},\"unique_event_graphs\":{},\"unique_state_transitions\":{},\"unique_causal_chains\":{},\"unique_epistemic_configs\":{},\"unique_full_structural\":{},\"unique_compound_sigs\":{},\"unique_surfaces\":{},\"unique_minimal_dep_graphs\":{},\"unique_minimal_supporting_facts\":{},\"unique_solution_strategies\":{},\"unique_ordered_strategies\":{},\"marginal_structural_novelty\":{:.6},\"marginal_min_dep_novelty\":{:.6}}}",
                cp.episodes,
                cp.unique_event_graphs,
                cp.unique_state_transitions,
                cp.unique_causal_chains,
                cp.unique_epistemic_configs,
                cp.unique_full_structural,
                cp.unique_compound_sigs,
                cp.unique_surfaces,
                cp.unique_min_dep_graphs,
                cp.unique_min_support_facts,
                cp.unique_solution_strategies,
                cp.unique_ordered_strategies,
                cp.marginal_structural_novelty,
                cp.marginal_min_dep_novelty,
            );
        }
        out.push(']');
    }
    if run_adv {
        let rows = run_adversarial_verifier_matrix(200);
        out.push_str(",\n  \"adversarial_matrix\": [");
        for (idx, r) in rows.iter().enumerate() {
            if idx > 0 {
                out.push_str(", ");
            }
            let fa = if r.is_positive {
                0.0
            } else {
                (r.accepted as f64) / (r.total.max(1) as f64)
            };
            let fr = if r.is_positive {
                (r.rejected as f64) / (r.total.max(1) as f64)
            } else {
                0.0
            };
            out.push_str("{\"category\":");
            write_json_str(&mut out, r.category);
            let _ = write!(
                out,
                ",\"is_positive\":{},\"total\":{},\"accepted\":{},\"rejected\":{},\"false_accept_rate\":{fa:.4},\"false_reject_rate\":{fr:.4}}}",
                if r.is_positive { "true" } else { "false" },
                r.total,
                r.accepted,
                r.rejected,
            );
        }
        out.push(']');
    }
    out.push_str("\n}");
    println!("{out}");
    ExitCode::from(0)
}

fn write_episodes_jsonl_or_err(
    path: &std::path::Path,
    episodes: &[WorldEpisode],
    compress: Compression,
) -> Result<u64, ExitCode> {
    write_episodes_jsonl_file(path, episodes, compress).map_err(|e| {
        eprintln!("write {} failed: {e}", path.display());
        ExitCode::from(3)
    })
}

fn write_lxep_or_err(path: &std::path::Path, episodes: &[WorldEpisode]) -> Result<(), ExitCode> {
    write_lxep_file(path, episodes).map_err(|e| {
        eprintln!("write {} failed: {e}", path.display());
        ExitCode::from(3)
    })
}

fn write_bytes_or_err(path: &std::path::Path, contents: &[u8]) -> Result<(), ExitCode> {
    fs::write(path, contents).map_err(|e| {
        eprintln!("write {} failed: {e}", path.display());
        ExitCode::from(3)
    })
}

fn cmd_episode_fixture_pack(args: &[String]) -> ExitCode {
    if let Some(rc) = check_subcommand_help(
        args,
        "Usage: lexq-cli episode-fixture-pack --out-dir DIR [--seed N] [--stage2d | --stage2d-v2]",
    ) {
        return rc;
    }
    let mut out_dir = PathBuf::from("./fixtures/world_episode_v1");
    let mut seed = 2026u64;
    let mut stage2d = false;
    let mut stage2d_v2 = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--out-dir" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("missing --out-dir");
                    return ExitCode::from(2);
                };
                out_dir = PathBuf::from(v);
                i += 2;
            }
            "--seed" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) else {
                    eprintln!("invalid --seed");
                    return ExitCode::from(2);
                };
                seed = v;
                i += 2;
            }
            "--stage2d" => {
                stage2d = true;
                i += 1;
            }
            "--stage2d-v2" => {
                stage2d_v2 = true;
                i += 1;
            }
            other => {
                eprintln!("unknown episode-fixture-pack flag: {other}");
                return ExitCode::from(2);
            }
        }
    }

    let masked_dir = out_dir.join("masked_views");
    let ood_dir = out_dir.join("compound_ood");
    if let Err(e) = fs::create_dir_all(&masked_dir).and_then(|_| fs::create_dir_all(&ood_dir)) {
        eprintln!("mkdir failed: {e}");
        return ExitCode::from(3);
    }

    let all_cfg = EpisodeGenConfig {
        seed,
        count: 48,
        include_contrasts: true,
        ..EpisodeGenConfig::default()
    };
    let all_eps = generate_episode_batch(&all_cfg, None, None);
    if let Err(rc) = write_episodes_jsonl_or_err(
        &out_dir.join("all_families.jsonl"),
        &all_eps,
        Compression::None,
    ) {
        return rc;
    }
    if let Err(rc) = write_lxep_or_err(&out_dir.join("all_families.lxep"), &all_eps) {
        return rc;
    }

    // Masked supervision views over the first 12 episodes
    let sample12 = &all_eps[..all_eps.len().min(12)];
    for (fname, mask) in [
        ("surfaces_only.jsonl", EpisodeViewMask::SURFACES_ONLY),
        ("surfaces_and_spans.jsonl", EpisodeViewMask::SURFACES_AND_SPANS),
        ("surfaces_and_outcomes.jsonl", EpisodeViewMask::SURFACES_AND_OUTCOMES),
        ("hide_events.jsonl", EpisodeViewMask::SURFACES_AND_STATES_HIDE_EVENTS),
    ] {
        let masked: Vec<WorldEpisode> = sample12.iter().map(|e| e.masked_view(mask)).collect();
        if let Err(rc) =
            write_episodes_jsonl_or_err(&masked_dir.join(fname), &masked, Compression::None)
        {
            return rc;
        }
    }

    // True Compound OOD split (100% atomic tag coverage in train, 0 compound/group overlap)
    let (train_ood, eval_ood, rep) = generate_compound_ood_split(seed, 120, 30, None, None);
    if let Err(rc) =
        write_episodes_jsonl_or_err(&ood_dir.join("train.jsonl"), &train_ood, Compression::None)
    {
        return rc;
    }
    if let Err(rc) = write_lxep_or_err(&ood_dir.join("train.lxep"), &train_ood) {
        return rc;
    }
    if let Err(rc) =
        write_episodes_jsonl_or_err(&ood_dir.join("eval_ood.jsonl"), &eval_ood, Compression::None)
    {
        return rc;
    }
    if let Err(rc) = write_lxep_or_err(&ood_dir.join("eval_ood.lxep"), &eval_ood) {
        return rc;
    }

    let sig_of = |ep: &WorldEpisode| -> Vec<String> {
        let mut s = ep.compound_tags.clone();
        s.sort();
        s.dedup();
        s
    };
    let tr_all_sigs: std::collections::BTreeSet<Vec<String>> = train_ood.iter().map(sig_of).collect();
    let ev_all_sigs: std::collections::BTreeSet<Vec<String>> = eval_ood.iter().map(sig_of).collect();
    let all_ep_overlap = tr_all_sigs.intersection(&ev_all_sigs).count();

    if stage2d_v2 {
        assert_eq!(
            all_ep_overlap, 0,
            "stage2d_v2 pack requires zero ALL-episode compound signature overlap"
        );
        let s2d_spec = CurriculumSpec {
            seed,
            count: 160,
            target_depth_min: 2,
            target_depth_max: 6,
            distractor_count: 2,
            mix: CurriculumMixRatios {
                targeted_ratio: 0.0,
                exploration_ratio: 1.0,
                replay_ratio: 0.0,
            },
            variance: VarianceControls {
                syntactic_styles: SyntacticStyle::ALL.to_vec(),
                lexical_verb_diversity: true,
                opening_style_diversity: true,
                multiword_entity_rate: 0.45,
                entity_name_overlap_rate: 0.15,
                query_paraphrase_diversity: true,
                epistemic_rate: 0.5,
                allow_asymmetric_visibility: true,
                bitemporal_note_rate: Some(0.25),
                external_report_rate: Some(0.25),
                evidential_prefix_rate: Some(0.30),
                counterfactual_rate: 1.0,
                counterfactual_kinds: vec![
                    ContrastKind::PolarityFlip,
                    ContrastKind::ModalityFlip,
                    ContrastKind::RoleSwap,
                ],
                emit_paraphrase_sibling: true,
                emit_order_permutation_sibling: true,
                emit_equifinal_sibling: true,
                anti_recency_tail_swaps: true,
                ..VarianceControls::default()
            },
            ..CurriculumSpec::default()
        };
        let (s2d_eps, s2d_rep) = generate_curriculum_episodes(&s2d_spec);
        assert_eq!(s2d_rep.audit_failed, 0, "stage2d_v2 curriculum audit failed");
        if let Err(rc) = write_episodes_jsonl_or_err(
            &out_dir.join("stage2d_curriculum.jsonl"),
            &s2d_eps,
            Compression::None,
        ) {
            return rc;
        }
        if let Err(rc) = write_lxep_or_err(&out_dir.join("stage2d_curriculum.lxep"), &s2d_eps) {
            return rc;
        }

        let split_audit = format!(
            "{{\n  \"seed\": {seed},\n  \"train_episodes\": {},\n  \"eval_episodes\": {},\n  \"train_groups\": {},\n  \"eval_groups\": {},\n  \"train_compound_sigs\": {},\n  \"eval_compound_sigs\": {},\n  \"atomic_tags_in_eval\": {},\n  \"atomic_tags_covered_in_train\": {},\n  \"group_overlap\": {},\n  \"compound_overlap\": {},\n  \"all_episode_compound_overlap\": {all_ep_overlap}\n}}\n",
            rep.train_episodes,
            rep.eval_episodes,
            rep.train_groups,
            rep.eval_groups,
            rep.train_compound_sigs,
            rep.eval_compound_sigs,
            rep.atomic_tags_in_eval,
            rep.atomic_tags_covered_in_train,
            rep.group_overlap,
            rep.compound_overlap,
        );
        if let Err(rc) = write_bytes_or_err(&ood_dir.join("split_audit.json"), split_audit.as_bytes())
        {
            return rc;
        }

        let manifest = format!(
            "{{\n  \"schema_version\": 1,\n  \"pack_version\": \"stage2d_v2\",\n  \"seed\": {seed},\n  \"all_families_count\": {},\n  \"masked_view_count\": {},\n  \"stage2d_curriculum_count\": {},\n  \"compound_ood_train\": {},\n  \"compound_ood_eval\": {},\n  \"all_episode_compound_overlap\": {all_ep_overlap},\n  \"curriculum_spec\": {{\n    \"seed\": {seed},\n    \"count\": 160,\n    \"target_depth_min\": 2,\n    \"target_depth_max\": 6,\n    \"distractor_count\": 2,\n    \"mix\": {{\"targeted_ratio\": 0.0, \"exploration_ratio\": 1.0, \"replay_ratio\": 0.0}},\n    \"variance\": {{\n      \"syntactic_styles\": [\"canonical\", \"passive\", \"inverted\", \"object_fronted\", \"pronoun_coref\", \"pro_drop\"],\n      \"lexical_verb_diversity\": true,\n      \"opening_style_diversity\": true,\n      \"multiword_entity_rate\": 0.45,\n      \"entity_name_overlap_rate\": 0.15,\n      \"query_paraphrase_diversity\": true,\n      \"epistemic_rate\": 0.5,\n      \"allow_asymmetric_visibility\": true,\n      \"bitemporal_note_rate\": 0.25,\n      \"external_report_rate\": 0.25,\n      \"evidential_prefix_rate\": 0.30,\n      \"counterfactual_rate\": 1.0,\n      \"counterfactual_kinds\": [\"polarity_flip\", \"modality_flip\", \"role_swap\"],\n      \"emit_paraphrase_sibling\": true,\n      \"emit_order_permutation_sibling\": true,\n      \"emit_equifinal_sibling\": true,\n      \"anti_recency_tail_swaps\": true\n    }}\n  }}\n}}\n",
            all_eps.len(),
            sample12.len(),
            s2d_eps.len(),
            rep.train_episodes,
            rep.eval_episodes,
        );
        if let Err(rc) = write_bytes_or_err(&out_dir.join("manifest.json"), manifest.as_bytes()) {
            return rc;
        }
        print!("{split_audit}");
        return ExitCode::from(0);
    }

    if stage2d {
        assert_eq!(
            all_ep_overlap, 0,
            "stage2d pack requires zero ALL-episode compound signature overlap"
        );
        let s2d_spec = CurriculumSpec {
            seed,
            count: 120,
            target_depth_min: 2,
            target_depth_max: 6,
            distractor_count: 2,
            mix: CurriculumMixRatios {
                targeted_ratio: 0.0,
                exploration_ratio: 1.0,
                replay_ratio: 0.0,
            },
            variance: VarianceControls {
                syntactic_styles: SyntacticStyle::ALL.to_vec(),
                lexical_verb_diversity: true,
                epistemic_rate: 0.5,
                allow_asymmetric_visibility: true,
                allow_reported_evidentiality: true,
                counterfactual_rate: 1.0,
                counterfactual_kinds: vec![
                    ContrastKind::PolarityFlip,
                    ContrastKind::ModalityFlip,
                    ContrastKind::RoleSwap,
                ],
                emit_paraphrase_sibling: true,
                emit_order_permutation_sibling: true,
                emit_equifinal_sibling: true,
                anti_recency_tail_swaps: true,
                ..VarianceControls::default()
            },
            ..CurriculumSpec::default()
        };
        let (s2d_eps, s2d_rep) = generate_curriculum_episodes(&s2d_spec);
        assert_eq!(s2d_rep.audit_failed, 0, "stage2d curriculum audit failed");
        if let Err(rc) = write_episodes_jsonl_or_err(
            &out_dir.join("stage2d_curriculum.jsonl"),
            &s2d_eps,
            Compression::None,
        ) {
            return rc;
        }
        if let Err(rc) = write_lxep_or_err(&out_dir.join("stage2d_curriculum.lxep"), &s2d_eps) {
            return rc;
        }

        let split_audit = format!(
            "{{\n  \"seed\": {seed},\n  \"train_episodes\": {},\n  \"eval_episodes\": {},\n  \"train_groups\": {},\n  \"eval_groups\": {},\n  \"train_compound_sigs\": {},\n  \"eval_compound_sigs\": {},\n  \"atomic_tags_in_eval\": {},\n  \"atomic_tags_covered_in_train\": {},\n  \"group_overlap\": {},\n  \"compound_overlap\": {},\n  \"all_episode_compound_overlap\": {all_ep_overlap}\n}}\n",
            rep.train_episodes,
            rep.eval_episodes,
            rep.train_groups,
            rep.eval_groups,
            rep.train_compound_sigs,
            rep.eval_compound_sigs,
            rep.atomic_tags_in_eval,
            rep.atomic_tags_covered_in_train,
            rep.group_overlap,
            rep.compound_overlap,
        );
        if let Err(rc) = write_bytes_or_err(&ood_dir.join("split_audit.json"), split_audit.as_bytes())
        {
            return rc;
        }

        let manifest = format!(
            "{{\n  \"schema_version\": 1,\n  \"pack_version\": \"stage2d_v1\",\n  \"seed\": {seed},\n  \"all_families_count\": {},\n  \"masked_view_count\": {},\n  \"stage2d_curriculum_count\": {},\n  \"compound_ood_train\": {},\n  \"compound_ood_eval\": {},\n  \"all_episode_compound_overlap\": {all_ep_overlap}\n}}\n",
            all_eps.len(),
            sample12.len(),
            s2d_eps.len(),
            rep.train_episodes,
            rep.eval_episodes,
        );
        if let Err(rc) = write_bytes_or_err(&out_dir.join("manifest.json"), manifest.as_bytes()) {
            return rc;
        }
        print!("{split_audit}");
        return ExitCode::from(0);
    }

    let split_audit = format!(
        "{{\n  \"seed\": {seed},\n  \"train_episodes\": {},\n  \"eval_episodes\": {},\n  \"train_groups\": {},\n  \"eval_groups\": {},\n  \"train_compound_sigs\": {},\n  \"eval_compound_sigs\": {},\n  \"atomic_tags_in_eval\": {},\n  \"atomic_tags_covered_in_train\": {},\n  \"group_overlap\": {},\n  \"compound_overlap\": {}\n}}\n",
        rep.train_episodes,
        rep.eval_episodes,
        rep.train_groups,
        rep.eval_groups,
        rep.train_compound_sigs,
        rep.eval_compound_sigs,
        rep.atomic_tags_in_eval,
        rep.atomic_tags_covered_in_train,
        rep.group_overlap,
        rep.compound_overlap,
    );
    if let Err(rc) = write_bytes_or_err(&ood_dir.join("split_audit.json"), split_audit.as_bytes()) {
        return rc;
    }

    let manifest = format!(
        "{{\n  \"schema_version\": 1,\n  \"seed\": {seed},\n  \"all_families_count\": {},\n  \"masked_view_count\": {},\n  \"compound_ood_train\": {},\n  \"compound_ood_eval\": {}\n}}\n",
        all_eps.len(),
        sample12.len(),
        rep.train_episodes,
        rep.eval_episodes,
    );
    if let Err(rc) = write_bytes_or_err(&out_dir.join("manifest.json"), manifest.as_bytes()) {
        return rc;
    }
    print!("{split_audit}");
    ExitCode::from(0)
}

fn cmd_episode_depth_bench(args: &[String]) -> ExitCode {
    if let Some(rc) = check_subcommand_help(
        args,
        "Usage: lexq-cli episode-depth-bench [--depths 2,4,8,16,32] [--per-depth N] [--topology NAME] [--distractors K] [--verify-minimality] [--seed N] [--out-dir DIR]",
    ) {
        return rc;
    }
    let mut depths: Vec<usize> = vec![2, 4, 8, 16, 32];
    let mut per_depth: usize = 2_000;
    let mut only_topo: Option<TopologyKind> = None;
    let mut distractors: usize = 0;
    let mut verify_min = false;
    let mut seed: u64 = 2026;
    let mut out_dir: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--depths" => {
                let Some(raw) = args.get(i + 1) else {
                    eprintln!("missing --depths");
                    return ExitCode::from(2);
                };
                match parse_depths_csv(raw) {
                    Ok(d) => depths = d,
                    Err(msg) => {
                        eprintln!("{msg}");
                        return ExitCode::from(2);
                    }
                }
                i += 2;
            }
            "--per-depth" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                    eprintln!("invalid --per-depth");
                    return ExitCode::from(2);
                };
                per_depth = v.max(1);
                i += 2;
            }
            "--distractors" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                    eprintln!("invalid --distractors");
                    return ExitCode::from(2);
                };
                distractors = v;
                i += 2;
            }
            "--verify-minimality" => {
                verify_min = true;
                i += 1;
            }
            "--topology" => {
                let Some(v) = args.get(i + 1).and_then(|s| TopologyKind::parse(s)) else {
                    eprintln!("invalid --topology");
                    return ExitCode::from(2);
                };
                only_topo = Some(v);
                i += 2;
            }
            "--seed" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) else {
                    eprintln!("invalid --seed");
                    return ExitCode::from(2);
                };
                seed = v;
                i += 2;
            }
            "--out-dir" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("missing --out-dir");
                    return ExitCode::from(2);
                };
                out_dir = Some(PathBuf::from(v));
                i += 2;
            }
            other => {
                eprintln!("unknown episode-depth-bench flag: {other}");
                return ExitCode::from(2);
            }
        }
    }

    if let Some(od) = &out_dir
        && let Err(e) = fs::create_dir_all(od)
    {
        eprintln!("mkdir failed: {e}");
        return ExitCode::from(3);
    }

    let mut rows_json = Vec::with_capacity(depths.len());
    for &d in &depths {
        let t0 = Instant::now();
        let results: Vec<(Vec<WorldEpisode>, lexq_gen::curriculum::DagSimPlan)> = (0..per_depth)
            .into_par_iter()
            .map(|idx| {
                let topo = only_topo.unwrap_or(TopologyKind::ALL[idx % TopologyKind::ALL.len()]);
                let mut rng = SplitMix64::from_coords(seed, d as u32, idx as u64, 0xD397_1100);
                let gid = (d as u64)
                    .wrapping_mul(1_000_000)
                    .wrapping_add(idx as u64 + 1);
                build_dag_first_world_group(
                    topo,
                    d,
                    distractors,
                    &[],
                    false,
                    gid,
                    gid,
                    &mut rng,
                )
            })
            .collect();
        let gen_secs = t0.elapsed().as_secs_f64();

        let mut eps = Vec::with_capacity(per_depth);
        let mut plans = Vec::with_capacity(if verify_min { per_depth.min(200) } else { 0 });
        for (idx, (grp, pl)) in results.into_iter().enumerate() {
            if let Some(ep) = grp.into_iter().next() {
                eps.push(ep);
                if verify_min && idx < 200 {
                    plans.push(pl);
                }
            }
        }
        let n_ep = eps.len().max(1);
        let lxep_bytes = if let Some(od) = &out_dir {
            let p = od.join(format!("dag_depth_{d}.lxep"));
            if let Err(rc) = write_lxep_or_err(&p, &eps) {
                return rc;
            }
            match fs::metadata(&p) {
                Ok(m) => m.len(),
                Err(e) => {
                    eprintln!("stat {} failed: {e}", p.display());
                    return ExitCode::from(3);
                }
            }
        } else {
            lexq_core::write_lxep_shard(&eps).len() as u64
        };

        let mut min_dg = HashSet::new();
        let mut strat_s = HashSet::new();
        let mut ord_strat_s = HashSet::new();
        let mut depth_sum = 0u64;
        let mut depth_min = u32::MAX;
        let mut depth_max = 0u32;
        let mut pq_min_ev_sum = 0u64;
        let mut pq_tot_ev_sum = 0u64;
        let mut audit_failed = 0u64;
        let mut audit_times = Vec::with_capacity(eps.len().min(500));
        let mut iso_times = Vec::with_capacity(eps.len().min(500));
        let opts = SemanticIsoOptions::default();

        for (idx, ep) in eps.iter().enumerate() {
            let mr = ep.minimal_reasoning_fingerprints();
            min_dg.insert(mr.minimal_dep_graph_hash);
            strat_s.insert(mr.solution_strategy_hash);
            ord_strat_s.insert(mr.ordered_strategy_hash);
            if let Some(pq0) = ep.per_query_reasoning_metrics().into_iter().next() {
                depth_sum += pq0.query_causal_depth as u64;
                if pq0.query_causal_depth < depth_min {
                    depth_min = pq0.query_causal_depth;
                }
                if pq0.query_causal_depth > depth_max {
                    depth_max = pq0.query_causal_depth;
                }
                pq_min_ev_sum += pq0.query_minimal_events as u64;
                pq_tot_ev_sum += pq0.total_events as u64;
            }
            if idx < 500 {
                let ta = Instant::now();
                if !audit_world_episode(ep).ok {
                    audit_failed += 1;
                }
                audit_times.push(ta.elapsed().as_secs_f64() * 1_000_000.0);
                let ti = Instant::now();
                let _ = verify_episode_state_isomorphic(
                    &ep.entities,
                    &ep.facts,
                    &ep.beliefs,
                    &ep.entities,
                    &ep.facts,
                    &ep.beliefs,
                    opts,
                );
                iso_times.push(ti.elapsed().as_secs_f64() * 1_000_000.0);
            }
        }
        if depth_min == u32::MAX {
            depth_min = 0;
        }

        let mut min_block = String::new();
        if verify_min && !plans.is_empty() {
            let mut dep_sum = 0.0f64;
            let mut wid_sum = 0.0f64;
            let mut work_sum = 0.0f64;
            let mut p_sum = 0.0f64;
            let mut r_sum = 0.0f64;
            let mut exact_cnt = 0usize;
            let mut exh_checked = 0usize;
            let mut s_exact = 0usize;
            let mut s_subs_sum = 0usize;
            let mut s_sz_sum = 0usize;
            let mut u_exact = 0usize;
            let mut u_subs_sum = 0usize;
            let mut u_sz_sum = 0usize;
            for pl in &plans {
                let mr = verify_plan_minimality(pl);
                dep_sum += mr.critical_path_depth as f64;
                wid_sum += mr.parallel_width as f64;
                work_sum += mr.total_work as f64;
                p_sum += mr.closure_precision;
                r_sum += mr.closure_recall;
                if mr.exact_intervention_match {
                    exact_cnt += 1;
                }
                if mr.exhaustive_checked {
                    exh_checked += 1;
                    if mr.single_init_closure_exact_minimal {
                        s_exact += 1;
                    }
                    s_subs_sum += mr.single_init_minimal_subsets_count;
                    s_sz_sum += mr.single_init_min_subset_size;
                    if mr.universal_transform_closure_exact_minimal {
                        u_exact += 1;
                    }
                    u_subs_sum += mr.universal_transform_minimal_subsets_count;
                    u_sz_sum += mr.universal_transform_min_subset_size;
                }
            }
            let pn = plans.len() as f64;
            let ec_f = exh_checked.max(1) as f64;
            let _ = write!(
                min_block,
                ",\"minimality\":{{\"checked\":{},\"generation_depth\":{d},\"avg_critical_path_depth\":{:.3},\"avg_parallel_width\":{:.3},\"avg_total_work\":{:.3},\"avg_closure_precision\":{:.4},\"avg_closure_recall\":{:.4},\"exact_intervention_match_rate\":{:.4},\"exhaustive_checked\":{exh_checked},\"avg_single_init_min_subset_size\":{:.2},\"single_init_exact_minimal_rate\":{:.4},\"avg_single_init_subsets\":{:.2},\"avg_universal_transform_min_subset_size\":{:.2},\"universal_transform_exact_minimal_rate\":{:.4},\"avg_universal_transform_subsets\":{:.2}}}",
                plans.len(),
                dep_sum / pn,
                wid_sum / pn,
                work_sum / pn,
                p_sum / pn,
                r_sum / pn,
                (exact_cnt as f64) / pn,
                if exh_checked > 0 { (s_sz_sum as f64) / ec_f } else { 0.0 },
                if exh_checked > 0 { (s_exact as f64) / ec_f } else { 0.0 },
                if exh_checked > 0 { (s_subs_sum as f64) / ec_f } else { 0.0 },
                if exh_checked > 0 { (u_sz_sum as f64) / ec_f } else { 0.0 },
                if exh_checked > 0 { (u_exact as f64) / ec_f } else { 0.0 },
                if exh_checked > 0 { (u_subs_sum as f64) / ec_f } else { 0.0 },
            );
        }

        let rel_ratio = if pq_tot_ev_sum > 0 {
            (pq_min_ev_sum as f64) / (pq_tot_ev_sum as f64)
        } else {
            0.0
        };
        let eps_per_sec = if gen_secs > 0.0 {
            (eps.len() as f64) / gen_secs
        } else {
            0.0
        };
        rows_json.push(format!(
            "{{\"target_depth\":{d},\"episodes\":{},\"distractors\":{distractors},\"gen_eps_per_sec\":{eps_per_sec:.2},\"lxep_bytes_per_ep\":{:.2},\"audit_failed_in_sample\":{audit_failed},\"audit_p50_us\":{:.3},\"audit_p99_us\":{:.3},\"iso_verify_p50_us\":{:.3},\"iso_verify_p99_us\":{:.3},\"avg_per_query_causal_depth\":{:.3},\"min_per_query_causal_depth\":{depth_min},\"max_per_query_causal_depth\":{depth_max},\"per_query_relevant_event_ratio\":{rel_ratio:.4},\"unique_minimal_dep_graphs\":{},\"unique_solution_strategies\":{},\"unique_ordered_strategies\":{}{min_block}}}",
            eps.len(),
            (lxep_bytes as f64) / (n_ep as f64),
            percentile_us(&mut audit_times, 0.50),
            percentile_us(&mut audit_times, 0.99),
            percentile_us(&mut iso_times, 0.50),
            percentile_us(&mut iso_times, 0.99),
            (depth_sum as f64) / (n_ep as f64),
            min_dg.len(),
            strat_s.len(),
            ord_strat_s.len(),
        ));
    }

    println!("[{}]", rows_json.join(",\n"));
    ExitCode::from(0)
}

fn cmd_episode_curriculum(args: &[String]) -> ExitCode {
    if let Some(rc) = check_subcommand_help(
        args,
        "Usage: lexq-cli episode-curriculum [--spec-json JSON] [--count N] [--out-dir DIR] [--depths 2,4,8,16] [--distractors K] [--targeted-ratio F] [--explore-ratio F] [--replay-ratio F] [--split-mode group|compound_ood] [--syntactic-styles canonical,passive,inverted,object_fronted,pronoun_coref,pro_drop] [--lexical-verbs] [--opening-diversity] [--multiword-rate F] [--entity-overlap-rate F] [--query-diversity] [--bitemporal-rate F] [--external-report-rate F] [--evidential-rate F] [--epistemic-rate F] [--counterfactual-rate F] [--paraphrase] [--order-perm] [--equifinal] [--anti-recency] [--seed N]",
    ) {
        return rc;
    }
    let mut spec = CurriculumSpec::default();
    let mut out_dir: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--spec-json" => {
                let Some(raw) = args.get(i + 1) else {
                    eprintln!("missing --spec-json");
                    return ExitCode::from(2);
                };
                match CurriculumSpec::from_json_bytes(raw.as_bytes()) {
                    Ok(s) => spec = s,
                    Err(e) => {
                        eprintln!("invalid --spec-json: {e}");
                        return ExitCode::from(2);
                    }
                }
                i += 2;
            }
            "--count" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                    eprintln!("invalid --count");
                    return ExitCode::from(2);
                };
                spec.count = v;
                i += 2;
            }
            "--seed" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) else {
                    eprintln!("invalid --seed");
                    return ExitCode::from(2);
                };
                spec.seed = v;
                i += 2;
            }
            "--depths" => {
                let Some(raw) = args.get(i + 1) else {
                    eprintln!("missing --depths");
                    return ExitCode::from(2);
                };
                let vals = match parse_depths_csv(raw) {
                    Ok(v) => v,
                    Err(msg) => {
                        eprintln!("{msg}");
                        return ExitCode::from(2);
                    }
                };
                if let (Some(&lo), Some(&hi)) = (vals.iter().min(), vals.iter().max()) {
                    spec.target_depth_min = lo;
                    spec.target_depth_max = hi;
                }
                i += 2;
            }
            "--distractors" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                    eprintln!("invalid --distractors");
                    return ExitCode::from(2);
                };
                spec.distractor_count = v;
                i += 2;
            }
            "--targeted-ratio" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f64>().ok()) else {
                    eprintln!("invalid --targeted-ratio");
                    return ExitCode::from(2);
                };
                spec.mix.targeted_ratio = v;
                i += 2;
            }
            "--explore-ratio" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f64>().ok()) else {
                    eprintln!("invalid --explore-ratio");
                    return ExitCode::from(2);
                };
                spec.mix.exploration_ratio = v;
                i += 2;
            }
            "--replay-ratio" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f64>().ok()) else {
                    eprintln!("invalid --replay-ratio");
                    return ExitCode::from(2);
                };
                spec.mix.replay_ratio = v;
                i += 2;
            }
            "--split-mode" => {
                let Some(v) = args.get(i + 1).and_then(|s| parse_episode_split_mode(s)) else {
                    eprintln!("invalid --split-mode");
                    return ExitCode::from(2);
                };
                spec.split_mode = v;
                i += 2;
            }
            "--syntactic-styles" => {
                let Some(raw) = args.get(i + 1) else {
                    eprintln!("missing --syntactic-styles");
                    return ExitCode::from(2);
                };
                spec.variance.syntactic_styles.clear();
                for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    let Some(st) = SyntacticStyle::parse(tok) else {
                        eprintln!("invalid syntactic style: {tok}");
                        return ExitCode::from(2);
                    };
                    if !spec.variance.syntactic_styles.contains(&st) {
                        spec.variance.syntactic_styles.push(st);
                    }
                }
                i += 2;
            }
            "--lexical-verbs" => {
                spec.variance.lexical_verb_diversity = true;
                i += 1;
            }
            "--epistemic-rate" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f64>().ok()) else {
                    eprintln!("invalid --epistemic-rate");
                    return ExitCode::from(2);
                };
                spec.variance.epistemic_rate = v;
                i += 2;
            }
            "--counterfactual-rate" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f64>().ok()) else {
                    eprintln!("invalid --counterfactual-rate");
                    return ExitCode::from(2);
                };
                spec.variance.counterfactual_rate = v;
                i += 2;
            }
            "--paraphrase" => {
                spec.variance.emit_paraphrase_sibling = true;
                i += 1;
            }
            "--order-perm" => {
                spec.variance.emit_order_permutation_sibling = true;
                i += 1;
            }
            "--equifinal" => {
                spec.variance.emit_equifinal_sibling = true;
                i += 1;
            }
            "--anti-recency" => {
                spec.variance.anti_recency_tail_swaps = true;
                i += 1;
            }
            "--opening-diversity" => {
                spec.variance.opening_style_diversity = true;
                i += 1;
            }
            "--multiword-rate" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f64>().ok()) else {
                    eprintln!("invalid --multiword-rate");
                    return ExitCode::from(2);
                };
                spec.variance.multiword_entity_rate = v;
                i += 2;
            }
            "--entity-overlap-rate" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f64>().ok()) else {
                    eprintln!("invalid --entity-overlap-rate");
                    return ExitCode::from(2);
                };
                spec.variance.entity_name_overlap_rate = v;
                i += 2;
            }
            "--query-diversity" => {
                spec.variance.query_paraphrase_diversity = true;
                i += 1;
            }
            "--bitemporal-rate" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f64>().ok()) else {
                    eprintln!("invalid --bitemporal-rate");
                    return ExitCode::from(2);
                };
                spec.variance.bitemporal_note_rate = Some(v);
                i += 2;
            }
            "--external-report-rate" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f64>().ok()) else {
                    eprintln!("invalid --external-report-rate");
                    return ExitCode::from(2);
                };
                spec.variance.external_report_rate = Some(v);
                i += 2;
            }
            "--evidential-rate" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f64>().ok()) else {
                    eprintln!("invalid --evidential-rate");
                    return ExitCode::from(2);
                };
                spec.variance.evidential_prefix_rate = Some(v);
                i += 2;
            }
            "--out-dir" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("missing --out-dir");
                    return ExitCode::from(2);
                };
                out_dir = Some(PathBuf::from(v));
                i += 2;
            }
            other => {
                eprintln!("unknown episode-curriculum flag: {other}");
                return ExitCode::from(2);
            }
        }
    }

    let _ = CurriculumMixRatios::default();
    let (eps, report) = generate_curriculum_episodes(&spec);
    if let Some(od) = out_dir {
        if let Err(e) = fs::create_dir_all(&od) {
            eprintln!("mkdir failed: {e}");
            return ExitCode::from(3);
        }
        if let Err(rc) =
            write_episodes_jsonl_or_err(&od.join("curriculum.jsonl"), &eps, Compression::None)
        {
            return rc;
        }
        if let Err(rc) = write_lxep_or_err(&od.join("curriculum.lxep"), &eps) {
            return rc;
        }
    }
    println!("{}", report.to_json_string());
    ExitCode::from(0)
}

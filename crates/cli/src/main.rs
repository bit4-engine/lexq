#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use rayon::prelude::*;

use lexq_core::{
    Compression, CurriculumProfile, Domain, FamilyId, GenMode, KnowledgePack, OutputFormat,
    PackError, approx_tokens,
};
use lexq_gen::{
    AuditConfig, FilterConfig, GenerateConfig, audit_dataset, filter_dataset, format_sample,
    generate_batch_with_pack, generate_stream_with_pack,
};
use lexq_ingest::{IngestConfig, run_ingest};
use lexq_verify::{
    VerifierSpec, VerifyScratch, diagnose_and_coach, parse_json_bytes, score_lexq_steps,
    verify_bytes, verify_with_steps,
};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print_usage();
        return ExitCode::from(0);
    }

    match args[0].as_str() {
        "gen" | "generate" => cmd_gen(&args[1..]),
        "verify" => cmd_verify(&args[1..]),
        "prm" => cmd_prm(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        "ingest" => cmd_ingest(&args[1..]),
        "pack-info" => cmd_pack_info(&args[1..]),
        "filter" => cmd_filter(&args[1..]),
        "audit" => cmd_audit(&args[1..]),
        "coach" => cmd_coach(&args[1..]),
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
                         Supports --curriculum easy|pretrain|balanced|hard, --tiers 1,2, --families f1,f2\n  \
           verify    Verify response against VerifierSpec JSON (or --jsonl batch)\n  \
           prm       Score multi-step reasoning checkpoints ('step1 || step2 || ...')\n  \
           bench     Benchmark lexq-verify (>=5M tok/s) and streaming throughput\n  \
           ingest    Compile Wikidata + EN Wikipedia Leads into lexq_pack.bin\n  \
           pack-info Inspect lexq_pack.bin header, xxh3_64 checksum, and section counts\n  \
           filter    Layer-B verify/filter external JSONL or JSONL.zst datasets\n  \
           audit     Audit generated JSONL or JSONL.zst shard integrity, dedup, and verification\n  \
           coach     Run zero-leak Diagnostic Tutor on a response + VerifierSpec"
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

fn cmd_gen(args: &[String]) -> ExitCode {
    let mut count: Option<usize> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut cfg = GenerateConfig::default();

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
                    eprintln!("invalid --curriculum (expected easy|pretrain|balanced|hard)");
                    return ExitCode::from(2);
                };
                cfg.curriculum = c;
                i += 2;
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
            "--audit" => {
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
                ExitCode::from(0)
            }
            Err(err) => pack_err_exit(err),
        }
    } else {
        let n = count.unwrap_or(10);
        match generate_batch_with_pack(&cfg, n, pack.as_ref()) {
            Ok(samples) => {
                let is_jsonl = cfg.format == OutputFormat::Jsonl;
                for (idx, s) in samples.iter().enumerate() {
                    if idx > 0 && !is_jsonl {
                        println!();
                    }
                    println!("{}", format_sample(s, cfg.format));
                }
                ExitCode::from(0)
            }
            Err(err) => pack_err_exit(err),
        }
    }
}

fn cmd_verify(args: &[String]) -> ExitCode {
    let mut spec_json: Option<String> = None;
    let mut response: Option<String> = None;
    let mut jsonl_path: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--spec-json" => {
                spec_json = args.get(i + 1).cloned();
                i += 2;
            }
            "--response" => {
                response = args.get(i + 1).cloned();
                i += 2;
            }
            "--jsonl" => {
                jsonl_path = args.get(i + 1).map(PathBuf::from);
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
            let vr = verify_with_steps(resp.as_bytes(), steps.as_deref(), &spec, &mut scratch);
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
    let vr = verify_bytes(resp.as_bytes(), &spec, &mut scratch);
    println!("{}", vr.to_json_string());
    if vr.outcome_ok && vr.format_ok {
        ExitCode::from(0)
    } else {
        ExitCode::from(1)
    }
}

fn cmd_prm(args: &[String]) -> ExitCode {
    let mut steps_arg: Option<String> = None;
    let mut spec_json: Option<String> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--spec-json" => {
                spec_json = args.get(i + 1).cloned();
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
    let res = score_lexq_steps(&steps, spec.as_ref());
    println!("{}", res.to_json_string());
    ExitCode::from(0)
}

fn cmd_bench(args: &[String]) -> ExitCode {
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
    let mut cfg = IngestConfig::default();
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
            other => {
                eprintln!("unknown flag for ingest: {other}");
                return ExitCode::from(2);
            }
        }
    }

    match run_ingest(&cfg) {
        Ok(stats) => {
            println!("{}", stats.to_json_string());
            ExitCode::from(0)
        }
        Err(e) => pack_err_exit(e),
    }
}

fn cmd_pack_info(args: &[String]) -> ExitCode {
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
    let mut input_path: Option<PathBuf> = None;
    let mut out_pass: Option<PathBuf> = None;
    let mut out_reject: Option<PathBuf> = None;
    let mut min_prm: f64 = 0.85;
    let mut reject_first_error: bool = false;
    let mut max_records: Option<usize> = None;
    let mut pack_path: Option<PathBuf> = None;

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

    match filter_dataset(&cfg) {
        Ok(report) => {
            println!("{}", report.to_json_string());
            ExitCode::from(0)
        }
        Err(e) => pack_err_exit(e),
    }
}

fn cmd_audit(args: &[String]) -> ExitCode {
    let mut input_path: Option<PathBuf> = None;
    let mut max_records: Option<usize> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => {
                input_path = args.get(i + 1).map(PathBuf::from);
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
            other => {
                eprintln!("unknown flag for audit: {other}");
                return ExitCode::from(2);
            }
        }
    }

    let Some(inp) = input_path else {
        eprintln!("audit requires --input <file.jsonl|file.jsonl.zst>");
        return ExitCode::from(2);
    };

    let cfg = AuditConfig {
        input_path: inp,
        max_records,
    };

    match audit_dataset(&cfg) {
        Ok(report) => {
            println!("{}", report.to_json_string());
            if report.failed_records == 0
                && report.forbidden_tag_count == 0
                && report.non_en_count == 0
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
    let mut response: Option<String> = None;
    let mut spec_json: Option<String> = None;
    let mut steps_raw: Option<String> = None;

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

    let hint = diagnose_and_coach(
        &resp,
        if step_vec.is_empty() {
            None
        } else {
            Some(&step_vec)
        },
        &spec,
    );
    println!("{}", hint.to_json_string());
    if hint.needs_coaching {
        ExitCode::from(1)
    } else {
        ExitCode::from(0)
    }
}

use core::fmt::Write as _;
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use rayon::prelude::*;
use zstd::stream::read::Decoder as ZstdDecoder;

use lexq_core::{
    GenMode, KnowledgePack, Lang, PackError, has_forbidden_tag, is_valid_text, prompt_fingerprint,
};
use lexq_verify::{
    JsonVal, LexqErrorKind, VerifierSpec, VerifyScratch, parse_json_bytes, score_lexq_steps_lang,
    verify_with_steps_lang, write_json_str,
};

#[derive(Debug, Clone)]
pub struct FilterConfig {
    pub input_path: PathBuf,
    pub out_pass_path: PathBuf,
    pub out_reject_path: Option<PathBuf>,
    pub min_prm: f64,
    pub reject_first_error: bool,
    pub max_records: Option<usize>,
    pub pack_path: Option<PathBuf>,
}

#[derive(Debug, Clone, Default)]
pub struct FilterReport {
    pub total_records: u64,
    pub passed_records: u64,
    pub rejected_records: u64,
    pub elapsed_secs: f64,
    pub reject_reasons: BTreeMap<String, u64>,
}

impl FilterReport {
    pub fn to_json_string(&self) -> String {
        let mut out = String::with_capacity(256);
        let _ = write!(
            out,
            "{{\"total_records\":{},\"passed_records\":{},\"rejected_records\":{},\"elapsed_secs\":{:.4},\"reject_reasons\":{{",
            self.total_records, self.passed_records, self.rejected_records, self.elapsed_secs
        );
        for (i, (k, v)) in self.reject_reasons.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_json_str(&mut out, k);
            let _ = write!(out, ":{v}");
        }
        out.push_str("}}");
        out
    }
}

enum LineSink {
    Zstd(zstd::stream::write::Encoder<'static, BufWriter<File>>),
    Raw(BufWriter<File>),
}

impl LineSink {
    fn open(path: &std::path::Path) -> std::io::Result<Self> {
        if let Some(p) = path.parent()
            && !p.as_os_str().is_empty() {
                fs::create_dir_all(p)?;
            }
        let file = File::create(path)?;
        let bw = BufWriter::with_capacity(256 * 1024, file);
        if path
            .to_string_lossy()
            .to_ascii_lowercase()
            .ends_with(".zst")
        {
            Ok(Self::Zstd(zstd::stream::write::Encoder::new(bw, 3)?))
        } else {
            Ok(Self::Raw(bw))
        }
    }

    fn write_line(&mut self, line: &str) -> std::io::Result<()> {
        match self {
            Self::Zstd(enc) => {
                enc.write_all(line.as_bytes())?;
                enc.write_all(b"\n")
            }
            Self::Raw(bw) => {
                bw.write_all(line.as_bytes())?;
                bw.write_all(b"\n")
            }
        }
    }

    fn finish(self) -> std::io::Result<()> {
        match self {
            Self::Zstd(enc) => {
                let mut bw = enc.finish()?;
                bw.flush()
            }
            Self::Raw(mut bw) => bw.flush(),
        }
    }
}

pub fn collect_prompt_fingerprints(path: &Path) -> Result<HashSet<u64>, PackError> {
    let mut reader = open_line_reader(path)?;
    let mut fps = HashSet::new();
    let mut buf = String::with_capacity(512);
    loop {
        buf.clear();
        if reader.read_line(&mut buf)? == 0 {
            break;
        }
        let s = buf.trim();
        if s.is_empty() {
            continue;
        }
        if let Ok(val) = parse_json_bytes(s.as_bytes())
            && let Some(pr) = val.get("prompt").and_then(JsonVal::as_str)
        {
            fps.insert(prompt_fingerprint(pr));
        }
    }
    Ok(fps)
}

fn open_line_reader(path: &std::path::Path) -> std::io::Result<Box<dyn BufRead>> {
    let file = File::open(path)?;
    if path
        .to_string_lossy()
        .to_ascii_lowercase()
        .ends_with(".zst")
    {
        Ok(Box::new(BufReader::with_capacity(
            256 * 1024,
            ZstdDecoder::new(file)?,
        )))
    } else {
        Ok(Box::new(BufReader::with_capacity(256 * 1024, file)))
    }
}

enum RowOutcome {
    Pass { out_line: String },
    Reject { out_line: String, reason: String },
}

fn eval_filter_row(
    raw_line: &str,
    min_prm: f64,
    reject_first_error: bool,
    lang: Lang,
    scratch: &mut VerifyScratch,
) -> RowOutcome {
    let Ok(val) = parse_json_bytes(raw_line.as_bytes()) else {
        return RowOutcome::Reject {
            out_line: append_reject_field(raw_line, "ParseFailure"),
            reason: "ParseFailure".to_owned(),
        };
    };

    let Some(spec_val) = val.get("verifier_spec") else {
        return RowOutcome::Reject {
            out_line: append_reject_field(raw_line, "MissingVerifierSpec"),
            reason: "MissingVerifierSpec".to_owned(),
        };
    };
    let Ok(spec) = VerifierSpec::from_json_val(spec_val) else {
        return RowOutcome::Reject {
            out_line: append_reject_field(raw_line, "ParseFailure"),
            reason: "ParseFailure".to_owned(),
        };
    };

    let resp_str = val
        .get("response")
        .and_then(JsonVal::as_str)
        .or_else(|| val.get("final_answer").and_then(JsonVal::as_str));
    let Some(resp) = resp_str else {
        return RowOutcome::Reject {
            out_line: append_reject_field(raw_line, "ParseFailure"),
            reason: "ParseFailure".to_owned(),
        };
    };

    let steps: Option<Vec<&str>> = match val.get("steps") {
        None => None,
        Some(JsonVal::Array(arr)) => {
            let mut v = Vec::with_capacity(arr.len());
            for item in arr {
                let Some(st) = item.as_str() else {
                    return RowOutcome::Reject {
                        out_line: append_reject_field(raw_line, "ParseFailure"),
                        reason: "ParseFailure".to_owned(),
                    };
                };
                v.push(st);
            }
            Some(v)
        }
        Some(_) => {
            return RowOutcome::Reject {
                out_line: append_reject_field(raw_line, "ParseFailure"),
                reason: "ParseFailure".to_owned(),
            };
        }
    };

    let vr = verify_with_steps_lang(resp.as_bytes(), steps.as_deref(), &spec, lang, scratch);

    if !vr.format_ok || !vr.outcome_ok {
        let reason = vr.error_kind.as_str().to_owned();
        return RowOutcome::Reject {
            out_line: append_reject_field(raw_line, &reason),
            reason,
        };
    }

    if let Some(ref st) = steps
        && (!spec.is_direct_output() || !st.is_empty())
    {
        if !spec.is_direct_output() && st.len() < 2 {
            return RowOutcome::Reject {
                out_line: append_reject_field(raw_line, "LowPrmScore"),
                reason: "LowPrmScore".to_owned(),
            };
        }
        if st.len() >= 2 {
            if reject_first_error
                && let Some(err_idx) = vr.first_error_step
            {
                let prm = score_lexq_steps_lang(st, Some(&spec), lang);
                let ek = prm
                    .steps
                    .get(err_idx)
                    .map(|s| s.error_kind)
                    .unwrap_or(LexqErrorKind::StateViolation);
                let reason = ek.as_str().to_owned();
                return RowOutcome::Reject {
                    out_line: append_reject_field(raw_line, &reason),
                    reason,
                };
            }
            if vr.prm_score < min_prm {
                return RowOutcome::Reject {
                    out_line: append_reject_field(raw_line, "LowPrmScore"),
                    reason: "LowPrmScore".to_owned(),
                };
            }
        }
    }

    RowOutcome::Pass {
        out_line: append_pass_fields(raw_line, vr.prm_score),
    }
}

fn append_pass_fields(raw_line: &str, prm_score: f64) -> String {
    let trimmed = raw_line.trim_end();
    if let Some(body) = trimmed.strip_suffix('}') {
        format!("{body},\"lexq_prm_score\":{prm_score:.4},\"lexq_verified\":true}}")
    } else {
        trimmed.to_owned()
    }
}

fn append_reject_field(raw_line: &str, reason: &str) -> String {
    let trimmed = raw_line.trim_end();
    if let Some(body) = trimmed.strip_suffix('}') {
        let mut out = String::with_capacity(trimmed.len() + reason.len() + 24);
        out.push_str(body);
        out.push_str(",\"reject_reason\":");
        write_json_str(&mut out, reason);
        out.push('}');
        out
    } else {
        let mut out = String::new();
        out.push_str("{\"raw\":");
        write_json_str(&mut out, trimmed);
        out.push_str(",\"reject_reason\":");
        write_json_str(&mut out, reason);
        out.push('}');
        out
    }
}

pub fn filter_dataset(cfg: &FilterConfig) -> Result<FilterReport, PackError> {
    filter_dataset_lang(cfg, Lang::En)
}

pub fn filter_dataset_lang(cfg: &FilterConfig, lang: Lang) -> Result<FilterReport, PackError> {
    if let Some(pack_path) = &cfg.pack_path {
        let _ = KnowledgePack::open(pack_path)?;
    }

    let start = Instant::now();
    let mut reader = open_line_reader(&cfg.input_path)?;
    let mut pass_sink = LineSink::open(&cfg.out_pass_path)?;
    let mut rej_sink = match &cfg.out_reject_path {
        Some(p) => Some(LineSink::open(p)?),
        None => None,
    };

    let mut report = FilterReport::default();
    let mut batch: Vec<String> = Vec::with_capacity(4_096);
    let mut line = String::with_capacity(1024);

    loop {
        if let Some(max) = cfg.max_records
            && report.total_records as usize >= max {
                break;
            }
        batch.clear();
        while batch.len() < 4_096 {
            if let Some(max) = cfg.max_records
                && (report.total_records as usize) + batch.len() >= max {
                    break;
                }
            line.clear();
            let n = reader.read_line(&mut line)?;
            if n == 0 {
                break;
            }
            let t = line.trim();
            if !t.is_empty() {
                batch.push(t.to_owned());
            }
        }

        if batch.is_empty() {
            break;
        }

        let outcomes: Vec<RowOutcome> = batch
            .par_iter()
            .map_init(VerifyScratch::new, |scratch, row| {
                eval_filter_row(row, cfg.min_prm, cfg.reject_first_error, lang, scratch)
            })
            .collect();

        report.total_records += outcomes.len() as u64;
        for outcome in outcomes {
            match outcome {
                RowOutcome::Pass { out_line } => {
                    report.passed_records += 1;
                    pass_sink.write_line(&out_line)?;
                }
                RowOutcome::Reject { out_line, reason } => {
                    report.rejected_records += 1;
                    *report.reject_reasons.entry(reason).or_insert(0) += 1;
                    if let Some(ref mut rs) = rej_sink {
                        rs.write_line(&out_line)?;
                    }
                }
            }
        }
    }

    pass_sink.finish()?;
    if let Some(rs) = rej_sink {
        rs.finish()?;
    }
    report.elapsed_secs = start.elapsed().as_secs_f64().max(1e-6);
    Ok(report)
}

#[derive(Debug, Clone)]
pub struct AuditConfig {
    pub input_path: PathBuf,
    pub max_records: Option<usize>,
}

#[derive(Debug, Clone, Default)]
pub struct AuditReport {
    pub total_records: u64,
    pub passed_records: u64,
    pub failed_records: u64,
    pub forbidden_tag_count: u64,
    pub non_en_count: u64,
    pub duplicate_prompt_count: u64,
    pub word_len_p50: usize,
    pub word_len_p95: usize,
    pub word_len_max: usize,
    pub elapsed_secs: f64,
    pub by_pillar: BTreeMap<String, u64>,
    pub by_family: BTreeMap<String, u64>,
    pub by_tier: BTreeMap<String, u64>,
    pub failure_reasons: BTreeMap<String, u64>,
}

impl AuditReport {
    pub fn to_json_string(&self) -> String {
        let mut out = String::with_capacity(512);
        let _ = write!(
            out,
            "{{\"total_records\":{},\"passed_records\":{},\"failed_records\":{},\"forbidden_tag_count\":{},\"non_en_count\":{},\"duplicate_prompt_count\":{},\"word_len_p50\":{},\"word_len_p95\":{},\"word_len_max\":{},\"elapsed_secs\":{:.4},\"by_pillar\":{{",
            self.total_records,
            self.passed_records,
            self.failed_records,
            self.forbidden_tag_count,
            self.non_en_count,
            self.duplicate_prompt_count,
            self.word_len_p50,
            self.word_len_p95,
            self.word_len_max,
            self.elapsed_secs
        );
        for (i, (k, v)) in self.by_pillar.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_json_str(&mut out, k);
            let _ = write!(out, ":{v}");
        }
        out.push_str("},\"by_family\":{");
        for (i, (k, v)) in self.by_family.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_json_str(&mut out, k);
            let _ = write!(out, ":{v}");
        }
        out.push_str("},\"by_tier\":{");
        for (i, (k, v)) in self.by_tier.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_json_str(&mut out, k);
            let _ = write!(out, ":{v}");
        }
        out.push_str("},\"failure_reasons\":{");
        for (i, (k, v)) in self.failure_reasons.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_json_str(&mut out, k);
            let _ = write!(out, ":{v}");
        }
        out.push_str("}}");
        out
    }
}

fn derive_companion_verify_path(input: &Path) -> Option<PathBuf> {
    let fname = input.file_name()?.to_str()?;
    let repl = if let Some(stem) = fname.strip_suffix(".txt.zst") {
        format!("{stem}.verify.jsonl.zst")
    } else if let Some(stem) = fname.strip_suffix(".chatml.zst") {
        format!("{stem}.verify.jsonl.zst")
    } else if let Some(stem) = fname.strip_suffix(".txt") {
        format!("{stem}.verify.jsonl")
    } else {
        let stem = fname.strip_suffix(".chatml")?;
        format!("{stem}.verify.jsonl")
    };
    Some(input.with_file_name(repl))
}

fn is_plain_text_shard(input: &Path) -> bool {
    let fname = input
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    fname.ends_with(".txt")
        || fname.ends_with(".txt.zst")
        || fname.ends_with(".chatml")
        || fname.ends_with(".chatml.zst")
}

pub fn audit_dataset(cfg: &AuditConfig) -> Result<AuditReport, PackError> {
    audit_dataset_with_mode(cfg, None, None)
}

pub fn audit_dataset_with_mode(
    cfg: &AuditConfig,
    mode: Option<GenMode>,
    verify_manifest: Option<&Path>,
) -> Result<AuditReport, PackError> {
    audit_dataset_with_mode_lang(cfg, mode, verify_manifest, Lang::En)
}

pub fn audit_dataset_with_mode_lang(
    cfg: &AuditConfig,
    mode: Option<GenMode>,
    verify_manifest: Option<&Path>,
    lang: Lang,
) -> Result<AuditReport, PackError> {
    let start = Instant::now();
    let (jsonl_path, text_hygiene) = if is_plain_text_shard(&cfg.input_path) {
        if mode != Some(GenMode::Pretrain) && verify_manifest.is_none() {
            // Legacy strict JSONL audit will naturally reject raw text with ParseFailure.
            (cfg.input_path.clone(), None)
        } else {
            let mut tr = open_line_reader(&cfg.input_path)?;
            let mut tline = String::with_capacity(512);
            let mut txt_forbidden = 0u64;
            let mut txt_non_en = 0u64;
            let mut txt_lines = 0u64;
            loop {
                tline.clear();
                let n = tr.read_line(&mut tline)?;
                if n == 0 {
                    break;
                }
                let s = tline.trim();
                if s.is_empty() {
                    continue;
                }
                txt_lines += 1;
                if has_forbidden_tag(s.as_bytes()) {
                    txt_forbidden += 1;
                }
                if !is_valid_text(s.as_bytes(), lang) {
                    txt_non_en += 1;
                }
            }
            let companion = verify_manifest
                .map(Path::to_path_buf)
                .or_else(|| derive_companion_verify_path(&cfg.input_path));
            let Some(comp_path) = companion.filter(|p| p.exists()) else {
                let mut report = AuditReport {
                    total_records: txt_lines.max(1),
                    passed_records: 0,
                    failed_records: 1 + txt_forbidden + txt_non_en,
                    forbidden_tag_count: txt_forbidden,
                    non_en_count: txt_non_en,
                    elapsed_secs: start.elapsed().as_secs_f64().max(1e-6),
                    ..AuditReport::default()
                };
                report
                    .failure_reasons
                    .insert("MissingVerifierSpec".to_owned(), 1);
                if txt_forbidden > 0 {
                    report
                        .failure_reasons
                        .insert("ForbiddenTag".to_owned(), txt_forbidden);
                }
                if txt_non_en > 0 {
                    report
                        .failure_reasons
                        .insert("NonEnglishText".to_owned(), txt_non_en);
                }
                return Ok(report);
            };
            (comp_path, Some((txt_lines, txt_forbidden, txt_non_en)))
        }
    } else {
        (cfg.input_path.clone(), None)
    };

    let mut reader = open_line_reader(&jsonl_path)?;
    let mut report = AuditReport::default();
    let mut seen_prompts: HashSet<u64> = HashSet::new();
    let mut scratch = VerifyScratch::new();
    let mut word_lens: Vec<usize> = Vec::new();
    let mut line = String::with_capacity(1024);

    loop {
        if let Some(max) = cfg.max_records
            && report.total_records as usize >= max
        {
            break;
        }
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let s = line.trim();
        if s.is_empty() {
            continue;
        }
        report.total_records += 1;

        let Ok(val) = parse_json_bytes(s.as_bytes()) else {
            report.failed_records += 1;
            *report
                .failure_reasons
                .entry("ParseFailure".to_owned())
                .or_insert(0) += 1;
            continue;
        };

        if let Some(p) = val.get("pillar").and_then(JsonVal::as_str) {
            *report.by_pillar.entry(p.to_owned()).or_insert(0) += 1;
        }
        if let Some(f) = val.get("family").and_then(JsonVal::as_str) {
            *report.by_family.entry(f.to_owned()).or_insert(0) += 1;
        }
        if let Some(t) = val.get("difficulty_tier").and_then(JsonVal::as_i64) {
            *report.by_tier.entry(format!("tier_{t}")).or_insert(0) += 1;
        }

        let prompt = val.get("prompt").and_then(JsonVal::as_str).unwrap_or("");
        let resp = val
            .get("response")
            .and_then(JsonVal::as_str)
            .or_else(|| val.get("gold_response").and_then(JsonVal::as_str))
            .or_else(|| val.get("final_answer").and_then(JsonVal::as_str))
            .unwrap_or("");
        word_lens.push(lexq_core::count_words_bytes(resp.as_bytes()));

        let steps_raw = val.get("steps").or_else(|| val.get("gold_steps"));
        let steps: Option<Vec<&str>> = match steps_raw {
            None => None,
            Some(JsonVal::Array(arr)) => {
                let mut v = Vec::with_capacity(arr.len());
                let mut bad = false;
                for item in arr {
                    if let Some(st) = item.as_str() {
                        v.push(st);
                    } else {
                        bad = true;
                        break;
                    }
                }
                if bad {
                    report.failed_records += 1;
                    *report
                        .failure_reasons
                        .entry("ParseFailure".to_owned())
                        .or_insert(0) += 1;
                    continue;
                }
                Some(v)
            }
            Some(_) => {
                report.failed_records += 1;
                *report
                    .failure_reasons
                    .entry("ParseFailure".to_owned())
                    .or_insert(0) += 1;
                continue;
            }
        };

        let step_has_tag = steps
            .as_ref()
            .is_some_and(|st| st.iter().any(|x| has_forbidden_tag(x.as_bytes())));
        if has_forbidden_tag(prompt.as_bytes()) || has_forbidden_tag(resp.as_bytes()) || step_has_tag {
            report.forbidden_tag_count += 1;
            report.failed_records += 1;
            *report
                .failure_reasons
                .entry("ForbiddenTag".to_owned())
                .or_insert(0) += 1;
            continue;
        }
        let step_non_en = steps
            .as_ref()
            .is_some_and(|st| st.iter().any(|x| !x.is_empty() && !is_valid_text(x.as_bytes(), lang)));
        if (!prompt.is_empty() && !is_valid_text(prompt.as_bytes(), lang))
            || (!resp.is_empty() && !is_valid_text(resp.as_bytes(), lang))
            || step_non_en
        {
            report.non_en_count += 1;
            report.failed_records += 1;
            *report
                .failure_reasons
                .entry("NonEnglishText".to_owned())
                .or_insert(0) += 1;
            continue;
        }
        if !prompt.is_empty() {
            let fp = prompt_fingerprint(prompt);
            if !seen_prompts.insert(fp) {
                report.duplicate_prompt_count += 1;
            }
        }

        let Some(spec_val) = val.get("verifier_spec") else {
            report.failed_records += 1;
            *report
                .failure_reasons
                .entry("MissingVerifierSpec".to_owned())
                .or_insert(0) += 1;
            continue;
        };
        let Ok(spec) = VerifierSpec::from_json_val(spec_val) else {
            report.failed_records += 1;
            *report
                .failure_reasons
                .entry("InvalidVerifierSpec".to_owned())
                .or_insert(0) += 1;
            continue;
        };

        let vr = verify_with_steps_lang(resp.as_bytes(), steps.as_deref(), &spec, lang, &mut scratch);
        let prm_ok = match steps.as_ref() {
            Some(st) if !spec.is_direct_output() || !st.is_empty() => {
                st.len() >= 2 && vr.prm_score >= 1.0 - 1e-9
            }
            _ => true,
        };
        if vr.outcome_ok && vr.format_ok && prm_ok {
            report.passed_records += 1;
        } else {
            report.failed_records += 1;
            let reason = if vr.outcome_ok && vr.format_ok && !prm_ok {
                "LowPrmScore".to_owned()
            } else {
                vr.error_kind.as_str().to_owned()
            };
            *report.failure_reasons.entry(reason).or_insert(0) += 1;
        }
    }

    if !word_lens.is_empty() {
        word_lens.sort_unstable();
        let n = word_lens.len();
        report.word_len_p50 = word_lens[(n - 1) * 50 / 100];
        report.word_len_p95 = word_lens[(n - 1) * 95 / 100];
        report.word_len_max = word_lens[n - 1];
    }
    if let Some((txt_lines, txt_forbidden, txt_non_en)) = text_hygiene {
        if txt_lines == 0 {
            report.failed_records += 1;
            *report
                .failure_reasons
                .entry("EmptyPretrainText".to_owned())
                .or_insert(0) += 1;
        }
        if txt_forbidden > 0 {
            report.forbidden_tag_count += txt_forbidden;
            report.failed_records += txt_forbidden;
            *report
                .failure_reasons
                .entry("ForbiddenTag".to_owned())
                .or_insert(0) += txt_forbidden;
        }
        if txt_non_en > 0 {
            report.non_en_count += txt_non_en;
            report.failed_records += txt_non_en;
            *report
                .failure_reasons
                .entry("NonEnglishText".to_owned())
                .or_insert(0) += txt_non_en;
        }
    }
    report.elapsed_secs = start.elapsed().as_secs_f64().max(1e-6);
    Ok(report)
}

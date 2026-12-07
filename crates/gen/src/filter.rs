use core::fmt::Write as _;
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

use rayon::prelude::*;
use zstd::stream::read::Decoder as ZstdDecoder;

use lexq_core::{PackError, has_forbidden_tag, is_valid_en_text, prompt_fingerprint};
use lexq_verify::{
    JsonVal, LexqErrorKind, VerifierSpec, VerifyScratch, parse_json_bytes, verify_with_steps,
    write_json_str,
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

    let steps: Option<Vec<&str>> = val
        .get("steps")
        .and_then(JsonVal::as_array)
        .map(|arr| arr.iter().filter_map(JsonVal::as_str).collect());

    let vr = verify_with_steps(resp.as_bytes(), steps.as_deref(), &spec, scratch);

    if !vr.format_ok || !vr.outcome_ok {
        let reason = vr.error_kind.as_str().to_owned();
        return RowOutcome::Reject {
            out_line: append_reject_field(raw_line, &reason),
            reason,
        };
    }

    if let Some(ref st) = steps
        && st.len() >= 2 {
            if reject_first_error
                && let Some(err_idx) = vr.first_error_step {
                    let prm = lexq_verify::score_lexq_steps(st, Some(&spec));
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
                eval_filter_row(row, cfg.min_prm, cfg.reject_first_error, scratch)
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
    pub elapsed_secs: f64,
    pub by_pillar: BTreeMap<String, u64>,
    pub by_family: BTreeMap<String, u64>,
    pub failure_reasons: BTreeMap<String, u64>,
}

impl AuditReport {
    pub fn to_json_string(&self) -> String {
        let mut out = String::with_capacity(512);
        let _ = write!(
            out,
            "{{\"total_records\":{},\"passed_records\":{},\"failed_records\":{},\"forbidden_tag_count\":{},\"non_en_count\":{},\"duplicate_prompt_count\":{},\"elapsed_secs\":{:.4},\"by_pillar\":{{",
            self.total_records,
            self.passed_records,
            self.failed_records,
            self.forbidden_tag_count,
            self.non_en_count,
            self.duplicate_prompt_count,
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

pub fn audit_dataset(cfg: &AuditConfig) -> Result<AuditReport, PackError> {
    let start = Instant::now();
    let mut reader = open_line_reader(&cfg.input_path)?;
    let mut report = AuditReport::default();
    let mut seen_prompts: HashSet<u64> = HashSet::new();
    let mut scratch = VerifyScratch::new();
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

        let prompt = val.get("prompt").and_then(JsonVal::as_str).unwrap_or("");
        let resp = val
            .get("response")
            .and_then(JsonVal::as_str)
            .or_else(|| val.get("final_answer").and_then(JsonVal::as_str))
            .unwrap_or("");

        if has_forbidden_tag(prompt.as_bytes()) || has_forbidden_tag(resp.as_bytes()) {
            report.forbidden_tag_count += 1;
            report.failed_records += 1;
            *report
                .failure_reasons
                .entry("ForbiddenTag".to_owned())
                .or_insert(0) += 1;
            continue;
        }
        if (!prompt.is_empty() && !is_valid_en_text(prompt.as_bytes()))
            || (!resp.is_empty() && !is_valid_en_text(resp.as_bytes()))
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

        let steps: Option<Vec<&str>> = val
            .get("steps")
            .and_then(JsonVal::as_array)
            .map(|arr| arr.iter().filter_map(JsonVal::as_str).collect());

        let vr = verify_with_steps(resp.as_bytes(), steps.as_deref(), &spec, &mut scratch);
        let prm_ok = steps.as_ref().is_none_or(|st| st.len() < 2 || vr.prm_score >= 1.0 - 1e-9);
        if vr.outcome_ok && vr.format_ok && prm_ok {
            report.passed_records += 1;
        } else {
            report.failed_records += 1;
            let reason = if !prm_ok {
                "LowPrmScore".to_owned()
            } else {
                vr.error_kind.as_str().to_owned()
            };
            *report.failure_reasons.entry(reason).or_insert(0) += 1;
        }
    }

    report.elapsed_secs = start.elapsed().as_secs_f64().max(1e-6);
    Ok(report)
}

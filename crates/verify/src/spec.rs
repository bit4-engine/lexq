use core::fmt::Write as _;
use std::collections::BTreeMap;

use crate::json::{JsonVal, parse_json_bytes, write_json_str};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LexqErrorKind {
    None,
    ForbiddenTag,
    NonEnglishText,
    ParseFailure,
    FormatViolation,
    ExactMismatch,
    AliasMismatch,
    OrderMismatch,
    SchemaViolation,
    ConstraintViolation,
    UnitMismatch,
    SpanNotGrounded,
    SpanTooLong,
    ParametricLeak,
    ConflictPairMismatch,
    NoProgress,
    StateViolation,
}

impl LexqErrorKind {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::ForbiddenTag => "ForbiddenTag",
            Self::NonEnglishText => "NonEnglishText",
            Self::ParseFailure => "ParseFailure",
            Self::FormatViolation => "FormatViolation",
            Self::ExactMismatch => "ExactMismatch",
            Self::AliasMismatch => "AliasMismatch",
            Self::OrderMismatch => "OrderMismatch",
            Self::SchemaViolation => "SchemaViolation",
            Self::ConstraintViolation => "ConstraintViolation",
            Self::UnitMismatch => "UnitMismatch",
            Self::SpanNotGrounded => "SpanNotGrounded",
            Self::SpanTooLong => "SpanTooLong",
            Self::ParametricLeak => "ParametricLeak",
            Self::ConflictPairMismatch => "ConflictPairMismatch",
            Self::NoProgress => "NoProgress",
            Self::StateViolation => "StateViolation",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NliLabel {
    Supported,
    Refuted,
    NotMentioned,
}

impl NliLabel {
    pub const fn as_wire(self) -> &'static str {
        match self {
            Self::Supported => "Supported",
            Self::Refuted => "Refuted",
            Self::NotMentioned => "NotMentioned",
        }
    }

    pub fn parse_wire(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "supported" => Some(Self::Supported),
            "refuted" | "contradicted" => Some(Self::Refuted),
            "notmentioned" | "not_mentioned" | "not mentioned" => Some(Self::NotMentioned),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JsonFieldType {
    Str,
    Int,
    Bool,
    ArrayStr,
    ArrayInt,
}

impl JsonFieldType {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Str => "Str",
            Self::Int => "Int",
            Self::Bool => "Bool",
            Self::ArrayStr => "ArrayStr",
            Self::ArrayInt => "ArrayInt",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "Str" | "str" | "string" => Some(Self::Str),
            "Int" | "int" | "integer" => Some(Self::Int),
            "Bool" | "bool" | "boolean" => Some(Self::Bool),
            "ArrayStr" | "array_str" => Some(Self::ArrayStr),
            "ArrayInt" | "array_int" => Some(Self::ArrayInt),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonFieldSpec {
    pub name: String,
    pub ty: JsonFieldType,
    pub min: Option<i64>,
    pub max: Option<i64>,
    pub enum_vals: Option<Vec<String>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JsonExpectedVal {
    Str(String),
    Int(i64),
    Bool(bool),
    ArrayStr(Vec<String>),
    ArrayInt(Vec<i64>),
}

#[derive(Debug, Clone, PartialEq)]
pub enum VerifierSpec {
    ExactLabel {
        expected: String,
        allowed_labels: Vec<String>,
        case_sensitive: bool,
    },
    ExactIntOrYear {
        expected: i64,
        allow_year_suffix: bool,
        min_val: Option<i64>,
        max_val: Option<i64>,
    },
    ExactEntityAlias {
        canonical: String,
        aliases: Vec<String>,
        case_sensitive: bool,
    },
    OrderedList {
        expected: Vec<String>,
        allow_alias_per_slot: Vec<Vec<String>>,
        require_strict_order: bool,
    },
    KeyValueMap {
        expected: BTreeMap<String, String>,
        aliases: BTreeMap<String, Vec<String>>,
        require_all_keys: bool,
    },
    NliWithSpan {
        label: NliLabel,
        passage: String,
        gold_spans: Vec<String>,
        max_span_chars: usize,
        max_passage_ratio: f64,
        forbidden_leak_terms: Vec<String>,
    },
    AbstentionCheck {
        should_abstain: bool,
        expected_answer: Option<String>,
        aliases: Vec<String>,
        abstention_phrases: Vec<String>,
        passage: String,
        forbidden_leak_terms: Vec<String>,
    },
    StrictJsonSchema {
        required_keys: Vec<JsonFieldSpec>,
        allow_extra_keys: bool,
        exact_values: Option<BTreeMap<String, JsonExpectedVal>>,
        require_sorted_keys: bool,
    },
    ConstraintBundle {
        min_words: Option<usize>,
        max_words: Option<usize>,
        exact_sentences: Option<usize>,
        min_sentences: Option<usize>,
        max_sentences: Option<usize>,
        exact_items: Option<usize>,
        must_include: Vec<String>,
        must_exclude: Vec<String>,
        require_acrostic: Option<String>,
        require_sorted: bool,
        ending_punct: Option<char>,
        forbid_markdown_bullets: bool,
    },
    ExactQty {
        expected_num: i128,
        expected_den: u128,
        unit: String,
        rel_tol_num: u64,
        rel_tol_den: u64,
        abs_tol_num: u64,
        abs_tol_den: u64,
        allow_equivalent_units: bool,
    },
    ConflictPairCheck {
        claim_a: String,
        claim_b: String,
        conflict_attr: String,
        doc_a: String,
        doc_b: String,
        allow_aliases_a: Vec<String>,
        allow_aliases_b: Vec<String>,
    },
}

impl VerifierSpec {
    #[inline]
    pub const fn is_direct_output(&self) -> bool {
        matches!(
            self,
            Self::StrictJsonSchema { .. } | Self::ConstraintBundle { .. }
        )
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct VerifyResult {
    pub outcome_ok: bool,
    pub prm_score: f64,
    pub format_ok: bool,
    pub error_kind: LexqErrorKind,
    pub first_error_step: Option<usize>,
}

impl VerifyResult {
    pub fn to_json_string(&self) -> String {
        let mut out = String::with_capacity(128);
        self.write_json(&mut out);
        out
    }

    pub fn write_json(&self, out: &mut String) {
        out.push_str("{\"outcome_ok\":");
        out.push_str(if self.outcome_ok { "true" } else { "false" });
        let _ = write!(out, ",\"prm_score\":{:.4}", self.prm_score);
        out.push_str(",\"format_ok\":");
        out.push_str(if self.format_ok { "true" } else { "false" });
        out.push_str(",\"error_kind\":");
        write_json_str(out, self.error_kind.as_str());
        out.push_str(",\"first_error_step\":");
        match self.first_error_step {
            Some(idx) => {
                let _ = write!(out, "{idx}");
            }
            None => out.push_str("null"),
        }
        out.push('}');
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct StepScore {
    pub step_index: usize,
    pub soundness: f64,
    pub progress: f64,
    pub bridgeability: f64,
    pub error_kind: LexqErrorKind,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PrmResult {
    pub first_error_step: Option<usize>,
    pub overall_score: f64,
    pub steps: Vec<StepScore>,
}

impl PrmResult {
    pub fn to_json_string(&self) -> String {
        let mut out = String::with_capacity(256);
        out.push_str("{\"first_error_step\":");
        match self.first_error_step {
            Some(idx) => {
                let _ = write!(out, "{idx}");
            }
            None => out.push_str("null"),
        }
        let _ = write!(out, ",\"overall_score\":{:.4},\"steps\":[", self.overall_score);
        for (i, s) in self.steps.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"step_index\":{},\"soundness\":{:.4},\"progress\":{:.4},\"bridgeability\":{:.4},\"error_kind\":",
                s.step_index, s.soundness, s.progress, s.bridgeability
            );
            write_json_str(&mut out, s.error_kind.as_str());
            out.push('}');
        }
        out.push_str("]}");
        out
    }
}

impl VerifierSpec {
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let val = parse_json_bytes(bytes)?;
        Self::from_json_val(&val)
    }

    pub fn from_json_val(val: &JsonVal) -> Result<Self, &'static str> {
        let kind = val
            .get("kind")
            .and_then(|v| v.as_str())
            .ok_or("missing VerifierSpec kind")?;
        match kind {
            "ExactLabel" => Ok(Self::ExactLabel {
                expected: req_str(val, "expected")?,
                allowed_labels: opt_str_vec(val, "allowed_labels")?,
                case_sensitive: opt_bool(val, "case_sensitive", false),
            }),
            "ExactIntOrYear" => Ok(Self::ExactIntOrYear {
                expected: req_i64(val, "expected")?,
                allow_year_suffix: opt_bool(val, "allow_year_suffix", true),
                min_val: opt_i64(val, "min_val"),
                max_val: opt_i64(val, "max_val"),
            }),
            "ExactEntityAlias" => Ok(Self::ExactEntityAlias {
                canonical: req_str(val, "canonical")?,
                aliases: opt_str_vec(val, "aliases")?,
                case_sensitive: opt_bool(val, "case_sensitive", false),
            }),
            "OrderedList" => Ok(Self::OrderedList {
                expected: req_str_vec(val, "expected")?,
                allow_alias_per_slot: opt_str_vec_vec(val, "allow_alias_per_slot")?,
                require_strict_order: opt_bool(val, "require_strict_order", true),
            }),
            "KeyValueMap" => Ok(Self::KeyValueMap {
                expected: req_str_map(val, "expected")?,
                aliases: opt_str_vec_map(val, "aliases")?,
                require_all_keys: opt_bool(val, "require_all_keys", true),
            }),
            "NliWithSpan" => Ok(Self::NliWithSpan {
                label: NliLabel::parse_wire(&req_str(val, "label")?).ok_or("invalid NliLabel")?,
                passage: req_str(val, "passage")?,
                gold_spans: opt_str_vec(val, "gold_spans")?,
                max_span_chars: opt_usize(val, "max_span_chars", 220),
                max_passage_ratio: opt_f64(val, "max_passage_ratio", 0.45),
                forbidden_leak_terms: opt_str_vec(val, "forbidden_leak_terms")?,
            }),
            "AbstentionCheck" => Ok(Self::AbstentionCheck {
                should_abstain: val
                    .get("should_abstain")
                    .and_then(|v| v.as_bool())
                    .ok_or("missing should_abstain")?,
                expected_answer: opt_str(val, "expected_answer"),
                aliases: opt_str_vec(val, "aliases")?,
                abstention_phrases: opt_str_vec(val, "abstention_phrases")?,
                passage: opt_str(val, "passage").unwrap_or_default(),
                forbidden_leak_terms: opt_str_vec(val, "forbidden_leak_terms")?,
            }),
            "StrictJsonSchema" => {
                let req_keys_arr = val
                    .get("required_keys")
                    .and_then(|v| v.as_array())
                    .ok_or("missing required_keys")?;
                let mut required_keys = Vec::with_capacity(req_keys_arr.len());
                for item in req_keys_arr {
                    let name = req_str(item, "name")?;
                    let ty_s = req_str(item, "ty")?;
                    let ty = JsonFieldType::parse(&ty_s).ok_or("invalid JsonFieldType")?;
                    let min = opt_i64(item, "min");
                    let max = opt_i64(item, "max");
                    let enum_vals = item.get("enum_vals").and_then(|v| match v {
                        JsonVal::Null => None,
                        JsonVal::Array(a) => Some(
                            a.iter()
                                .filter_map(|x| x.as_str().map(str::to_owned))
                                .collect::<Vec<_>>(),
                        ),
                        _ => None,
                    });
                    required_keys.push(JsonFieldSpec {
                        name,
                        ty,
                        min,
                        max,
                        enum_vals,
                    });
                }
                let exact_values = match val.get("exact_values") {
                    None | Some(JsonVal::Null) => None,
                    Some(JsonVal::Object(entries)) => {
                        let mut map = BTreeMap::new();
                        for (k, ev) in entries {
                            map.insert(k.clone(), parse_expected_val(ev)?);
                        }
                        Some(map)
                    }
                    _ => return Err("invalid exact_values"),
                };
                Ok(Self::StrictJsonSchema {
                    required_keys,
                    allow_extra_keys: opt_bool(val, "allow_extra_keys", false),
                    exact_values,
                    require_sorted_keys: opt_bool(val, "require_sorted_keys", false),
                })
            }
            "ConstraintBundle" => {
                let ending_punct = opt_str(val, "ending_punct")
                    .and_then(|s| s.chars().next());
                Ok(Self::ConstraintBundle {
                    min_words: opt_usize_opt(val, "min_words"),
                    max_words: opt_usize_opt(val, "max_words"),
                    exact_sentences: opt_usize_opt(val, "exact_sentences"),
                    min_sentences: opt_usize_opt(val, "min_sentences"),
                    max_sentences: opt_usize_opt(val, "max_sentences"),
                    exact_items: opt_usize_opt(val, "exact_items"),
                    must_include: opt_str_vec(val, "must_include")?,
                    must_exclude: opt_str_vec(val, "must_exclude")?,
                    require_acrostic: opt_str(val, "require_acrostic"),
                    require_sorted: opt_bool(val, "require_sorted", false),
                    ending_punct,
                    forbid_markdown_bullets: opt_bool(val, "forbid_markdown_bullets", false),
                })
            }
            "ExactQty" => {
                let expected_num = parse_i128_field(val, "expected_num")?;
                let expected_den = parse_u128_field(val, "expected_den")?;
                Ok(Self::ExactQty {
                    expected_num,
                    expected_den,
                    unit: req_str(val, "unit")?,
                    rel_tol_num: opt_tol_num(val, "rel_tol_num", 0)?,
                    rel_tol_den: opt_tol_den(val, "rel_tol_den", 1)?,
                    abs_tol_num: opt_tol_num(val, "abs_tol_num", 0)?,
                    abs_tol_den: opt_tol_den(val, "abs_tol_den", 1)?,
                    allow_equivalent_units: opt_bool(val, "allow_equivalent_units", true),
                })
            }
            "ConflictPairCheck" => Ok(Self::ConflictPairCheck {
                claim_a: req_str(val, "claim_a")?,
                claim_b: req_str(val, "claim_b")?,
                conflict_attr: req_str(val, "conflict_attr")?,
                doc_a: req_str(val, "doc_a")?,
                doc_b: req_str(val, "doc_b")?,
                allow_aliases_a: opt_str_vec(val, "allow_aliases_a")?,
                allow_aliases_b: opt_str_vec(val, "allow_aliases_b")?,
            }),
            _ => Err("unknown VerifierSpec kind"),
        }
    }

    pub fn write_json(&self, out: &mut String) {
        out.push('{');
        match self {
            Self::ExactLabel {
                expected,
                allowed_labels,
                case_sensitive,
            } => {
                out.push_str("\"kind\":\"ExactLabel\",\"expected\":");
                write_json_str(out, expected);
                out.push_str(",\"allowed_labels\":");
                write_str_slice(out, allowed_labels);
                let _ = write!(out, ",\"case_sensitive\":{case_sensitive}");
            }
            Self::ExactIntOrYear {
                expected,
                allow_year_suffix,
                min_val,
                max_val,
            } => {
                let _ = write!(
                    out,
                    "\"kind\":\"ExactIntOrYear\",\"expected\":{expected},\"allow_year_suffix\":{allow_year_suffix},\"min_val\":"
                );
                write_opt_i64(out, *min_val);
                out.push_str(",\"max_val\":");
                write_opt_i64(out, *max_val);
            }
            Self::ExactEntityAlias {
                canonical,
                aliases,
                case_sensitive,
            } => {
                out.push_str("\"kind\":\"ExactEntityAlias\",\"canonical\":");
                write_json_str(out, canonical);
                out.push_str(",\"aliases\":");
                write_str_slice(out, aliases);
                let _ = write!(out, ",\"case_sensitive\":{case_sensitive}");
            }
            Self::OrderedList {
                expected,
                allow_alias_per_slot,
                require_strict_order,
            } => {
                out.push_str("\"kind\":\"OrderedList\",\"expected\":");
                write_str_slice(out, expected);
                out.push_str(",\"allow_alias_per_slot\":[");
                for (i, slot) in allow_alias_per_slot.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_str_slice(out, slot);
                }
                let _ = write!(out, "],\"require_strict_order\":{require_strict_order}");
            }
            Self::KeyValueMap {
                expected,
                aliases,
                require_all_keys,
            } => {
                out.push_str("\"kind\":\"KeyValueMap\",\"expected\":{");
                for (i, (k, v)) in expected.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_json_str(out, k);
                    out.push(':');
                    write_json_str(out, v);
                }
                out.push_str("},\"aliases\":{");
                for (i, (k, v)) in aliases.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_json_str(out, k);
                    out.push(':');
                    write_str_slice(out, v);
                }
                let _ = write!(out, "}},\"require_all_keys\":{require_all_keys}");
            }
            Self::NliWithSpan {
                label,
                passage,
                gold_spans,
                max_span_chars,
                max_passage_ratio,
                forbidden_leak_terms,
            } => {
                out.push_str("\"kind\":\"NliWithSpan\",\"label\":");
                write_json_str(out, label.as_wire());
                out.push_str(",\"passage\":");
                write_json_str(out, passage);
                out.push_str(",\"gold_spans\":");
                write_str_slice(out, gold_spans);
                let _ = write!(
                    out,
                    ",\"max_span_chars\":{max_span_chars},\"max_passage_ratio\":{max_passage_ratio:.4},\"forbidden_leak_terms\":"
                );
                write_str_slice(out, forbidden_leak_terms);
            }
            Self::AbstentionCheck {
                should_abstain,
                expected_answer,
                aliases,
                abstention_phrases,
                passage,
                forbidden_leak_terms,
            } => {
                let _ = write!(
                    out,
                    "\"kind\":\"AbstentionCheck\",\"should_abstain\":{should_abstain},\"expected_answer\":"
                );
                match expected_answer {
                    Some(s) => write_json_str(out, s),
                    None => out.push_str("null"),
                }
                out.push_str(",\"aliases\":");
                write_str_slice(out, aliases);
                out.push_str(",\"abstention_phrases\":");
                write_str_slice(out, abstention_phrases);
                out.push_str(",\"passage\":");
                write_json_str(out, passage);
                out.push_str(",\"forbidden_leak_terms\":");
                write_str_slice(out, forbidden_leak_terms);
            }
            Self::StrictJsonSchema {
                required_keys,
                allow_extra_keys,
                exact_values,
                require_sorted_keys,
            } => {
                out.push_str("\"kind\":\"StrictJsonSchema\",\"required_keys\":[");
                for (i, f) in required_keys.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str("{\"name\":");
                    write_json_str(out, &f.name);
                    out.push_str(",\"ty\":");
                    write_json_str(out, f.ty.as_str());
                    out.push_str(",\"min\":");
                    write_opt_i64(out, f.min);
                    out.push_str(",\"max\":");
                    write_opt_i64(out, f.max);
                    out.push_str(",\"enum_vals\":");
                    match &f.enum_vals {
                        Some(v) => write_str_slice(out, v),
                        None => out.push_str("null"),
                    }
                    out.push('}');
                }
                let _ = write!(
                    out,
                    "],\"allow_extra_keys\":{allow_extra_keys},\"require_sorted_keys\":{require_sorted_keys},\"exact_values\":"
                );
                match exact_values {
                    None => out.push_str("null"),
                    Some(map) => {
                        out.push('{');
                        for (i, (k, ev)) in map.iter().enumerate() {
                            if i > 0 {
                                out.push(',');
                            }
                            write_json_str(out, k);
                            out.push(':');
                            write_expected_val(out, ev);
                        }
                        out.push('}');
                    }
                }
            }
            Self::ConstraintBundle {
                min_words,
                max_words,
                exact_sentences,
                min_sentences,
                max_sentences,
                exact_items,
                must_include,
                must_exclude,
                require_acrostic,
                require_sorted,
                ending_punct,
                forbid_markdown_bullets,
            } => {
                out.push_str("\"kind\":\"ConstraintBundle\",\"min_words\":");
                write_opt_usize(out, *min_words);
                out.push_str(",\"max_words\":");
                write_opt_usize(out, *max_words);
                out.push_str(",\"exact_sentences\":");
                write_opt_usize(out, *exact_sentences);
                out.push_str(",\"min_sentences\":");
                write_opt_usize(out, *min_sentences);
                out.push_str(",\"max_sentences\":");
                write_opt_usize(out, *max_sentences);
                out.push_str(",\"exact_items\":");
                write_opt_usize(out, *exact_items);
                out.push_str(",\"must_include\":");
                write_str_slice(out, must_include);
                out.push_str(",\"must_exclude\":");
                write_str_slice(out, must_exclude);
                out.push_str(",\"require_acrostic\":");
                match require_acrostic {
                    Some(s) => write_json_str(out, s),
                    None => out.push_str("null"),
                }
                let _ = write!(
                    out,
                    ",\"require_sorted\":{require_sorted},\"forbid_markdown_bullets\":{forbid_markdown_bullets},\"ending_punct\":"
                );
                match ending_punct {
                    Some(c) => {
                        let mut buf = [0u8; 4];
                        let s = c.encode_utf8(&mut buf);
                        write_json_str(out, s);
                    }
                    None => out.push_str("null"),
                }
            }
            Self::ExactQty {
                expected_num,
                expected_den,
                unit,
                rel_tol_num,
                rel_tol_den,
                abs_tol_num,
                abs_tol_den,
                allow_equivalent_units,
            } => {
                out.push_str("\"kind\":\"ExactQty\",\"expected_num\":");
                if let Ok(n) = i64::try_from(*expected_num) {
                    let _ = write!(out, "{n}");
                } else {
                    write_json_str(out, &expected_num.to_string());
                }
                out.push_str(",\"expected_den\":");
                if let Ok(d) = i64::try_from(*expected_den) {
                    let _ = write!(out, "{d}");
                } else {
                    write_json_str(out, &expected_den.to_string());
                }
                out.push_str(",\"unit\":");
                write_json_str(out, unit);
                let _ = write!(
                    out,
                    ",\"rel_tol_num\":{rel_tol_num},\"rel_tol_den\":{rel_tol_den},\"abs_tol_num\":{abs_tol_num},\"abs_tol_den\":{abs_tol_den},\"allow_equivalent_units\":{allow_equivalent_units}"
                );
            }
            Self::ConflictPairCheck {
                claim_a,
                claim_b,
                conflict_attr,
                doc_a,
                doc_b,
                allow_aliases_a,
                allow_aliases_b,
            } => {
                out.push_str("\"kind\":\"ConflictPairCheck\",\"claim_a\":");
                write_json_str(out, claim_a);
                out.push_str(",\"claim_b\":");
                write_json_str(out, claim_b);
                out.push_str(",\"conflict_attr\":");
                write_json_str(out, conflict_attr);
                out.push_str(",\"doc_a\":");
                write_json_str(out, doc_a);
                out.push_str(",\"doc_b\":");
                write_json_str(out, doc_b);
                out.push_str(",\"allow_aliases_a\":");
                write_str_slice(out, allow_aliases_a);
                out.push_str(",\"allow_aliases_b\":");
                write_str_slice(out, allow_aliases_b);
            }
        }
        out.push('}');
    }

    pub fn to_json_string(&self) -> String {
        let mut out = String::with_capacity(256);
        self.write_json(&mut out);
        out
    }
}

fn write_str_slice(out: &mut String, items: &[String]) {
    out.push('[');
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_json_str(out, item);
    }
    out.push(']');
}

fn write_opt_i64(out: &mut String, v: Option<i64>) {
    match v {
        Some(n) => {
            let _ = write!(out, "{n}");
        }
        None => out.push_str("null"),
    }
}

fn write_opt_usize(out: &mut String, v: Option<usize>) {
    match v {
        Some(n) => {
            let _ = write!(out, "{n}");
        }
        None => out.push_str("null"),
    }
}

fn write_expected_val(out: &mut String, ev: &JsonExpectedVal) {
    out.push_str("{\"ty\":");
    match ev {
        JsonExpectedVal::Str(s) => {
            write_json_str(out, "Str");
            out.push_str(",\"val\":");
            write_json_str(out, s);
        }
        JsonExpectedVal::Int(n) => {
            write_json_str(out, "Int");
            let _ = write!(out, ",\"val\":{n}");
        }
        JsonExpectedVal::Bool(b) => {
            write_json_str(out, "Bool");
            let _ = write!(out, ",\"val\":{b}");
        }
        JsonExpectedVal::ArrayStr(v) => {
            write_json_str(out, "ArrayStr");
            out.push_str(",\"val\":");
            write_str_slice(out, v);
        }
        JsonExpectedVal::ArrayInt(v) => {
            write_json_str(out, "ArrayInt");
            out.push_str(",\"val\":[");
            for (i, n) in v.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{n}");
            }
            out.push(']');
        }
    }
    out.push('}');
}

fn parse_expected_val(v: &JsonVal) -> Result<JsonExpectedVal, &'static str> {
    let ty = req_str(v, "ty")?;
    let val = v.get("val").ok_or("missing exact_values val")?;
    match ty.as_str() {
        "Str" => Ok(JsonExpectedVal::Str(
            val.as_str().ok_or("expected Str")?.to_owned(),
        )),
        "Int" => Ok(JsonExpectedVal::Int(val.as_i64().ok_or("expected Int")?)),
        "Bool" => Ok(JsonExpectedVal::Bool(val.as_bool().ok_or("expected Bool")?)),
        "ArrayStr" => {
            let arr = val.as_array().ok_or("expected ArrayStr")?;
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                out.push(item.as_str().ok_or("expected Str in ArrayStr")?.to_owned());
            }
            Ok(JsonExpectedVal::ArrayStr(out))
        }
        "ArrayInt" => {
            let arr = val.as_array().ok_or("expected ArrayInt")?;
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                out.push(item.as_i64().ok_or("expected Int in ArrayInt")?);
            }
            Ok(JsonExpectedVal::ArrayInt(out))
        }
        _ => Err("invalid JsonExpectedVal ty"),
    }
}

fn req_str(val: &JsonVal, key: &str) -> Result<String, &'static str> {
    val.get(key)
        .and_then(|v| v.as_str())
        .map(str::to_owned)
        .ok_or("missing string field")
}

fn opt_str(val: &JsonVal, key: &str) -> Option<String> {
    val.get(key).and_then(|v| match v {
        JsonVal::Null => None,
        JsonVal::Str(s) => Some(s.clone()),
        _ => None,
    })
}

fn req_i64(val: &JsonVal, key: &str) -> Result<i64, &'static str> {
    val.get(key).and_then(|v| v.as_i64()).ok_or("missing i64 field")
}

fn opt_i64(val: &JsonVal, key: &str) -> Option<i64> {
    val.get(key).and_then(|v| match v {
        JsonVal::Null => None,
        _ => v.as_i64(),
    })
}

fn opt_tol_num(val: &JsonVal, key: &str, default: u64) -> Result<u64, &'static str> {
    match val.get(key) {
        None | Some(JsonVal::Null) => Ok(default),
        Some(v) => {
            let n = v.as_i64().ok_or("invalid ExactQty tolerance numerator")?;
            if n < 0 {
                return Err("negative ExactQty tolerance numerator");
            }
            Ok(n as u64)
        }
    }
}

fn opt_tol_den(val: &JsonVal, key: &str, default: u64) -> Result<u64, &'static str> {
    match val.get(key) {
        None | Some(JsonVal::Null) => Ok(default),
        Some(v) => {
            let n = v.as_i64().ok_or("invalid ExactQty tolerance denominator")?;
            if n < 1 {
                return Err("non-positive ExactQty tolerance denominator");
            }
            Ok(n as u64)
        }
    }
}

fn opt_usize(val: &JsonVal, key: &str, default: usize) -> usize {
    opt_usize_opt(val, key).unwrap_or(default)
}

fn opt_usize_opt(val: &JsonVal, key: &str) -> Option<usize> {
    opt_i64(val, key).and_then(|n| usize::try_from(n).ok())
}

fn opt_bool(val: &JsonVal, key: &str, default: bool) -> bool {
    val.get(key).and_then(|v| v.as_bool()).unwrap_or(default)
}

fn opt_f64(val: &JsonVal, key: &str, default: f64) -> f64 {
    val.get(key).and_then(|v| v.as_f64()).unwrap_or(default)
}

fn opt_str_vec(val: &JsonVal, key: &str) -> Result<Vec<String>, &'static str> {
    match val.get(key) {
        None | Some(JsonVal::Null) => Ok(Vec::new()),
        Some(JsonVal::Array(a)) => {
            let mut out = Vec::with_capacity(a.len());
            for item in a {
                out.push(item.as_str().ok_or("expected string element")?.to_owned());
            }
            Ok(out)
        }
        _ => Err("expected array of strings"),
    }
}

fn req_str_vec(val: &JsonVal, key: &str) -> Result<Vec<String>, &'static str> {
    let arr = val
        .get(key)
        .and_then(|v| v.as_array())
        .ok_or("missing string array")?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(item.as_str().ok_or("expected string element")?.to_owned());
    }
    Ok(out)
}

fn opt_str_vec_vec(val: &JsonVal, key: &str) -> Result<Vec<Vec<String>>, &'static str> {
    match val.get(key) {
        None | Some(JsonVal::Null) => Ok(Vec::new()),
        Some(JsonVal::Array(a)) => {
            let mut out = Vec::with_capacity(a.len());
            for sub in a {
                let arr = sub.as_array().ok_or("expected nested array")?;
                let mut inner = Vec::with_capacity(arr.len());
                for item in arr {
                    inner.push(item.as_str().ok_or("expected string element")?.to_owned());
                }
                out.push(inner);
            }
            Ok(out)
        }
        _ => Err("expected nested string array"),
    }
}

fn req_str_map(val: &JsonVal, key: &str) -> Result<BTreeMap<String, String>, &'static str> {
    let obj = val
        .get(key)
        .and_then(|v| v.as_object())
        .ok_or("missing object field")?;
    let mut map = BTreeMap::new();
    for (k, v) in obj {
        map.insert(k.clone(), v.as_str().ok_or("expected string map value")?.to_owned());
    }
    Ok(map)
}

fn opt_str_vec_map(
    val: &JsonVal,
    key: &str,
) -> Result<BTreeMap<String, Vec<String>>, &'static str> {
    match val.get(key) {
        None | Some(JsonVal::Null) => Ok(BTreeMap::new()),
        Some(JsonVal::Object(entries)) => {
            let mut map = BTreeMap::new();
            for (k, v) in entries {
                let arr = v.as_array().ok_or("expected array value in aliases map")?;
                let mut vec = Vec::with_capacity(arr.len());
                for item in arr {
                    vec.push(item.as_str().ok_or("expected string")?.to_owned());
                }
                map.insert(k.clone(), vec);
            }
            Ok(map)
        }
        _ => Err("expected object for aliases map"),
    }
}

fn parse_i128_field(val: &JsonVal, key: &str) -> Result<i128, &'static str> {
    let v = val.get(key).ok_or("missing i128 field")?;
    match v {
        JsonVal::Int(n) => Ok(*n as i128),
        JsonVal::Str(s) => s.trim().parse::<i128>().map_err(|_| "invalid i128 string"),
        _ => Err("invalid i128 field"),
    }
}

fn parse_u128_field(val: &JsonVal, key: &str) -> Result<u128, &'static str> {
    let v = val.get(key).ok_or("missing u128 field")?;
    match v {
        JsonVal::Int(n) if *n > 0 => Ok(*n as u128),
        JsonVal::Str(s) => s
            .trim()
            .parse::<u128>()
            .ok()
            .filter(|&d| d > 0)
            .ok_or("invalid u128 string"),
        _ => Err("invalid u128 field"),
    }
}

use core::fmt::Write as _;

use lexq_core::{
    AnswerStyle, DifficultyTier, Domain, FamilyId, OutputFormat, Pillar, TraceStyle, approx_tokens,
};
use lexq_verify::{VerifierSpec, write_json_str};

#[derive(Debug, Clone)]
pub struct SyntheticSample {
    pub id: u64,
    pub pillar: Pillar,
    pub domain: Domain,
    pub family: FamilyId,
    pub difficulty_tier: DifficultyTier,
    pub style: TraceStyle,
    pub template_id: u16,
    pub answer_style: AnswerStyle,
    pub approx_tokens: u64,
    pub rule_tags: Vec<&'static str>,
    pub prompt: String,
    pub response: String,
    pub steps: Vec<String>,
    pub final_answer: String,
    pub verifier_spec: VerifierSpec,
    pub verified: bool,
}

impl SyntheticSample {
    pub fn recompute_approx_tokens(&mut self) {
        self.approx_tokens = approx_tokens(&self.prompt) + approx_tokens(&self.response);
    }

    pub fn to_jsonl_line(&self) -> String {
        let mut out = String::with_capacity(self.prompt.len() + self.response.len() + 384);
        self.write_jsonl(&mut out);
        out
    }

    pub fn write_jsonl(&self, out: &mut String) {
        let _ = write!(out, "{{\"id\":{},\"pillar\":", self.id);
        write_json_str(out, self.pillar.as_wire());
        out.push_str(",\"domain\":");
        write_json_str(out, self.domain.as_str());
        out.push_str(",\"family\":");
        write_json_str(out, self.family.as_str());
        let _ = write!(
            out,
            ",\"difficulty_tier\":{},\"style\":",
            self.difficulty_tier.as_u8()
        );
        write_json_str(out, self.style.as_str());
        let _ = write!(out, ",\"template_id\":{},\"answer_style\":", self.template_id);
        write_json_str(out, self.answer_style.as_str());
        let _ = write!(out, ",\"approx_tokens\":{},\"rule_tags\":[", self.approx_tokens);
        for (i, tag) in self.rule_tags.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_json_str(out, tag);
        }
        out.push_str("],\"prompt\":");
        write_json_str(out, &self.prompt);
        out.push_str(",\"response\":");
        write_json_str(out, &self.response);
        out.push_str(",\"steps\":[");
        for (i, step) in self.steps.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_json_str(out, step);
        }
        out.push_str("],\"final_answer\":");
        write_json_str(out, &self.final_answer);
        out.push_str(",\"verifier_spec\":");
        self.verifier_spec.write_json(out);
        let _ = write!(out, ",\"verified\":{}}}", self.verified);
    }
}

pub fn format_sample(sample: &SyntheticSample, format: OutputFormat) -> String {
    match format {
        OutputFormat::Textbook => {
            if sample.rule_tags.contains(&"pretrain_prose") && sample.steps.is_empty() {
                return sample.response.clone();
            }
            let (q_hdr, a_hdr) = match sample.id % 6 {
                0 => ("Problem:", "Solution:"),
                1 => ("Example.", "Derivation:"),
                2 => ("Exercise:", "Steps:"),
                3 => ("Worked Example:", "Reasoning:"),
                4 => ("Study Problem:", "Proof:"),
                _ => ("Practice Task:", "Work:"),
            };
            format!("{q_hdr}\n{}\n\n{a_hdr}\n{}", sample.prompt, sample.response)
        }
        OutputFormat::ChatMl => {
            format!(
                "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n{}<|im_end|>",
                sample.prompt, sample.response
            )
        }
        OutputFormat::Jsonl => sample.to_jsonl_line(),
    }
}

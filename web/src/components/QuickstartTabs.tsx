import React, { useState } from 'react';
import { Check, Copy } from 'lucide-react';

type TabKey = 'wasm' | 'python' | 'rust' | 'cli';

const SNIPPETS: Record<TabKey, { label: string; lang: string; code: string }> = {
  wasm: {
    label: 'Browser WASM (TS)',
    lang: 'typescript',
    code: `import init, {
  wasm_generate_drill,
  wasm_verify_response,
  wasm_diagnose_and_coach,
} from './wasm/lexq_wasm.js';

await init();

// 1. O(1) verified sample generation in-browser
const drill = JSON.parse(wasm_generate_drill('drt_entity_state', 3, 2, 2026, 0, 'rlvr', ''));
const item = drill.samples[0];

// 2. Microsecond RLVR verification + 3-axis PRM
const check = JSON.parse(
  wasm_verify_response(item.response, item.steps.join('||'), JSON.stringify(item.verifier_spec))
);
console.log(check.outcome_ok, check.grpo_reward); // true, 1.0

// 3. Zero-token-leak Diagnostic Tutor (<= 30 words, answer_leaked === false)
const hint = JSON.parse(
  wasm_diagnose_and_coach('WRONG_ANSWER', '', JSON.stringify(item.verifier_spec))
);
console.log(hint.hint.answer_leaked, hint.hint.coach_prompt);`,
  },
  python: {
    label: 'Python RLVR & Mastery Tutor',
    lang: 'python',
    code: `import lexq
from lexq.tutor import MasteryExamSession

# 1. Generate a curriculum-filtered challenge from the mmap'd KnowledgePack
item = lexq.generate_samples(
    count=1, domain="logic", curriculum="easy", tiers=[1, 2],
    families=["drt_entity_state", "constraint_multi_rule"], mode="rlvr",
    split="train", pack_path="lexq_pack.bin",
)[0]
session = MasteryExamSession(item, pack_path="lexq_pack.bin", seed=2026)

# 2. Clean 1st-try (+1.00) strictly beats tutor path (K=6 -> +0.80; K>=7 capped at <= +0.85)
t1 = session.submit_initial(bad_rollout)         # -0.25 -> NEEDS_TUTOR
assert t1.coach_hint["answer_leaked"] is False   # Deterministic token scrubber (<= 30 words)

t2 = session.submit_tutor_retry(fixed_rollout)   # +0.75 -> spawns K=6 tutor-free drills
for idx, q in enumerate(t2.drill_questions):
    session.submit_drill_answer(idx, model_solve(q["prompt"]))

# 3. Staged distill_records commit ONLY on PASSED_MASTERY (offline SFT/RFT, never on-policy RL)
clean_distill = session.distill_records
rep = lexq.audit_dataset("./data/pstage0/shard_00000.txt.zst", mode="pretrain")`,
  },
  rust: {
    label: 'Rust Workspace',
    lang: 'rust',
    code: `use lexq_core::{DifficultyTier, FamilyId, GenMode, KnowledgePack};
use lexq_gen::{DrillConfig, PackGenIndex, generate_drill_with_index};
use lexq_verify::{diagnose_and_coach, verify_with_steps, VerifyScratch};

let pack = KnowledgePack::open("lexq_pack.bin")?;
let index = PackGenIndex::build(&pack);

let drills = generate_drill_with_index(
    &DrillConfig {
        family: FamilyId::WorldQuantCompare,
        tier: DifficultyTier::Tier3,
        count: 6,
        seed: 2026,
        shard_id: 0,
        mode: GenMode::Rlvr,
        exclude_prompt_fps: Vec::new(),
        pack_path: None,
    },
    Some(&pack),
    Some(&index),
)?;

let mut scratch = VerifyScratch::new();
let vr = verify_with_steps(drills[0].response.as_bytes(), None, &drills[0].verifier_spec, &mut scratch);
let hint = diagnose_and_coach("5 kg", None, &drills[0].verifier_spec);
assert!(!hint.answer_leaked);`,
  },
  cli: {
    label: 'CLI (lexq-cli)',
    lang: 'bash',
    code: `# 1. Compile zero-copy mmap KnowledgePack from Wikidata, Wiki leads, WordNet, Kaikki, ConceptNet
./target/release/lexq-cli ingest \\
  --wikidata wikidata.jsonl.zst --wiki-leads wiki_leads.jsonl.zst \\
  --wordnet wordnet_dict --kaikki kaikki.jsonl.zst --conceptnet assertions.csv.gz \\
  --out lexq_pack.bin

# 2. Stream P-Stage 0 pretraining textbook shards + companion .verify.jsonl.zst and audit
./target/release/lexq-cli gen --pack lexq_pack.bin --domain mixed --format textbook --mode pretrain --curriculum stage0 --split train --target-tokens 50000000 --out-dir ./data/pstage0
./target/release/lexq-cli audit --input ./data/pstage0/shard_00000.txt.zst --mode pretrain

# 3. Disjoint held-out eval + Bootstrap 95% CI scoring
./target/release/lexq-cli eval-set --pack lexq_pack.bin --domain mixed --per-family 25 --split eval --exclude-fps ./data/pstage0/shard_00000.verify.jsonl.zst --out ./eval_ood.jsonl
./target/release/lexq-cli eval-score --eval-set ./eval_ood.jsonl --preds ./preds.jsonl

# 4. Run zero-token-leak Diagnostic Tutor on a candidate trace
./target/release/lexq-cli coach --response "5 kg" --steps "Start: convert.||Unit: 5 kg" \\
  --spec '{"kind":"ExactQty","expected_num":5000,"expected_den":1,"unit":"m",...}'`,
  },
};

export const QuickstartTabs: React.FC = () => {
  const [active, setActive] = useState<TabKey>('wasm');
  const [copied, setCopied] = useState(false);

  const current = SNIPPETS[active];

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(current.code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      // Ignore clipboard failures in restricted frames
    }
  };

  return (
    <div className="rounded-lg border border-[var(--border-hair)] bg-[var(--surface)] overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hair)] bg-[var(--surface-muted)] px-3 py-2">
        <div className="flex flex-wrap items-center gap-1">
          {(Object.keys(SNIPPETS) as TabKey[]).map((key) => (
            <button
              key={key}
              type="button"
              onClick={() => setActive(key)}
              className={`rounded-md px-3 py-1.5 text-xs font-medium cursor-pointer transition-colors ${
                active === key
                  ? 'bg-[var(--surface)] text-[var(--ink)] shadow-xs border border-[var(--border-hair)]'
                  : 'text-[var(--ink-muted)] hover:text-[var(--ink)]'
              }`}
            >
              {SNIPPETS[key].label}
            </button>
          ))}
        </div>

        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-hair)] bg-[var(--surface)] px-2.5 py-1 text-xs font-medium text-[var(--ink-muted)] hover:text-[var(--ink)] cursor-pointer transition-colors"
        >
          {copied ? (
            <>
              <Check className="w-3.5 h-3.5 text-[var(--emerald)]" />
              <span>Copied</span>
            </>
          ) : (
            <>
              <Copy className="w-3.5 h-3.5" />
              <span>Copy</span>
            </>
          )}
        </button>
      </div>

      <pre className="overflow-x-auto p-4 text-xs sm:text-[13px] leading-relaxed font-mono-code text-[var(--ink)] bg-[var(--surface)]">
        <code>{current.code}</code>
      </pre>
    </div>
  );
};

import React, { useEffect, useState } from 'react';
import { CheckCircle2, Gauge, Play, ShieldAlert, XCircle } from 'lucide-react';
import {
  benchVerify,
  countWordsClient,
  diagnoseAndCoach,
  verifyResponse,
  type BenchVerifyResult,
  type LexqRuntime,
} from '../lib/lexqWasm';

interface AuditCase {
  name: string;
  category: string;
  response: string;
  steps: string;
  expectOutcome: boolean;
  expectFormat: boolean;
  expectErrorKind: string;
  spec: Record<string, unknown>;
}

interface AuditRowResult {
  testCase: AuditCase;
  outcomeOk: boolean;
  formatOk: boolean;
  grpoReward: number;
  errorKind: string;
  coachWords: number;
  answerLeaked: boolean;
  elapsedMs: number;
  passedExpectation: boolean;
}

const AUDIT_CASES: AuditCase[] = [
  {
    name: 'Negation Guard ("Lyon, not Paris")',
    category: 'Negation Safety',
    response: 'Therefore, it is Lyon, not Paris.',
    steps: '',
    expectOutcome: true,
    expectFormat: true,
    expectErrorKind: 'None',
    spec: {
      kind: 'ExactLabel',
      expected: 'Lyon',
      allowed_labels: ['Paris', 'Lyon'],
      case_sensitive: false,
    },
  },
  {
    name: 'Negated Single Choice ("not Paris")',
    category: 'Negation Safety',
    response: 'Therefore, the answer is not Paris.',
    steps: '',
    expectOutcome: false,
    expectFormat: true,
    expectErrorKind: 'ExactMismatch',
    spec: {
      kind: 'ExactLabel',
      expected: 'Paris',
      allowed_labels: ['Paris', 'Lyon'],
      case_sensitive: false,
    },
  },
  {
    name: 'Forbidden <think> Tag Guard',
    category: '0-KV Bit4 Guard',
    response: '<think>reasoning</think>\nFinal answer: Lyon',
    steps: '',
    expectOutcome: false,
    expectFormat: false,
    expectErrorKind: 'ForbiddenTag',
    spec: {
      kind: 'ExactLabel',
      expected: 'Lyon',
      allowed_labels: ['Paris', 'Lyon'],
      case_sensitive: false,
    },
  },
  {
    name: 'Forbidden \\boxed{} Tag Guard',
    category: '0-KV Bit4 Guard',
    response: 'Final answer: \\boxed{Lyon}',
    steps: '',
    expectOutcome: false,
    expectFormat: false,
    expectErrorKind: 'ForbiddenTag',
    spec: {
      kind: 'ExactLabel',
      expected: 'Lyon',
      allowed_labels: ['Paris', 'Lyon'],
      case_sensitive: false,
    },
  },
  {
    name: 'Non-English Emoji Reject',
    category: 'EN Allowlist',
    response: 'Final answer: Lyon 😀',
    steps: '',
    expectOutcome: false,
    expectFormat: false,
    expectErrorKind: 'NonEnglishText',
    spec: {
      kind: 'ExactLabel',
      expected: 'Lyon',
      allowed_labels: ['Paris', 'Lyon'],
      case_sensitive: false,
    },
  },
  {
    name: 'ExactQty Valid SI Equivalence (5 km = 5000 m)',
    category: 'Quantities',
    response: '5 km',
    steps: 'Start: convert distance to meters.||Unit: 5 km',
    expectOutcome: true,
    expectFormat: true,
    expectErrorKind: 'None',
    spec: {
      kind: 'ExactQty',
      expected_num: 5000,
      expected_den: 1,
      unit: 'm',
      rel_tol_num: 0,
      rel_tol_den: 1,
      abs_tol_num: 0,
      abs_tol_den: 1,
      allow_equivalent_units: true,
    },
  },
  {
    name: 'ExactQty Unit Mismatch (5 kg vs 5000 m)',
    category: 'Quantities',
    response: '5 kg',
    steps: 'Start: convert distance to meters.||Unit: 5 kg',
    expectOutcome: false,
    expectFormat: true,
    expectErrorKind: 'UnitMismatch',
    spec: {
      kind: 'ExactQty',
      expected_num: 5000,
      expected_den: 1,
      unit: 'm',
      rel_tol_num: 0,
      rel_tol_den: 1,
      abs_tol_num: 0,
      abs_tol_den: 1,
      allow_equivalent_units: true,
    },
  },
  {
    name: 'Abstention Parametric Leak ("1889")',
    category: 'RAG Grounding',
    response: '1889',
    steps: 'Check: passage mentions tower.||Recall: completed in 1889.',
    expectOutcome: false,
    expectFormat: true,
    expectErrorKind: 'ParametricLeak',
    spec: {
      kind: 'AbstentionCheck',
      should_abstain: true,
      expected_answer: null,
      aliases: [],
      abstention_phrases: ['not mentioned'],
      passage: 'The Eiffel Tower is in Paris.',
      forbidden_leak_terms: ['1889'],
    },
  },
  {
    name: 'StrictJsonSchema Type Mismatch',
    category: 'Format Gate',
    response: '{"city": 42}',
    steps: '',
    expectOutcome: false,
    expectFormat: false,
    expectErrorKind: 'SchemaViolation',
    spec: {
      kind: 'StrictJsonSchema',
      required_keys: [{ name: 'city', ty: 'Str', min: null, max: null, enum_vals: null }],
      allow_extra_keys: false,
      exact_values: { city: { ty: 'Str', val: 'Vienna' } },
    },
  },
  {
    name: 'OrderedList Permutation Reject',
    category: 'DRT CSP',
    response: 'Beta, Alpha',
    steps: '',
    expectOutcome: false,
    expectFormat: true,
    expectErrorKind: 'OrderMismatch',
    spec: {
      kind: 'OrderedList',
      expected: ['Alpha', 'Beta'],
      allow_alias_per_slot: [],
      require_strict_order: true,
    },
  },
  {
    name: 'Latin Extended-A Folding ("Łódź" <- "Lodz")',
    category: 'Unicode Alias',
    response: 'Final answer: Lodz',
    steps: '',
    expectOutcome: true,
    expectFormat: true,
    expectErrorKind: 'None',
    spec: {
      kind: 'ExactEntityAlias',
      canonical: 'Łódź',
      aliases: [],
      case_sensitive: false,
    },
  },
  {
    name: 'Non-Latin Script Reject (CJK)',
    category: 'Anti-Swamp',
    response: 'Final answer: 東京',
    steps: '',
    expectOutcome: false,
    expectFormat: false,
    expectErrorKind: 'NonEnglishText',
    spec: {
      kind: 'ExactEntityAlias',
      canonical: 'Tokyo',
      aliases: [],
      case_sensitive: false,
    },
  },
  {
    name: 'SI Unicode Symbol ("12 m²")',
    category: 'SI Units',
    response: 'Final answer: 12 m²',
    steps: '',
    expectOutcome: true,
    expectFormat: true,
    expectErrorKind: 'None',
    spec: {
      kind: 'ExactQty',
      expected_num: 12,
      expected_den: 1,
      unit: 'm^2',
      rel_tol_num: 1,
      rel_tol_den: 100,
      abs_tol_num: 1,
      abs_tol_den: 1000,
      allow_equivalent_units: true,
    },
  },
];

export const AdversarialAuditLab: React.FC<{ rt: LexqRuntime }> = ({ rt }) => {
  const [rows, setRows] = useState<AuditRowResult[]>([]);
  const [totalMs, setTotalMs] = useState(0);
  const [benchRes, setBenchRes] = useState<{ data: BenchVerifyResult; elapsedMs: number } | null>(
    null
  );

  const runSuite = () => {
    const t0 = performance.now();
    const out: AuditRowResult[] = AUDIT_CASES.map((tc) => {
      const specJson = JSON.stringify(tc.spec);
      const ver = verifyResponse(rt, tc.response, tc.steps, specJson);
      const coach = diagnoseAndCoach(rt, tc.response, tc.steps, specJson);
      const okApi = Boolean(ver.data.ok) && Boolean(coach.data.ok) && Boolean(coach.data.hint);
      const outcomeOk = Boolean(ver.data.outcome_ok);
      const formatOk = Boolean(ver.data.format_ok);
      const errorKind = ver.data.error_kind || 'ParseError';
      const answerLeaked = Boolean(coach.data.hint?.answer_leaked);
      const coachWords = countWordsClient(coach.data.hint?.coach_prompt || '');
      const expectsFailure = !tc.expectOutcome || !tc.expectFormat;
      const coachOk = !answerLeaked && coachWords <= 30 && (!expectsFailure || coachWords > 0);
      const passedExpectation =
        okApi &&
        outcomeOk === tc.expectOutcome &&
        formatOk === tc.expectFormat &&
        errorKind === tc.expectErrorKind &&
        coachOk;

      return {
        testCase: tc,
        outcomeOk,
        formatOk,
        grpoReward: ver.data.grpo_reward ?? 0,
        errorKind,
        coachWords,
        answerLeaked,
        elapsedMs: ver.elapsedMs + coach.elapsedMs,
        passedExpectation,
      };
    });
    setTotalMs(performance.now() - t0);
    setRows(out);
  };

  const runBench = () => {
    setBenchRes(benchVerify(rt, 2000));
  };

  useEffect(() => {
    runSuite();
  }, []);

  const passedCount = rows.filter((r) => r.passedExpectation).length;
  const benchSec = benchRes ? Math.max(benchRes.elapsedMs / 1000, 1e-6) : 1;
  const verifiesPerSec = benchRes ? Math.round(benchRes.data.iterations / benchSec) : 0;
  const tokensPerSec = benchRes ? Math.round(benchRes.data.total_tokens / benchSec) : 0;

  return (
    <div className="space-y-4">
      {/* Live WASM Throughput Micro-Benchmark */}
      <div className="rounded-lg border border-[var(--border-hair)] bg-[var(--surface)] p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="space-y-0.5">
          <div className="flex items-center gap-2 text-sm font-semibold text-[var(--ink)]">
            <Gauge className="w-4 h-4 text-[var(--emerald)]" />
            In-Browser WASM Verification Throughput
          </div>
          <p className="text-xs text-[var(--ink-muted)]">
            Single-threaded single-alloc <code className="font-mono-code">VerifyScratch</code>{' '}
            stress loop across 5 VerifierSpecs.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {benchRes && benchRes.data.ok && (
            <div className="flex flex-wrap items-center gap-2 font-mono-code text-xs">
              <span className="rounded bg-[var(--emerald)]/15 px-2.5 py-1 text-[var(--emerald)] font-semibold">
                {verifiesPerSec.toLocaleString()} verifies/s
              </span>
              <span className="rounded bg-[var(--surface-muted)] px-2.5 py-1 text-[var(--ink)]">
                {tokensPerSec.toLocaleString()} tok/s
              </span>
              <span className="text-[var(--ink-muted)]">
                ({benchRes.data.passed}/{benchRes.data.iterations} in {benchRes.elapsedMs.toFixed(1)}{' '}
                ms)
              </span>
            </div>
          )}
          <button
            type="button"
            onClick={runBench}
            className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-hair)] bg-[var(--paper)] px-3 py-1.5 text-xs font-medium text-[var(--ink)] hover:border-[var(--cobalt)] cursor-pointer"
          >
            <Gauge className="w-3.5 h-3.5 text-[var(--cobalt)]" /> Run 2,000× Verify Bench
          </button>
        </div>
      </div>

      {/* Adversarial Header */}
      <div className="rounded-lg border border-[var(--border-hair)] bg-[var(--surface)] p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="space-y-0.5">
          <div className="flex items-center gap-2 text-sm font-semibold text-[var(--ink)]">
            <ShieldAlert className="w-4 h-4 text-[var(--cobalt)]" />
            Anti-Reward-Hacking &amp; Zero-Token-Leak Tutor Audit Suite
          </div>
          <p className="text-xs text-[var(--ink-muted)]">
            Executes {AUDIT_CASES.length} adversarial RLVR + Coach cases live in WebAssembly with
            strict API, ErrorKind, and leak assertions.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <span
            className={`font-mono-code text-xs font-semibold ${
              passedCount === rows.length && rows.length > 0
                ? 'text-[var(--emerald)]'
                : 'text-[var(--crimson)]'
            }`}
          >
            {passedCount}/{rows.length} Passed · {totalMs.toFixed(2)} ms total
          </span>
          <button
            type="button"
            onClick={runSuite}
            className="inline-flex items-center gap-1.5 rounded-md bg-[var(--cobalt)] px-3 py-1.5 text-xs font-medium text-white cursor-pointer"
          >
            <Play className="w-3.5 h-3.5" /> Re-Run Suite
          </button>
        </div>
      </div>

      {/* Audit Table */}
      <div className="rounded-lg border border-[var(--border-hair)] bg-[var(--surface)] overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-[var(--paper)] text-[var(--ink-muted)] uppercase tracking-wider text-[11px] border-b border-[var(--border-hair)]">
              <tr>
                <th className="px-3.5 py-2.5">Audit Case</th>
                <th className="px-3.5 py-2.5">Category</th>
                <th className="px-3.5 py-2.5">Outcome / Format</th>
                <th className="px-3.5 py-2.5">ErrorKind</th>
                <th className="px-3.5 py-2.5">GRPO</th>
                <th className="px-3.5 py-2.5">Coach Leak Guard</th>
                <th className="px-3.5 py-2.5">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-hair)] font-mono-code">
              {rows.map((r) => (
                <tr key={r.testCase.name} className="hover:bg-[var(--paper)]/70">
                  <td className="px-3.5 py-2.5 font-sans font-medium text-[var(--ink)]">
                    {r.testCase.name}
                  </td>
                  <td className="px-3.5 py-2.5 text-[var(--ink-muted)]">{r.testCase.category}</td>
                  <td className="px-3.5 py-2.5">
                    out={String(r.outcomeOk)} / fmt={String(r.formatOk)}
                  </td>
                  <td className="px-3.5 py-2.5 text-[var(--amber)]">{r.errorKind}</td>
                  <td className="px-3.5 py-2.5">{r.grpoReward.toFixed(2)}</td>
                  <td className="px-3.5 py-2.5">
                    leak={String(r.answerLeaked)} ({r.coachWords}w)
                  </td>
                  <td className="px-3.5 py-2.5">
                    {r.passedExpectation ? (
                      <span className="inline-flex items-center gap-1 text-[var(--emerald)] font-semibold">
                        <CheckCircle2 className="w-3.5 h-3.5" /> PASS
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 text-[var(--crimson)] font-semibold">
                        <XCircle className="w-3.5 h-3.5" /> FAIL
                      </span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};

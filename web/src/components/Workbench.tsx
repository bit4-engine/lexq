import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Cpu,
  GraduationCap,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  XCircle,
} from 'lucide-react';
import {
  countWordsClient,
  diagnoseAndCoach,
  generateDrill,
  loadLexqWasm,
  verifyResponse,
  type DiagnoseCoachResult,
  type LexqRuntime,
  type LexqSample,
  type VerifyResponseResult,
} from '../lib/lexqWasm';

type WorkbenchTab = 'generate' | 'verify' | 'coach';

interface WorkbenchProps {
  wasmGzKib?: string;
}

const VERIFY_PRESETS: {
  label: string;
  tag: string;
  response: string;
  steps: string;
  spec: string;
}[] = [
  {
    label: 'Negation Guard (Not Paris)',
    tag: 'RLVR Pass',
    response: 'Therefore, it is Lyon, not Paris.',
    steps: '',
    spec: JSON.stringify(
      {
        kind: 'ExactLabel',
        expected: 'Lyon',
        allowed_labels: ['Paris', 'Lyon'],
        case_sensitive: false,
      },
      null,
      2
    ),
  },
  {
    label: 'ExactQty Unit Mismatch',
    tag: 'PRM Fail',
    response: '5 kg',
    steps: 'Start: convert distance to meters.||Unit: 5 kg',
    spec: JSON.stringify(
      {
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
      null,
      2
    ),
  },
  {
    label: 'Abstention Parametric Leak',
    tag: 'Leak Guard',
    response: '1889',
    steps: 'Check: passage mentions tower.||Recall: completed in 1889.',
    spec: JSON.stringify(
      {
        kind: 'AbstentionCheck',
        should_abstain: true,
        expected_answer: null,
        aliases: [],
        abstention_phrases: ['not mentioned', 'not stated'],
        passage: 'The Eiffel Tower stands in Paris.',
        forbidden_leak_terms: ['1889'],
      },
      null,
      2
    ),
  },
  {
    label: 'Forbidden <think> Tag',
    tag: 'Bit4 Guard',
    response: '<think>reasoning trace</think>\nFinal answer: Lyon',
    steps: '',
    spec: JSON.stringify(
      {
        kind: 'ExactLabel',
        expected: 'Lyon',
        allowed_labels: ['Paris', 'Lyon'],
        case_sensitive: false,
      },
      null,
      2
    ),
  },
  {
    label: 'StrictJsonSchema Type Trap',
    tag: 'JSON Schema',
    response: '{"city": 42}',
    steps: '',
    spec: JSON.stringify(
      {
        kind: 'StrictJsonSchema',
        required_keys: [{ name: 'city', ty: 'Str', min: null, max: null, enum_vals: null }],
        allow_extra_keys: false,
        exact_values: { city: { ty: 'Str', val: 'Vienna' } },
      },
      null,
      2
    ),
  },
  {
    label: 'NLI Unchecked Span Copy',
    tag: 'Anti-Hack',
    response: 'Supported | Span: Mars has two moons.',
    steps: 'Check: inspect passage text.||Span: Mars has two moons.',
    spec: JSON.stringify(
      {
        kind: 'NliWithSpan',
        label: 'Refuted',
        passage: 'The Nile flows north through Egypt into the Mediterranean Sea.',
        gold_spans: ['The Nile flows north'],
        max_span_chars: 120,
        max_passage_ratio: 0.9,
        forbidden_leak_terms: ['Amazon'],
      },
      null,
      2
    ),
  },
];

export const Workbench: React.FC<WorkbenchProps> = ({ wasmGzKib }) => {
  const [rt, setRt] = useState<LexqRuntime | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [tab, setTab] = useState<WorkbenchTab>('generate');

  // Tab 1: Synthetic Generator state
  const [genFamily, setGenFamily] = useState('drt_entity_state');
  const [genTier, setGenTier] = useState(3);
  const [genMode, setGenMode] = useState<'rlvr' | 'pretrain'>('rlvr');
  const [genSeed, setGenSeed] = useState(2026);
  const [genSample, setGenSample] = useState<LexqSample | null>(null);
  const [genMs, setGenMs] = useState<number | null>(null);
  const [genErr, setGenErr] = useState<string | null>(null);

  // Tab 2 & 3: Verifier & Coach shared candidate state
  const [candResponse, setCandResponse] = useState(VERIFY_PRESETS[1].response);
  const [candSteps, setCandSteps] = useState(VERIFY_PRESETS[1].steps);
  const [candSpec, setCandSpec] = useState(VERIFY_PRESETS[1].spec);
  const [verifyOut, setVerifyOut] = useState<{ data: VerifyResponseResult; elapsedMs: number } | null>(
    null
  );
  const [coachOut, setCoachOut] = useState<{ data: DiagnoseCoachResult; elapsedMs: number } | null>(
    null
  );

  const stateRef = useRef({ rt, genTier, genMode, genSeed });
  stateRef.current = { rt, genTier, genMode, genSeed };

  useEffect(() => {
    const onSelectFamily = (ev: Event) => {
      const detail = (ev as CustomEvent<{ family?: string }>).detail;
      if (!detail?.family) return;
      const fam = detail.family;
      setTab('generate');
      setGenFamily(fam);
      const { rt: curRt, genTier: curTier, genMode: curMode, genSeed: curSeed } = stateRef.current;
      if (!curRt) return;
      setGenErr(null);
      const { data, elapsedMs } = generateDrill(curRt, fam, curTier, 1, curSeed, 0, curMode, []);
      setGenMs(elapsedMs);
      if (!data.ok || !data.samples?.length) {
        setGenSample(null);
        setGenErr(data.error || 'No sample emitted for this family/tier on embedded mini-pack.');
      } else {
        setGenSample(data.samples[0]);
      }
    };
    window.addEventListener('lexq:select-family', onSelectFamily);
    return () => window.removeEventListener('lexq:select-family', onSelectFamily);
  }, []);

  useEffect(() => {
    let active = true;
    loadLexqWasm()
      .then((runtime) => {
        if (!active) return;
        setRt(runtime);
        const firstGen = generateDrill(runtime, 'drt_entity_state', 3, 1, 2026, 0, 'rlvr', []);
        if (firstGen.data.ok && firstGen.data.samples?.length) {
          setGenSample(firstGen.data.samples[0]);
          setGenMs(firstGen.elapsedMs);
        }
        setVerifyOut(verifyResponse(runtime, VERIFY_PRESETS[1].response, VERIFY_PRESETS[1].steps, VERIFY_PRESETS[1].spec));
        setCoachOut(diagnoseAndCoach(runtime, VERIFY_PRESETS[1].response, VERIFY_PRESETS[1].steps, VERIFY_PRESETS[1].spec));
      })
      .catch((err) => {
        if (active) setLoadError(err instanceof Error ? err.message : String(err));
      });
    return () => {
      active = false;
    };
  }, []);

  const runGenerate = (
    family = genFamily,
    tier = genTier,
    mode = genMode,
    seed = genSeed
  ) => {
    if (!rt) return;
    setGenErr(null);
    const { data, elapsedMs } = generateDrill(rt, family, tier, 1, seed, 0, mode, []);
    setGenMs(elapsedMs);
    if (!data.ok || !data.samples?.length) {
      setGenSample(null);
      setGenErr(data.error || 'No sample emitted for this family/tier on embedded mini-pack.');
      return;
    }
    setGenSample(data.samples[0]);
  };

  const runVerifyAndCoach = (resp = candResponse, steps = candSteps, spec = candSpec) => {
    if (!rt) return;
    setVerifyOut(verifyResponse(rt, resp, steps, spec));
    setCoachOut(diagnoseAndCoach(rt, resp, steps, spec));
  };

  const handoffSample = (sample: LexqSample, targetTab: 'verify' | 'coach', corrupt = false) => {
    const resp = corrupt ? 'INCORRECT_CANDIDATE_ANSWER' : sample.response;
    const steps = corrupt ? '' : sample.steps.join('||');
    const spec = JSON.stringify(sample.verifier_spec, null, 2);
    setCandResponse(resp);
    setCandSteps(steps);
    setCandSpec(spec);
    if (rt) {
      setVerifyOut(verifyResponse(rt, resp, steps, spec));
      setCoachOut(diagnoseAndCoach(rt, resp, steps, spec));
    }
    setTab(targetTab);
  };

  if (loadError) {
    return (
      <div className="rounded-lg border border-[var(--crimson)] bg-[var(--surface)] p-5 text-sm text-[var(--crimson)]">
        Failed to load <code className="font-mono-code">lexq_wasm_bg.wasm</code>: {loadError}
      </div>
    );
  }

  return (
    <div className="rounded-lg border border-[var(--border-hair)] bg-[var(--surface)] shadow-xs overflow-hidden">
      {/* Workbench Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border-hair)] bg-[var(--surface-muted)] px-4 py-2.5">
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => setTab('generate')}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium cursor-pointer transition-colors ${
              tab === 'generate'
                ? 'bg-[var(--cobalt)] text-white'
                : 'text-[var(--ink-muted)] hover:text-[var(--ink)] hover:bg-[var(--surface)]'
            }`}
          >
            <Sparkles className="w-3.5 h-3.5" /> 18-Family Generator
          </button>
          <button
            type="button"
            onClick={() => setTab('verify')}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium cursor-pointer transition-colors ${
              tab === 'verify'
                ? 'bg-[var(--cobalt)] text-white'
                : 'text-[var(--ink-muted)] hover:text-[var(--ink)] hover:bg-[var(--surface)]'
            }`}
          >
            <ShieldCheck className="w-3.5 h-3.5" /> RLVR &amp; PRM Verifier
          </button>
          <button
            type="button"
            onClick={() => setTab('coach')}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium cursor-pointer transition-colors ${
              tab === 'coach'
                ? 'bg-[var(--cobalt)] text-white'
                : 'text-[var(--ink-muted)] hover:text-[var(--ink)] hover:bg-[var(--surface)]'
            }`}
          >
            <GraduationCap className="w-3.5 h-3.5" /> Zero-Token-Leak Tutor
          </button>
        </div>

        <div className="flex items-center gap-2 font-mono-code text-[11px] text-[var(--ink-muted)]">
          <Cpu className="w-3.5 h-3.5 text-[var(--emerald)]" />
          {rt ? (
            <span>
              WASM ready ({rt.initMs.toFixed(1)} ms
              {wasmGzKib ? ` · ${wasmGzKib} KiB gz` : ''} · {rt.pack.entity_count} ent /{' '}
              {rt.pack.wn_synset_count} syn)
            </span>
          ) : (
            <span>Initializing WASM engine…</span>
          )}
        </div>
      </div>

      {/* Tab 1: Synthetic Generator */}
      {tab === 'generate' && (
        <div className="p-4 sm:p-5 space-y-4">
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
            <label className="lg:col-span-2 block space-y-1">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
                Family (4 Pillars · 18 Families)
              </span>
              <select
                value={genFamily}
                onChange={(e) => {
                  setGenFamily(e.target.value);
                  runGenerate(e.target.value, genTier, genMode, genSeed);
                }}
                className="w-full rounded-md border border-[var(--border-hair)] bg-[var(--paper)] px-2.5 py-2 font-mono-code text-xs text-[var(--ink)]"
              >
                {(rt?.pack.families || [{ id: 'drt_entity_state', pillar: 'P1', domain: 'logic', milestone: 1 }]).map((f) => (
                  <option key={f.id} value={f.id}>
                    [{f.pillar}] {f.id}
                  </option>
                ))}
              </select>
            </label>

            <label className="block space-y-1">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
                Tier (1–5)
              </span>
              <select
                value={genTier}
                onChange={(e) => {
                  const t = Number(e.target.value);
                  setGenTier(t);
                  runGenerate(genFamily, t, genMode, genSeed);
                }}
                className="w-full rounded-md border border-[var(--border-hair)] bg-[var(--paper)] px-2.5 py-2 font-mono-code text-xs text-[var(--ink)]"
              >
                {[1, 2, 3, 4, 5].map((t) => (
                  <option key={t} value={t}>
                    Tier {t}
                  </option>
                ))}
              </select>
            </label>

            <label className="block space-y-1">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
                Mode
              </span>
              <select
                value={genMode}
                onChange={(e) => {
                  const m = e.target.value as 'rlvr' | 'pretrain';
                  setGenMode(m);
                  runGenerate(genFamily, genTier, m, genSeed);
                }}
                className="w-full rounded-md border border-[var(--border-hair)] bg-[var(--paper)] px-2.5 py-2 font-mono-code text-xs text-[var(--ink)]"
              >
                <option value="rlvr">rlvr</option>
                <option value="pretrain">pretrain</option>
              </select>
            </label>

            <div className="flex items-end gap-2">
              <label className="flex-1 space-y-1">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
                  Seed
                </span>
                <input
                  type="number"
                  value={genSeed}
                  onChange={(e) => setGenSeed(Number(e.target.value) || 0)}
                  className="w-full rounded-md border border-[var(--border-hair)] bg-[var(--paper)] px-2.5 py-2 font-mono-code text-xs text-[var(--ink)]"
                />
              </label>
              <button
                type="button"
                onClick={() => {
                  const next = genSeed + 1;
                  setGenSeed(next);
                  runGenerate(genFamily, genTier, genMode, next);
                }}
                disabled={!rt}
                className="inline-flex items-center gap-1.5 rounded-md bg-[var(--cobalt)] px-3 py-2 text-xs font-medium text-white hover:opacity-90 cursor-pointer disabled:opacity-50"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                Next
              </button>
            </div>
          </div>

          {genErr && (
            <div className="rounded-md border border-[var(--amber)] bg-[var(--paper)] p-3 text-xs text-[var(--amber)]">
              {genErr}
            </div>
          )}

          {genSample && (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-mono-code">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="rounded bg-[var(--surface-muted)] px-2 py-0.5 text-[var(--ink)]">
                    {genSample.pillar} · {genSample.family} · Tier {genSample.difficulty_tier}
                  </span>
                  <span className="inline-flex items-center gap-1 rounded bg-[var(--emerald)]/15 px-2 py-0.5 text-[var(--emerald)]">
                    <CheckCircle2 className="w-3 h-3" /> Verified · ~{genSample.approx_tokens} tok
                  </span>
                  <span className="text-[var(--ink-muted)]">
                    fp={genSample.prompt_fingerprint.slice(0, 12)}…
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  {genMs !== null && (
                    <span className="text-[var(--ink-muted)]">{genMs.toFixed(2)} ms</span>
                  )}
                  <button
                    type="button"
                    onClick={() => handoffSample(genSample, 'verify', false)}
                    className="inline-flex items-center gap-1 rounded border border-[var(--border-hair)] bg-[var(--paper)] px-2 py-1 text-[11px] text-[var(--cobalt)] hover:border-[var(--cobalt)] cursor-pointer"
                  >
                    Verify Trace <ArrowRight className="w-3 h-3" />
                  </button>
                  <button
                    type="button"
                    onClick={() => handoffSample(genSample, 'coach', true)}
                    className="inline-flex items-center gap-1 rounded border border-[var(--border-hair)] bg-[var(--paper)] px-2 py-1 text-[11px] text-[var(--amber)] hover:border-[var(--amber)] cursor-pointer"
                  >
                    Simulate Fail → Coach <ArrowRight className="w-3 h-3" />
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
                <div className="rounded-md border border-[var(--border-hair)] bg-[var(--paper)] p-3.5 space-y-1.5">
                  <div className="text-[11px] uppercase tracking-wider font-semibold text-[var(--ink-muted)]">
                    Prompt
                  </div>
                  <pre className="whitespace-pre-wrap break-words font-mono-code text-xs text-[var(--ink)] leading-relaxed">
                    {genSample.prompt}
                  </pre>
                </div>

                <div className="rounded-md border border-[var(--border-hair)] bg-[var(--paper)] p-3.5 space-y-1.5">
                  <div className="text-[11px] uppercase tracking-wider font-semibold text-[var(--ink-muted)]">
                    Verified Target Response
                  </div>
                  <pre className="whitespace-pre-wrap break-words font-mono-code text-xs text-[var(--ink)] leading-relaxed">
                    {genSample.response}
                  </pre>
                </div>
              </div>

              <details className="rounded-md border border-[var(--border-hair)] bg-[var(--paper)] px-3.5 py-2">
                <summary className="cursor-pointer font-mono-code text-xs text-[var(--ink-muted)] select-none">
                  VerifierSpec JSON (0-LLM Deterministic Spec)
                </summary>
                <pre className="mt-2 overflow-x-auto font-mono-code text-[11px] text-[var(--ink)]">
                  {JSON.stringify(genSample.verifier_spec, null, 2)}
                </pre>
              </details>
            </div>
          )}
        </div>
      )}

      {/* Tab 2 & 3 Shared Preset Strip */}
      {(tab === 'verify' || tab === 'coach') && (
        <div className="p-4 sm:p-5 space-y-4">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--ink-muted)] mr-1">
              Presets:
            </span>
            {VERIFY_PRESETS.map((p) => (
              <button
                key={p.label}
                type="button"
                onClick={() => {
                  setCandResponse(p.response);
                  setCandSteps(p.steps);
                  setCandSpec(p.spec);
                  runVerifyAndCoach(p.response, p.steps, p.spec);
                }}
                className="rounded-md border border-[var(--border-hair)] bg-[var(--paper)] px-2.5 py-1 text-[11px] font-medium text-[var(--ink)] hover:border-[var(--cobalt)] cursor-pointer transition-colors"
              >
                {p.label}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
            <div className="space-y-3">
              <label className="block space-y-1">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
                  Candidate Response
                </span>
                <textarea
                  rows={3}
                  value={candResponse}
                  onChange={(e) => setCandResponse(e.target.value)}
                  className="w-full rounded-md border border-[var(--border-hair)] bg-[var(--paper)] p-2.5 font-mono-code text-xs text-[var(--ink)]"
                />
              </label>

              <label className="block space-y-1">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
                  Reasoning Checkpoints (optional, joined by <code>||</code>)
                </span>
                <input
                  type="text"
                  value={candSteps}
                  onChange={(e) => setCandSteps(e.target.value)}
                  placeholder="Start: check clues.||Unit: 5 kg"
                  className="w-full rounded-md border border-[var(--border-hair)] bg-[var(--paper)] px-2.5 py-2 font-mono-code text-xs text-[var(--ink)]"
                />
              </label>

              <button
                type="button"
                onClick={() => runVerifyAndCoach()}
                disabled={!rt}
                className="inline-flex items-center gap-1.5 rounded-md bg-[var(--cobalt)] px-3.5 py-2 text-xs font-medium text-white hover:opacity-90 cursor-pointer disabled:opacity-50"
              >
                {tab === 'verify' ? 'Evaluate RLVR & PRM' : 'Run Zero-Token-Leak Tutor'}
              </button>
            </div>

            <label className="block space-y-1">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
                VerifierSpec JSON
              </span>
              <textarea
                rows={8}
                value={candSpec}
                onChange={(e) => setCandSpec(e.target.value)}
                className="w-full rounded-md border border-[var(--border-hair)] bg-[var(--paper)] p-2.5 font-mono-code text-[11px] text-[var(--ink)]"
              />
            </label>
          </div>

          {/* Results */}
          {tab === 'verify' && verifyOut && (
            <div className="rounded-md border border-[var(--border-hair)] bg-[var(--paper)] p-4 space-y-3">
              {!verifyOut.data.ok ? (
                <div className="text-xs text-[var(--crimson)] font-mono-code">
                  Error: {verifyOut.data.error}
                </div>
              ) : (
                <>
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2 font-mono-code text-xs">
                      <span
                        className={`inline-flex items-center gap-1 rounded px-2 py-0.5 font-semibold ${
                          verifyOut.data.outcome_ok && verifyOut.data.format_ok
                            ? 'bg-[var(--emerald)]/15 text-[var(--emerald)]'
                            : 'bg-[var(--crimson)]/15 text-[var(--crimson)]'
                        }`}
                      >
                        {verifyOut.data.outcome_ok && verifyOut.data.format_ok ? (
                          <CheckCircle2 className="w-3.5 h-3.5" />
                        ) : (
                          <XCircle className="w-3.5 h-3.5" />
                        )}
                        outcome={String(verifyOut.data.outcome_ok)} · format=
                        {String(verifyOut.data.format_ok)}
                      </span>
                      <span className="rounded bg-[var(--surface)] border border-[var(--border-hair)] px-2 py-0.5">
                        GRPO: {verifyOut.data.grpo_reward?.toFixed(3)}
                      </span>
                      <span className="rounded bg-[var(--surface)] border border-[var(--border-hair)] px-2 py-0.5">
                        PRM: {verifyOut.data.prm_score?.toFixed(3)}
                      </span>
                      <span className="rounded bg-[var(--surface)] border border-[var(--border-hair)] px-2 py-0.5 text-[var(--amber)]">
                        error_kind={verifyOut.data.error_kind}
                      </span>
                    </div>
                    <span className="font-mono-code text-[11px] text-[var(--ink-muted)]">
                      {verifyOut.elapsedMs.toFixed(2)} ms
                    </span>
                  </div>

                  {verifyOut.data.steps && verifyOut.data.steps.length > 0 && (
                    <div className="space-y-1.5 pt-1">
                      {verifyOut.data.steps.map((st) => (
                        <div
                          key={st.step_index}
                          className="flex flex-wrap items-center justify-between gap-2 rounded border border-[var(--border-hair)] bg-[var(--surface)] px-3 py-1.5 font-mono-code text-[11px]"
                        >
                          <span>Transition #{st.step_index + 1}</span>
                          <span className="text-[var(--ink-muted)]">
                            sound={st.soundness} · prog={st.progress} · bridge={st.bridgeability}
                          </span>
                          <span
                            className={
                              st.error_kind === 'None'
                                ? 'text-[var(--emerald)]'
                                : 'text-[var(--crimson)] font-semibold'
                            }
                          >
                            {st.error_kind}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                </>
              )}
            </div>
          )}

          {tab === 'coach' && coachOut && (
            <div className="rounded-md border border-[var(--border-hair)] bg-[var(--paper)] p-4 space-y-3">
              {!coachOut.data.ok || !coachOut.data.hint ? (
                <div className="text-xs text-[var(--crimson)] font-mono-code">
                  Error: {coachOut.data.error}
                </div>
              ) : (
                <>
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2 font-mono-code text-xs">
                      <span
                        className={`inline-flex items-center gap-1 rounded px-2 py-0.5 font-semibold ${
                          coachOut.data.hint.needs_coaching
                            ? 'bg-[var(--amber)]/15 text-[var(--amber)]'
                            : 'bg-[var(--emerald)]/15 text-[var(--emerald)]'
                        }`}
                      >
                        {coachOut.data.hint.needs_coaching ? (
                          <AlertTriangle className="w-3.5 h-3.5" />
                        ) : (
                          <CheckCircle2 className="w-3.5 h-3.5" />
                        )}
                        needs_coaching={String(coachOut.data.hint.needs_coaching)}
                      </span>
                      <span
                        className={`inline-flex items-center gap-1 rounded px-2 py-0.5 font-semibold ${
                          !coachOut.data.hint.answer_leaked
                            ? 'bg-[var(--emerald)]/15 text-[var(--emerald)]'
                            : 'bg-[var(--crimson)]/15 text-[var(--crimson)]'
                        }`}
                      >
                        <ShieldCheck className="w-3.5 h-3.5" />
                        answer_leaked={String(coachOut.data.hint.answer_leaked)}
                      </span>
                      <span className="rounded bg-[var(--surface)] border border-[var(--border-hair)] px-2 py-0.5">
                        words={countWordsClient(coachOut.data.hint.coach_prompt)}/30
                      </span>
                      <span className="rounded bg-[var(--surface)] border border-[var(--border-hair)] px-2 py-0.5">
                        {coachOut.data.hint.error_kind}
                      </span>
                    </div>
                    <span className="font-mono-code text-[11px] text-[var(--ink-muted)]">
                      {coachOut.elapsedMs.toFixed(2)} ms
                    </span>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
                    <div className="rounded border border-[var(--border-hair)] bg-[var(--surface)] p-3 space-y-1">
                      <div className="text-[11px] uppercase tracking-wider font-semibold text-[var(--ink-muted)]">
                        Diagnosis
                      </div>
                      <p className="text-[var(--ink)]">{coachOut.data.hint.diagnosis}</p>
                    </div>
                    <div className="rounded border border-[var(--border-hair)] bg-[var(--surface)] p-3 space-y-1">
                      <div className="text-[11px] uppercase tracking-wider font-semibold text-[var(--ink-muted)]">
                        Rule Tip
                      </div>
                      <p className="text-[var(--ink)]">{coachOut.data.hint.rule_tip}</p>
                    </div>
                  </div>

                  <div className="rounded border border-[var(--cobalt)]/40 bg-[var(--cobalt)]/5 p-3 space-y-1">
                    <div className="text-[11px] uppercase tracking-wider font-semibold text-[var(--cobalt)]">
                      Injected Tutor Feedback (&le; 30 Words, Zero Answer-Token Leak)
                    </div>
                    <p className="font-mono-code text-xs text-[var(--ink)]">
                      {coachOut.data.hint.coach_prompt || '(Passing response — no coach prompt needed)'}
                    </p>
                  </div>
                </>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
};

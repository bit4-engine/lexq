import React, { useEffect, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Copy,
  GraduationCap,
  Play,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  XCircle,
} from 'lucide-react';
import {
  countWordsClient,
  diagnoseAndCoach,
  generateDrill,
  tutorRewardSummary,
  verifyResponse,
  type CoachHint,
  type LexqRuntime,
  type LexqSample,
  type TutorRewardSummary,
} from '../lib/lexqWasm';

type SessionStatus =
  | 'INITIAL'
  | 'PASSED_CLEAN'
  | 'NEEDS_TUTOR'
  | 'FAILED_TUTOR_RETRY'
  | 'MASTERY_DRILL'
  | 'PASSED_MASTERY'
  | 'FAILED_MAX_ROUNDS'
  | 'FAILED_NO_DRILLS';

interface DistillRecord {
  prompt: string;
  response: string;
  family: string;
  tier: number;
  source: 'clean_first_try' | 'tutor_distilled_turn2' | 'tutor_free_drill';
}

interface MasteryExamLabProps {
  rt: LexqRuntime;
}

const CHECKPOINT_PREFIX_RE =
  /^(step |state:|constraint:|rule:|bridge:|date delta:|unit:|span:|check:|order:|eliminate:|assign:)/i;

function extractCheckpointList(text: string): string[] {
  const lines = text
    .split('\n')
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !l.toLowerCase().startsWith('final answer:'));
  if (lines.length >= 3 && !CHECKPOINT_PREFIX_RE.test(lines[lines.length - 1])) {
    lines.pop();
  }
  return lines;
}

function isDirectSpec(spec: Record<string, unknown>): boolean {
  const kind = spec.kind;
  return kind === 'ConstraintBundle' || kind === 'StrictJsonSchema';
}

export const MasteryExamLab: React.FC<MasteryExamLabProps> = ({ rt }) => {
  const [family, setFamily] = useState('drt_entity_state');
  const [tier, setTier] = useState(3);
  const [drillCount, setDrillCount] = useState(6);
  const [seed, setSeed] = useState(2026);

  const [status, setStatus] = useState<SessionStatus>('INITIAL');
  const [round, setRound] = useState(0);
  const [rawReward, setRawReward] = useState(0);
  const [cleanFirstTry, setCleanFirstTry] = useState(false);
  const [rewardInfo, setRewardInfo] = useState<TutorRewardSummary | null>(null);

  const [activeItem, setActiveItem] = useState<LexqSample | null>(null);
  const [seenFps, setSeenFps] = useState<string[]>([]);
  const [coachHint, setCoachHint] = useState<CoachHint | null>(null);
  const [candidateInput, setCandidateInput] = useState('');

  const [drillQuestions, setDrillQuestions] = useState<LexqSample[]>([]);
  const [drillAnswers, setDrillAnswers] = useState<Record<number, string>>({});
  const [drillResults, setDrillResults] = useState<
    Record<number, { sample: LexqSample; ok: boolean; hint: CoachHint; stepReward: number }>
  >({});

  const [distillRecords, setDistillRecords] = useState<DistillRecord[]>([]);
  const [pendingDistill, setPendingDistill] = useState<DistillRecord[]>([]);
  const [eventLog, setEventLog] = useState<string[]>([]);
  const [copiedDistill, setCopiedDistill] = useState(false);

  const syncReward = (isClean: boolean, nextRaw: number, actualK: number) => {
    const res = tutorRewardSummary(rt, isClean, nextRaw, Math.max(1, actualK));
    setRewardInfo(res.data);
    return res.data;
  };

  const evaluateWithPrm = (
    respText: string,
    spec: Record<string, unknown>,
    stepsOverride?: string[]
  ): { ok: boolean; hint: CoachHint; elapsedMs: number } | null => {
    const stepsList = stepsOverride ?? extractCheckpointList(respText);
    const stepsJoined = stepsList.join('||');
    const specStr = JSON.stringify(spec);
    const verRes = verifyResponse(rt, respText, stepsJoined, specStr);
    const coachRes = diagnoseAndCoach(rt, respText, stepsJoined, specStr);
    if (!verRes.data.ok || !coachRes.data.ok || !coachRes.data.hint) return null;

    const ver = verRes.data;
    let hint = coachRes.data.hint;
    const direct = isDirectSpec(spec);
    const prmOk = direct || (stepsList.length >= 2 && (ver.prm_score ?? 0) >= 0.90);
    const ok = !hint.needs_coaching && Boolean(ver.outcome_ok) && Boolean(ver.format_ok) && prmOk;
    if (!ok && !hint.needs_coaching) {
      let errKind = ver.error_kind || 'LowPrmScore';
      if (!prmOk && errKind === 'None') {
        errKind = 'LowPrmScore';
      }
      hint = {
        ...hint,
        needs_coaching: true,
        error_kind: errKind,
        first_error_step: ver.first_error_step ?? null,
        coach_prompt:
          hint.coach_prompt ||
          'Provide at least 2 verified reasoning steps (prm_score >= 0.90) matching your final answer.',
      };
    }
    return { ok, hint, elapsedMs: verRes.elapsedMs + coachRes.elapsedMs };
  };

  const startNewEpisode = (fam = family, t = tier, k = drillCount, s = seed) => {
    const gen = generateDrill(rt, fam, t, 1, s, 0, 'rlvr', []);
    if (!gen.data.ok || !gen.data.samples?.length) {
      setEventLog([`Failed to start episode: ${gen.data.error || 'empty generator pool'}`]);
      return;
    }
    const item = gen.data.samples[0];
    setActiveItem(item);
    setStatus('INITIAL');
    setRound(0);
    setRawReward(0);
    setCleanFirstTry(false);
    setSeenFps([item.prompt_fingerprint]);
    setCoachHint(null);
    setCandidateInput('');
    setDrillQuestions([]);
    setDrillAnswers({});
    setDrillResults({});
    setDistillRecords([]);
    setPendingDistill([]);
    setEventLog([`Initialized ${item.family} (Tier ${item.difficulty_tier}) · K=${k} mastery drills`]);
    syncReward(false, 0, k);
  };

  useEffect(() => {
    startNewEpisode();
  }, []);

  const handleSubmitInitial = (respText: string, stepsOverride?: string[]) => {
    if (!activeItem || status !== 'INITIAL') return;
    const evaluated = evaluateWithPrm(respText, activeItem.verifier_spec, stepsOverride);
    if (!evaluated) return;
    const { ok, hint, elapsedMs } = evaluated;

    if (ok) {
      const rew = syncReward(true, 1.0, drillCount);
      setCleanFirstTry(true);
      setRawReward(rew.clean_first_try_reward);
      setStatus('PASSED_CLEAN');
      setPendingDistill([]);
      setDistillRecords([
        {
          prompt: activeItem.prompt,
          response: respText,
          family: activeItem.family,
          tier: activeItem.difficulty_tier,
          source: 'clean_first_try',
        },
      ]);
      setEventLog((prev) => [
        ...prev,
        `Turn 1 PASSED CLEAN (+${rew.clean_first_try_reward.toFixed(2)}) in ${elapsedMs.toFixed(2)} ms`,
      ]);
      return;
    }

    const rew = syncReward(false, 0, drillCount);
    const nextRaw = rew.first_try_fail_penalty;
    syncReward(false, nextRaw, drillCount);
    setRound(1);
    setRawReward(nextRaw);
    setCoachHint(hint);
    setCandidateInput('');
    setPendingDistill([]);
    setStatus('NEEDS_TUTOR');
    setEventLog((prev) => [
      ...prev,
      `Turn 1 FAILED (${hint.error_kind}, ${rew.first_try_fail_penalty.toFixed(2)}) -> Coach (${countWordsClient(hint.coach_prompt)}w, answer_leaked=${String(hint.answer_leaked)})`,
    ]);
  };

  const spawnRoundDrills = (
    currentSeen: string[],
    nextRound: number,
    nextRaw: number,
    nextPending: DistillRecord[]
  ) => {
    if (!activeItem) return;
    const gen = generateDrill(
      rt,
      activeItem.family,
      activeItem.difficulty_tier,
      drillCount,
      seed + nextRound * 1009,
      nextRound,
      'rlvr',
      currentSeen
    );
    const drills = gen.data.samples || [];
    const updatedSeen = [...currentSeen, ...drills.map((d) => d.prompt_fingerprint)];
    setSeenFps(updatedSeen);
    setDrillQuestions(drills);
    const defaults: Record<number, string> = {};
    drills.forEach((_, i) => {
      defaults[i] = '';
    });
    setDrillAnswers(defaults);
    setDrillResults({});

    if (drills.length === 0) {
      setPendingDistill([]);
      setStatus('FAILED_NO_DRILLS');
      syncReward(false, nextRaw, drillCount);
      setEventLog((prev) => [...prev, `No unused drills left on mini-pack -> FAILED_NO_DRILLS`]);
      return;
    }

    setPendingDistill(nextPending);
    setStatus('MASTERY_DRILL');
    syncReward(false, nextRaw, drills.length);
    setEventLog((prev) => [
      ...prev,
      `Spawned ${drills.length} tutor-free ${activeItem.family} Tier-${activeItem.difficulty_tier} drills (Round ${nextRound}) in ${gen.elapsedMs.toFixed(2)} ms`,
    ]);
  };

  const handleSubmitTutorRetry = (respText: string, stepsOverride?: string[]) => {
    if (!activeItem || status !== 'NEEDS_TUTOR') return;
    const evaluated = evaluateWithPrm(respText, activeItem.verifier_spec, stepsOverride);
    if (!evaluated) return;
    const { ok, hint } = evaluated;
    const baseCfg = syncReward(false, rawReward, drillCount);

    if (!ok) {
      const nextRaw = rawReward + baseCfg.tutor_fix_fail_penalty;
      setRawReward(nextRaw);
      setCoachHint(hint);
      setPendingDistill([]);
      setStatus('FAILED_TUTOR_RETRY');
      syncReward(false, nextRaw, drillCount);
      setEventLog((prev) => [
        ...prev,
        `Tutor Retry FAILED (${hint.error_kind}, ${baseCfg.tutor_fix_fail_penalty.toFixed(2)}) -> Episode terminated`,
      ]);
      return;
    }

    const fixRew = round <= 1 ? baseCfg.tutor_fix_round1_reward : baseCfg.tutor_fix_round2_reward;
    const nextRaw = rawReward + fixRew;
    setRawReward(nextRaw);

    const distilled: DistillRecord = {
      prompt: activeItem.prompt,
      response: respText,
      family: activeItem.family,
      tier: activeItem.difficulty_tier,
      source: 'tutor_distilled_turn2',
    };
    const nextPending = [...pendingDistill, distilled];
    setEventLog((prev) => [
      ...prev,
      `Tutor Fix PASSED (+${fixRew.toFixed(2)}) -> Staged for distillation (Turn-1 fail & hint pruned)`,
    ]);
    spawnRoundDrills(seenFps, round, nextRaw, nextPending);
  };

  const finalizeDrillBatch = (
    nextResults: Record<number, { sample: LexqSample; ok: boolean; hint: CoachHint; stepReward: number }>,
    nextRaw: number,
    nextPending: DistillRecord[]
  ) => {
    if (Object.keys(nextResults).length < drillQuestions.length) return;
    const failedIndices = drillQuestions
      .map((_, i) => i)
      .filter((i) => nextResults[i] && !nextResults[i].ok);

    if (failedIndices.length === 0) {
      setDistillRecords((prev) => [...prev, ...nextPending]);
      setPendingDistill([]);
      setStatus('PASSED_MASTERY');
      setEventLog((prev) => [
        ...prev,
        `All ${drillQuestions.length} tutor-free drills PASSED -> PASSED_MASTERY (capped reward < 1.00)`,
      ]);
      return;
    }

    const maxRounds = rewardInfo?.max_remediation_rounds ?? 2;
    if (round < maxRounds) {
      const firstFailIdx = failedIndices[0];
      const failedEntry = nextResults[firstFailIdx];
      const nextRound = round + 1;
      setRound(nextRound);
      setActiveItem(failedEntry.sample);
      setCoachHint(failedEntry.hint);
      setCandidateInput('');
      setStatus('NEEDS_TUTOR');
      setPendingDistill(nextPending);
      syncReward(false, nextRaw, drillQuestions.length);
      setEventLog((prev) => [
        ...prev,
        `Drill #${firstFailIdx + 1} failed (${failedEntry.hint.error_kind}) -> Entering Remediation Round ${nextRound}`,
      ]);
      return;
    }

    setPendingDistill([]);
    setStatus('FAILED_MAX_ROUNDS');
    setEventLog((prev) => [
      ...prev,
      `Reached max_remediation_rounds=${maxRounds} with failed drills -> FAILED_MAX_ROUNDS (staged records discarded)`,
    ]);
  };

  const handleSubmitSingleDrill = (idx: number, respText: string, stepsOverride?: string[]) => {
    if (status !== 'MASTERY_DRILL' || drillResults[idx]) return;
    const q = drillQuestions[idx];
    const evaluated = evaluateWithPrm(respText, q.verifier_spec, stepsOverride);
    if (!evaluated) return;
    const { ok, hint } = evaluated;
    const summary = syncReward(false, rawReward, drillQuestions.length);
    const stepRew = ok ? summary.per_drill_pass_bonus : summary.drill_fail_penalty;
    const nextRaw = rawReward + stepRew;
    setRawReward(nextRaw);
    syncReward(false, nextRaw, drillQuestions.length);

    const nextResults = {
      ...drillResults,
      [idx]: { sample: q, ok, hint, stepReward: stepRew },
    };
    setDrillResults(nextResults);

    const nextPending = ok
      ? [
          ...pendingDistill,
          {
            prompt: q.prompt,
            response: respText,
            family: q.family,
            tier: q.difficulty_tier,
            source: 'tutor_free_drill' as const,
          },
        ]
      : pendingDistill;
    setPendingDistill(nextPending);
    finalizeDrillBatch(nextResults, nextRaw, nextPending);
  };

  const handleBatchResolveDrills = (failFirst: boolean) => {
    if (status !== 'MASTERY_DRILL') return;
    let runningRaw = rawReward;
    const nextResults = { ...drillResults };
    const nextPending = [...pendingDistill];
    const summary = syncReward(false, runningRaw, drillQuestions.length);

    drillQuestions.forEach((q, i) => {
      if (nextResults[i]) return;
      const isFail = failFirst && i === 0;
      const ans = isFail ? 'WRONG_DRILL_RESPONSE' : q.response;
      const evaluated = evaluateWithPrm(ans, q.verifier_spec, isFail ? [] : q.steps);
      if (!evaluated) return;
      const { ok, hint } = evaluated;
      const stepRew = ok ? summary.per_drill_pass_bonus : summary.drill_fail_penalty;
      runningRaw += stepRew;
      nextResults[i] = { sample: q, ok, hint, stepReward: stepRew };
      if (ok) {
        nextPending.push({
          prompt: q.prompt,
          response: ans,
          family: q.family,
          tier: q.difficulty_tier,
          source: 'tutor_free_drill',
        });
      }
    });

    setRawReward(runningRaw);
    setDrillResults(nextResults);
    setPendingDistill(nextPending);
    syncReward(false, runningRaw, drillQuestions.length);
    finalizeDrillBatch(nextResults, runningRaw, nextPending);
  };

  const copyDistillJsonl = async () => {
    const jsonl = distillRecords.map((r) => JSON.stringify(r)).join('\n');
    try {
      await navigator.clipboard.writeText(jsonl);
      setCopiedDistill(true);
      setTimeout(() => setCopiedDistill(false), 1600);
    } catch {}
  };

  const displayEpisodeReward = rewardInfo?.episode_reward ?? 0;

  return (
    <div className="space-y-5">
      {/* Controls Bar */}
      <div className="rounded-lg border border-[var(--border-hair)] bg-[var(--surface)] p-4 flex flex-wrap items-end justify-between gap-3">
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 flex-1 min-w-[280px]">
          <label className="col-span-2 sm:col-span-1 block space-y-1">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
              Family
            </span>
            <select
              value={family}
              onChange={(e) => {
                setFamily(e.target.value);
                startNewEpisode(e.target.value, tier, drillCount, seed);
              }}
              className="w-full rounded-md border border-[var(--border-hair)] bg-[var(--paper)] px-2.5 py-2 font-mono-code text-xs text-[var(--ink)]"
            >
              {rt.pack.families.map((f) => (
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
              value={tier}
              onChange={(e) => {
                const t = Number(e.target.value);
                setTier(t);
                startNewEpisode(family, t, drillCount, seed);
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
              Drill K (5–10)
            </span>
            <select
              value={drillCount}
              onChange={(e) => {
                const k = Number(e.target.value);
                setDrillCount(k);
                startNewEpisode(family, tier, k, seed);
              }}
              className="w-full rounded-md border border-[var(--border-hair)] bg-[var(--paper)] px-2.5 py-2 font-mono-code text-xs text-[var(--ink)]"
            >
              {[5, 6, 7, 8, 9, 10].map((k) => (
                <option key={k} value={k}>
                  K = {k}
                </option>
              ))}
            </select>
          </label>

          <label className="block space-y-1">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
              Seed
            </span>
            <input
              type="number"
              value={seed}
              onChange={(e) => setSeed(Number(e.target.value) || 0)}
              className="w-full rounded-md border border-[var(--border-hair)] bg-[var(--paper)] px-2.5 py-2 font-mono-code text-xs text-[var(--ink)]"
            />
          </label>
        </div>

        <button
          type="button"
          onClick={() => {
            const next = seed + 1;
            setSeed(next);
            startNewEpisode(family, tier, drillCount, next);
          }}
          className="inline-flex items-center gap-1.5 rounded-md bg-[var(--cobalt)] px-3.5 py-2 text-xs font-medium text-white hover:opacity-90 cursor-pointer"
        >
          <RotateCcw className="w-3.5 h-3.5" /> New Exam Episode
        </button>
      </div>

      {/* Live Telemetry Strip */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <div className="rounded-lg border border-[var(--border-hair)] bg-[var(--surface)] p-3.5">
          <div className="text-[11px] uppercase tracking-wider font-semibold text-[var(--ink-muted)]">
            Episode State
          </div>
          <div className="mt-1 font-mono-code text-sm font-semibold text-[var(--cobalt)]">
            {status}
          </div>
          <div className="mt-0.5 text-xs text-[var(--ink-muted)]">
            Round {round} / {rewardInfo?.max_remediation_rounds ?? 2}
          </div>
        </div>

        <div className="rounded-lg border border-[var(--border-hair)] bg-[var(--surface)] p-3.5">
          <div className="text-[11px] uppercase tracking-wider font-semibold text-[var(--ink-muted)]">
            Capped Episode Reward
          </div>
          <div
            className={`mt-1 font-serif-display text-2xl font-medium ${
              displayEpisodeReward >= 0.99
                ? 'text-[var(--emerald)]'
                : displayEpisodeReward > 0
                  ? 'text-[var(--cobalt)]'
                  : 'text-[var(--crimson)]'
            }`}
          >
            {displayEpisodeReward >= 0 ? `+${displayEpisodeReward.toFixed(2)}` : displayEpisodeReward.toFixed(2)}
          </div>
          <div className="mt-0.5 text-xs text-[var(--ink-muted)]">
            {cleanFirstTry ? 'Clean 1st-try (+1.00)' : 'K=6 max +0.80 · K≥7 capped +0.85'}
          </div>
        </div>

        <div className="rounded-lg border border-[var(--border-hair)] bg-[var(--surface)] p-3.5">
          <div className="text-[11px] uppercase tracking-wider font-semibold text-[var(--ink-muted)]">
            Context Distill Buffer
          </div>
          <div className="mt-1 font-serif-display text-2xl font-medium text-[var(--ink)]">
            {distillRecords.length}
          </div>
          <div className="mt-0.5 text-xs text-[var(--ink-muted)]">
            Clean prompt → answer pairs
          </div>
        </div>

        <div className="rounded-lg border border-[var(--border-hair)] bg-[var(--surface)] p-3.5">
          <div className="text-[11px] uppercase tracking-wider font-semibold text-[var(--ink-muted)]">
            Drill Bonus Scale
          </div>
          <div className="mt-1 font-mono-code text-sm font-semibold text-[var(--ink)]">
            +{rewardInfo?.per_drill_pass_bonus.toFixed(3) ?? '0.050'} / pass
          </div>
          <div className="mt-0.5 text-xs text-[var(--ink-muted)]">
            Fail penalty: {rewardInfo?.drill_fail_penalty.toFixed(3) ?? '−0.100'} (2× pass) · Cap: +0.35
          </div>
        </div>
      </div>

      {/* Main Split Area */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        <div className="lg:col-span-2 space-y-4">
          {/* Active Question / Remediation Card */}
          {(status === 'INITIAL' || status === 'NEEDS_TUTOR') && activeItem && (
            <div className="rounded-lg border border-[var(--border-hair)] bg-[var(--surface)] p-4 sm:p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 font-semibold text-sm text-[var(--ink)]">
                  <GraduationCap className="w-4 h-4 text-[var(--cobalt)]" />
                  {status === 'INITIAL'
                    ? 'Turn 1: Baseline Attempt (No Tutor)'
                    : `Remediation Round ${round}: Retry After Zero-Token-Leak Hint`}
                </span>
                <span className="font-mono-code text-xs text-[var(--ink-muted)]">
                  {activeItem.family} · Tier {activeItem.difficulty_tier}
                </span>
              </div>

              <pre className="whitespace-pre-wrap break-words rounded-md border border-[var(--border-hair)] bg-[var(--paper)] p-3.5 font-mono-code text-xs text-[var(--ink)] leading-relaxed">
                {activeItem.prompt}
              </pre>

              {status === 'NEEDS_TUTOR' && coachHint && (
                <div className="rounded-md border border-[var(--amber)]/50 bg-[var(--amber)]/5 p-3.5 space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2 font-mono-code text-xs">
                    <span className="font-semibold text-[var(--amber)] inline-flex items-center gap-1">
                      <AlertTriangle className="w-3.5 h-3.5" /> Error: {coachHint.error_kind}
                      {coachHint.first_error_step !== null && (
                        <span className="ml-1 rounded bg-[var(--amber)]/20 px-1.5 py-0.5 text-[10px]">
                          Step #{coachHint.first_error_step + 1}
                        </span>
                      )}
                    </span>
                    <span className="inline-flex items-center gap-1 text-[var(--emerald)] font-semibold">
                      <ShieldCheck className="w-3.5 h-3.5" /> answer_leaked=
                      {String(coachHint.answer_leaked)} ({countWordsClient(coachHint.coach_prompt)}/30 words)
                    </span>
                  </div>
                  <p className="font-mono-code text-xs text-[var(--ink)]">{coachHint.coach_prompt}</p>
                </div>
              )}

              <div className="space-y-2">
                <textarea
                  rows={3}
                  value={candidateInput}
                  onChange={(e) => setCandidateInput(e.target.value)}
                  placeholder="Enter candidate model response..."
                  className="w-full rounded-md border border-[var(--border-hair)] bg-[var(--paper)] p-2.5 font-mono-code text-xs text-[var(--ink)]"
                />
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() =>
                      status === 'INITIAL'
                        ? handleSubmitInitial(candidateInput)
                        : handleSubmitTutorRetry(candidateInput)
                    }
                    className="inline-flex items-center gap-1.5 rounded-md bg-[var(--cobalt)] px-3.5 py-2 text-xs font-medium text-white hover:opacity-90 cursor-pointer"
                  >
                    <Play className="w-3.5 h-3.5" />
                    {status === 'INITIAL' ? 'Submit Turn 1' : 'Submit Turn 2 Fix'}
                  </button>

                  {status === 'INITIAL' && (
                    <button
                      type="button"
                      onClick={() => handleSubmitInitial('INCORRECT_GUESS')}
                      className="rounded-md border border-[var(--amber)]/60 bg-[var(--paper)] px-3 py-2 text-xs font-medium text-[var(--amber)] hover:bg-[var(--amber)]/10 cursor-pointer"
                    >
                      Simulate Turn-1 Mistake (−0.25 → Tutor)
                    </button>
                  )}

                  <button
                    type="button"
                    onClick={() =>
                      status === 'INITIAL'
                        ? handleSubmitInitial(activeItem.response, activeItem.steps)
                        : handleSubmitTutorRetry(activeItem.response, activeItem.steps)
                    }
                    className="rounded-md border border-[var(--emerald)]/60 bg-[var(--paper)] px-3 py-2 text-xs font-medium text-[var(--emerald)] hover:bg-[var(--emerald)]/10 cursor-pointer"
                  >
                    {status === 'INITIAL'
                      ? 'Submit Verified Answer (+1.00)'
                      : `Submit Corrected Answer (+${round <= 1 ? '0.75' : '0.50'} → Drills)`}
                  </button>
                </div>
              </div>
            </div>
          )}

          {/* Mastery Drill Batch */}
          {status === 'MASTERY_DRILL' && (
            <div className="rounded-lg border border-[var(--border-hair)] bg-[var(--surface)] p-4 sm:p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-[var(--ink)]">
                    Tutor-Free Mastery Drills (Round {round})
                  </h3>
                  <p className="text-xs text-[var(--ink-muted)]">
                    Same family &amp; tier, deduplicated by prompt fingerprint. All {drillQuestions.length}{' '}
                    must pass without tutor assistance.
                  </p>
                </div>
                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    onClick={() => handleBatchResolveDrills(false)}
                    className="inline-flex items-center gap-1 rounded-md bg-[var(--emerald)] px-3 py-1.5 text-xs font-medium text-white hover:opacity-90 cursor-pointer"
                  >
                    <Sparkles className="w-3.5 h-3.5" /> Auto-Pass All Drills
                  </button>
                  <button
                    type="button"
                    onClick={() => handleBatchResolveDrills(true)}
                    className="rounded-md border border-[var(--amber)]/60 bg-[var(--paper)] px-3 py-1.5 text-xs font-medium text-[var(--amber)] hover:bg-[var(--amber)]/10 cursor-pointer"
                  >
                    {round < (rewardInfo?.max_remediation_rounds ?? 2)
                      ? 'Fail Drill #1 → Round 2 Remediation'
                      : 'Fail Drill #1 → Max Rounds Cap'}
                  </button>
                </div>
              </div>

              <div className="space-y-3">
                {drillQuestions.map((q, idx) => {
                  const res = drillResults[idx];
                  return (
                    <div
                      key={q.prompt_fingerprint}
                      className="rounded-md border border-[var(--border-hair)] bg-[var(--paper)] p-3 space-y-2"
                    >
                      <div className="flex items-center justify-between text-xs font-mono-code">
                        <span className="font-semibold text-[var(--ink)]">
                          Drill #{idx + 1} · {q.family} (T{q.difficulty_tier})
                        </span>
                        {res ? (
                          <span
                            className={`inline-flex items-center gap-1 font-semibold ${
                              res.ok ? 'text-[var(--emerald)]' : 'text-[var(--crimson)]'
                            }`}
                          >
                            {res.ok ? (
                              <CheckCircle2 className="w-3.5 h-3.5" />
                            ) : (
                              <XCircle className="w-3.5 h-3.5" />
                            )}
                            {res.ok ? `+${res.stepReward.toFixed(3)}` : `${res.stepReward.toFixed(2)} (${res.hint.error_kind})`}
                          </span>
                        ) : (
                          <span className="text-[var(--ink-muted)]">pending</span>
                        )}
                      </div>
                      <pre className="whitespace-pre-wrap break-words font-mono-code text-[11px] text-[var(--ink-muted)]">
                        {q.prompt}
                      </pre>
                      {!res && (
                        <div className="flex flex-wrap gap-2 pt-1">
                          <input
                            type="text"
                            value={drillAnswers[idx] || ''}
                            onChange={(e) =>
                              setDrillAnswers((prev) => ({ ...prev, [idx]: e.target.value }))
                            }
                            placeholder="Response..."
                            className="flex-1 min-w-[160px] rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2.5 py-1 font-mono-code text-xs text-[var(--ink)]"
                          />
                          <button
                            type="button"
                            onClick={() => handleSubmitSingleDrill(idx, drillAnswers[idx] || '')}
                            className="rounded bg-[var(--cobalt)] px-2.5 py-1 text-xs font-medium text-white cursor-pointer"
                          >
                            Check
                          </button>
                          <button
                            type="button"
                            onClick={() => handleSubmitSingleDrill(idx, q.response, q.steps)}
                            className="rounded border border-[var(--emerald)]/50 px-2.5 py-1 text-xs font-medium text-[var(--emerald)] cursor-pointer"
                          >
                            Use Valid Answer
                          </button>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Terminal Banner */}
          {(status === 'PASSED_CLEAN' ||
            status === 'PASSED_MASTERY' ||
            status === 'FAILED_TUTOR_RETRY' ||
            status === 'FAILED_MAX_ROUNDS' ||
            status === 'FAILED_NO_DRILLS') && (
            <div
              className={`rounded-lg border p-5 space-y-2 ${
                status.startsWith('PASSED')
                  ? 'border-[var(--emerald)]/50 bg-[var(--emerald)]/5'
                  : 'border-[var(--crimson)]/50 bg-[var(--crimson)]/5'
              }`}
            >
              <div className="flex items-center gap-2 font-serif-display text-xl font-medium text-[var(--ink)]">
                {status.startsWith('PASSED') ? (
                  <CheckCircle2 className="w-5 h-5 text-[var(--emerald)]" />
                ) : (
                  <XCircle className="w-5 h-5 text-[var(--crimson)]" />
                )}
                Episode Complete: {status}
              </div>
              <p className="text-xs text-[var(--ink-muted)]">
                Final Episode Reward:{' '}
                <strong className="font-mono-code text-[var(--ink)]">
                  {displayEpisodeReward >= 0
                    ? `+${displayEpisodeReward.toFixed(3)}`
                    : displayEpisodeReward.toFixed(3)}
                </strong>{' '}
                · Clean Context-Distilled Records Captured:{' '}
                <strong className="font-mono-code text-[var(--ink)]">
                  {distillRecords.length}
                </strong>
                . Click <em>New Exam Episode</em> above to test another path.
              </p>
            </div>
          )}
        </div>

        {/* Right Sidebar: Event Trace + Context Distillation Drawer */}
        <div className="space-y-4">
          <div className="rounded-lg border border-[var(--border-hair)] bg-[var(--surface)] p-4 space-y-2.5">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
              Episode State Trace
            </h3>
            <ul className="space-y-1.5 font-mono-code text-[11px] text-[var(--ink)]">
              {eventLog.map((line, i) => (
                <li
                  key={i}
                  className="rounded border border-[var(--border-hair)] bg-[var(--paper)] px-2.5 py-1.5"
                >
                  {line}
                </li>
              ))}
            </ul>
          </div>

          <div className="rounded-lg border border-[var(--border-hair)] bg-[var(--surface)] p-4 space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
                Distill Buffer ({distillRecords.length})
              </h3>
              <button
                type="button"
                onClick={copyDistillJsonl}
                disabled={distillRecords.length === 0}
                className="inline-flex items-center gap-1 rounded border border-[var(--border-hair)] bg-[var(--paper)] px-2 py-1 text-[11px] text-[var(--ink)] cursor-pointer disabled:opacity-40"
              >
                <Copy className="w-3 h-3" />
                {copiedDistill ? 'Copied!' : 'Copy JSONL'}
              </button>
            </div>
            <p className="text-[11px] text-[var(--ink-muted)]">
              Offline NLL buffer (kept separate from on-policy RL): tutor independence is enforced structurally
              by stripping Turn-1 fails/hints and admitting only <code className="font-mono-code">PASSED_MASTERY</code>{' '}
              traces (episode_reward serves multi-turn RL &amp; gating).
            </p>
            <div className="max-h-64 overflow-y-auto space-y-1.5">
              {distillRecords.length === 0 ? (
                <div className="text-xs font-mono-code text-[var(--ink-muted)] italic">
                  No distilled records yet.
                </div>
              ) : (
                distillRecords.map((rec, i) => (
                  <div
                    key={i}
                    className="rounded border border-[var(--border-hair)] bg-[var(--paper)] p-2 font-mono-code text-[11px]"
                  >
                    <div className="text-[var(--emerald)] font-semibold">{rec.source}</div>
                    <div className="truncate text-[var(--ink)]">{rec.prompt}</div>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

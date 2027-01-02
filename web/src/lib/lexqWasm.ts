import init, * as wasm from '../wasm/lexq_wasm.js';
import wasmUrl from '../wasm/lexq_wasm_bg.wasm?url';

export type LexqLang = 'en' | 'tr';

export interface FamilyMeta {
  id: string;
  pillar: 'P1' | 'P2' | 'P3' | 'P4' | string;
  domain: string;
  milestone: number;
}

export interface PackInfoResult {
  ok: boolean;
  is_custom?: boolean;
  error?: string;
  pack_bytes: number;
  format_version: number;
  flags: number;
  payload_xxh3_64: string;
  entity_count: number;
  alias_count: number;
  claim_count: number;
  wiki_doc_count: number;
  wiki_sent_count: number;
  wn_synset_count: number;
  kaikki_entry_count: number;
  cn_edge_count: number;
  string_arena_bytes: number;
  families: FamilyMeta[];
}

export interface LexqSample {
  id: number;
  pillar: string;
  domain: string;
  family: string;
  difficulty_tier: number;
  style: string;
  approx_tokens: number;
  prompt: string;
  response: string;
  steps: string[];
  final_answer: string;
  prompt_fingerprint: string;
  verifier_spec: Record<string, unknown>;
  verified: boolean;
}

export interface GenerateDrillResult {
  ok: boolean;
  error?: string;
  samples?: LexqSample[];
}

export interface PrmStepScore {
  step_index: number;
  soundness: number;
  progress: number;
  bridgeability: number;
  error_kind: string;
}

export interface VerifyResponseResult {
  ok: boolean;
  error?: string;
  outcome_ok?: boolean;
  format_ok?: boolean;
  prm_score?: number;
  grpo_reward?: number;
  error_kind?: string;
  first_error_step?: number | null;
  steps?: PrmStepScore[];
}

export interface CoachHint {
  needs_coaching: boolean;
  error_kind: string;
  first_error_step: number | null;
  diagnosis: string;
  rule_tip: string;
  coach_prompt: string;
  answer_leaked: boolean;
}

export interface DiagnoseCoachResult {
  ok: boolean;
  error?: string;
  hint?: CoachHint;
}

export interface TutorRewardSummary {
  ok: boolean;
  clean_first_try_reward: number;
  first_try_fail_penalty: number;
  tutor_fix_round1_reward: number;
  tutor_fix_round2_reward: number;
  tutor_fix_fail_penalty: number;
  per_drill_pass_bonus: number;
  drill_fail_penalty: number;
  drill_bonus_cap: number;
  max_remediation_rounds: number;
  episode_reward: number;
}

export interface BenchVerifyResult {
  ok: boolean;
  error?: string;
  iterations: number;
  passed: number;
  total_tokens: number;
}

export interface LexqRuntime {
  initMs: number;
  version: number;
  pack: PackInfoResult;
  wasm: typeof wasm;
}

let runtimePromise: Promise<LexqRuntime> | null = null;

export async function loadLexqWasm(): Promise<LexqRuntime> {
  if (typeof window === 'undefined') {
    throw new Error('lexq WASM runtime can only be initialized in the browser.');
  }
  if (!runtimePromise) {
    runtimePromise = (async () => {
      const t0 = performance.now();
      await init({ module_or_path: wasmUrl });
      const initMs = performance.now() - t0;
      const version = wasm.wasm_version();
      const pack = JSON.parse(wasm.wasm_pack_info()) as PackInfoResult;
      return { initMs, version, pack, wasm };
    })();
  }
  return runtimePromise;
}

export function timedCall<T>(fn: () => T): { data: T; elapsedMs: number } {
  const t0 = performance.now();
  const data = fn();
  return { data, elapsedMs: performance.now() - t0 };
}

export function generateDrill(
  rt: LexqRuntime,
  family: string,
  tier: number,
  count: number,
  seed: number,
  shardId = 0,
  mode: 'rlvr' | 'pretrain' = 'rlvr',
  excludeFps: string[] = []
): { data: GenerateDrillResult; elapsedMs: number } {
  return timedCall(
    () =>
      JSON.parse(
        rt.wasm.wasm_generate_drill(
          family,
          tier,
          count,
          seed >>> 0,
          shardId >>> 0,
          mode,
          excludeFps.join(',')
        )
      ) as GenerateDrillResult
  );
}

export function generateDrillLang(
  rt: LexqRuntime,
  family: string,
  tier: number,
  count: number,
  seed: number,
  shardId = 0,
  mode: 'rlvr' | 'pretrain' = 'rlvr',
  excludeFps: string[] = [],
  lang: LexqLang = 'en'
): { data: GenerateDrillResult; elapsedMs: number } {
  return timedCall(
    () =>
      JSON.parse(
        rt.wasm.wasm_generate_drill_lang(
          family,
          tier,
          count,
          seed >>> 0,
          shardId >>> 0,
          mode,
          excludeFps.join(','),
          lang
        )
      ) as GenerateDrillResult
  );
}

export function verifyResponse(
  rt: LexqRuntime,
  response: string,
  stepsJoined: string,
  specJson: string
): { data: VerifyResponseResult; elapsedMs: number } {
  return timedCall(
    () =>
      JSON.parse(rt.wasm.wasm_verify_response(response, stepsJoined, specJson)) as VerifyResponseResult
  );
}

export function verifyResponseLang(
  rt: LexqRuntime,
  response: string,
  stepsJoined: string,
  specJson: string,
  lang: LexqLang = 'en'
): { data: VerifyResponseResult; elapsedMs: number } {
  return timedCall(
    () =>
      JSON.parse(
        rt.wasm.wasm_verify_response_lang(response, stepsJoined, specJson, lang)
      ) as VerifyResponseResult
  );
}

export function diagnoseAndCoach(
  rt: LexqRuntime,
  response: string,
  stepsJoined: string,
  specJson: string
): { data: DiagnoseCoachResult; elapsedMs: number } {
  return timedCall(
    () =>
      JSON.parse(
        rt.wasm.wasm_diagnose_and_coach(response, stepsJoined, specJson)
      ) as DiagnoseCoachResult
  );
}

export function diagnoseAndCoachLang(
  rt: LexqRuntime,
  response: string,
  stepsJoined: string,
  specJson: string,
  lang: LexqLang = 'en'
): { data: DiagnoseCoachResult; elapsedMs: number } {
  return timedCall(
    () =>
      JSON.parse(
        rt.wasm.wasm_diagnose_and_coach_lang(response, stepsJoined, specJson, lang)
      ) as DiagnoseCoachResult
  );
}

export function tutorRewardSummary(
  rt: LexqRuntime,
  cleanFirstTry: boolean,
  rawSum: number,
  drillCount: number
): { data: TutorRewardSummary; elapsedMs: number } {
  return timedCall(
    () =>
      JSON.parse(
        rt.wasm.wasm_tutor_reward_summary(cleanFirstTry, rawSum, drillCount)
      ) as TutorRewardSummary
  );
}

export function promptFingerprint(rt: LexqRuntime, prompt: string): string {
  return rt.wasm.wasm_prompt_fingerprint(prompt);
}

export function benchVerify(
  rt: LexqRuntime,
  iterations = 2000
): { data: BenchVerifyResult; elapsedMs: number } {
  return timedCall(() => JSON.parse(rt.wasm.wasm_bench_verify(iterations)) as BenchVerifyResult);
}

export function loadCustomPack(
  rt: LexqRuntime,
  bytes: Uint8Array
): { data: PackInfoResult; elapsedMs: number } {
  const res = timedCall(
    () => JSON.parse(rt.wasm.wasm_load_pack_bytes(bytes)) as PackInfoResult
  );
  if (res.data.ok) {
    rt.pack = res.data;
  }
  return res;
}

export function resetDemoPack(rt: LexqRuntime): { data: PackInfoResult; elapsedMs: number } {
  const res = timedCall(() => JSON.parse(rt.wasm.wasm_reset_demo_pack()) as PackInfoResult);
  if (res.data.ok) {
    rt.pack = res.data;
  }
  return res;
}

export function countWordsClient(text: string): number {
  const trimmed = text.trim();
  if (!trimmed) return 0;
  return trimmed.split(/\s+/).length;
}

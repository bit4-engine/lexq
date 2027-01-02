/* tslint:disable */
/* eslint-disable */

export function wasm_bench_verify(iterations: number): string;

export function wasm_diagnose_and_coach(response: string, steps_joined: string, spec_json: string): string;

export function wasm_diagnose_and_coach_lang(response: string, steps_joined: string, spec_json: string, lang: string): string;

export function wasm_generate_drill(family: string, tier: number, count: number, seed: number, shard_id: number, mode: string, exclude_fps_csv: string): string;

export function wasm_generate_drill_lang(family: string, tier: number, count: number, seed: number, shard_id: number, mode: string, exclude_fps_csv: string, lang: string): string;

export function wasm_load_pack_bytes(bytes: Uint8Array | number[]): string;

export function wasm_pack_info(): string;

export function wasm_prompt_fingerprint(prompt: string): string;

export function wasm_reset_demo_pack(): string;

export function wasm_tutor_reward_summary(clean_first_try: boolean, raw_sum: number, drill_count: number): string;

export function wasm_verify_response(response: string, steps_joined: string, spec_json: string): string;

export function wasm_verify_response_lang(response: string, steps_joined: string, spec_json: string, lang: string): string;

export function wasm_version(): number;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly wasm_bench_verify: (a: number) => [number, number];
    readonly wasm_diagnose_and_coach: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number];
    readonly wasm_diagnose_and_coach_lang: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => [number, number];
    readonly wasm_generate_drill: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number) => [number, number];
    readonly wasm_generate_drill_lang: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number) => [number, number];
    readonly wasm_load_pack_bytes: (a: number, b: number) => [number, number];
    readonly wasm_pack_info: () => [number, number];
    readonly wasm_prompt_fingerprint: (a: number, b: number) => [number, number];
    readonly wasm_reset_demo_pack: () => [number, number];
    readonly wasm_tutor_reward_summary: (a: number, b: number, c: number) => [number, number];
    readonly wasm_verify_response: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number];
    readonly wasm_verify_response_lang: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => [number, number];
    readonly wasm_version: () => number;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
from typing import Any


def _find_library() -> Path:
    env_path = os.environ.get("LEXQ_LIB_PATH")
    if env_path:
        p = Path(env_path)
        if p.exists():
            return p
        raise FileNotFoundError(f"LEXQ_LIB_PATH does not exist: {env_path}")

    repo_root = Path(__file__).resolve().parents[4]
    names = ("liblexq_py.dylib", "liblexq_py.so", "liblexq_py.dll")
    for profile in ("release", "debug"):
        for name in names:
            cand = repo_root / "target" / profile / name
            if cand.exists():
                return cand
    raise FileNotFoundError(
        "Could not locate liblexq_py.{dylib,so,dll}; build with `cargo build --release -p lexq-py` or set LEXQ_LIB_PATH"
    )


_LIB = ctypes.CDLL(str(_find_library()))

_LIB.lexq_verify_response.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
_LIB.lexq_verify_response.restype = ctypes.c_void_p

_LIB.lexq_verify_batch_jsonl.argtypes = [ctypes.c_char_p]
_LIB.lexq_verify_batch_jsonl.restype = ctypes.c_void_p

_LIB.lexq_score_prm_json.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
_LIB.lexq_score_prm_json.restype = ctypes.c_void_p

_LIB.lexq_compute_grpo_reward_json.argtypes = [
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
]
_LIB.lexq_compute_grpo_reward_json.restype = ctypes.c_void_p

_LIB.lexq_generate_jsonl.argtypes = [
    ctypes.c_uint64,
    ctypes.c_uint32,
    ctypes.c_size_t,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
]
_LIB.lexq_generate_jsonl.restype = ctypes.c_void_p

_LIB.lexq_generate_jsonl_ex.argtypes = [
    ctypes.c_uint64,
    ctypes.c_uint32,
    ctypes.c_size_t,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
]
_LIB.lexq_generate_jsonl_ex.restype = ctypes.c_void_p

_LIB.lexq_generate_stream_json.argtypes = [
    ctypes.c_char_p,
    ctypes.c_uint64,
    ctypes.c_uint32,
    ctypes.c_uint64,
    ctypes.c_uint64,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
]
_LIB.lexq_generate_stream_json.restype = ctypes.c_void_p

_LIB.lexq_generate_stream_json_ex.argtypes = [
    ctypes.c_char_p,
    ctypes.c_uint64,
    ctypes.c_uint32,
    ctypes.c_uint64,
    ctypes.c_uint64,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
]
_LIB.lexq_generate_stream_json_ex.restype = ctypes.c_void_p

_LIB.lexq_generate_jsonl_v2.argtypes = [
    ctypes.c_uint64,
    ctypes.c_uint32,
    ctypes.c_size_t,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
]
_LIB.lexq_generate_jsonl_v2.restype = ctypes.c_void_p

_LIB.lexq_generate_stream_json_v2.argtypes = [
    ctypes.c_char_p,
    ctypes.c_uint64,
    ctypes.c_uint32,
    ctypes.c_uint64,
    ctypes.c_uint64,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
]
_LIB.lexq_generate_stream_json_v2.restype = ctypes.c_void_p

_LIB.lexq_audit_dataset_json.argtypes = [
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_size_t,
]
_LIB.lexq_audit_dataset_json.restype = ctypes.c_void_p

_LIB.lexq_mine_hard_jsonl.argtypes = [
    ctypes.c_uint64,
    ctypes.c_uint32,
    ctypes.c_size_t,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
]
_LIB.lexq_mine_hard_jsonl.restype = ctypes.c_void_p

_LIB.lexq_filter_dataset_json.argtypes = [
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_double,
    ctypes.c_int,
    ctypes.c_size_t,
    ctypes.c_char_p,
]
_LIB.lexq_filter_dataset_json.restype = ctypes.c_void_p

_LIB.lexq_pack_info_json.argtypes = [ctypes.c_char_p]
_LIB.lexq_pack_info_json.restype = ctypes.c_void_p

_LIB.lexq_diagnose_and_coach_json.argtypes = [
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
]
_LIB.lexq_diagnose_and_coach_json.restype = ctypes.c_void_p

_LIB.lexq_generate_drill_jsonl.argtypes = [
    ctypes.c_uint64,
    ctypes.c_uint32,
    ctypes.c_size_t,
    ctypes.c_char_p,
    ctypes.c_uint8,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
]
_LIB.lexq_generate_drill_jsonl.restype = ctypes.c_void_p

_LIB.lexq_generate_lessons_jsonl.argtypes = [
    ctypes.c_uint64,
    ctypes.c_uint32,
    ctypes.c_size_t,
    ctypes.c_char_p,
    ctypes.c_uint8,
    ctypes.c_char_p,
]
_LIB.lexq_generate_lessons_jsonl.restype = ctypes.c_void_p

_LIB.lexq_generate_lesson_stream_json.argtypes = [
    ctypes.c_char_p,
    ctypes.c_uint64,
    ctypes.c_uint32,
    ctypes.c_uint64,
    ctypes.c_uint64,
    ctypes.c_char_p,
    ctypes.c_uint8,
    ctypes.c_char_p,
    ctypes.c_char_p,
]
_LIB.lexq_generate_lesson_stream_json.restype = ctypes.c_void_p

_LIB.lexq_verify_response_lang.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
_LIB.lexq_verify_response_lang.restype = ctypes.c_void_p

_LIB.lexq_score_prm_lang_json.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
_LIB.lexq_score_prm_lang_json.restype = ctypes.c_void_p

_LIB.lexq_compute_grpo_reward_lang_json.argtypes = [
    ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
]
_LIB.lexq_compute_grpo_reward_lang_json.restype = ctypes.c_void_p

_LIB.lexq_diagnose_and_coach_lang_json.argtypes = [
    ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
]
_LIB.lexq_diagnose_and_coach_lang_json.restype = ctypes.c_void_p

_LIB.lexq_generate_jsonl_v3.argtypes = [
    ctypes.c_uint64, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_char_p,
    ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
    ctypes.c_char_p,
]
_LIB.lexq_generate_jsonl_v3.restype = ctypes.c_void_p

_LIB.lexq_generate_stream_json_v3.argtypes = [
    ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64,
    ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
    ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
]
_LIB.lexq_generate_stream_json_v3.restype = ctypes.c_void_p

_LIB.lexq_audit_dataset_lang_json.argtypes = [
    ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p,
]
_LIB.lexq_audit_dataset_lang_json.restype = ctypes.c_void_p

_LIB.lexq_generate_lessons_jsonl_v2.argtypes = [
    ctypes.c_uint64, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_char_p,
    ctypes.c_uint8, ctypes.c_char_p, ctypes.c_char_p,
]
_LIB.lexq_generate_lessons_jsonl_v2.restype = ctypes.c_void_p

_LIB.lexq_generate_lesson_stream_json_v2.argtypes = [
    ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64,
    ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint8, ctypes.c_char_p, ctypes.c_char_p,
    ctypes.c_char_p,
]
_LIB.lexq_generate_lesson_stream_json_v2.restype = ctypes.c_void_p

_LIB.lexq_prompt_fingerprint.argtypes = [ctypes.c_char_p]
_LIB.lexq_prompt_fingerprint.restype = ctypes.c_uint64

_LIB.lexq_free_str.argtypes = [ctypes.c_void_p]
_LIB.lexq_free_str.restype = None


def _take_str(ptr: int | None) -> str:
    if not ptr:
        raise RuntimeError("lexq C-ABI returned NULL pointer")
    try:
        raw = ctypes.cast(ptr, ctypes.c_char_p).value
        return raw.decode("utf-8") if raw is not None else ""
    finally:
        _LIB.lexq_free_str(ptr)


def _spec_to_bytes(spec: dict[str, Any] | str) -> bytes:
    if isinstance(spec, str):
        return spec.encode("utf-8")
    return json.dumps(spec, separators=(",", ":")).encode("utf-8")


def _opt_bytes(val: str | None) -> bytes | None:
    return val.encode("utf-8") if val is not None else None


def verify_response(
    response: str, spec: dict[str, Any] | str, lang: str = "en"
) -> dict[str, Any]:
    ptr = _LIB.lexq_verify_response_lang(
        response.encode("utf-8"), _spec_to_bytes(spec), lang.encode("utf-8")
    )
    return json.loads(_take_str(ptr))


def verify_batch(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    payload = "\n".join(json.dumps(item, separators=(",", ":")) for item in items)
    ptr = _LIB.lexq_verify_batch_jsonl(payload.encode("utf-8"))
    return json.loads(_take_str(ptr))


def score_prm(
    steps: list[str], spec: dict[str, Any] | str | None = None, lang: str = "en"
) -> dict[str, Any]:
    joined = json.dumps(steps, separators=(",", ":")).encode("utf-8")
    spec_b = _spec_to_bytes(spec) if spec is not None else None
    ptr = _LIB.lexq_score_prm_lang_json(joined, spec_b, lang.encode("utf-8"))
    return json.loads(_take_str(ptr))


def compute_grpo_reward(
    response: str,
    spec: dict[str, Any] | str,
    steps: list[str] | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    joined = json.dumps(steps, separators=(",", ":")).encode("utf-8") if steps else None
    ptr = _LIB.lexq_compute_grpo_reward_lang_json(
        response.encode("utf-8"), _spec_to_bytes(spec), joined, lang.encode("utf-8")
    )
    return json.loads(_take_str(ptr))


def _parse_jsonl_or_error(text: str) -> list[dict[str, Any]]:
    text = text.strip()
    if not text:
        return []
    first = json.loads(text.splitlines()[0])
    if isinstance(first, dict) and "error" in first and "id" not in first:
        raise RuntimeError(first)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _seq_to_csv_bytes(val: list[Any] | tuple[Any, ...] | str | None) -> bytes | None:
    if val is None:
        return None
    if isinstance(val, str):
        s = val.strip()
        return s.encode("utf-8") if s else None
    s = ",".join(str(x).strip() for x in val if str(x).strip())
    return s.encode("utf-8") if s else None


def generate_samples(
    count: int = 32,
    seed: int = 42,
    shard_id: int = 0,
    domain: str = "mixed",
    mode: str = "pretrain",
    pack_path: str | None = None,
    curriculum: str = "balanced",
    tiers: list[int] | tuple[int, ...] | str | None = None,
    families: list[str] | tuple[str, ...] | str | None = None,
    split: str = "all",
    lang: str = "en",
) -> list[dict[str, Any]]:
    ptr = _LIB.lexq_generate_jsonl_v3(
        seed,
        shard_id,
        count,
        domain.encode("utf-8"),
        mode.encode("utf-8"),
        curriculum.encode("utf-8"),
        _seq_to_csv_bytes(tiers),
        _seq_to_csv_bytes(families),
        split.encode("utf-8"),
        lang.encode("utf-8"),
        _opt_bytes(pack_path),
    )
    return _parse_jsonl_or_error(_take_str(ptr))


def generate_stream(
    out_dir: str,
    target_tokens: int = 10_000_000,
    shard_tokens: int = 5_000_000,
    seed: int = 42,
    start_shard_id: int = 0,
    domain: str = "mixed",
    format: str = "textbook",
    mode: str = "pretrain",
    curriculum: str = "balanced",
    compress: str = "zstd",
    pack_path: str | None = None,
    tiers: list[int] | tuple[int, ...] | str | None = None,
    families: list[str] | tuple[str, ...] | str | None = None,
    split: str = "all",
    lang: str = "en",
) -> dict[str, Any]:
    ptr = _LIB.lexq_generate_stream_json_v3(
        out_dir.encode("utf-8"),
        seed,
        start_shard_id,
        target_tokens,
        shard_tokens,
        domain.encode("utf-8"),
        format.encode("utf-8"),
        mode.encode("utf-8"),
        curriculum.encode("utf-8"),
        _seq_to_csv_bytes(tiers),
        _seq_to_csv_bytes(families),
        split.encode("utf-8"),
        lang.encode("utf-8"),
        compress.encode("utf-8"),
        _opt_bytes(pack_path),
    )
    return json.loads(_take_str(ptr))


def audit_dataset(
    input_path: str,
    mode: str | None = None,
    verify_manifest: str | None = None,
    max_records: int | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    ptr = _LIB.lexq_audit_dataset_lang_json(
        input_path.encode("utf-8"),
        _opt_bytes(mode),
        _opt_bytes(verify_manifest),
        int(max_records or 0),
        lang.encode("utf-8"),
    )
    return json.loads(_take_str(ptr))


def mine_hard_examples(
    failed_rules: dict[str, int] | list[str] | None = None,
    failed_domains: dict[str, int] | list[str] | None = None,
    count: int = 32,
    seed: int = 42,
    shard_id: int = 0,
    pack_path: str | None = None,
) -> list[dict[str, Any]]:
    def _to_csv(val: dict[str, int] | list[str] | None) -> str:
        if val is None:
            return ""
        if isinstance(val, dict):
            if not val:
                return ""
            max_v = max(1, max(int(v) for v in val.values()))
            parts: list[str] = []
            for k, v in val.items():
                iv = int(v)
                if iv <= 0:
                    continue
                reps = min(64, max(1, round(iv * 64 / max_v) if max_v > 64 else iv))
                parts.extend([k] * reps)
            return ",".join(parts)
        return ",".join(val)

    ptr = _LIB.lexq_mine_hard_jsonl(
        seed,
        shard_id,
        count,
        _to_csv(failed_rules).encode("utf-8"),
        _to_csv(failed_domains).encode("utf-8"),
        _opt_bytes(pack_path),
    )
    return _parse_jsonl_or_error(_take_str(ptr))


def filter_dataset(
    input_path: str,
    out_pass: str,
    out_reject: str | None = None,
    min_prm: float = 0.85,
    reject_first_error: bool = True,
    max_records: int | None = None,
    pack_path: str | None = None,
) -> dict[str, Any]:
    ptr = _LIB.lexq_filter_dataset_json(
        input_path.encode("utf-8"),
        out_pass.encode("utf-8"),
        _opt_bytes(out_reject),
        float(min_prm),
        1 if reject_first_error else 0,
        int(max_records or 0),
        _opt_bytes(pack_path),
    )
    return json.loads(_take_str(ptr))


def pack_info(pack_path: str) -> dict[str, Any]:
    ptr = _LIB.lexq_pack_info_json(pack_path.encode("utf-8"))
    return json.loads(_take_str(ptr))


def prompt_fingerprint(prompt: str) -> int:
    return int(_LIB.lexq_prompt_fingerprint(prompt.encode("utf-8")))


def diagnose_and_coach(
    response: str,
    spec: dict[str, Any] | str,
    steps: list[str] | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    steps_b = json.dumps(steps, separators=(",", ":")).encode("utf-8") if steps else None
    ptr = _LIB.lexq_diagnose_and_coach_lang_json(
        response.encode("utf-8"),
        steps_b,
        _spec_to_bytes(spec),
        lang.encode("utf-8"),
    )
    return json.loads(_take_str(ptr))


def generate_drill(
    family: str,
    tier: int = 3,
    count: int = 6,
    seed: int = 42,
    shard_id: int = 0,
    mode: str = "rlvr",
    exclude_fps: list[int] | set[int] | None = None,
    pack_path: str | None = None,
) -> list[dict[str, Any]]:
    ex_csv = ",".join(str(x) for x in exclude_fps) if exclude_fps else ""
    ptr = _LIB.lexq_generate_drill_jsonl(
        seed,
        shard_id,
        count,
        family.encode("utf-8"),
        int(tier),
        mode.encode("utf-8"),
        ex_csv.encode("utf-8"),
        _opt_bytes(pack_path),
    )
    return _parse_jsonl_or_error(_take_str(ptr))


def generate_lessons(
    pack_path: str,
    count: int = 8,
    seed: int = 2026,
    shard_id: int = 0,
    split: str = "all",
    core_first: bool = True,
    lang: str = "en",
    bridge_pack_path: str | None = None,
) -> list[dict[str, Any]]:
    ptr = _LIB.lexq_generate_lessons_jsonl_v2(
        seed,
        shard_id,
        count,
        split.encode("utf-8"),
        lang.encode("utf-8"),
        1 if core_first else 0,
        pack_path.encode("utf-8"),
        _opt_bytes(bridge_pack_path),
    )
    return _parse_jsonl_or_error(_take_str(ptr))


def generate_lesson_stream(
    out_dir: str,
    pack_path: str,
    target_tokens: int = 1_000_000,
    shard_tokens: int = 1_000_000,
    seed: int = 2026,
    start_shard_id: int = 0,
    split: str = "all",
    core_first: bool = True,
    compress: str = "zstd",
    lang: str = "en",
    bridge_pack_path: str | None = None,
) -> dict[str, Any]:
    ptr = _LIB.lexq_generate_lesson_stream_json_v2(
        out_dir.encode("utf-8"),
        seed,
        start_shard_id,
        target_tokens,
        shard_tokens,
        split.encode("utf-8"),
        lang.encode("utf-8"),
        1 if core_first else 0,
        compress.encode("utf-8"),
        pack_path.encode("utf-8"),
        _opt_bytes(bridge_pack_path),
    )
    return json.loads(_take_str(ptr))


__all__ = [
    "audit_dataset",
    "compute_grpo_reward",
    "diagnose_and_coach",
    "filter_dataset",
    "generate_drill",
    "generate_lesson_stream",
    "generate_lessons",
    "generate_samples",
    "generate_stream",
    "mine_hard_examples",
    "pack_info",
    "prompt_fingerprint",
    "score_prm",
    "verify_batch",
    "verify_response",
]

from __future__ import annotations

import ctypes
import json
import mmap
import os
import struct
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

_LIB.lexq_generate_curriculum_episodes_jsonl.argtypes = [ctypes.c_char_p]
_LIB.lexq_generate_curriculum_episodes_jsonl.restype = ctypes.c_void_p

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

_LIB.lexq_verify_batch_jsonl_lang.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
_LIB.lexq_verify_batch_jsonl_lang.restype = ctypes.c_void_p

_LIB.lexq_mine_hard_jsonl_lang.argtypes = [
    ctypes.c_uint64,
    ctypes.c_uint32,
    ctypes.c_size_t,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
]
_LIB.lexq_mine_hard_jsonl_lang.restype = ctypes.c_void_p

_LIB.lexq_filter_dataset_lang_json.argtypes = [
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_double,
    ctypes.c_int,
    ctypes.c_size_t,
    ctypes.c_char_p,
    ctypes.c_char_p,
]
_LIB.lexq_filter_dataset_lang_json.restype = ctypes.c_void_p

_LIB.lexq_generate_drill_jsonl_lang.argtypes = [
    ctypes.c_uint64,
    ctypes.c_uint32,
    ctypes.c_size_t,
    ctypes.c_char_p,
    ctypes.c_uint8,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
]
_LIB.lexq_generate_drill_jsonl_lang.restype = ctypes.c_void_p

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


def _raise_if_cabi_error(obj: Any) -> Any:
    if isinstance(obj, dict) and "error" in obj:
        err = obj["error"]
        if err == "UnsupportedInMilestone":
            raise RuntimeError(
                f"UnsupportedInMilestone (requires milestone {obj.get('milestone_required')})"
            )
        msg = str(err)
        lower = msg.lower()
        if any(
            tok in lower
            for tok in (
                "panic inside",
                "interior nul",
                "no such file",
                "os error",
                "i/o",
                "io error",
                "permission denied",
            )
        ):
            raise RuntimeError(msg)
        raise ValueError(msg)
    return obj


def verify_response(
    response: str, spec: dict[str, Any] | str, lang: str = "en"
) -> dict[str, Any]:
    ptr = _LIB.lexq_verify_response_lang(
        response.encode("utf-8"), _spec_to_bytes(spec), lang.encode("utf-8")
    )
    return _raise_if_cabi_error(json.loads(_take_str(ptr)))


def verify_batch(
    items: list[dict[str, Any]], lang: str = "en"
) -> list[dict[str, Any]]:
    payload = "\n".join(json.dumps(item, separators=(",", ":")) for item in items)
    ptr = _LIB.lexq_verify_batch_jsonl_lang(
        payload.encode("utf-8"), lang.encode("utf-8")
    )
    res = _raise_if_cabi_error(json.loads(_take_str(ptr)))
    if not isinstance(res, list):
        raise RuntimeError(f"unexpected verify_batch result: {type(res).__name__}")
    return [_raise_if_cabi_error(item) for item in res]


def score_prm(
    steps: list[str], spec: dict[str, Any] | str | None = None, lang: str = "en"
) -> dict[str, Any]:
    joined = (
        json.dumps(steps, separators=(",", ":")).encode("utf-8")
        if steps is not None
        else None
    )
    spec_b = _spec_to_bytes(spec) if spec is not None else None
    ptr = _LIB.lexq_score_prm_lang_json(joined, spec_b, lang.encode("utf-8"))
    return _raise_if_cabi_error(json.loads(_take_str(ptr)))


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
    return _raise_if_cabi_error(json.loads(_take_str(ptr)))


def _parse_jsonl_or_error(text: str) -> list[dict[str, Any]]:
    text = text.strip()
    if not text:
        return []
    first = json.loads(text.splitlines()[0])
    if (
        isinstance(first, dict)
        and "error" in first
        and "id" not in first
        and "episode_id" not in first
        and "lesson_id" not in first
    ):
        _raise_if_cabi_error(first)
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
    return _raise_if_cabi_error(json.loads(_take_str(ptr)))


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
    return _raise_if_cabi_error(json.loads(_take_str(ptr)))


def mine_hard_examples(
    failed_rules: dict[str, int] | list[str] | None = None,
    failed_domains: dict[str, int] | list[str] | None = None,
    count: int = 32,
    seed: int = 42,
    shard_id: int = 0,
    pack_path: str | None = None,
    lang: str = "en",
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

    ptr = _LIB.lexq_mine_hard_jsonl_lang(
        seed,
        shard_id,
        count,
        _to_csv(failed_rules).encode("utf-8"),
        _to_csv(failed_domains).encode("utf-8"),
        lang.encode("utf-8"),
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
    lang: str = "en",
) -> dict[str, Any]:
    ptr = _LIB.lexq_filter_dataset_lang_json(
        input_path.encode("utf-8"),
        out_pass.encode("utf-8"),
        _opt_bytes(out_reject),
        float(min_prm),
        1 if reject_first_error else 0,
        int(max_records or 0),
        lang.encode("utf-8"),
        _opt_bytes(pack_path),
    )
    return _raise_if_cabi_error(json.loads(_take_str(ptr)))


def pack_info(pack_path: str) -> dict[str, Any]:
    ptr = _LIB.lexq_pack_info_json(pack_path.encode("utf-8"))
    return _raise_if_cabi_error(json.loads(_take_str(ptr)))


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
    return _raise_if_cabi_error(json.loads(_take_str(ptr)))


def generate_drill(
    family: str,
    tier: int = 3,
    count: int = 6,
    seed: int = 42,
    shard_id: int = 0,
    mode: str = "rlvr",
    exclude_fps: list[int] | set[int] | None = None,
    pack_path: str | None = None,
    lang: str = "en",
) -> list[dict[str, Any]]:
    ex_csv = ",".join(str(x) for x in exclude_fps) if exclude_fps else ""
    ptr = _LIB.lexq_generate_drill_jsonl_lang(
        seed,
        shard_id,
        count,
        family.encode("utf-8"),
        int(tier),
        mode.encode("utf-8"),
        ex_csv.encode("utf-8"),
        lang.encode("utf-8"),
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
    return _raise_if_cabi_error(json.loads(_take_str(ptr)))


_LIB.lexq_generate_episodes_jsonl.argtypes = [
    ctypes.c_uint64,
    ctypes.c_uint32,
    ctypes.c_size_t,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_uint8,
    ctypes.c_char_p,
]
_LIB.lexq_generate_episodes_jsonl.restype = ctypes.c_void_p

_LIB.lexq_write_episodes_lxep.argtypes = [
    ctypes.c_char_p,
    ctypes.c_uint64,
    ctypes.c_uint32,
    ctypes.c_size_t,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_uint8,
    ctypes.c_char_p,
]
_LIB.lexq_write_episodes_lxep.restype = ctypes.c_void_p

_LIB.lexq_decode_episode_bin_json.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_LIB.lexq_decode_episode_bin_json.restype = ctypes.c_void_p

_LIB.lexq_audit_episode_json.argtypes = [ctypes.c_char_p]
_LIB.lexq_audit_episode_json.restype = ctypes.c_void_p

_LIB.lexq_verify_semantic_iso_json.argtypes = [ctypes.c_char_p]
_LIB.lexq_verify_semantic_iso_json.restype = ctypes.c_void_p

_LIB.lexq_score_twin_probe_json.argtypes = [ctypes.c_char_p]
_LIB.lexq_score_twin_probe_json.restype = ctypes.c_void_p

_LXEP_HEADER_STRUCT = struct.Struct("<4sIHHIQQQQQQ")
_LXEP_INDEX_STRUCT = struct.Struct("<QQQQIHH")
_LXEP_MAGIC = b"LXEP"
_LXEP_ENDIAN_BOM = 0x01020304


def generate_episodes(
    count: int = 24,
    seed: int = 2026,
    shard_id: int = 0,
    families: list[str] | str | None = None,
    split: str = "all",
    split_mode: str = "group",
    view: str = "full",
    include_contrasts: bool = True,
    pack_path: str | None = None,
) -> list[dict[str, Any]]:
    fam_csv = ",".join(families) if isinstance(families, list) else (families or "")
    ptr = _LIB.lexq_generate_episodes_jsonl(
        seed,
        shard_id,
        count,
        fam_csv.encode("utf-8"),
        split.encode("utf-8"),
        split_mode.encode("utf-8"),
        view.encode("utf-8"),
        1 if include_contrasts else 0,
        _opt_bytes(pack_path),
    )
    return _parse_jsonl_or_error(_take_str(ptr))


def write_episode_shard(
    out_path: str,
    count: int = 24,
    seed: int = 2026,
    shard_id: int = 0,
    families: list[str] | str | None = None,
    split: str = "all",
    split_mode: str = "group",
    view: str = "full",
    include_contrasts: bool = True,
    pack_path: str | None = None,
) -> dict[str, Any]:
    fam_csv = ",".join(families) if isinstance(families, list) else (families or "")
    ptr = _LIB.lexq_write_episodes_lxep(
        out_path.encode("utf-8"),
        seed,
        shard_id,
        count,
        fam_csv.encode("utf-8"),
        split.encode("utf-8"),
        split_mode.encode("utf-8"),
        view.encode("utf-8"),
        1 if include_contrasts else 0,
        _opt_bytes(pack_path),
    )
    return _raise_if_cabi_error(json.loads(_take_str(ptr)))


class EpisodeShard:
    """Zero-copy mmap reader over a `.lxep` WorldEpisode binary shard."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._file = self.path.open("rb")
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        self._view = memoryview(self._mm)
        total_len = len(self._view)
        if total_len < _LXEP_HEADER_STRUCT.size:
            self.close()
            raise ValueError("LXEP shard smaller than 64-byte header")
        (
            magic,
            fmt_ver,
            schema_ver,
            flags,
            bom,
            ep_count,
            index_off,
            payload_off,
            payload_len,
            checksum,
            _reserved,
        ) = _LXEP_HEADER_STRUCT.unpack_from(self._view, 0)
        if magic != _LXEP_MAGIC:
            self.close()
            raise ValueError(f"bad LXEP magic: {magic!r}")
        if fmt_ver != 1:
            self.close()
            raise ValueError(f"unsupported LXEP format version: {fmt_ver}")
        if schema_ver != 1:
            self.close()
            raise ValueError(f"unsupported WorldEpisode schema version: {schema_ver}")
        if bom != _LXEP_ENDIAN_BOM:
            self.close()
            raise ValueError(f"unsupported LXEP endian BOM: {bom:#x}")
        if index_off != _LXEP_HEADER_STRUCT.size:
            self.close()
            raise ValueError(
                f"invalid LXEP index_offset: {index_off} != {_LXEP_HEADER_STRUCT.size}"
            )
        expected_payload_off = _LXEP_HEADER_STRUCT.size + ep_count * _LXEP_INDEX_STRUCT.size
        if payload_off != expected_payload_off:
            self.close()
            raise ValueError(
                f"invalid LXEP payload_offset: {payload_off} != {expected_payload_off}"
            )
        if payload_off + payload_len != total_len:
            self.close()
            raise ValueError(
                f"LXEP payload length mismatch: {payload_off + payload_len} != {total_len}"
            )
        self.header: dict[str, Any] = {
            "format_version": fmt_ver,
            "schema_version": schema_ver,
            "flags": flags,
            "episode_count": ep_count,
            "index_offset": index_off,
            "payload_offset": payload_off,
            "payload_len": payload_len,
            "payload_xxh3_64": str(checksum),
        }

    def __len__(self) -> int:
        return int(self.header["episode_count"])

    def index_entry(self, idx: int) -> dict[str, Any]:
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)
        off = _LXEP_HEADER_STRUCT.size + idx * _LXEP_INDEX_STRUCT.size
        ep_id, group_id, compound_sig, rec_off, rec_len, surf_cnt, ent_cnt = (
            _LXEP_INDEX_STRUCT.unpack_from(self._view, off)
        )
        return {
            "episode_id": str(ep_id),
            "episode_group_id": str(group_id),
            "compound_sig": str(compound_sig),
            "record_offset": rec_off,
            "record_len": rec_len,
            "surface_count": surf_cnt,
            "entity_count": ent_cnt,
        }

    def raw_record_view(self, idx: int) -> memoryview:
        entry = self.index_entry(idx)
        rec_off = entry["record_offset"]
        rec_len = entry["record_len"]
        if rec_off + rec_len > self.header["payload_len"]:
            raise ValueError(
                f"LXEP record {idx} out of payload bounds: {rec_off + rec_len} > {self.header['payload_len']}"
            )
        start = self.header["payload_offset"] + rec_off
        end = start + rec_len
        if end > len(self._view):
            raise ValueError(
                f"LXEP record {idx} out of file bounds: {end} > {len(self._view)}"
            )
        return self._view[start:end]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        mv = self.raw_record_view(idx)
        try:
            if len(mv) == 0:
                raise ValueError(f"empty LXEP record at index {idx}")
            buf = (ctypes.c_char * len(mv)).from_buffer_copy(mv)
            raw_ptr = ctypes.addressof(buf)
            ptr = _LIB.lexq_decode_episode_bin_json(raw_ptr, len(mv))
            return _raise_if_cabi_error(json.loads(_take_str(ptr)))
        finally:
            mv.release()

    def group_indices(self, episode_group_id: str | int) -> list[int]:
        target = str(episode_group_id)
        return [
            i for i in range(len(self)) if self.index_entry(i)["episode_group_id"] == target
        ]

    def close(self) -> None:
        if getattr(self, "_view", None) is not None:
            self._view.release()
            self._view = None  # type: ignore[assignment]
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None  # type: ignore[assignment]
        if getattr(self, "_file", None) is not None:
            self._file.close()
            self._file = None  # type: ignore[assignment]

    def __enter__(self) -> EpisodeShard:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def open_episode_shard(path: str | Path) -> EpisodeShard:
    return EpisodeShard(path)


def audit_episode(episode: dict[str, Any] | str) -> dict[str, Any]:
    raw = episode if isinstance(episode, str) else json.dumps(episode, ensure_ascii=False)
    ptr = _LIB.lexq_audit_episode_json(raw.encode("utf-8"))
    return _raise_if_cabi_error(json.loads(_take_str(ptr)))


def verify_semantic_state(
    gold_entities: list[dict[str, Any]],
    gold_facts: list[dict[str, Any]],
    pred_entities: list[dict[str, Any]],
    pred_facts: list[dict[str, Any]],
    check_bitemporal: bool = True,
    check_source_reliability: bool = True,
    check_evidentiality: bool = True,
) -> dict[str, Any]:
    payload = json.dumps(
        {
            "gold_entities": gold_entities,
            "gold_facts": gold_facts,
            "pred_entities": pred_entities,
            "pred_facts": pred_facts,
            "check_bitemporal": check_bitemporal,
            "check_source_reliability": check_source_reliability,
            "check_evidentiality": check_evidentiality,
        },
        ensure_ascii=False,
    )
    ptr = _LIB.lexq_verify_semantic_iso_json(payload.encode("utf-8"))
    return _raise_if_cabi_error(json.loads(_take_str(ptr)))


def score_twin_probe(orig_ok: bool, variants: list[dict[str, Any]]) -> dict[str, Any]:
    payload = json.dumps({"orig_ok": orig_ok, "variants": variants}, ensure_ascii=False)
    ptr = _LIB.lexq_score_twin_probe_json(payload.encode("utf-8"))
    return _raise_if_cabi_error(json.loads(_take_str(ptr)))


def generate_curriculum_episodes(spec: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    payload = json.dumps(spec, ensure_ascii=False)
    ptr = _LIB.lexq_generate_curriculum_episodes_jsonl(payload.encode("utf-8"))
    data = _raise_if_cabi_error(json.loads(_take_str(ptr)))
    raw_jsonl = data["episodes_jsonl"]
    episodes = [json.loads(line) for line in raw_jsonl.splitlines() if line.strip()]
    return episodes, data["report"]


__all__ = [
    "EpisodeShard",
    "audit_dataset",
    "audit_episode",
    "compute_grpo_reward",
    "diagnose_and_coach",
    "filter_dataset",
    "generate_curriculum_episodes",
    "generate_drill",
    "generate_episodes",
    "generate_lesson_stream",
    "generate_lessons",
    "generate_samples",
    "generate_stream",
    "mine_hard_examples",
    "open_episode_shard",
    "pack_info",
    "prompt_fingerprint",
    "score_prm",
    "score_twin_probe",
    "verify_batch",
    "verify_response",
    "verify_semantic_state",
    "write_episode_shard",
]

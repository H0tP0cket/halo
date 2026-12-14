"""Bind verifier cache entries to their input contract, output bytes and exact set of work keys."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

try:
    from huggingface_hub import HfApi
except ImportError:
    HfApi = None


def fingerprint(*parts: Any) -> str:
    """Return a deterministic SHA-256 for JSON values, independent of object key ordering."""
    digest = hashlib.sha256()
    encoder = json.JSONEncoder(sort_keys=True, separators=(",", ":"), allow_nan=False)
    for chunk in encoder.iterencode(parts):
        digest.update(chunk.encode())
    return digest.hexdigest()


def file_hash(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _manifest(output: Path) -> Path:
    return output.with_name(output.name + ".cache.json")


def cache_hit(output: Path, digest: str) -> bool:
    """An unsigned legacy output or interrupted write cannot prove a cache hit."""
    if not output.is_file():
        return False
    try:
        recorded = json.loads(_manifest(output).read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return False
    return (
        isinstance(recorded, dict)
        and recorded.get("input_sha256") == digest
        and recorded.get("output_sha256") == file_hash(output)
    )


def publish_cache(output: Path, digest: str) -> None:
    """Publish only after the job has finished and checked its work keys."""
    record = {"input_sha256": digest, "output_sha256": file_hash(output)}
    _manifest(output).write_text(json.dumps(record) + "\n", encoding="utf-8")


def _unique_keys(rows: Iterable[Mapping[str, Any]], fields: tuple[str, ...], label: str) -> set[tuple]:
    keys = set()
    for row in rows:
        key = tuple(row[field] for field in fields)
        if key in keys:
            raise ValueError(f"Duplicate {label} key for {fields}: {key}")
        keys.add(key)
    return keys


def require_keys(
    rows: Iterable[Mapping[str, Any]], expected: Iterable[Mapping[str, Any]], fields: tuple[str, ...]
) -> None:
    """Reject duplicates on either side and unequal input and output identities."""
    required = _unique_keys(expected, fields, "input")
    observed = _unique_keys(rows, fields, "output")
    if required != observed:
        raise ValueError(
            f"Mismatched {fields}: missing {len(required - observed)}, unexpected {len(observed - required)}"
        )


def validate_prompts(prompts: list[dict[str, Any]]) -> None:
    if not prompts:
        raise ValueError("Expected at least one prompt")
    _unique_keys(({"prompt_idx": int(p["prompt_idx"])} for p in prompts), ("prompt_idx",), "prompt")


def validate_rollouts(rows, jobs, model: str) -> None:
    """Check request identity even when the number of samples happens to agree."""
    expected = (
        {
            "prompt_idx": int(p["prompt_idx"]),
            "sample_idx": i,
            "model": model,
            "instance_id": p["instance_id"],
            "candidate_patch_sha256": p.get("candidate_patch_sha256", ""),
            "pack_sha256": p.get("pack_sha256", ""),
        }
        for p, i in jobs
    )
    require_keys(
        rows, expected, ("prompt_idx", "sample_idx", "model", "instance_id", "candidate_patch_sha256", "pack_sha256")
    )


def generation_digest(model: str, prompts: list[dict], template: str, settings: dict, sources: list[Path]) -> str:
    """Bind reuse to checkpoint contents, runtime, sampling, prompt order and renderer."""
    local = Path(model)
    if local.is_dir():
        # Include weights, tokenizer and config even if the run tag and directory name were reused.
        revision = {
            p.name: file_hash(p)
            for p in sorted(local.iterdir())
            if p.is_file() and p.suffix in {".json", ".safetensors", ".bin", ".model", ".txt", ".jinja", ".py"}
        }
        if not revision:
            raise ValueError(f"Cannot identify checkpoint contents in {model}")
    else:
        if HfApi is None:
            raise RuntimeError("Install huggingface_hub to identify remote model revisions")

        revision = HfApi().model_info(model).sha
        if not revision:
            raise ValueError(f"Cannot identify model revision for {model}")
    parser = Path("/opt/gpt_oss_reasoning_parser.py")
    runtime = {name: importlib.metadata.version(name) for name in ("vllm", "transformers", "torch")}
    return fingerprint(
        revision,
        file_hash(parser) if parser.is_file() else None,
        prompts,
        template,
        settings,
        runtime,
        [file_hash(src) for src in sources],
        file_hash(Path(__file__)),
        file_hash(Path(__file__).with_name("rollout_capture.py")),
    )


def rollout_jobs(prompts: list[dict], k_broken: int, k_clean: int) -> list[tuple[dict, int]]:
    validate_prompts(prompts)
    jobs = []
    for row in prompts:
        count = int(row.get("k_override", k_clean if row.get("candidate_is_clean") else k_broken))
        start = int(row.get("sample_idx_start", 0))
        if count < 0 or start < 0:
            raise ValueError("Negative rollout count or sample_idx_start")
        jobs.extend((row, start + i) for i in range(count))
    return jobs

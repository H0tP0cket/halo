"""Grade-shard identities and exact rollout joins shared by HF Jobs and Modal."""

from __future__ import annotations

import importlib.metadata
import json
import sys
from pathlib import Path
from typing import Any

if __package__:
    from .artifact_cache import cache_hit, file_hash, fingerprint, require_keys
else:
    from artifact_cache import cache_hit, file_hash, fingerprint, require_keys


def load_tasks(path: Path) -> dict[str, dict[str, Any]]:
    tasks = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            task = json.loads(line)
            iid = task["instance_id"]
            if iid in tasks:
                raise ValueError(f"Duplicate task {iid!r} in {path}")
            tasks[iid] = task
    return tasks


def validate_grades(rows: list[dict], expected: list[dict], *, regrade: bool = False) -> None:
    """Enforce the same unique integer keys builders consume, and check the associated candidate and generation."""

    def keys(records: list[dict]) -> list[dict]:
        return [
            {
                "source": r["src"] if regrade else "",
                "prompt": int(r["prompt_idx"]),
                "sample": int(r.get("sample_idx", 0)),
                "identity": tuple(
                    r.get(k)
                    for k in (
                        "instance_id",
                        "candidate_is_clean",
                        "candidate_patch_sha256",
                        "pack_sha256",
                        "model_tag",
                        "seed",
                        "capture_sha256",
                        "sampling_seed",
                        "prompt_token_ids_sha256",
                        "code_sha256",
                    )
                ),
            }
            for r in records
        ]

    fields = ("source", "prompt", "sample")
    got = keys(rows)
    want = got if rows is expected else keys(expected)
    require_keys(got, want, fields)
    if got is not want:
        require_keys(got, want, (*fields, "identity"))


def load_rollouts(path: Path) -> list[dict]:
    """Reject duplicate sample keys before scheduling shards, including duplicates spanning different tasks."""
    rows = []
    with path.open("rb") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            # Keep the lossless trace in the rollout archive. Only its digest needs to travel to the grader.
            if "completion_token_ids" in row:
                row["capture_sha256"] = fingerprint(
                    row.pop("prompt_token_ids"), row.pop("completion_token_ids"), row.pop("raw_completion_text")
                )
            rows.append(row)
    validate_grades(rows, rows)
    return rows


def grading_digest(
    groups: list[dict],
    *,
    worker: Path,
    harness: Path,
    snapshot_dirs: tuple[Path, ...],
    image: str,
    prompts: Path | None = None,
    **settings: Any,
) -> str:
    """Bind the grade to the actual grader sources, execution inputs and runtime seen by the worker."""
    snapshots = {}
    for bundle in groups:
        iid = bundle["task"]["instance_id"]
        snapshot = next((d / f"{iid}.tar.gz" for d in snapshot_dirs if (d / f"{iid}.tar.gz").is_file()), None)
        snapshots[iid] = file_hash(snapshot) if snapshot else None
    sources = {
        p.relative_to(harness).as_posix(): file_hash(p)
        for p in harness.rglob("*")
        if p.suffix in {".py", ".jinja"} and p.is_file()
    }
    packages = sorted(
        (d.metadata["Name"], d.version or "") for d in importlib.metadata.distributions() if d.metadata.get("Name")
    )
    return fingerprint(
        groups,
        settings,
        file_hash(prompts) if prompts else None,
        snapshots,
        sources,
        file_hash(worker),
        file_hash(Path(__file__)),
        image,
        sys.version,
        packages,
    )


def cached_grades(output: Path, digest: str, expected: list[dict], *, regrade: bool = False) -> list[dict] | None:
    if not cache_hit(output, digest):
        return None
    rows = [json.loads(ln) for ln in output.read_text(encoding="utf-8").splitlines() if ln.strip()]
    validate_grades(rows, expected, regrade=regrade)
    return rows

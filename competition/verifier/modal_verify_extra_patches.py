"""Check unused OpenHands patches against each train task's hidden tests, so verified ones can join train.

The public OpenHands trajectory set holds several runs per task and the splits kept at most two patches of each
kind. For every task this reads the runs the task does not hold yet, drops any whose edit repeats a held one, and
runs the hidden tests on the rest. The task's own patches run too, as controls with a known answer.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import fsspec
import modal
import pyarrow.parquet as pq

_VERIFIER_DIR = Path(__file__).resolve().parent if modal.is_local() else Path("/workspace/competition/verifier")
if str(_VERIFIER_DIR) not in sys.path:
    sys.path.insert(0, str(_VERIFIER_DIR))

from harness.hidden_tests import (  # noqa: E402
    VERDICT_FAIL,
    VERDICT_PASS,
    HiddenTestSetupError,
    build_hidden_test_bench,
    run_hidden_tests,
)
from harness.patch_utils import changed_line_signature, ensure_trailing_newline, strip_test_hunks  # noqa: E402
from harness.preflight import scan_prompt_injection  # noqa: E402
from harness.task_records import held_patches  # noqa: E402

logger = logging.getLogger(__name__)

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VOL_NAME = "halo-verifier-vol"
OPENHANDS_RUNS = "nebius/SWE-rebench-openhands-trajectories"
OPENHANDS_PAIR_GROUP = f"{OPENHANDS_RUNS}|openhands"
TASK_SPECS = "nebius/SWE-rebench"
TASK_SPLITS = ("filtered", "test")
TASK_SPEC_COLUMNS = [
    "repo", "base_commit", "patch", "test_patch", "FAIL_TO_PASS", "problem_statement", "created_at", "license_name",
]
HTTP_HEADERS = {"User-Agent": "dataset-reader"}
# The hidden-test verdict each kind of patch must get to be kept.
EXPECTED_VERDICT = {"buggy": VERDICT_FAIL, "clean": VERDICT_PASS}

app = modal.App("halo-verifier-extra-patches")
image = modal.Image.from_registry(HALO_IMAGE)
if modal.is_local():
    image = image.add_local_dir(
        str(Path(__file__).resolve().parents[2]),
        remote_path="/workspace",
        ignore=[".git", ".git/**", "checkpoints", "checkpoints/**", "*.log", "__pycache__", "**/__pycache__/**"],
    )
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)


def select_new_candidates(
    gold_patch: str, held: list[str], runs: list[tuple[bool, str]], *, max_broken: int, max_good: int
) -> list[dict[str, Any]]:
    """Pick the OpenHands patches worth checking for one task from its (resolved, raw patch) runs.

    A run is dropped when it edits no Python source, carries instruction-like text, or makes the same edit as
    the true fix, a patch in `held` or an earlier pick. Good patches are capped at the number of broken ones
    picked, shortest first, so a task never gains more good prompts than broken ones.
    """
    gold, _, _ = strip_test_hunks(gold_patch, remove_git_index=False, strip_binary_and_junk=True)
    seen = {changed_line_signature(gold)} | {changed_line_signature(patch) for patch in held}
    picked: dict[str, list[dict[str, Any]]] = {"buggy": [], "clean": []}
    for resolved, raw in sorted(runs, key=lambda run: (run[0], len(run[1]) if run[0] else 0)):
        if not raw.strip() or ("diff --git" not in raw and "--- " not in raw):
            continue
        patch, _, kept = strip_test_hunks(ensure_trailing_newline(raw), remove_git_index=False, strip_binary_and_junk=True)
        if not patch.strip() or not any(path.endswith(".py") for path in kept):
            continue
        signature = changed_line_signature(patch)
        if signature in seen or scan_prompt_injection(patch):
            continue
        kind = "clean" if resolved else "buggy"
        limit = min(max_good, len(picked["buggy"])) if resolved else max_broken
        if len(picked[kind]) >= limit:
            continue
        seen.add(signature)
        patch = ensure_trailing_newline(patch)
        picked[kind].append({
            "kind": kind,
            "source": OPENHANDS_RUNS,
            "model": "openhands",
            "pair_group": OPENHANDS_PAIR_GROUP,
            "patch": patch,
            "patch_sha256": hashlib.sha256(patch.encode("utf-8")).hexdigest(),
        })
    return picked["buggy"] + picked["clean"]


def read_parquet_rows(dataset: str, split: str, columns: list[str], instance_ids: set[str] | None) -> list[dict[str, Any]]:
    """Return the given columns of a public HuggingFace dataset split, for every row or for the given tasks only."""
    listing = urllib.request.Request(
        f"https://datasets-server.huggingface.co/parquet?dataset={dataset}&config=default&split={split}",
        headers=HTTP_HEADERS,
    )
    with urllib.request.urlopen(listing, timeout=60) as response:
        urls = [f["url"] for f in json.loads(response.read())["parquet_files"] if f["split"] == split]
    out: list[dict[str, Any]] = []
    for url in urls:
        http = fsspec.filesystem("https", block_size=4 * 1024 * 1024, client_kwargs={"headers": HTTP_HEADERS})
        with http.open(url, "rb") as handle:
            parquet = pq.ParquetFile(handle)
            for group in range(parquet.num_row_groups):
                ids = parquet.read_row_group(group, columns=["instance_id"])["instance_id"].to_pylist()
                keep = [i for i, iid in enumerate(ids) if instance_ids is None or iid in instance_ids]
                if not keep:
                    continue
                rows = parquet.read_row_group(group, columns=columns).to_pydict()
                out.extend({"instance_id": ids[i], **{col: rows[col][i] for col in columns}} for i in keep)
    return out


def is_resolved(flag: Any) -> bool:
    return str(flag).strip().lower() in ("true", "1")


@app.function(image=image, cpu=4.0, memory=16384, timeout=1800)
def read_openhands_runs(instance_ids: list[str]) -> dict[str, list[tuple[bool, str]]]:
    """Return every distinct (resolved, raw patch) run the OpenHands trajectory set holds for the given tasks."""
    runs: dict[str, dict[tuple[bool, str], None]] = defaultdict(dict)
    for row in read_parquet_rows(OPENHANDS_RUNS, "train", ["resolved", "model_patch"], set(instance_ids)):
        if row["model_patch"]:
            runs[row["instance_id"]][(is_resolved(row["resolved"]), str(row["model_patch"]))] = None
    return {iid: list(seen) for iid, seen in runs.items()}


@app.function(image=image, cpu=4.0, memory=16384, timeout=1800)
def count_openhands_runs() -> dict[str, tuple[int, int]]:
    """Return (resolved runs, unresolved runs) for every task in the OpenHands trajectory set."""
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for row in read_parquet_rows(OPENHANDS_RUNS, "train", ["resolved"], None):
        counts[row["instance_id"]][0 if is_resolved(row["resolved"]) else 1] += 1
    return {iid: (n[0], n[1]) for iid, n in counts.items()}


@app.function(image=image, cpu=4.0, memory=16384, timeout=1800)
def read_task_specs(instance_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Return the SWE-rebench task row of each given task, with the split it was read from."""
    specs: dict[str, dict[str, Any]] = {}
    for split in TASK_SPLITS:
        for row in read_parquet_rows(TASK_SPECS, split, TASK_SPEC_COLUMNS, set(instance_ids)):
            specs.setdefault(row["instance_id"], {**row, "source_split": f"rebench:{split}"})
    return specs


def check_task(bundle: dict[str, Any], *, uv_bin: str, uv_cache_dir: Path, pytest_prefix: tuple[str, ...]) -> dict[str, Any]:
    """Run the hidden tests on one task's controls and candidates and return their verdicts.

    `bundle` holds the task record, `controls` (patches with a known verdict) and `candidates` (new patches).
    """
    task = bundle["task"]
    root = Path(tempfile.mkdtemp(prefix="hxp_"))
    out: dict[str, Any] = {"instance_id": task["instance_id"], "setup": "OK", "controls": [], "candidates": []}
    try:
        bench = build_hidden_test_bench(
            repo=task["repo"],
            base_commit=task["base_commit"],
            test_patch=task["test_patch"],
            fail_to_pass=task["f2p"],
            pinned_wheels=task["pinned_wheels"] if task["install_mode"] == "pinned_wheels" else [],
            root=root,
            uv_bin=uv_bin,
            uv_cache_dir=uv_cache_dir,
            pytest_prefix=pytest_prefix,
        )
        for idx, control in enumerate(bundle["controls"]):
            run = run_hidden_tests(bench, control["patch"], f"control_{idx}")
            out["controls"].append({
                "kind": control["kind"], "patch_sha256": control["patch_sha256"], "verdict": run.verdict,
            })
        for idx, cand in enumerate(bundle["candidates"]):
            run = run_hidden_tests(bench, cand["patch"], f"new_{idx}")
            out["candidates"].append({
                **cand, "verdict": run.verdict, "failed": run.failed, "errors": run.errors, "executed": run.executed,
            })
    except HiddenTestSetupError as exc:
        out["setup"] = exc.reason
    except subprocess.TimeoutExpired:
        out["setup"] = "SETUP_TIMEOUT"
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return out


@app.function(image=image, cpu=4.0, memory=8192, timeout=3600)
def check_shard(shard_idx: int, bundles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Check every task bundle of one shard, four tasks at a time."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    started = time.monotonic()
    probe = subprocess.run(["unshare", "-rn", "true"], capture_output=True, timeout=10, check=False)
    pytest_prefix = ("unshare", "-rn") if probe.returncode == 0 else ()
    uv_bin = shutil.which("uv")
    if uv_bin is None:
        raise RuntimeError("check_shard: `uv` is not on PATH, so pinned wheels cannot be installed; run on the Halo image.")
    uv_cache_dir = Path(tempfile.mkdtemp(prefix="hxp_uv_"))

    def check(bundle: dict[str, Any]) -> dict[str, Any]:
        return check_task(bundle, uv_bin=uv_bin, uv_cache_dir=uv_cache_dir, pytest_prefix=pytest_prefix)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(check, bundles))
    logger.info("[EXTRA %d] %d tasks in %.0fs", shard_idx, len(results), time.monotonic() - started)
    return results


def summarize_checks(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Count setups, control agreement and verified candidates over all checked tasks."""
    controls = [c for r in results for c in r["controls"]]
    candidates = [c for r in results for c in r["candidates"]]
    verified = [c for c in candidates if c["verdict"] == EXPECTED_VERDICT[c["kind"]]]
    return {
        "tasks": len(results),
        "setup": dict(Counter(r["setup"] for r in results)),
        "controls": len(controls),
        "controls_agreeing": sum(c["verdict"] == EXPECTED_VERDICT[c["kind"]] for c in controls),
        "control_verdicts": dict(Counter(f"{c['kind']}:{c['verdict']}" for c in controls)),
        "candidates": dict(Counter(c["kind"] for c in candidates)),
        "candidate_verdicts": dict(Counter(f"{c['kind']}:{c['verdict']}" for c in candidates)),
        "verified": dict(Counter(c["kind"] for c in verified)),
        "tasks_gaining_a_broken_patch": len({r["instance_id"] for r in results for c in r["candidates"] if c in verified and c["kind"] == "buggy"}),
        "broken_verified_by_assertion": sum(c["kind"] == "buggy" and c["failed"] > 0 for c in verified),
    }


@app.local_entrypoint()
def main(
    tasks_jsonl: str = "~/.halo_verifier_runs/splits_v2/train_tasks.jsonl",
    out_json: str = "~/.halo_verifier_runs/splits_v3/train_extra_patches.json",
    max_broken: int = 6,
    max_good: int = 3,
    limit_tasks: int = 0,
    n_shards: int = 12,
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    lines = Path(tasks_jsonl).expanduser().read_text(encoding="utf-8").splitlines()
    tasks = {t["instance_id"]: t for t in (json.loads(ln) for ln in lines if ln.strip())}
    runs = read_openhands_runs.remote(sorted(tasks))
    bundles = []
    for iid in sorted(tasks):
        held = [{"kind": kind, **entry} for kind, entry, _ in held_patches(tasks[iid])]
        candidates = select_new_candidates(
            tasks[iid]["gold_patch"], [h["patch"] for h in held], runs.get(iid, []), max_broken=max_broken, max_good=max_good
        )
        if candidates:
            bundles.append({"task": tasks[iid], "controls": held, "candidates": candidates})
    if limit_tasks > 0:
        bundles = bundles[:limit_tasks]
    n_new = sum(len(b["candidates"]) for b in bundles)
    logger.info("[EXTRA] %d tasks hold %d unused OpenHands patches to check", len(bundles), n_new)

    shards = [bundles[i::n_shards] for i in range(min(n_shards, len(bundles)))]
    results = [row for shard in check_shard.map(range(len(shards)), shards) for row in shard]
    results.sort(key=lambda r: r["instance_id"])
    summary = summarize_checks(results)
    out_path = Path(out_json).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"summary": summary, "tasks": results}), encoding="utf-8")
    logger.info("%s", json.dumps({**summary, "saved_to": str(out_path)}, indent=2))

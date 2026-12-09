"""Re-run already-graded winning tests (CATCH / REPRO) against every candidate patch a task has on disk.

A winner was graded against one candidate only. This runs it on the primary broken and good patches and on
the spare broken and good patches, so a test that fails a second valid fix is marked brittle and a test
written without seeing the patch is checked against the broken patch for the first time.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VOL_NAME = "halo-verifier-vol"
WINNER_TIERS = ("CATCH", "REPRO")
# Variant slots of ProvisionedTaskEnv, in the order they are reported.
VARIANT_SLOTS = ("buggy", "clean", "extra_buggy", "extra_clean")

app = modal.App("halo-verifier-regrade-multipatch")
image = modal.Image.from_registry(HALO_IMAGE)
if modal.is_local():
    image = image.add_local_dir(
        str(Path(__file__).resolve().parents[2]),
        remote_path="/workspace",
        ignore=[".git", ".git/**", "checkpoints", "checkpoints/**", "*.log", "__pycache__", "**/__pycache__/**"],
    )
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)


@app.function(image=image, cpu=8.0, memory=24576, timeout=1800, volumes={"/vol": vol})
def regrade_shard(shard_idx: int, task_groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return one row per winner with its PASS / FAIL / ERROR outcome on each available variant slot."""
    import hashlib
    import shutil
    import subprocess
    import sys
    import tarfile
    import tempfile
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed

    sys.path.insert(0, "/workspace/competition/verifier")
    from harness.env_provisioner import EnvProvisioner
    from harness.grader import ExecutionCache, VerifierGrader

    vol.reload()
    t0 = time.monotonic()
    uv_bin = shutil.which("uv") or ""
    snap_dir = Path("/vol/splits_v2/snapshots_all")

    def regrade_one_task(bundle: dict[str, Any]) -> list[dict[str, Any]]:
        task = bundle["task"]
        iid = task["instance_id"]
        tmp = Path(tempfile.mkdtemp(prefix=f"hmp_{shard_idx}_"))
        try:
            extra_pp: list[Path] = []
            if task.get("install_mode") == "pinned_wheels" and task.get("pinned_wheels"):
                if not uv_bin:
                    raise RuntimeError("uv binary missing for pinned_wheels task")
                wheel_dir = tmp / "_wheels"
                ins = subprocess.run(
                    [
                        uv_bin, "pip", "install", "--only-binary=:all:", "--no-build-isolation",
                        "--cache-dir", str(tmp / "_uv_cache"), "--target", str(wheel_dir), *task["pinned_wheels"],
                    ],
                    capture_output=True, text=True, timeout=60,
                )
                if ins.returncode != 0:
                    raise RuntimeError(f"uv wheel install failed rc={ins.returncode}: {ins.stderr[:240]}")
                extra_pp.append(wheel_dir)

            prov = EnvProvisioner(
                python_bin=sys.executable,
                work_root=tmp / "prov",
                repo_cache_dir=tmp / "repo_cache",
                exec_root=tmp / "exec_sb",
                extra_pythonpath=extra_pp,
            )
            grader = VerifierGrader(
                provisioner=prov,
                cache=ExecutionCache(db_path=tmp / "cache.sqlite"),
                timeout_sec=10,
                check_flaky=True,
                block_network=True,
            )
            patches = dict(
                task_id=iid,
                repo=task["repo"],
                base_commit=task["base_commit"],
                gold_patch=task["gold_patch"],
                candidate_patch=task["buggy_patch"]["patch"],
                clean_candidate_patch=task["clean_patch"]["patch"],
                pool_patches=[p["patch"] for p in task.get("extra_clean_patches") or []],
                other_buggy_patches=[p["patch"] for p in task.get("extra_buggy_patches") or []],
            )
            snapshot = snap_dir / f"{iid}.tar.gz"
            if snapshot.is_file():
                src_base = tmp / "src_base"
                src_base.mkdir(parents=True, exist_ok=True)
                with tarfile.open(snapshot, "r:gz") as tf:
                    tf.extractall(src_base, filter="data")
                env = prov.provision_from_local_dir(source_base_dir=src_base, **patches)
            else:
                env = prov.provision(**patches)

            variants = {
                "buggy": env.candidate,
                "clean": env.clean_candidate,
                "extra_buggy": env.other_buggy[0] if env.other_buggy else None,
                "extra_clean": env.pool[0] if env.pool else None,
            }
            rows: list[dict[str, Any]] = []
            for winner in bundle["winners"]:
                code = winner["extracted_code"]
                sha = hashlib.sha256(code.encode("utf-8")).hexdigest()
                outcomes: dict[str, str] = {}
                for slot, variant in variants.items():
                    if variant is None:
                        outcomes[slot] = ""
                        continue
                    res, _ = grader._run_test_code_on_variant(env=env, variant=variant, test_code=code, test_sha=sha)
                    outcomes[slot] = res.outcome.value
                rows.append({**{k: v for k, v in winner.items() if k != "extracted_code"}, "outcomes": outcomes})
            return rows
        except Exception as exc:
            return [
                {
                    **{k: v for k, v in winner.items() if k != "extracted_code"},
                    "outcomes": {},
                    "regrade_error": f"{type(exc).__name__}:{str(exc)[:200]}",
                }
                for winner in bundle["winners"]
            ]
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    out: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(regrade_one_task, b) for b in task_groups]
        for done, fut in enumerate(as_completed(futs), 1):
            out.extend(fut.result())
            if done % 10 == 0 or done == len(task_groups):
                print(
                    f"[REGRADE SHARD {shard_idx}] tasks {done}/{len(task_groups)} rows={len(out)} "
                    f"{time.monotonic() - t0:.0f}s",
                    flush=True,
                )
    return out


def summarize_regraded(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Count, per source file, how many winners are brittle and how many reject each broken patch."""
    by_src: dict[str, Counter[str]] = defaultdict(Counter)
    for r in rows:
        c = by_src[r["src"]]
        o = r["outcomes"]
        c["winners"] += 1
        if not o:
            c["regrade_error"] += 1
            continue
        if o.get("extra_clean"):
            c["has_extra_clean"] += 1
            c["brittle_fails_extra_clean"] += o["extra_clean"] != "PASS"
        if o.get("extra_buggy"):
            c["has_extra_buggy"] += 1
            c["rejects_extra_buggy"] += o["extra_buggy"] == "FAIL"
        c["rejects_primary_buggy"] += o.get("buggy") == "FAIL"
        c["rejects_primary_clean"] += o.get("clean") == "FAIL"
        # A winner graded against its own candidate must reproduce that stored outcome.
        own = o.get("clean" if r["candidate_is_clean"] else "buggy")
        if r.get("cand_outcome") and own:
            c["own_side_checked"] += 1
            c["own_side_reproduced"] += own == r["cand_outcome"]
    return {src: dict(c) for src, c in sorted(by_src.items())}


@app.local_entrypoint()
def main(
    graded_jsonl: str,
    tasks_jsonl: str,
    out_jsonl: str,
    n_shards: int = 16,
    limit_tasks: int = 0,
) -> None:
    """`graded_jsonl` is a comma-separated list of graded rollout files; each file's stem tags its rows."""
    tasks = {
        r["instance_id"]: r
        for r in (json.loads(ln) for ln in Path(tasks_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in (Path(p.strip()).expanduser() for p in graded_jsonl.split(",") if p.strip()):
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            if row.get("tier") not in WINNER_TIERS or not row.get("extracted_code"):
                continue
            if row["instance_id"] not in tasks:
                raise ValueError(f"{path.name}: instance_id {row['instance_id']} is not in {tasks_jsonl}")
            by_task[row["instance_id"]].append({
                "src": path.stem,
                "prompt_idx": int(row["prompt_idx"]),
                "sample_idx": int(row.get("sample_idx", 0)),
                "instance_id": row["instance_id"],
                "arm": row.get("arm", ""),
                "candidate_is_clean": bool(row["candidate_is_clean"]),
                "tier": row["tier"],
                "cand_outcome": row.get("cand_outcome", ""),
                "extracted_code": row["extracted_code"],
            })

    task_ids = sorted(by_task)
    if limit_tasks > 0:
        task_ids = task_ids[:limit_tasks]
    bundles = [{"task": tasks[iid], "winners": by_task[iid]} for iid in task_ids]
    shards: list[list[dict[str, Any]]] = [[] for _ in range(max(1, min(n_shards, len(bundles))))]
    for i, b in enumerate(bundles):
        shards[i % len(shards)].append(b)
    print(f"[REGRADE] {sum(len(b['winners']) for b in bundles)} winners over {len(bundles)} tasks, {len(shards)} shards")

    rows: list[dict[str, Any]] = []
    for res in regrade_shard.map(list(range(len(shards))), shards):
        rows.extend(res)
    rows.sort(key=lambda r: (r["src"], r["prompt_idx"], r["sample_idx"]))

    out_p = Path(out_jsonl).expanduser()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"slots": list(VARIANT_SLOTS), "by_source": summarize_regraded(rows), "saved_to": str(out_p)}
    out_p.with_name(out_p.stem + "_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

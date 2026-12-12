"""Re-run already-graded winning tests (CATCH / REPRO) against every candidate patch a task has on disk.

A winner was graded against one candidate only. This runs it on the primary broken and good patches and on
the spare broken and good patches, so a test that fails a second valid fix is marked brittle and a test
written without seeing the patch is checked against the broken patch for the first time.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent) if modal.is_local() else "/workspace/competition/verifier")
from grading_cache import load_rollouts, load_tasks, validate_grades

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
    import shutil
    import subprocess
    import tarfile
    import tempfile
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from harness.env_provisioner import EnvProvisioner
    from harness.grader import ExecutionCache, VerifierGrader

    vol.reload()
    t0 = time.monotonic()
    uv_bin = shutil.which("uv") or ""
    snap_dirs = (
        Path("/vol/splits_v2/snapshots_all"),
        Path("/vol/splits_v2/test_snapshots"),
        Path("/vol/splits_v4/snapshots_all"),
    )
    import importlib.metadata as _im
    halo_excludes_p = Path(f"/tmp/halo_excludes_regrade_{shard_idx}.txt")
    halo_pkgs = sorted(
        {d.metadata["Name"].strip().lower().replace("_", "-") for d in _im.distributions() if d.metadata.get("Name")}
    )
    halo_excludes_p.write_text("\n".join(halo_pkgs) + "\n", encoding="utf-8")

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
                        uv_bin, "pip", "install", "--excludes", str(halo_excludes_p),
                        "--cache-dir", str(tmp / "_uv_cache"), "--target", str(wheel_dir), *task["pinned_wheels"],
                    ],
                    capture_output=True, text=True, timeout=90,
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
            snapshot = next((d / f"{iid}.tar.gz" for d in snap_dirs if (d / f"{iid}.tar.gz").is_file()), None)
            if snapshot is not None:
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
                # Grade against ALL verified extra broken & extra clean siblings (full sibling denominator!)
                other_buggy_outcomes: list[str] = []
                for idx_ob, ob_var in enumerate(env.other_buggy or []):
                    if idx_ob == 0 and outcomes.get("extra_buggy"):
                        other_buggy_outcomes.append(outcomes["extra_buggy"])
                    else:
                        res_ob, _ = grader._run_test_code_on_variant(env=env, variant=ob_var, test_code=code, test_sha=sha)
                        other_buggy_outcomes.append(res_ob.outcome.value)
                pool_outcomes: list[str] = []
                for idx_pl, pl_var in enumerate(env.pool or []):
                    if idx_pl == 0 and outcomes.get("extra_clean"):
                        pool_outcomes.append(outcomes["extra_clean"])
                    else:
                        res_pl, _ = grader._run_test_code_on_variant(env=env, variant=pl_var, test_code=code, test_sha=sha)
                        pool_outcomes.append(res_pl.outcome.value)
                n_ob = len(other_buggy_outcomes)
                n_ob_killed = sum(1 for o in other_buggy_outcomes if o == "FAIL")
                n_pl = len(pool_outcomes)
                all_clean_pass = (outcomes.get("clean") in ("PASS", "")) and all(o == "PASS" for o in pool_outcomes)
                rows.append({
                    **{k: v for k, v in winner.items() if k != "extracted_code"},
                    "outcomes": outcomes,
                    "other_buggy_outcomes": other_buggy_outcomes,
                    "pool_outcomes": pool_outcomes,
                    "n_other_buggy": n_ob,
                    "n_other_buggy_killed": n_ob_killed,
                    "other_buggy_kill_rate": (n_ob_killed / n_ob) if n_ob else None,
                    "n_extra_clean": n_pl,
                    "all_clean_siblings_pass": all_clean_pass,
                })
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
    tasks = load_tasks(Path(tasks_jsonl))
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in (Path(p.strip()).expanduser() for p in graded_jsonl.split(",") if p.strip()):
        for row in load_rollouts(path):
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
                "code_sha256": hashlib.sha256(row["extracted_code"].encode()).hexdigest(),
                "extracted_code": row["extracted_code"],
            })

    task_ids = sorted(by_task)
    if limit_tasks > 0:
        task_ids = task_ids[:limit_tasks]
    bundles = [{"task": tasks[iid], "winners": by_task[iid]} for iid in task_ids]
    expected = [r for b in bundles for r in b["winners"]]
    validate_grades(expected, expected, regrade=True)
    shards: list[list[dict[str, Any]]] = [[] for _ in range(max(1, min(n_shards, len(bundles))))]
    for i, b in enumerate(bundles):
        shards[i % len(shards)].append(b)
    print(f"[REGRADE] {sum(len(b['winners']) for b in bundles)} winners over {len(bundles)} tasks, {len(shards)} shards")

    rows: list[dict[str, Any]] = []
    for res in regrade_shard.map(list(range(len(shards))), shards):
        rows.extend(res)
    validate_grades(rows, expected, regrade=True)
    rows.sort(key=lambda r: (r["src"], r["prompt_idx"], r["sample_idx"]))

    out_p = Path(out_jsonl).expanduser()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"slots": list(VARIANT_SLOTS), "by_source": summarize_regraded(rows), "saved_to": str(out_p)}
    out_p.with_name(out_p.stem + "_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

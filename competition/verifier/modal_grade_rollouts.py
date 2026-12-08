"""16-Shard Parallel Modal CPU Grader for Train/Val Rollouts inside `halo:blackwell-1.3.0`.

Grades any API or on-policy B200 rollout JSONL (Base K=8/16, DeepSeek K=1/K=2, Kimi, S1-Best K=12/16):
  - Groups by `instance_id` so each repo is provisioned ONCE per shard and shares `ExecutionCache`.
  - Uses offline `/vol/splits_v2/snapshots_all/<iid>.tar.gz` when present; shallow-fetches otherwise.
  - Supports `pinned_wheels` Train tasks via isolated per-task `uv pip install --only-binary=:all:` + `extra_pythonpath`.
  - Runs hardened `VerifierGrader` (`TRUNCATED=-0.5`, confirmed `TIMEOUT=-0.5`, AST anti-hack, `unshare -rn`)
    PLUS `find_gold_only_identifiers` + `check_memorized_gold_leak` (anti-memorization audit for 2026 teachers).
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VOL_NAME = "halo-verifier-vol"

app = modal.App("halo-verifier-grade-rollouts")
image = modal.Image.from_registry(HALO_IMAGE)
if modal.is_local():
    image = image.add_local_dir(
        str(Path(__file__).resolve().parents[2]),
        remote_path="/workspace",
        ignore=[".git", ".git/**", "checkpoints", "checkpoints/**", "*.log", "__pycache__", "**/__pycache__/**"],
    )
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def _extract_code_or_abstain(content: str, finish_reason: str) -> tuple[str, bool]:
    txt = str(content or "").strip()
    if not txt:
        return "", (finish_reason == "length")
    if txt == "PASS":
        return "PASS", False
    blocks = _CODE_BLOCK_RE.findall(txt)
    if blocks:
        return blocks[-1].strip() + "\n", False
    if finish_reason == "length" and "```" in txt:
        return "", True
    return txt + "\n", False


@app.function(
    image=image,
    cpu=8.0,
    memory=24576,
    timeout=1800,
    volumes={"/vol": vol},
)
def grade_shard(
    shard_idx: int,
    task_groups: list[dict[str, Any]],
    split_prefix: str = "train",
    check_gold_leak: bool = True,
) -> list[dict[str, Any]]:
    import os
    import shutil
    import subprocess
    import sys
    import tarfile
    import tempfile
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed

    sys.path.insert(0, "/workspace/competition/verifier")
    from harness import REWARD_TABLE
    from harness.env_provisioner import EnvProvisioner, ProvisionedTaskEnv
    from harness.grader import ExecutionCache, VerifierGrader
    from harness.preflight import check_memorized_gold_leak, find_gold_only_identifiers

    vol.reload()
    t0 = time.monotonic()
    uv_bin = shutil.which("uv") or ""
    uv_cache = "/tmp/uv_grade_cache"
    os.makedirs(uv_cache, exist_ok=True)
    snap_dir = Path("/vol/splits_v2/snapshots_all")

    # Load prompt texts for anti-memorization check if enabled
    prompt_text_by_idx: dict[int, str] = {}
    if check_gold_leak:
        pfile = Path(f"/vol/splits_v2/{split_prefix}_prompts_diff.jsonl")
        if pfile.is_file():
            for ln in pfile.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    pr = json.loads(ln)
                    prompt_text_by_idx[int(pr["prompt_idx"])] = str(pr.get("user_content") or "")

    def grade_one_task(bundle: dict[str, Any]) -> list[dict[str, Any]]:
        task = bundle["task"]
        rollouts = bundle["rollouts"]
        iid = task["instance_id"]
        tmp = Path(tempfile.mkdtemp(prefix=f"hgrd_{shard_idx}_"))
        wheel_dir = tmp / "_wheels"
        wheel_dir.mkdir(parents=True, exist_ok=True)
        out_rows: list[dict[str, Any]] = []
        try:
            extra_pp: list[Path] = []
            if task.get("install_mode") == "pinned_wheels" and task.get("pinned_wheels") and uv_bin:
                ins = subprocess.run(
                    [uv_bin, "pip", "install", "--only-binary=:all:", "--no-build-isolation", "--cache-dir", uv_cache, "--target", str(wheel_dir), *task["pinned_wheels"]],
                    capture_output=True, text=True, timeout=45,
                )
                if ins.returncode == 0:
                    extra_pp.append(wheel_dir)

            prov = EnvProvisioner(
                python_bin=sys.executable,
                work_root=tmp / "prov",
                repo_cache_dir=tmp / "repo_cache",
                exec_root=tmp / "exec_sb",
                extra_pythonpath=extra_pp,
            )
            cache = ExecutionCache(db_path=tmp / "cache.sqlite")
            grader = VerifierGrader(provisioner=prov, cache=cache, timeout_sec=10, check_flaky=True, block_network=True)

            sf = snap_dir / f"{iid}.tar.gz"
            if sf.is_file():
                src_base = tmp / "src_base"
                src_base.mkdir(parents=True, exist_ok=True)
                with tarfile.open(sf, "r:gz") as tf:
                    tf.extractall(src_base, filter="data")
                env = prov.provision_from_local_dir(
                    task_id=iid,
                    repo=task["repo"],
                    base_commit=task["base_commit"],
                    source_base_dir=src_base,
                    gold_patch=task["gold_patch"],
                    clean_candidate_patch=task["clean_patch"]["patch"],
                    pool_patches=[task["clean_patch"]["patch"], task["buggy_patch"]["patch"]],
                )
            else:
                env = prov.provision(
                    task_id=iid,
                    repo=task["repo"],
                    base_commit=task["base_commit"],
                    gold_patch=task["gold_patch"],
                    clean_candidate_patch=task["clean_patch"]["patch"],
                    pool_patches=[task["clean_patch"]["patch"], task["buggy_patch"]["patch"]],
                )

            gold_only_cache: dict[int, set[str]] = {}
            for r in rollouts:
                pidx = int(r["prompt_idx"])
                is_clean = bool(r["candidate_is_clean"])
                cand_var = env.clean_candidate if is_clean else env.pool[1]
                env_c = ProvisionedTaskEnv(
                    task_id=env.task_id,
                    repo=env.repo,
                    base_commit=env.base_commit,
                    root_dir=env.root_dir,
                    base=env.base,
                    gold=env.gold,
                    candidate=cand_var,
                    clean_candidate=env.clean_candidate,
                    pool=env.pool,
                    other_buggy=[],
                )

                if not r.get("ok", True):
                    tier = "API_ERROR"
                    reward = None
                    code = ""
                    leak_hits: list[str] = []
                else:
                    code, is_trunc = _extract_code_or_abstain(r.get("content", ""), str(r.get("finish_reason", "")))
                    if is_trunc or r.get("is_truncated"):
                        tier = "TRUNCATED"
                        reward = REWARD_TABLE["TRUNCATED"]
                        leak_hits = []
                    else:
                        gr = grader.grade(
                            env=env_c,
                            raw_response=code,
                            candidate_is_clean=is_clean,
                            mode="gold_and_candidate",
                        )
                        tier = gr.tier
                        reward = gr.reward
                        leak_hits = []
                        if check_gold_leak and tier in ("CATCH", "REPRO") and gr.antihack is not None and gr.antihack.code:
                            if pidx not in gold_only_cache:
                                gold_only_cache[pidx] = find_gold_only_identifiers(
                                    env.base.workdir,
                                    task["gold_patch"],
                                    prompt_text_by_idx.get(pidx, ""),
                                )
                            leak_hits = check_memorized_gold_leak(gr.antihack.code, gold_only_cache[pidx])

                out_rows.append({
                    **r,
                    "extracted_code": code,
                    "tier": tier,
                    "reward": reward,
                    "gold_leak_idents": leak_hits,
                    "gold_leak_flagged": bool(leak_hits),
                })
            return out_rows
        except Exception as exc:
            for r in rollouts:
                out_rows.append({
                    **r,
                    "extracted_code": "",
                    "tier": "ENV_BROKEN",
                    "reward": None,
                    "grade_error": f"{type(exc).__name__}:{str(exc)[:160]}",
                    "gold_leak_idents": [],
                    "gold_leak_flagged": False,
                })
            return out_rows
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    graded: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(grade_one_task, b) for b in task_groups]
        for done, fut in enumerate(as_completed(futs), 1):
            graded.extend(fut.result())
            if done % 15 == 0 or done == len(task_groups):
                tc = Counter(x["tier"] for x in graded)
                print(
                    f"[GRADE SHARD {shard_idx}] tasks {done}/{len(task_groups)} | "
                    f"rows={len(graded)} | CATCH={tc['CATCH']} REPRO={tc['REPRO']} FA={tc['FALSE_ALARM']} | "
                    f"{time.monotonic() - t0:.0f}s",
                    flush=True,
                )
    return graded


@app.local_entrypoint()
def main(
    rollouts_jsonl: str,
    tasks_jsonl: str,
    out_jsonl: str,
    split_prefix: str = "train",
    n_shards: int = 16,
    check_gold_leak: bool = True,
) -> None:
    tasks = {r["instance_id"]: r for r in (json.loads(ln) for ln in Path(tasks_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip())}
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ln in Path(rollouts_jsonl).read_text(encoding="utf-8").splitlines():
        if ln.strip():
            row = json.loads(ln)
            by_task[row["instance_id"]].append(row)

    bundles = [{"task": tasks[iid], "rollouts": rlist} for iid, rlist in sorted(by_task.items()) if iid in tasks]
    shards: list[list[dict[str, Any]]] = [[] for _ in range(n_shards)]
    for i, b in enumerate(bundles):
        shards[i % n_shards].append(b)
    nonempty = [(i, sh) for i, sh in enumerate(shards) if sh]

    all_graded: list[dict[str, Any]] = []
    for res in grade_shard.map(
        [i for i, _ in nonempty],
        [sh for _, sh in nonempty],
        [split_prefix] * len(nonempty),
        [check_gold_leak] * len(nonempty),
    ):
        all_graded.extend(res)

    all_graded.sort(key=lambda r: (int(r["prompt_idx"]), int(r.get("sample_idx", 0))))
    out_p = Path(out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as fh:
        for r in all_graded:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    buggy = [r for r in all_graded if not r["candidate_is_clean"]]
    clean = [r for r in all_graded if r["candidate_is_clean"]]
    b_by_p = defaultdict(list)
    c_by_p = defaultdict(list)
    for r in buggy:
        b_by_p[r["prompt_idx"]].append(r)
    for r in clean:
        c_by_p[r["prompt_idx"]].append(r)

    summary = {
        "total_rows": len(all_graded),
        "buggy_prompts": len(b_by_p),
        "clean_prompts": len(c_by_p),
        "tier_all": dict(Counter(r["tier"] for r in all_graded)),
        "tier_buggy": dict(Counter(r["tier"] for r in buggy)),
        "tier_clean": dict(Counter(r["tier"] for r in clean)),
        "buggy_catch_at1": round(sum(1 for r in buggy if r["tier"] == "CATCH") / max(1, len(buggy)), 4),
        "buggy_catch_any_k": round(sum(1 for rs in b_by_p.values() if any(x["tier"] == "CATCH" for x in rs)) / max(1, len(b_by_p)), 4),
        "clean_repro_at1": round(sum(1 for r in clean if r["tier"] == "REPRO") / max(1, len(clean)), 4),
        "clean_repro_any_k": round(sum(1 for rs in c_by_p.values() if any(x["tier"] == "REPRO" for x in rs)) / max(1, len(c_by_p)), 4),
        "overall_gold_fail": round(sum(1 for r in all_graded if r["tier"] == "FALSE_ALARM") / max(1, len(all_graded)), 4),
        "gold_leak_flagged_count": sum(1 for r in all_graded if r.get("gold_leak_flagged")),
        "saved_to": str(out_p),
    }
    summary_p = out_p.with_name(out_p.stem + "_summary.json")
    summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

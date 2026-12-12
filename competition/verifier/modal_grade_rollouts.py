"""Hardened 16-Shard Parallel Modal CPU Grader for Train/Val Rollouts inside `halo:blackwell-1.3.0`.

Fixes all forensic audit findings:
  - Uses `candidate_patch=buggy_patch` (env.candidate) and `clean_candidate_patch=clean_patch`
    with `pool_patches=()` -> eliminates `env.pool[1]` IndexError when `clean_patch == gold_patch`!
  - Strict `pinned_wheels` erroring: raises RuntimeError (-> `ENV_BROKEN`, `reward=None`) if `uv` fails,
    using per-task cache dirs to avoid cross-thread contention.
  - Records full outcome telemetry (`base_outcome`, `cand_outcome`, `gold_outcome`, `antihack_passed`,
    `kill_rate`, `gold_reason`, `cand_reason`, `base_reason`, `antihack_reasons`), PLUS both
    `gold_leak_idents` AND `test_patch_leak_hits` (anti-memorization audit).
  - Unconditionally marks `finish_reason == "length"` / `truncated_length` as `TRUNCATED (-0.5)`.
  - Hands raw `content` cleanly to `VerifierGrader` (preserving `ast_antihack`'s `multiple_test_code_blocks`
    guard and `<think>` stripping).
  - Rejects duplicate `(prompt_idx, sample_idx)` keys, parameterizes `--arm`
    and `--mode` (`gold_and_candidate` vs `base_plus_gold` for truly patch-blind `none` control),
    and fails loudly on unmatched `instance_id`s.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import modal

_VERIFIER = Path(__file__).resolve().parent if modal.is_local() else Path("/workspace/competition/verifier")
sys.path.insert(0, str(_VERIFIER))
from artifact_cache import publish_cache
from grading_cache import cached_grades, grading_digest, load_rollouts, load_tasks, validate_grades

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


@app.function(
    image=image,
    cpu=8.0,
    memory=24576,
    timeout=3600,
    volumes={"/vol": vol},
)
def grade_shard(
    shard_idx: int,
    task_groups: list[dict[str, Any]],
    split_prefix: str = "train",
    arm: str = "pre_plus_diff",
    grader_mode: str = "gold_and_candidate",
    check_gold_leak: bool = True,
    splits_name: str = "splits_v3",
    cache_tag: str = "",
) -> list[dict[str, Any]]:
    import hashlib
    import os
    import secrets
    import shutil
    import subprocess
    import tarfile
    import tempfile
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from harness import REWARD_TABLE
    from harness.env_provisioner import EnvProvisioner, ProvisionedTaskEnv, ProvisionedVariant
    from harness.grader import ExecutionCache, Outcome, VerifierGrader, format_error_summary
    from harness.patch_utils import collect_repo_top_level_packages
    from harness.preflight import (
        check_memorized_gold_leak,
        check_test_patch_memorization,
        find_gold_only_identifiers,
    )
    from harness.task_records import held_patches

    vol.reload()
    expected = [r for b in task_groups for r in b["rollouts"]]
    snap_dirs = (Path("/vol/splits_v2/snapshots_all"), Path("/vol/splits_v2/test_snapshots"))
    arm_tag = "diff" if arm == "diff_issue_first" else arm
    pfile = Path(f"/vol/{splits_name}/{split_prefix}_prompts_{arm_tag}.jsonl")
    prompts = pfile if check_gold_leak and pfile.is_file() else None
    cache_p = Path(f"/vol/grade_cache/{cache_tag}/shard_{shard_idx}.jsonl") if cache_tag else None
    if cache_p is not None:
        digest = grading_digest(
            task_groups, worker=_VERIFIER / "modal_grade_rollouts.py", harness=_VERIFIER / "harness",
            snapshot_dirs=snap_dirs, image=HALO_IMAGE, mode="grade", grader_mode=grader_mode,
            check_gold_leak=check_gold_leak, prompts=prompts, arm=arm, split_prefix=split_prefix, splits_name=splits_name,
        )
        cached = cached_grades(cache_p, digest, expected)
        if cached is not None:
            print(f"[GRADE SHARD {shard_idx}] Verified cache hit ({len(cached)} rows).", flush=True)
            return cached
    t0 = time.monotonic()
    uv_bin = shutil.which("uv") or ""
    import importlib.metadata as _im
    halo_excludes_p = Path(f"/tmp/halo_excludes_grd_{shard_idx}.txt")
    halo_pkgs = sorted({d.metadata["Name"].strip().lower().replace("_", "-") for d in _im.distributions() if d.metadata.get("Name")})
    halo_excludes_p.write_text("\n".join(halo_pkgs) + "\n", encoding="utf-8")

    prompt_text_by_idx: dict[int, str] = {}
    if prompts is not None:
        for ln in prompts.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                pr = json.loads(ln)
                if int(pr["prompt_idx"]) in prompt_text_by_idx:
                    raise ValueError(f"Duplicate prompt index {pr['prompt_idx']} in {prompts}")
                prompt_text_by_idx[int(pr["prompt_idx"])] = str(pr.get("user_content") or "")

    def grade_one_task(bundle: dict[str, Any]) -> list[dict[str, Any]]:
        task = bundle["task"]
        rollouts = bundle["rollouts"]
        iid = task["instance_id"]
        tmp = Path(tempfile.mkdtemp(prefix=f"hgrd_{shard_idx}_"))
        wheel_dir = tmp / "_wheels"
        uv_cache_dir = tmp / "_uv_cache"
        wheel_dir.mkdir(parents=True, exist_ok=True)
        uv_cache_dir.mkdir(parents=True, exist_ok=True)
        out_rows: list[dict[str, Any]] = []
        try:
            extra_pp: list[Path] = []
            if task.get("install_mode") == "pinned_wheels" and task.get("pinned_wheels"):
                if not uv_bin:
                    raise RuntimeError("uv binary missing for pinned_wheels task")
                ins = subprocess.run(
                    [
                        uv_bin, "pip", "install", "--excludes", str(halo_excludes_p),
                        "--cache-dir", str(uv_cache_dir), "--target", str(wheel_dir), *task["pinned_wheels"],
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
            cache = ExecutionCache(db_path=tmp / "cache.sqlite")
            grader = VerifierGrader(provisioner=prov, cache=cache, timeout_sec=10, check_flaky=True, block_network=True)

            sf = next((d / f"{iid}.tar.gz" for d in snap_dirs if (d / f"{iid}.tar.gz").is_file()), None)
            if sf is not None:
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
                    candidate_patch=task["buggy_patch"]["patch"],
                    clean_candidate_patch=task["clean_patch"]["patch"],
                    pool_patches=(),
                )
            else:
                env = prov.provision(
                    task_id=iid,
                    repo=task["repo"],
                    base_commit=task["base_commit"],
                    gold_patch=task["gold_patch"],
                    candidate_patch=task["buggy_patch"]["patch"],
                    clean_candidate_patch=task["clean_patch"]["patch"],
                    pool_patches=(),
                )

            repo_pkgs = collect_repo_top_level_packages(env.gold.workdir) | collect_repo_top_level_packages(
                env.base.workdir
            )
            patch_entry_by_sha = {entry["patch_sha256"]: (kind, entry) for kind, entry, _ in held_patches(task)}
            variant_by_sha: dict[str, ProvisionedVariant] = {}
            if env.candidate is not None and task["buggy_patch"].get("patch_sha256"):
                variant_by_sha[task["buggy_patch"]["patch_sha256"]] = env.candidate
            if env.clean_candidate is not None and task["clean_patch"].get("patch_sha256"):
                variant_by_sha[task["clean_patch"]["patch_sha256"]] = env.clean_candidate

            def _resolve_candidate_variant(cand_sha: str, is_clean_flag: bool) -> ProvisionedVariant | None:
                if cand_sha and cand_sha in variant_by_sha:
                    return variant_by_sha[cand_sha]
                if cand_sha and cand_sha in patch_entry_by_sha:
                    kind_k, entry = patch_entry_by_sha[cand_sha]
                    vdir = env.root_dir / f"ex_{secrets.token_hex(4)}"
                    shutil.copytree(env.base.workdir, vdir, symlinks=True)
                    ok_p, p_sha, stripped, err_p = prov._apply_patch_to_dir(
                        vdir, entry["patch"], strip_tests=prov.strip_agent_test_hunks, require_nonempty=True
                    )
                    if not ok_p:
                        raise RuntimeError(f"extra patch apply failed ({cand_sha[:12]}): {err_p}")
                    var = ProvisionedVariant(
                        name=f"extra_{kind_k}_{cand_sha[:8]}",
                        workdir=vdir,
                        patch_sha256=p_sha,
                        patch_applied=True,
                        stripped_test_files=stripped,
                    )
                    variant_by_sha[cand_sha] = var
                    return var
                if cand_sha:
                    raise RuntimeError(f"candidate_patch_sha256 {cand_sha[:12]} not found in task {iid}")
                return env.clean_candidate if is_clean_flag else env.candidate

            gold_only_cache: dict[int, set[str]] = {}
            for r in rollouts:
                pidx = int(r["prompt_idx"])
                is_clean = bool(r["candidate_is_clean"])
                cand_var = _resolve_candidate_variant(str(r.get("candidate_patch_sha256") or ""), is_clean)
                env_c = ProvisionedTaskEnv(
                    task_id=env.task_id,
                    repo=env.repo,
                    base_commit=env.base_commit,
                    root_dir=env.root_dir,
                    base=env.base,
                    gold=env.gold,
                    candidate=cand_var,
                    clean_candidate=env.clean_candidate,
                    pool=[],
                    other_buggy=[],
                )

                base_out = cand_out = gold_out = ""
                base_reason = cand_reason = gold_reason = ""
                base_exc = cand_exc = gold_exc = ""
                base_err = cand_err = gold_err = ""
                antihack_ok = False
                antihack_reasons: list[str] = []
                kill_rate = 0.0
                extracted_code = ""
                gold_leak_hits: list[str] = []
                tp_leak_hits: list[str] = []

                if not r.get("ok", True):
                    tier = "API_ERROR"
                    reward = None
                elif r.get("truncated_length") or r.get("is_truncated") or str(r.get("finish_reason", "")) == "length":
                    tier = "TRUNCATED"
                    reward = REWARD_TABLE["TRUNCATED"]
                else:
                    gr = grader.grade(
                        env=env_c,
                        raw_response=str(r.get("content") or ""),
                        candidate_is_clean=None if grader_mode == "base_plus_gold" else is_clean,
                        mode=grader_mode,
                    )
                    tier = gr.tier
                    reward = gr.reward
                    kill_rate = float(gr.kill_rate or 0.0)
                    if gr.antihack is not None:
                        antihack_ok = gr.antihack.status == "VALID"
                        antihack_reasons = list(gr.antihack.reasons)
                        extracted_code = gr.antihack.code or ""
                    if gr.gold is not None:
                        gold_out, gold_reason = gr.gold.outcome.value, gr.gold.reason
                        gold_exc, gold_err = gr.gold.exc_type, format_error_summary(gr.gold)

                    # Q10: Always record (base, candidate) outcomes even when gold short-circuited (FALSE_ALARM)!
                    if antihack_ok and extracted_code and (gr.base is None or (gr.candidate is None and cand_var is not None)):
                        t_sha = hashlib.sha256(extracted_code.encode("utf-8")).hexdigest()
                        c_res = gr.candidate
                        if c_res is None and cand_var is not None and grader_mode != "base_plus_gold":
                            c_res, _ = grader._run_test_code_on_variant(
                                env=env_c, variant=cand_var, test_code=extracted_code, test_sha=t_sha
                            )
                        b_res = gr.base
                        if b_res is None:
                            allow_inpkg = c_res is not None and c_res.outcome != Outcome.ERROR
                            b_res, _ = grader._run_test_code_on_variant(
                                env=env_c,
                                variant=env_c.base,
                                test_code=extracted_code,
                                test_sha=t_sha,
                                allow_base_inpkg_import_fail=allow_inpkg,
                                repo_top_packages=repo_pkgs,
                            )
                        if b_res is not None:
                            base_out, base_reason = b_res.outcome.value, b_res.reason
                            base_exc, base_err = b_res.exc_type, format_error_summary(b_res)
                        if c_res is not None:
                            cand_out, cand_reason = c_res.outcome.value, c_res.reason
                            cand_exc, cand_err = c_res.exc_type, format_error_summary(c_res)
                    else:
                        if gr.base is not None:
                            base_out, base_reason = gr.base.outcome.value, gr.base.reason
                            base_exc, base_err = gr.base.exc_type, format_error_summary(gr.base)
                        if gr.candidate is not None:
                            cand_out, cand_reason = gr.candidate.outcome.value, gr.candidate.reason
                            cand_exc, cand_err = gr.candidate.exc_type, format_error_summary(gr.candidate)

                    if check_gold_leak and tier in ("CATCH", "REPRO") and extracted_code:
                        ptxt = prompt_text_by_idx.get(pidx, "")
                        if pidx not in gold_only_cache:
                            gold_only_cache[pidx] = find_gold_only_identifiers(
                                env.base.workdir, task["gold_patch"], ptxt
                            )
                        gold_leak_hits = check_memorized_gold_leak(extracted_code, gold_only_cache[pidx])
                        tp_leak_hits = check_test_patch_memorization(extracted_code, task.get("test_patch", ""), ptxt)

                out_rows.append({
                    **r,
                    "grader_mode": grader_mode,
                    "extracted_code": extracted_code,
                    "tier": tier,
                    "reward": reward,
                    "kill_rate": kill_rate,
                    "antihack_passed": antihack_ok,
                    "antihack_reasons": antihack_reasons,
                    "base_outcome": base_out,
                    "base_reason": base_reason,
                    "base_exc_type": base_exc,
                    "base_error_summary": base_err,
                    "cand_outcome": cand_out,
                    "cand_reason": cand_reason,
                    "cand_exc_type": cand_exc,
                    "cand_error_summary": cand_err,
                    "gold_outcome": gold_out,
                    "gold_reason": gold_reason,
                    "gold_exc_type": gold_exc,
                    "gold_error_summary": gold_err,
                    "gold_leak_idents": gold_leak_hits,
                    "test_patch_leak_hits": tp_leak_hits,
                    "gold_leak_flagged": bool(gold_leak_hits or tp_leak_hits),
                })
            return out_rows
        except Exception as exc:
            for r in rollouts[len(out_rows):]:
                out_rows.append({
                    **r,
                    "grader_mode": grader_mode,
                    "extracted_code": "",
                    "tier": "ENV_BROKEN",
                    "reward": None,
                    "kill_rate": 0.0,
                    "antihack_passed": False,
                    "antihack_reasons": [],
                    "base_outcome": "",
                    "base_reason": "",
                    "cand_outcome": "",
                    "cand_reason": "",
                    "gold_outcome": "",
                    "gold_reason": "",
                    "grade_error": f"{type(exc).__name__}:{str(exc)[:200]}",
                    "gold_leak_idents": [],
                    "test_patch_leak_hits": [],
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
                    f"rows={len(graded)} | CATCH={tc['CATCH']} REPRO={tc['REPRO']} FA={tc['FALSE_ALARM']} ERR={tc['ENV_BROKEN']} | "
                    f"{time.monotonic() - t0:.0f}s",
                    flush=True,
                )
    validate_grades(graded, expected)
    if cache_p is not None:
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        with cache_p.open("w", encoding="utf-8") as fh:
            for r in graded:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        publish_cache(cache_p, digest)
        vol.commit()
    return graded


@app.local_entrypoint()
def main(
    rollouts_jsonl: str,
    tasks_jsonl: str,
    out_jsonl: str,
    split_prefix: str = "train",
    arm: str = "pre_plus_diff",
    grader_mode: str = "gold_and_candidate",
    n_shards: int = 16,
    check_gold_leak: bool = True,
    splits_name: str = "splits_v3",
    cache_tag: str = "",
) -> None:
    tasks = load_tasks(Path(tasks_jsonl))
    rollouts = load_rollouts(Path(rollouts_jsonl))

    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    missing_iids: set[str] = set()
    for row in rollouts:
        iid = row["instance_id"]
        if iid not in tasks:
            missing_iids.add(iid)
        else:
            by_task[iid].append(row)
    if missing_iids:
        raise ValueError(f"Unmatched instance_ids in rollouts_jsonl ({len(missing_iids)}): {sorted(missing_iids)[:5]}")

    bundles = [{"task": tasks[iid], "rollouts": rlist} for iid, rlist in sorted(by_task.items())]
    # Greedy bin-pack by rollout count so heavy multi-patch tasks never stack on one shard.
    bundles.sort(key=lambda b: (-len(b["rollouts"]), b["task"]["instance_id"]))
    shards: list[list[dict[str, Any]]] = [[] for _ in range(n_shards)]
    shard_loads = [0] * n_shards
    for b in bundles:
        idx = min(range(n_shards), key=lambda i: shard_loads[i])
        shards[idx].append(b)
        shard_loads[idx] += len(b["rollouts"])
    nonempty = [(i, sh) for i, sh in enumerate(shards) if sh]

    all_graded: list[dict[str, Any]] = []
    for res in grade_shard.map(
        [i for i, _ in nonempty],
        [sh for _, sh in nonempty],
        [split_prefix] * len(nonempty),
        [arm] * len(nonempty),
        [grader_mode] * len(nonempty),
        [check_gold_leak] * len(nonempty),
        [splits_name] * len(nonempty),
        [cache_tag] * len(nonempty),
    ):
        all_graded.extend(res)

    validate_grades(all_graded, rollouts)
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
        "grader_mode": grader_mode,
        "arm": arm,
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
        "test_patch_leak_count": sum(1 for r in all_graded if r.get("test_patch_leak_hits")),
        "env_broken_count": sum(1 for r in all_graded if r["tier"] == "ENV_BROKEN"),
        "saved_to": str(out_p),
    }
    summary_p = out_p.with_name(out_p.stem + "_summary.json")
    summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

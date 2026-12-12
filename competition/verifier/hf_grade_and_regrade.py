"""100% HF-Jobs-Native Parallel CPU Grader & Full-Sibling Regrader (`cpu-upgrade`, 8 vCPU / 32 GB @ $0.03/hr).

Runs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` mounted with `hf://buckets/sidsri06/halo-runs:/vol:rw`,
eliminating all Modal spend while preserving byte-for-byte identical grading/regrading logic and output schemas
to `modal_grade_rollouts.py` and `modal_regrade_multipatch.py`.

Subcommands:
  - `grade`   : Parallel N-shard rollout grading -> local `out_jsonl` + `*_summary.json`
  - `regrade` : Parallel N-shard full-sibling vetting on `CATCH`/`REPRO` winners -> local `out_jsonl` + summary
  - `_worker-grade` / `_worker-regrade` : Internal in-container shard workers
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import secrets
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

if __package__:
    from .artifact_cache import publish_cache
    from .grading_cache import cached_grades, grading_digest, load_rollouts, load_tasks, validate_grades
else:
    from artifact_cache import publish_cache
    from grading_cache import cached_grades, grading_digest, load_rollouts, load_tasks, validate_grades

HALO_HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
BUCKET_ID = "sidsri06/halo-runs"
WINNER_TIERS = ("CATCH", "REPRO")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _build_halo_excludes_file(path: Path) -> Path:
    pkgs = sorted(
        {
            d.metadata["Name"].strip().lower().replace("_", "-")
            for d in importlib.metadata.distributions()
            if d.metadata.get("Name")
        }
    )
    path.write_text("\n".join(pkgs) + "\n", encoding="utf-8")
    return path


def _worker_grade(args: argparse.Namespace) -> None:
    job_dir = Path(args.job_dir)
    sys.path.insert(0, str(job_dir / "code"))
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

    out_shard = job_dir / f"out_shard_{args.shard_idx}.jsonl"
    shard_spec = json.loads((job_dir / f"in_shard_{args.shard_idx}.json").read_text(encoding="utf-8"))
    task_groups: list[dict[str, Any]] = shard_spec["task_groups"]
    expected = [r for b in task_groups for r in b["rollouts"]]
    snap_dirs = (Path("/vol/snapshots_all"),)
    prompts_p = job_dir / "prompts.jsonl" if args.check_gold_leak and shard_spec.get("has_prompts") else None
    digest = grading_digest(
        task_groups, worker=Path(__file__), harness=job_dir / "code/harness", snapshot_dirs=snap_dirs,
        image=HALO_HOPPER_IMAGE, mode="grade", grader_mode=args.grader_mode,
        check_gold_leak=args.check_gold_leak, prompts=prompts_p,
    )
    if cached_grades(out_shard, digest, expected) is not None:
        print(f"[HF GRADE SHARD {args.shard_idx}] Verified cache hit ({len(expected)} rows).", flush=True)
        return

    t0 = time.monotonic()
    uv_bin = shutil.which("uv") or ""
    halo_excludes_p = _build_halo_excludes_file(Path(f"/tmp/halo_excludes_grd_{args.shard_idx}.txt"))

    prompt_text_by_idx: dict[int, str] = {}
    if prompts_p is not None:
        for pr in _load_jsonl(prompts_p):
            if int(pr["prompt_idx"]) in prompt_text_by_idx:
                raise ValueError(f"Duplicate prompt index {pr['prompt_idx']} in {prompts_p}")
            prompt_text_by_idx[int(pr["prompt_idx"])] = str(pr.get("user_content") or "")

    def grade_one_task(bundle: dict[str, Any]) -> list[dict[str, Any]]:
        task = bundle["task"]
        rollouts = bundle["rollouts"]
        iid = task["instance_id"]
        tmp = Path(tempfile.mkdtemp(prefix=f"hfgrd_{args.shard_idx}_"))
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
            grader = VerifierGrader(provisioner=prov, cache=cache, timeout_sec=15, check_flaky=True, block_network=True)

            buggy_primary = task.get("buggy_patch") or {}
            clean_primary = task.get("clean_patch") or {}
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
                    candidate_patch=buggy_primary.get("patch"),
                    clean_candidate_patch=clean_primary.get("patch"),
                    pool_patches=(),
                )
            else:
                env = prov.provision(
                    task_id=iid,
                    repo=task["repo"],
                    base_commit=task["base_commit"],
                    gold_patch=task["gold_patch"],
                    candidate_patch=buggy_primary.get("patch"),
                    clean_candidate_patch=clean_primary.get("patch"),
                    pool_patches=(),
                )

            repo_pkgs = collect_repo_top_level_packages(env.gold.workdir) | collect_repo_top_level_packages(
                env.base.workdir
            )
            patch_entry_by_sha = {entry["patch_sha256"]: (kind, entry) for kind, entry, _ in held_patches(task)}
            variant_by_sha: dict[str, ProvisionedVariant] = {}
            if env.candidate is not None and buggy_primary.get("patch_sha256"):
                variant_by_sha[buggy_primary["patch_sha256"]] = env.candidate
            if env.clean_candidate is not None and clean_primary.get("patch_sha256"):
                variant_by_sha[clean_primary["patch_sha256"]] = env.clean_candidate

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
                        candidate_is_clean=None if args.grader_mode == "base_plus_gold" else is_clean,
                        mode=args.grader_mode,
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

                    if antihack_ok and extracted_code and (gr.base is None or (gr.candidate is None and cand_var is not None)):
                        t_sha = hashlib.sha256(extracted_code.encode("utf-8")).hexdigest()
                        c_res = gr.candidate
                        if c_res is None and cand_var is not None and args.grader_mode != "base_plus_gold":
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

                    if args.check_gold_leak and tier in ("CATCH", "REPRO") and extracted_code:
                        ptxt = prompt_text_by_idx.get(pidx, "")
                        if pidx not in gold_only_cache:
                            gold_only_cache[pidx] = find_gold_only_identifiers(
                                env.base.workdir, task["gold_patch"], ptxt
                            )
                        gold_leak_hits = check_memorized_gold_leak(extracted_code, gold_only_cache[pidx])
                        tp_leak_hits = check_test_patch_memorization(extracted_code, task.get("test_patch", ""), ptxt)

                out_rows.append({
                    **r,
                    "grader_mode": args.grader_mode,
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
                    "grader_mode": args.grader_mode,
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
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(grade_one_task, b) for b in task_groups]
        for done, fut in enumerate(as_completed(futs), 1):
            graded.extend(fut.result())
            if done % 5 == 0 or done == len(task_groups):
                tc = Counter(x["tier"] for x in graded)
                print(
                    f"[HF GRADE SHARD {args.shard_idx}] tasks {done}/{len(task_groups)} | rows={len(graded)} | "
                    f"CATCH={tc['CATCH']} REPRO={tc['REPRO']} FA={tc['FALSE_ALARM']} ERR={tc['ENV_BROKEN']} | {time.monotonic()-t0:.0f}s",
                    flush=True,
                )
    validate_grades(graded, expected)
    _write_jsonl(out_shard, graded)
    publish_cache(out_shard, digest)


def _worker_regrade(args: argparse.Namespace) -> None:
    job_dir = Path(args.job_dir)
    sys.path.insert(0, str(job_dir / "code"))
    from harness.env_provisioner import EnvProvisioner
    from harness.grader import ExecutionCache, VerifierGrader

    out_shard = job_dir / f"out_shard_{args.shard_idx}.jsonl"
    shard_spec = json.loads((job_dir / f"in_shard_{args.shard_idx}.json").read_text(encoding="utf-8"))
    task_groups: list[dict[str, Any]] = shard_spec["task_groups"]
    expected = [r for b in task_groups for r in b["winners"]]
    snap_dirs = (Path("/vol/snapshots_all"),)
    digest = grading_digest(
        task_groups, worker=Path(__file__), harness=job_dir / "code/harness", snapshot_dirs=snap_dirs,
        image=HALO_HOPPER_IMAGE, mode="regrade",
    )
    if cached_grades(out_shard, digest, expected, regrade=True) is not None:
        print(f"[HF REGRADE SHARD {args.shard_idx}] Verified cache hit ({len(expected)} rows).", flush=True)
        return

    t0 = time.monotonic()
    uv_bin = shutil.which("uv") or ""
    halo_excludes_p = _build_halo_excludes_file(Path(f"/tmp/halo_excludes_regrade_{args.shard_idx}.txt"))

    def regrade_one_task(bundle: dict[str, Any]) -> list[dict[str, Any]]:
        task = bundle["task"]
        iid = task["instance_id"]
        tmp = Path(tempfile.mkdtemp(prefix=f"hfregrd_{args.shard_idx}_"))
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
                candidate_patch=(task.get("buggy_patch") or {}).get("patch"),
                clean_candidate_patch=(task.get("clean_patch") or {}).get("patch"),
                pool_patches=[p["patch"] for p in task.get("extra_clean_patches") or []],
                other_buggy_patches=[p["patch"] for p in task.get("extra_buggy_patches") or []],
            )
            sf = next((d / f"{iid}.tar.gz" for d in snap_dirs if (d / f"{iid}.tar.gz").is_file()), None)
            if sf is not None:
                src_base = tmp / "src_base"
                src_base.mkdir(parents=True, exist_ok=True)
                with tarfile.open(sf, "r:gz") as tf:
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
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(regrade_one_task, b) for b in task_groups]
        for done, fut in enumerate(as_completed(futs), 1):
            out.extend(fut.result())
            if done % 5 == 0 or done == len(task_groups):
                print(f"[HF REGRADE SHARD {args.shard_idx}] tasks {done}/{len(task_groups)} rows={len(out)} {time.monotonic()-t0:.0f}s", flush=True)
    validate_grades(out, expected, regrade=True)
    _write_jsonl(out_shard, out)
    publish_cache(out_shard, digest)


def _sync_code_and_run_shards(
    *,
    mode: str,
    run_tag: str,
    shards: list[list[dict[str, Any]]],
    flavor: str,
    timeout: str,
    extra_worker_args: list[str],
    extra_uploads: list[tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    from huggingface_hub import HfApi, Volume

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN missing; source ~/.config/halo-competition/keys.env")
    api = HfApi(token=token)

    script_p = Path(__file__).resolve()
    harness_dir = script_p.parent / "harness"
    prefix = f"grade_jobs/{run_tag}"

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"hf_{mode}_{run_tag}_"))
    try:
        adds: list[tuple[str, str]] = [
            (str(script_p), f"{prefix}/hf_grade_and_regrade.py"),
            (str(script_p.with_name("artifact_cache.py")), f"{prefix}/artifact_cache.py"),
            (str(script_p.with_name("grading_cache.py")), f"{prefix}/grading_cache.py"),
        ]
        for f in harness_dir.rglob("*.py"):
            if "__pycache__" in f.parts:
                continue
            rel = f.relative_to(script_p.parent).as_posix()
            adds.append((str(f), f"{prefix}/code/{rel}"))
        for f in harness_dir.rglob("*.jinja"):
            rel = f.relative_to(script_p.parent).as_posix()
            adds.append((str(f), f"{prefix}/code/{rel}"))
        if extra_uploads:
            adds.extend(extra_uploads)

        nonempty = [(i, sh) for i, sh in enumerate(shards) if sh]
        for i, sh in nonempty:
            sp = tmp_dir / f"in_shard_{i}.json"
            spec = {"task_groups": sh, "has_prompts": bool(extra_uploads)}
            sp.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
            adds.append((str(sp), f"{prefix}/in_shard_{i}.json"))

        print(f"[HF {mode.upper()} {run_tag}] Uploading {len(adds)} files ({len(nonempty)} shards) -> bucket...", flush=True)
        api.batch_bucket_files(bucket_id=BUCKET_ID, add=adds)

        active_jobs: dict[int, tuple[str, list[str], int]] = {}
        for i, _ in nonempty:
            cmd = [
                "python3",
                f"/vol/{prefix}/hf_grade_and_regrade.py",
                f"_worker-{mode}",
                "--job-dir", f"/vol/{prefix}",
                "--shard-idx", str(i),
                *extra_worker_args,
            ]
            j = api.run_job(
                image=HALO_HOPPER_IMAGE,
                command=cmd,
                flavor=flavor,
                timeout=timeout,
                scheduling_timeout="30m",
                name=f"hf-{mode}-{run_tag}-s{i}",
                namespace="sidsri06",
                secrets={"HF_TOKEN": token},
                volumes=[Volume(type="bucket", source=BUCKET_ID, mount_path="/vol")],
            )
            active_jobs[i] = (j.id, cmd, 1)
            time.sleep(0.5)
        print(f"[HF {mode.upper()} {run_tag}] Launched {len(active_jobs)} parallel `{flavor}` HF Jobs.", flush=True)

        # Poll all shard jobs cleanly until terminal (auto-retrying transient ECR pull 429s)
        import socket
        socket.setdefaulttimeout(30)
        os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
        done_ids: dict[int, str] = {}
        while len(done_ids) < len(active_jobs):
            time.sleep(20)
            poll_api = HfApi(token=token)
            for i in list(active_jobs):
                if i in done_ids:
                    continue
                jid, cmd, att = active_jobs[i]
                try:
                    info = poll_api.inspect_job(job_id=jid, namespace="sidsri06")
                except Exception as exc:
                    if "429" in str(exc) or isinstance(exc, (TimeoutError, OSError)):
                        time.sleep(30)
                        continue
                    raise
                st = info.status.stage
                msg = str(getattr(info.status, "message", "") or "")
                if st in ("COMPLETED", "ERROR", "CANCELED", "TIMEOUT"):
                    print(f"[HF {mode.upper()} {run_tag}] shard {i} ({jid}) -> {st} ({len(done_ids)+(1 if st=='COMPLETED' else 0)}/{len(active_jobs)}) {msg[:120]}", flush=True)
                    if st == "COMPLETED":
                        done_ids[i] = st
                    elif ("ErrImagePull" in msg or "429" in msg or "toomanyrequests" in msg) and att < 6:
                        print(f"[HF {mode.upper()} {run_tag}] shard {i} ECR pull 429 -> retry {att+1}/6...", flush=True)
                        time.sleep(15)
                        nj = api.run_job(
                            image=HALO_HOPPER_IMAGE,
                            command=cmd,
                            flavor=flavor,
                            timeout=timeout,
                            scheduling_timeout="30m",
                            name=f"hf-{mode}-{run_tag}-s{i}-r{att+1}",
                            namespace="sidsri06",
                            secrets={"HF_TOKEN": token},
                            volumes=[Volume(type="bucket", source=BUCKET_ID, mount_path="/vol")],
                        )
                        active_jobs[i] = (nj.id, cmd, att + 1)
                    else:
                        try:
                            logs = list(api.fetch_job_logs(job_id=jid, namespace="sidsri06"))
                            print("\n".join(logs[-30:]), flush=True)
                        except Exception:
                            pass
                        raise RuntimeError(f"HF shard {i} ({jid}) failed with stage={st} msg={msg[:200]}")

        # Download & merge shard outputs from bucket
        dl_dir = tmp_dir / "dl"
        dl_dir.mkdir(parents=True, exist_ok=True)
        api.download_bucket_files(
            bucket_id=BUCKET_ID,
            files=[(f"{prefix}/out_shard_{i}.jsonl", str(dl_dir / f"out_shard_{i}.jsonl")) for i, _ in nonempty],
        )
        merged: list[dict[str, Any]] = []
        for i, _ in nonempty:
            merged.extend(_load_jsonl(dl_dir / f"out_shard_{i}.jsonl"))
        return merged
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def cmd_grade(args: argparse.Namespace) -> None:
    tasks = load_tasks(args.tasks_jsonl)
    rollouts = load_rollouts(args.rollouts_jsonl)

    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rollouts:
        iid = row["instance_id"]
        if iid not in tasks:
            raise ValueError(f"Unmatched instance_id: {iid}")
        by_task[iid].append(row)

    bundles = [{"task": tasks[iid], "rollouts": rlist} for iid, rlist in sorted(by_task.items())]
    bundles.sort(key=lambda b: (-len(b["rollouts"]), b["task"]["instance_id"]))
    shards: list[list[dict[str, Any]]] = [[] for _ in range(args.n_shards)]
    loads = [0] * args.n_shards
    for b in bundles:
        idx = min(range(args.n_shards), key=lambda i: loads[i])
        shards[idx].append(b)
        loads[idx] += len(b["rollouts"])

    extra_up = []
    if args.prompts_jsonl:
        if not args.prompts_jsonl.is_file():
            raise FileNotFoundError(args.prompts_jsonl)
        extra_up.append((str(args.prompts_jsonl), f"grade_jobs/{args.run_tag}/prompts.jsonl"))

    extra_args = ["--grader-mode", args.grader_mode]
    if args.check_gold_leak:
        extra_args.append("--check-gold-leak")

    all_graded = _sync_code_and_run_shards(
        mode="grade",
        run_tag=args.run_tag,
        shards=shards,
        flavor=args.flavor,
        timeout=args.timeout,
        extra_worker_args=extra_args,
        extra_uploads=extra_up,
    )
    validate_grades(all_graded, rollouts)
    all_graded.sort(key=lambda r: (int(r["prompt_idx"]), int(r.get("sample_idx", 0))))
    _write_jsonl(args.out_jsonl, all_graded)

    buggy = [r for r in all_graded if not r["candidate_is_clean"]]
    clean = [r for r in all_graded if r["candidate_is_clean"]]
    b_by_p: dict[int, list[dict[str, Any]]] = defaultdict(list)
    c_by_p: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in buggy:
        b_by_p[r["prompt_idx"]].append(r)
    for r in clean:
        c_by_p[r["prompt_idx"]].append(r)

    summary = {
        "grader_mode": args.grader_mode,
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
        "saved_to": str(args.out_jsonl),
    }
    args.out_jsonl.with_name(args.out_jsonl.stem + "_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def cmd_regrade(args: argparse.Namespace) -> None:
    tasks = load_tasks(args.tasks_jsonl)
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in (Path(p.strip()).expanduser() for p in args.graded_jsonl.split(",") if p.strip()):
        for row in load_rollouts(path):
            if row.get("tier") not in WINNER_TIERS or not row.get("extracted_code"):
                continue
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

    bundles = [{"task": tasks[iid], "winners": by_task[iid]} for iid in sorted(by_task)]
    expected = [r for b in bundles for r in b["winners"]]
    validate_grades(expected, expected, regrade=True)
    shards: list[list[dict[str, Any]]] = [[] for _ in range(max(1, min(args.n_shards, len(bundles))))]
    for i, b in enumerate(bundles):
        shards[i % len(shards)].append(b)

    rows = _sync_code_and_run_shards(
        mode="regrade",
        run_tag=args.run_tag,
        shards=shards,
        flavor=args.flavor,
        timeout=args.timeout,
        extra_worker_args=[],
    )
    validate_grades(rows, expected, regrade=True)
    rows.sort(key=lambda r: (r["src"], r["prompt_idx"], r["sample_idx"]))
    _write_jsonl(args.out_jsonl, rows)
    print(json.dumps({"n_regraded": len(rows), "saved_to": str(args.out_jsonl)}, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="100% HF-Jobs-native CPU grader and full-sibling regrader.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("grade")
    p1.add_argument("--run-tag", required=True)
    p1.add_argument("--rollouts-jsonl", type=Path, required=True)
    p1.add_argument("--tasks-jsonl", type=Path, required=True)
    p1.add_argument("--prompts-jsonl", type=Path, default=None)
    p1.add_argument("--out-jsonl", type=Path, required=True)
    p1.add_argument("--grader-mode", default="gold_and_candidate")
    p1.add_argument("--n-shards", type=int, default=16)
    p1.add_argument("--flavor", default="cpu-upgrade")
    p1.add_argument("--timeout", default="45m")
    p1.add_argument("--no-check-gold-leak", dest="check_gold_leak", action="store_false")

    p2 = sub.add_parser("regrade")
    p2.add_argument("--run-tag", required=True)
    p2.add_argument("--graded-jsonl", required=True)
    p2.add_argument("--tasks-jsonl", type=Path, required=True)
    p2.add_argument("--out-jsonl", type=Path, required=True)
    p2.add_argument("--n-shards", type=int, default=16)
    p2.add_argument("--flavor", default="cpu-upgrade")
    p2.add_argument("--timeout", default="45m")

    p3 = sub.add_parser("_worker-grade")
    p3.add_argument("--job-dir", required=True)
    p3.add_argument("--shard-idx", type=int, required=True)
    p3.add_argument("--grader-mode", default="gold_and_candidate")
    p3.add_argument("--check-gold-leak", action="store_true")

    p4 = sub.add_parser("_worker-regrade")
    p4.add_argument("--job-dir", required=True)
    p4.add_argument("--shard-idx", type=int, required=True)

    args = ap.parse_args()
    if args.cmd == "grade":
        cmd_grade(args)
    elif args.cmd == "regrade":
        cmd_regrade(args)
    elif args.cmd == "_worker-grade":
        _worker_grade(args)
    elif args.cmd == "_worker-regrade":
        _worker_regrade(args)


if __name__ == "__main__":
    main()

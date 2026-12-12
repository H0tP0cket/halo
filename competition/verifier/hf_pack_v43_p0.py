"""Build train_tasks_v4_3.jsonl + Pack P0 Prompts & Cache Base Snapshots on Parallel HF CPU Jobs.

Zero-Modal, 100% HF-Jobs-native pipeline:
  1. After build_v42_p0_prompts.py, merges immutable `train_tasks_v4_2.jsonl` with verified patches from
     `v43_harvest/verified_patches.jsonl` into `prompts_v4_3_unverified/train_tasks_v4_3.jsonl` (Train-Core-disjoint ONLY;
     0 overlap with Val, Test, or Train-Dev repos).
  2. Launches N parallel `cpu-upgrade` ($0.03/hr) HF Jobs that shallow-clone missing base commits,
     cache clean `.tar.gz` snapshots to `/vol/snapshots_all/{iid}.tar.gz`, and pack exact locked
     `P0` (`pre_plus_diff`, `token_budget=20000`) prompts + gold-file visibility metadata.
  3. Downloads & merges into `prompts_v4_3_unverified/`, preserving archived prompts and their grades:
     - `v43_all_new_p0_prompts.jsonl` (all newly verified v4.3 Train-Core prompts)
     - `v43_step1_rollout_prompts.jsonl` (`750` repo-diverse broken + all new clean)
     - `c2_hint_roster_600.json` (`450` FULL_GOLD_FILE v4.3 broken + `150` unsolved v4.2 0/8)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import socket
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
    from .artifact_cache import cache_hit, file_hash, fingerprint, publish_cache, require_keys
    from .harness import context_pack
else:
    # On an HF worker the synced harness lives in the job directory's code/ subdirectory.
    sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))
    from artifact_cache import cache_hit, file_hash, fingerprint, publish_cache, require_keys
    from harness import context_pack

BUCKET_ID = "sidsri06/halo-runs"
HALO_HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
_DIFF_B_RE = re.compile(r"^\+\+\+ b/(.+)$", re.M)
_FILE_HEADER = re.compile(r"^### File: ([^\n]+)\n```\w*\n", re.M)
_CUT_MARKER = re.compile(r"^# \.\.\. \[(?:lines \d+-\d+ omitted|truncated)\]|^\.\.\. \(truncated", re.I | re.M)


def _source_key(patch: dict[str, Any]) -> str:
    # OpenHands is an agent tag when its underlying model isn't available.
    return json.dumps([patch["source"], patch["model"]], separators=(",", ":"))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _extract_gold_py_files(gold_patch: str) -> list[str]:
    files = []
    for m in _DIFF_B_RE.finditer(gold_patch or ""):
        p = m.group(1).strip()
        if p.endswith(".py") and p != "/dev/null":
            files.append(p)
    return sorted(set(files))


def _legacy_gold_visibility(gold_files: list[str], user_content: str) -> str:
    """Preserve the original selection criterion for the rollout and hint rosters."""
    if not gold_files:
        return "NO_GOLD_PY"
    uc = user_content or ""
    missing = 0
    trunc = 0
    for gf in gold_files:
        marker = f"### File: {gf}"
        alt = f"File: {gf}"
        pos = uc.find(marker)
        if pos < 0:
            pos = uc.find(alt)
        if pos < 0:
            missing += 1
        else:
            nxt = uc.find("\n### File:", pos + len(marker))
            section = uc[pos:nxt] if nxt > pos else uc[pos : pos + 40000]
            if "[truncated" in section.lower() or "... (truncated" in section.lower():
                trunc += 1
    if missing > 0:
        return "MISSING_GOLD_FILE"
    if trunc > 0:
        return "TRUNCATED_GOLD_FILE"
    return "FULL_GOLD_FILE"


def _check_gold_visibility(
    gold_files: list[str],
    user_content: str,
    *,
    included_files: list[str] | None = None,
    truncated_files: list[str] | None = None,
) -> str:
    """Audit exact P0 source sections, including omissions in archived packets without file lists."""
    if not gold_files:
        return "NO_GOLD_PY"
    context = user_content.rpartition("## Pre-Patch Repository Context\n")[2]
    context = context.partition("\n## Existing Pre-Patch Test Examples")[0]
    sections = _FILE_HEADER.split(context)
    files = dict(zip(sections[1::2], sections[2::2], strict=True))
    if any(path not in files or (included_files is not None and path not in included_files) for path in gold_files):
        return "MISSING_GOLD_FILE"
    cuts = set(truncated_files or ())
    for path in gold_files:
        body = files[path].rstrip()
        if path in cuts or not body.endswith("\n```") or _CUT_MARKER.search(body):
            return "TRUNCATED_GOLD_FILE"
    return "FULL_GOLD_FILE"


def _audit_prompt(task: dict[str, Any], prompt: dict[str, Any]) -> str:
    return _check_gold_visibility(
        _extract_gold_py_files(task.get("gold_patch", "")),
        prompt["user_content"],
        included_files=prompt.get("included_files"),
        truncated_files=prompt.get("truncated_files"),
    )


def audit_visibility(splits_dir: Path) -> dict[str, Any]:
    """Recount the saved C2 training roster locally without rewriting its eligibility or membership."""
    v43 = splits_dir / "prompts_v4_3"
    roster = json.loads((v43 / "c2_hint_roster_600.json").read_text(encoding="utf-8"))
    items = roster["tasks"]
    ids = {r["instance_id"] for r in items}
    if len(ids) != len(items) or len(items) != roster["total_tasks"]:
        raise ValueError("Duplicate or missing C2 roster entries")
    source = [t for t in _load_jsonl(splits_dir / "train_tasks_v4_3.jsonl") if t["instance_id"] in ids]
    tasks = {t["instance_id"]: t for t in source}
    if len(source) != len(tasks) or tasks.keys() != ids:
        raise ValueError("Duplicate or missing C2 training task")
    checks = {}
    for path in (splits_dir / "prompts_v4_2/train_core_paired_p0.jsonl", v43 / "v43_all_new_p0_prompts.jsonl"):
        for prompt in _load_jsonl(path):
            iid = prompt["instance_id"]
            if iid not in ids or prompt["candidate_is_clean"]:
                continue
            key = (iid, prompt["prompt_idx"])
            if key in checks or prompt["candidate_patch_sha256"] != tasks[iid]["buggy_patch"]["patch_sha256"]:
                raise ValueError(f"Duplicate or mismatched training prompt {key}")
            checks[key] = _audit_prompt(tasks[iid], prompt)
    if checks.keys() != {(r["instance_id"], r["prompt_idx"]) for r in items}:
        raise ValueError("Training prompts do not match C2 roster keys")
    audited = [{**r, "gold_visibility_audit": checks[r["instance_id"], r["prompt_idx"]]} for r in items]
    return {
        "total_tasks": len(items),
        "legacy_counts": dict(Counter(r["gold_visibility"] for r in items)),
        "audit_counts": dict(Counter(r["gold_visibility_audit"] for r in audited)),
        "changed": [r for r in audited if r["gold_visibility"] != r["gold_visibility_audit"]],
    }


def _shallow_checkout(repo: str, base_commit: str, dest: Path) -> tuple[bool, str]:
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    for att in range(3):
        try:
            subprocess.run(["git", "init", "-q"], cwd=dest, check=True, timeout=15, env=env)
            subprocess.run(
                ["git", "remote", "add", "origin", f"https://github.com/{repo}.git"],
                cwd=dest,
                check=True,
                timeout=15,
                env=env,
            )
            rf = subprocess.run(
                ["git", "fetch", "--depth=1", "-q", "origin", base_commit],
                cwd=dest,
                capture_output=True,
                text=True,
                timeout=60,
                env=env,
            )
            if rf.returncode != 0:
                if att < 2:
                    shutil.rmtree(dest, ignore_errors=True)
                    dest.mkdir(parents=True, exist_ok=True)
                    time.sleep(2 * (att + 1))
                    continue
                return False, f"fetch_rc={rf.returncode}:{rf.stderr[:160]}"
            subprocess.run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=dest, check=True, timeout=25, env=env)
            shutil.rmtree(dest / ".git", ignore_errors=True)
            return True, ""
        except Exception as exc:
            if att < 2:
                shutil.rmtree(dest, ignore_errors=True)
                dest.mkdir(parents=True, exist_ok=True)
                time.sleep(2 * (att + 1))
                continue
            return False, f"{type(exc).__name__}:{str(exc)[:160]}"
    return False, "exhausted"


def _validate_packs(tasks, prompts, errors):
    failed = {r["instance_id"] for r in errors}
    if len(failed) != len(errors) or not failed <= {t["instance_id"] for t in tasks}:
        raise ValueError("Duplicate or unexpected packing error")
    expected = (
        {"instance_id": task["instance_id"], "candidate_is_clean": clean,
         "candidate_patch_sha256": task[slot]["patch_sha256"], "base_commit": task["base_commit"]}
        for task in tasks if task["instance_id"] not in failed
        for clean, slot in ((False, "buggy_patch"), (True, "clean_patch"))
        if (task.get(slot) or {}).get("patch")
    )
    require_keys(prompts, expected, ("instance_id", "candidate_is_clean", "candidate_patch_sha256", "base_commit"))
    for prompt in prompts:
        context_pack.validate_p0_prompt(prompt)


def _worker_pack(args: argparse.Namespace) -> None:
    job_dir = Path(args.job_dir)

    out_shard = job_dir / f"out_shard_{args.shard_idx}.jsonl"
    err_shard = job_dir / f"err_shard_{args.shard_idx}.json"
    tasks = json.loads((job_dir / f"in_shard_{args.shard_idx}.json").read_text(encoding="utf-8"))["tasks"]
    harness = job_dir / "code/harness"
    digest = fingerprint(tasks, HALO_HOPPER_IMAGE, file_hash(Path(__file__)),
                         {p.name: file_hash(p) for p in harness.glob("*.py")})
    if cache_hit(out_shard, digest) and cache_hit(err_shard, digest):
        _validate_packs(tasks, _load_jsonl(out_shard), json.loads(err_shard.read_text())["errors"])
        print(f"[HF PACK SHARD {args.shard_idx}] Cache hit -> skipping.", flush=True)
        return

    snap_dir = Path("/vol/snapshots_all")
    snap_dir.mkdir(parents=True, exist_ok=True)
    tok = context_pack.ReferenceTokenizer()
    t0 = time.monotonic()

    def _pack_one(task: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        iid = task["instance_id"]
        tmp = Path(tempfile.mkdtemp(prefix=f"hfpack_{args.shard_idx}_"))
        try:
            src_base = tmp / "base"
            snap_path = snap_dir / f"{iid}.tar.gz"
            if snap_path.is_file() and snap_path.stat().st_size > 100:
                src_base.mkdir(parents=True, exist_ok=True)
                with tarfile.open(snap_path, "r:gz") as tf:
                    tf.extractall(src_base, filter="data")
                snap_cached = "hit"
            else:
                ok, err = _shallow_checkout(task["repo"], task["base_commit"], src_base)
                if not ok:
                    return [], {"instance_id": iid, "repo": task["repo"], "error": err}
                tmp_tar = tmp / f"{iid}.tar.gz"
                with tarfile.open(tmp_tar, "w:gz") as tf:
                    for item in sorted(src_base.iterdir()):
                        tf.add(item, arcname=item.name)
                try:
                    shutil.copy2(tmp_tar, snap_path)
                    snap_cached = "written"
                except Exception:
                    snap_cached = "write_err"

            gold_py = _extract_gold_py_files(task.get("gold_patch", ""))
            out_prompts: list[dict[str, Any]] = []
            for is_clean, slot in ((False, "buggy_patch"), (True, "clean_patch")):
                pinfo = task.get(slot)
                if not pinfo or not pinfo.get("patch"):
                    continue
                ti = context_pack.TaskInput(
                    task_id=iid,
                    repo=task["repo"],
                    problem_statement=task["problem_statement"],
                    base_workdir=src_base,
                    candidate_patch=pinfo["patch"],
                    candidate_workdir=None,
                )
                pack = context_pack.build_context_pack(
                    ti, "pre_plus_diff", tokenizer=tok, system_prompt=context_pack.SYSTEM_PROMPT_UNVERIFIED_PATCH
                )
                usr_c = pack.prompt_messages[1]["content"]
                vis = _legacy_gold_visibility(gold_py, usr_c)
                out_prompts.append({
                    "instance_id": iid,
                    "repo": task["repo"],
                    "base_commit": task["base_commit"],
                    "created_at": task.get("created_at", ""),
                    "install_mode": task.get("install_mode", "zero_install"),
                    "candidate_is_clean": is_clean,
                    "candidate_patch_sha256": pinfo["patch_sha256"],
                    "candidate_source": pinfo.get("source", ""),
                    "candidate_model": pinfo.get("model", ""),
                    "same_source_pair": bool(task.get("same_source", False)),
                    "v43_tier": task.get("v43_tier", ""),
                    "n_extra_buggy": len(task.get("extra_buggy_patches") or []),
                    "n_extra_clean": len(task.get("extra_clean_patches") or []),
                    "gold_visibility": vis,
                    "included_files": pack.included_files,
                    "truncated_files": pack.truncated_files,
                    "snap_status": snap_cached,
                    "arm": "pre_plus_diff",
                    "total_tokens": pack.total_tokens,
                    "pack_sha256": pack.pack_sha256,
                    "system_content": pack.prompt_messages[0]["content"],
                    "user_content": usr_c,
                    "split_partition": "train_core",
                    "v4_origin": task.get("v4_origin", "v43_public_realpairs"),
                })
            return out_prompts, None
        except Exception as exc:
            return [], {"instance_id": iid, "repo": task["repo"], "error": f"{type(exc).__name__}:{str(exc)[:180]}"}
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    all_prompts: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_pack_one, t) for t in tasks]
        for done, fut in enumerate(as_completed(futs), 1):
            prs, err = fut.result()
            all_prompts.extend(prs)
            if err:
                errors.append(err)
            if done % 10 == 0 or done == len(tasks):
                print(
                    f"[HF PACK SHARD {args.shard_idx}] {done}/{len(tasks)} | prompts={len(all_prompts)} err={len(errors)} | {time.monotonic()-t0:.0f}s",
                    flush=True,
                )
    _validate_packs(tasks, all_prompts, errors)
    _write_jsonl(out_shard, all_prompts)
    err_shard.write_text(json.dumps({"errors": errors}, indent=2), encoding="utf-8")
    publish_cache(out_shard, digest)
    publish_cache(err_shard, digest)


def _select_repo_diverse(items: list[dict[str, Any]], target_n: int, seed: int) -> list[dict[str, Any]]:
    """Round-robin across repos so unique repo count is maximized, deterministic given seed."""
    rng = random.Random(seed)
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_repo[it["repo"].lower()].append(it)
    repos = sorted(by_repo)
    rng.shuffle(repos)
    for rk in repos:
        by_repo[rk].sort(key=lambda x: x["instance_id"])
        rng.shuffle(by_repo[rk])
    picked: list[dict[str, Any]] = []
    r_idx = 0
    while len(picked) < min(target_n, len(items)):
        added = False
        for rk in repos:
            if r_idx < len(by_repo[rk]):
                picked.append(by_repo[rk][r_idx])
                added = True
                if len(picked) >= target_n:
                    break
        if not added:
            break
        r_idx += 1
    return picked


def cmd_run(args: argparse.Namespace) -> None:
    from huggingface_hub import HfApi, Volume

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN missing; source ~/.config/halo-competition/keys.env")

    v4 = Path.home() / ".halo_verifier_runs" / "splits_v4"
    v3 = Path.home() / ".halo_verifier_runs" / "splits_v3"
    v2 = Path.home() / ".halo_verifier_runs" / "splits_v2"

    v42_tasks = _load_jsonl(v4 / "train_tasks_v4_2.jsonl")
    split = json.loads((v4 / "train_dev_split_v4_2.json").read_text(encoding="utf-8"))
    dev_repos = {r.lower() for r in split["dev_repo_list"]}
    val_tasks = _load_jsonl(v3 / "val_tasks.jsonl")
    test = json.loads((v2 / "locked_split_v2.json").read_text(encoding="utf-8"))["test_judge_80"]
    forbid_ids = {t["instance_id"] for t in val_tasks} | set(test["ids"])
    forbid_repos = dev_repos | {t["repo"].lower() for t in val_tasks} | {repo.lower() for repo in test["repos"]}
    core = _load_jsonl(v4 / "prompts_v4_2_unverified" / "train_core_paired_p0.jsonl")
    v42_prompts_by_idx = {}
    for prompt in core:
        context_pack.validate_p0_prompt(prompt)
        idx = int(prompt["prompt_idx"])
        if (idx in v42_prompts_by_idx or prompt["split_partition"] != "train_core"
                or prompt["instance_id"] in forbid_ids or prompt["repo"].lower() in forbid_repos):
            raise ValueError(f"Duplicate or out-of-split P0 prompt {idx}")
        v42_prompts_by_idx[idx] = prompt

    # Index verified v4.3 deployment-stripped patches
    ver_clean: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ver_broken: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_sha: set[tuple[str, str]] = set()
    for p in _load_jsonl(v4 / "v43_harvest" / "verified_patches.jsonl"):
        v = p.get("verdict")
        if v not in ("CLEAN", "BROKEN"):
            continue
        iid = p["instance_id"]
        sha = p["patch_sha256"]
        if (iid, sha) in seen_sha:
            continue
        seen_sha.add((iid, sha))
        entry = {
            "source": p.get("source", "v43_public"),
            "model": p.get("model_name", ""),
            "patch": p["patch"],
            "patch_sha256": sha,
        }
        entry["pair_group"] = _source_key(entry)
        if v == "CLEAN":
            ver_clean[iid].append(entry)
        else:
            ver_broken[iid].append(entry)

    v43_tasks: list[dict[str, Any]] = []
    new_core_tasks: list[dict[str, Any]] = []
    tier_counts = Counter()

    for t in v42_tasks:
        t_out = dict(t)
        iid = t["instance_id"]
        repo_l = t["repo"].lower()
        already_paired = bool(t.get("buggy_patch") and t.get("clean_patch"))
        if already_paired:
            t_out["v43_tier"] = "v42_paired"
            tier_counts["v42_paired"] += 1
            v43_tasks.append(t_out)
            continue

        if iid in forbid_ids or repo_l in forbid_repos:
            t_out["v43_tier"] = "excluded_dev_val_test"
            tier_counts["excluded_dev_val_test"] += 1
            v43_tasks.append(t_out)
            continue

        cl = ver_clean.get(iid, [])
        bk = ver_broken.get(iid, [])
        if cl and bk:
            t_out["clean_patch"] = cl[0]
            t_out["extra_clean_patches"] = cl[1:6]
            t_out["buggy_patch"] = bk[0]
            t_out["extra_buggy_patches"] = bk[1:6]
            t_out["same_source"] = cl[0]["pair_group"] == bk[0]["pair_group"]
            t_out["v43_tier"] = "v43_paired"
            t_out["v4_origin"] = "v43_public_realpairs"
            tier_counts["v43_paired"] += 1
            new_core_tasks.append(t_out)
        elif bk:
            t_out["buggy_patch"] = bk[0]
            t_out["extra_buggy_patches"] = bk[1:6]
            t_out["clean_patch"] = None
            t_out["extra_clean_patches"] = []
            t_out["v43_tier"] = "v43_broken_only"
            t_out["v4_origin"] = "v43_public_realpairs"
            tier_counts["v43_broken_only"] += 1
            new_core_tasks.append(t_out)
        elif cl:
            t_out["clean_patch"] = cl[0]
            t_out["extra_clean_patches"] = cl[1:6]
            t_out["buggy_patch"] = None
            t_out["extra_buggy_patches"] = []
            t_out["v43_tier"] = "v43_clean_only"
            t_out["v4_origin"] = "v43_public_realpairs"
            tier_counts["v43_clean_only"] += 1
            new_core_tasks.append(t_out)
        else:
            t_out["v43_tier"] = "repro_only"
            tier_counts["repro_only"] += 1
        v43_tasks.append(t_out)

    # Strict zero-leak check
    for nt in new_core_tasks:
        assert nt["instance_id"] not in forbid_ids and nt["repo"].lower() not in forbid_repos

    out_dir = v4 / "prompts_v4_3_unverified"
    v43_tasks_path = out_dir / "train_tasks_v4_3.jsonl"
    _write_jsonl(v43_tasks_path, v43_tasks)
    print(f"[BUILD v4.3] Wrote {len(v43_tasks)} tasks -> {v43_tasks_path} | tiers={dict(tier_counts)}", flush=True)

    # Shard new_core_tasks across N parallel HF cpu-upgrade workers
    n_shards = max(1, min(args.n_shards, len(new_core_tasks)))
    shards: list[list[dict[str, Any]]] = [[] for _ in range(n_shards)]
    for i, t in enumerate(sorted(new_core_tasks, key=lambda x: x["instance_id"])):
        shards[i % n_shards].append(t)

    api = HfApi(token=token)
    script_p = Path(__file__).resolve()
    harness_dir = script_p.parent / "harness"
    prefix = f"pack_jobs/{args.run_tag}"
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"hf_pack_{args.run_tag}_"))
    try:
        adds: list[tuple[str, str]] = [(str(script_p), f"{prefix}/hf_pack_v43_p0.py")]
        adds.append((str(script_p.with_name("artifact_cache.py")), f"{prefix}/artifact_cache.py"))
        for f in harness_dir.rglob("*.py"):
            if "__pycache__" in f.parts:
                continue
            adds.append((str(f), f"{prefix}/code/{f.relative_to(script_p.parent).as_posix()}"))
        for f in harness_dir.rglob("*.jinja"):
            adds.append((str(f), f"{prefix}/code/{f.relative_to(script_p.parent).as_posix()}"))
        for i, sh in enumerate(shards):
            sp = tmp_dir / f"in_shard_{i}.json"
            sp.write_text(json.dumps({"tasks": sh}, ensure_ascii=False), encoding="utf-8")
            adds.append((str(sp), f"{prefix}/in_shard_{i}.json"))

        print(f"[HF PACK {args.run_tag}] Uploading {len(adds)} files ({n_shards} shards for {len(new_core_tasks)} tasks)...", flush=True)
        api.batch_bucket_files(bucket_id=BUCKET_ID, add=adds)

        active_jobs: dict[int, tuple[str, list[str], int]] = {}
        for i in range(n_shards):
            cmd = [
                "python3",
                f"/vol/{prefix}/hf_pack_v43_p0.py",
                "_worker-pack",
                "--job-dir", f"/vol/{prefix}",
                "--shard-idx", str(i),
            ]
            j = api.run_job(
                image=HALO_HOPPER_IMAGE,
                command=cmd,
                flavor=args.flavor,
                timeout=args.timeout,
                scheduling_timeout="30m",
                name=f"hf-pack-{args.run_tag}-s{i}",
                namespace="sidsri06",
                secrets={"HF_TOKEN": token},
                volumes=[Volume(type="bucket", source=BUCKET_ID, mount_path="/vol")],
            )
            active_jobs[i] = (j.id, cmd, 1)
            time.sleep(0.5)
        print(f"[HF PACK {args.run_tag}] Launched {len(active_jobs)} parallel `{args.flavor}` jobs.", flush=True)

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
                    print(f"[HF PACK {args.run_tag}] shard {i} ({jid}) -> {st} ({len(done_ids)+(1 if st=='COMPLETED' else 0)}/{len(active_jobs)}) {msg[:100]}", flush=True)
                    if st == "COMPLETED":
                        done_ids[i] = st
                    elif ("ErrImagePull" in msg or "429" in msg or "toomanyrequests" in msg) and att < 6:
                        time.sleep(15)
                        nj = poll_api.run_job(
                            image=HALO_HOPPER_IMAGE,
                            command=cmd,
                            flavor=args.flavor,
                            timeout=args.timeout,
                            scheduling_timeout="30m",
                            name=f"hf-pack-{args.run_tag}-s{i}-r{att+1}",
                            namespace="sidsri06",
                            secrets={"HF_TOKEN": token},
                            volumes=[Volume(type="bucket", source=BUCKET_ID, mount_path="/vol")],
                        )
                        active_jobs[i] = (nj.id, cmd, att + 1)
                    else:
                        raise RuntimeError(f"HF pack shard {i} ({jid}) failed stage={st} msg={msg[:200]}")

        dl_dir = tmp_dir / "dl"
        dl_dir.mkdir(parents=True, exist_ok=True)
        files_to_dl = []
        for i in range(n_shards):
            files_to_dl.append((f"{prefix}/out_shard_{i}.jsonl", str(dl_dir / f"out_shard_{i}.jsonl")))
            files_to_dl.append((f"{prefix}/err_shard_{i}.json", str(dl_dir / f"err_shard_{i}.json")))
        api.download_bucket_files(bucket_id=BUCKET_ID, files=files_to_dl)

        all_new: list[dict[str, Any]] = []
        all_errs: list[dict[str, Any]] = []
        for i in range(n_shards):
            all_new.extend(_load_jsonl(dl_dir / f"out_shard_{i}.jsonl"))
            all_errs.extend(json.loads((dl_dir / f"err_shard_{i}.json").read_text(encoding="utf-8")).get("errors", []))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # Sort deterministically & assign prompt_idx starting at 10000 (disjoint from v4.2 0..861!)
    _validate_packs(new_core_tasks, all_new, all_errs)
    all_new.sort(key=lambda r: (r["instance_id"], bool(r["candidate_is_clean"])))
    tasks_by_id = {t["instance_id"]: t for t in v43_tasks}
    for idx, pr in enumerate(all_new):
        pr["prompt_idx"] = 10000 + idx
        pr["gold_visibility_audit"] = _audit_prompt(tasks_by_id[pr["instance_id"]], pr)

    all_path = out_dir / "v43_all_new_p0_prompts.jsonl"
    _write_jsonl(all_path, all_new)

    # Build Step 1 rollout roster:
    # - ALL newly paired broken prompts + repo-diverse broken-only (FULL_GOLD_FILE first, then TRUNCATED, then MISSING) up to args.n_broken
    # - ALL newly verified clean prompts (paired + clean-only)
    brk_all = [p for p in all_new if not p["candidate_is_clean"]]
    cln_all = [p for p in all_new if p["candidate_is_clean"]]

    brk_paired = [p for p in brk_all if p.get("v43_tier") == "v43_paired"]
    brk_only_full = [p for p in brk_all if p.get("v43_tier") != "v43_paired" and p.get("gold_visibility") == "FULL_GOLD_FILE"]
    brk_only_trunc = [p for p in brk_all if p.get("v43_tier") != "v43_paired" and p.get("gold_visibility") == "TRUNCATED_GOLD_FILE"]
    brk_only_miss = [p for p in brk_all if p.get("v43_tier") != "v43_paired" and p.get("gold_visibility") not in ("FULL_GOLD_FILE", "TRUNCATED_GOLD_FILE")]

    step1_brk: list[dict[str, Any]] = list(brk_paired)
    for bucket, s_off in ((brk_only_full, 1), (brk_only_trunc, 2), (brk_only_miss, 3)):
        need = args.n_broken - len(step1_brk)
        if need <= 0:
            break
        step1_brk.extend(_select_repo_diverse(bucket, need, seed=args.seed + s_off))
    step1_brk = step1_brk[: args.n_broken]
    step1_prompts = sorted(step1_brk + cln_all, key=lambda r: int(r["prompt_idx"]))
    step1_path = out_dir / "v43_step1_rollout_prompts.jsonl"
    _write_jsonl(step1_path, step1_prompts)

    # Build C2 600-task multi-teacher hint roster:
    # 1) 450 v4.3 broken tasks inside step1_brk: ALL paired FULL/TRUNC first, then repo-diverse broken-only FULL_GOLD_FILE
    v43_hint_cands_p1 = [p for p in step1_brk if p.get("v43_tier") == "v43_paired" and p.get("gold_visibility") == "FULL_GOLD_FILE"]
    v43_hint_cands_p2 = [p for p in step1_brk if p.get("v43_tier") != "v43_paired" and p.get("gold_visibility") == "FULL_GOLD_FILE"]
    v43_hint_cands_p3 = [p for p in step1_brk if p.get("gold_visibility") == "TRUNCATED_GOLD_FILE"]
    v43_hint_pick: list[dict[str, Any]] = list(v43_hint_cands_p1)
    for bucket, s_off in ((v43_hint_cands_p2, 11), (v43_hint_cands_p3, 12)):
        need = args.n_v43_hints - len(v43_hint_pick)
        if need <= 0:
            break
        v43_hint_pick.extend(_select_repo_diverse(bucket, need, seed=args.seed + s_off))
    v43_hint_pick = v43_hint_pick[: args.n_v43_hints]

    # 2) 150 still-unsolved v4.2 0/8 broken tasks (excluding the 38 already unlocked in l4_5!)
    l45_rows = _load_jsonl(v4 / "l4_5" / "datasets" / "l4_5_self_distill.jsonl")
    already_unlocked_v42 = {r["instance_id"] for r in l45_rows if not r["candidate_is_clean"]}
    hard_v42 = json.loads((v4 / "l4_1" / "datasets" / "hard_0_of_8_broken_tasks.json").read_text(encoding="utf-8"))["all_hard_tasks"]

    v42_rem_full: list[dict[str, Any]] = []
    v42_rem_other: list[dict[str, Any]] = []
    for h in hard_v42:
        iid = h["instance_id"]
        if iid in already_unlocked_v42:
            continue
        pr = v42_prompts_by_idx[int(h["prompt_idx"])]
        if pr["instance_id"] != iid or pr["candidate_is_clean"]:
            raise ValueError(f"Historical hard-task index no longer matches the broken prompt for {iid}")
        vis = _legacy_gold_visibility(_extract_gold_py_files(tasks_by_id[iid].get("gold_patch", "")), pr["user_content"])
        item = {"prompt_idx": int(h["prompt_idx"]), "instance_id": iid, "repo": h["repo"], "source_pool": "v42_0_of_8", "gold_visibility": vis}
        item["gold_visibility_audit"] = _audit_prompt(tasks_by_id[iid], pr)
        if vis == "FULL_GOLD_FILE":
            v42_rem_full.append(item)
        else:
            v42_rem_other.append(item)

    v42_hint_pick = _select_repo_diverse(v42_rem_full, args.n_v42_hints, seed=args.seed + 21)
    if len(v42_hint_pick) < args.n_v42_hints:
        v42_hint_pick.extend(_select_repo_diverse(v42_rem_other, args.n_v42_hints - len(v42_hint_pick), seed=args.seed + 22))
    v42_hint_pick = v42_hint_pick[: args.n_v42_hints]

    hint_roster = [
        {
            "prompt_idx": int(p["prompt_idx"]),
            "instance_id": p["instance_id"],
            "repo": p["repo"],
            "source_pool": "v43_new",
            "v43_tier": p.get("v43_tier", ""),
            "gold_visibility": p.get("gold_visibility", ""),
            "gold_visibility_audit": p["gold_visibility_audit"],
        }
        for p in v43_hint_pick
    ] + v42_hint_pick

    roster_path = out_dir / "c2_hint_roster_600.json"
    roster_path.write_text(
        json.dumps(
            {
                "total_tasks": len(hint_roster),
                "v43_count": len(v43_hint_pick),
                "v42_count": len(v42_hint_pick),
                "unique_repos": len({x["repo"].lower() for x in hint_roster}),
                "visibility_counts": dict(Counter(x["gold_visibility"] for x in hint_roster)),
                "visibility_audit_counts": dict(Counter(x["gold_visibility_audit"] for x in hint_roster)),
                "tasks": hint_roster,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    summary = {
        "train_tasks_v4_3_total": len(v43_tasks),
        "tier_counts": dict(tier_counts),
        "packed_new_prompts_total": len(all_new),
        "packed_new_broken": len(brk_all),
        "packed_new_clean": len(cln_all),
        "pack_errors": len(all_errs),
        "broken_visibility": dict(Counter(p["gold_visibility"] for p in brk_all)),
        "clean_visibility": dict(Counter(p["gold_visibility"] for p in cln_all)),
        "broken_visibility_audit": dict(Counter(p["gold_visibility_audit"] for p in brk_all)),
        "clean_visibility_audit": dict(Counter(p["gold_visibility_audit"] for p in cln_all)),
        "step1_rollout_prompts_total": len(step1_prompts),
        "step1_broken": len(step1_brk),
        "step1_clean": len(cln_all),
        "step1_broken_visibility": dict(Counter(p["gold_visibility"] for p in step1_brk)),
        "step1_unique_repos": len({p["repo"].lower() for p in step1_prompts}),
        "c2_hint_roster_total": len(hint_roster),
        "c2_hint_v43": len(v43_hint_pick),
        "c2_hint_v42": len(v42_hint_pick),
        "c2_hint_visibility": dict(Counter(x["gold_visibility"] for x in hint_roster)),
        "c2_hint_visibility_audit": dict(Counter(x["gold_visibility_audit"] for x in hint_roster)),
        "errors_sample": all_errs[:10],
    }
    (out_dir / "v43_pack_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build v4.3 tasks + pack P0 prompts + cache snapshots on HF CPU.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("run")
    p1.add_argument("--run-tag", default="v43_pack_p0_unverified")
    p1.add_argument("--n-shards", type=int, default=24)
    p1.add_argument("--flavor", default="cpu-upgrade")
    p1.add_argument("--timeout", default="45m")
    p1.add_argument("--n-broken", type=int, default=750)
    p1.add_argument("--n-v43-hints", type=int, default=450)
    p1.add_argument("--n-v42-hints", type=int, default=150)
    p1.add_argument("--seed", type=int, default=42)

    p2 = sub.add_parser("_worker-pack")
    p2.add_argument("--job-dir", required=True)
    p2.add_argument("--shard-idx", type=int, required=True)

    audit = sub.add_parser("audit-visibility", help="Recount archived C2 Train visibility locally, writing JSON to stdout")
    audit.add_argument("--splits-dir", type=Path, default=Path.home() / ".halo_verifier_runs" / "splits_v4")

    args = ap.parse_args()
    if args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "audit-visibility":
        print(json.dumps(audit_visibility(args.splits_dir), indent=2))
    else:
        _worker_pack(args)


if __name__ == "__main__":
    main()

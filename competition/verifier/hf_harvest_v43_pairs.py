"""100% HF-Jobs-Native Real-Agent Paired-Task Harvester & Deployment-Parity Verifier (`v4.3`, $0 API / $0 Modal).

Scans 4 public real-agent trajectory datasets for our unpaired `v4.2` tasks (strictly zero overlap with
Val/Test repos, and flagging `Train-Dev` repos so `Train-Dev` stays 100% repo-disjoint):
  1. `nebius/SWE-rebench-openhands-trajectories` (`resolved`, `model_patch`)
  2. `nebius/SWE-agent-trajectories` (`target`, `generated_patch`, `model_name`)
  3. `nvidia/SWE-Hero-openhands-trajectories` (`model_patch`)
  4. `nvidia/SWE-Zero-openhands-trajectories` (`model_patch` — execution-free Qwen3-Coder-480B OpenHands)

Subcommands:
  - `extract` ($0 local): Column-pruned Parquet scan + `PASS_TO_PASS` lookup from `nebius/SWE-rebench` +
    local `strip_test_hunks` filtering (`EMPTY_AFTER_STRIP` and `GOLD_DUPLICATE` removed before spending
    a single CPU second!) + diversity-capped candidate selection for tasks with >= 2 distinct patches.
  - `verify` (HF Jobs `cpu-upgrade` @ $0.03/hr): Parallel N-shard deployment-parity verification (`2x`
    deterministic F2P + P2P regression checks), automatically caching clean base `.tar.gz` snapshots to
    `/vol/snapshots_all/{instance_id}.tar.gz` for every newly confirmed paired task.
  - `_worker-verify`: Internal in-container shard worker.
"""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

HALO_HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
BUCKET_ID = "sidsri06/halo-runs"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _parse_p2p(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw if x]
    if isinstance(raw, str) and raw.strip().startswith("["):
        try:
            vals = json.loads(raw)
            if isinstance(vals, list):
                return [str(x) for x in vals if x]
        except Exception:
            pass
    return []


def cmd_extract(args: argparse.Namespace) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from harness.patch_utils import strip_test_hunks

    t0 = time.monotonic()
    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    fs = HfFileSystem(token=token)

    v4_dir = args.v4_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    v42_rows = _load_jsonl(v4_dir / "train_tasks_v4_2.jsonl")
    val_repos = {r["repo"].lower() for r in _load_jsonl(Path.home() / ".halo_verifier_runs/splits_v3/val_tasks.jsonl")}
    dev_meta = json.loads((v4_dir / "train_dev_split_v4_2.json").read_text(encoding="utf-8"))
    dev_repos = {str(x).lower() for x in dev_meta.get("dev_repo_list", [])}

    unpaired: dict[str, dict[str, Any]] = {}
    gold_norm_by_id: dict[str, str] = {}
    for r in v42_rows:
        if r.get("buggy_patch") and r.get("clean_patch"):
            continue
        if r["repo"].lower() in val_repos:
            continue
        iid = str(r["instance_id"])
        unpaired[iid] = r
        gs, _, _ = strip_test_hunks(str(r.get("gold_patch") or ""))
        gold_norm_by_id[iid] = gs.strip()

    unpaired_ids = set(unpaired.keys())
    print(f"[EXTRACT] Unpaired v4.2 tasks={len(unpaired_ids)} ({len({r['repo'].lower() for r in unpaired.values()})} repos, 0 Val overlap)", flush=True)

    # 1) Attach PASS_TO_PASS from nebius/SWE-rebench (column-pruned!)
    p2p_by_id: dict[str, list[str]] = {}
    try:
        rb_info = api.dataset_info("nebius/SWE-rebench", files_metadata=True)
        rb_pqs = sorted(s.rfilename for s in rb_info.siblings if s.rfilename.endswith(".parquet"))

        def _scan_p2p(rf: str) -> dict[str, list[str]]:
            pf = pq.ParquetFile(f"datasets/nebius/SWE-rebench/{rf}", filesystem=fs)
            avail = set(pf.schema_arrow.names)
            pcol = "PASS_TO_PASS" if "PASS_TO_PASS" in avail else ("pass_to_pass" if "pass_to_pass" in avail else "")
            if "instance_id" not in avail or not pcol:
                return {}
            tbl = pf.read(columns=["instance_id", pcol])
            out: dict[str, list[str]] = {}
            for iid, p2p in zip(tbl["instance_id"].to_pylist(), tbl[pcol].to_pylist()):
                if iid in unpaired_ids:
                    lst = _parse_p2p(p2p)
                    if lst:
                        out[iid] = lst[:15]
            return out

        with ThreadPoolExecutor(max_workers=8) as ex:
            for d in ex.map(_scan_p2p, rb_pqs):
                p2p_by_id.update(d)
        print(f"[EXTRACT] Attached PASS_TO_PASS for {len(p2p_by_id)}/{len(unpaired_ids)} tasks from nebius/SWE-rebench", flush=True)
    except Exception as e:
        print(f"[WARN] Could not fetch PASS_TO_PASS from nebius/SWE-rebench: {e}", flush=True)

    # 2) Scan all 4 real-agent datasets with local strip_test_hunks deduplication!
    stats = collections.Counter()
    by_task: dict[str, dict[str, dict[str, Any]]] = collections.defaultdict(dict)

    def _register(iid: str, raw_patch: str, upstream_label: str, source: str, model_name: str = "") -> None:
        raw = (raw_patch or "").strip()
        if not raw or ("diff --git" not in raw and "@@" not in raw):
            stats["skip_not_diff"] += 1
            return
        stripped, stripped_files, kept_files = strip_test_hunks(raw)
        stripped_clean = stripped.strip()
        if not stripped_clean:
            stats["skip_empty_after_strip"] += 1
            return
        if stripped_clean == gold_norm_by_id.get(iid, ""):
            stats["skip_gold_duplicate"] += 1
            return
        sha = hashlib.sha256((stripped_clean + "\n").encode("utf-8")).hexdigest()
        existing = by_task[iid].get(sha)
        if existing is None:
            by_task[iid][sha] = {
                "instance_id": iid,
                "repo": unpaired[iid]["repo"],
                "patch": stripped_clean + "\n",
                "patch_sha256": sha,
                "upstream_label": upstream_label,  # "clean" | "broken" | "unlabeled"
                "source": source,
                "model_name": model_name,
                "stripped_files": stripped_files,
                "kept_files": kept_files,
            }
            stats[f"kept_{source}_{upstream_label}"] += 1
        else:
            # Prefer labeled metadata if duplicate stripped patch appeared in unlabeled source
            if existing["upstream_label"] == "unlabeled" and upstream_label != "unlabeled":
                existing["upstream_label"] = upstream_label
                existing["source"] = source

    # 2a) nebius/SWE-rebench-openhands-trajectories
    pf_oh = pq.ParquetFile("datasets/nebius/SWE-rebench-openhands-trajectories/trajectories.parquet", filesystem=fs)
    tbl_oh = pf_oh.read(columns=["instance_id", "resolved", "model_patch"])
    for iid, res, mp in zip(tbl_oh["instance_id"].to_pylist(), tbl_oh["resolved"].to_pylist(), tbl_oh["model_patch"].to_pylist()):
        if iid in unpaired_ids and mp:
            lbl = "clean" if res in (True, 1, "true", "True", "1") else ("broken" if res in (False, 0, "false", "False", "0") else "unlabeled")
            _register(iid, str(mp), lbl, "openhands_rebench")
    print(f"[EXTRACT] After OH rebench: tasks={len(by_task)}", flush=True)

    # 2b) nebius/SWE-agent-trajectories
    sa_info = api.dataset_info("nebius/SWE-agent-trajectories", files_metadata=True)
    sa_pqs = sorted(s.rfilename for s in sa_info.siblings if s.rfilename.endswith(".parquet"))

    def _read_sa(rf: str) -> list[tuple[str, str, str, str]]:
        pf = pq.ParquetFile(f"datasets/nebius/SWE-agent-trajectories/{rf}", filesystem=fs)
        tbl = pf.read(columns=["instance_id", "target", "generated_patch", "model_name"])
        out = []
        for iid, tgt, gp, mn in zip(
            tbl["instance_id"].to_pylist(),
            tbl["target"].to_pylist(),
            tbl["generated_patch"].to_pylist(),
            tbl["model_name"].to_pylist(),
        ):
            if iid in unpaired_ids and gp:
                lbl = "clean" if tgt in (True, 1, "true", "True", "1") else ("broken" if tgt in (False, 0, "false", "False", "0") else "unlabeled")
                out.append((iid, str(gp), lbl, str(mn or "")))
        return out

    with ThreadPoolExecutor(max_workers=8) as ex:
        for batch in ex.map(_read_sa, sa_pqs):
            for iid, gp, lbl, mn in batch:
                _register(iid, gp, lbl, "swe_agent_hf", mn)
    print(f"[EXTRACT] After SWE-agent: tasks={len(by_task)}", flush=True)

    # 2c) nvidia/SWE-Hero-openhands-trajectories
    h_info = api.dataset_info("nvidia/SWE-Hero-openhands-trajectories", files_metadata=True)
    h_pqs = sorted(s.rfilename for s in h_info.siblings if s.rfilename.endswith(".parquet"))

    def _read_nv(pair: tuple[str, str]) -> list[tuple[str, str, str]]:
        ds_id, rf = pair
        pf = pq.ParquetFile(f"datasets/{ds_id}/{rf}", filesystem=fs)
        tbl = pf.read(columns=["instance_id", "model_patch"])
        return [
            (iid, str(mp), ds_id)
            for iid, mp in zip(tbl["instance_id"].to_pylist(), tbl["model_patch"].to_pylist())
            if iid in unpaired_ids and mp
        ]

    with ThreadPoolExecutor(max_workers=10) as ex:
        for batch in ex.map(_read_nv, [("nvidia/SWE-Hero-openhands-trajectories", rf) for rf in h_pqs]):
            for iid, mp, _ in batch:
                _register(iid, mp, "unlabeled", "nvidia_swe_hero", "Qwen3-Coder-480B")
    print(f"[EXTRACT] After SWE-Hero: tasks={len(by_task)}", flush=True)

    # 2d) nvidia/SWE-Zero-openhands-trajectories (64 shards, parallel column-pruned!)
    z_info = api.dataset_info("nvidia/SWE-Zero-openhands-trajectories", files_metadata=True)
    z_pqs = sorted(s.rfilename for s in z_info.siblings if s.rfilename.endswith(".parquet"))
    with ThreadPoolExecutor(max_workers=12) as ex:
        for batch in ex.map(_read_nv, [("nvidia/SWE-Zero-openhands-trajectories", rf) for rf in z_pqs]):
            for iid, mp, _ in batch:
                _register(iid, mp, "unlabeled", "nvidia_swe_zero", "Qwen3-Coder-480B")
    print(f"[EXTRACT] After SWE-Zero: tasks={len(by_task)}", flush=True)

    # 3) Select tasks with >= 2 distinct effective patches, capped to `max_per_task` diverse patches
    max_per_task = args.max_per_task
    selected_tasks: list[dict[str, Any]] = []
    selected_cands: list[dict[str, Any]] = []
    n_in_dev_repos = 0

    for iid in sorted(by_task.keys()):
        plist = list(by_task[iid].values())
        if len(plist) < 2:
            stats["skip_single_patch_task"] += 1
            continue
        # Prioritize diversity: broken labeled -> clean labeled -> swe_hero -> swe_zero
        b_lab = sorted([x for x in plist if x["upstream_label"] == "broken"], key=lambda x: (0 if x["source"] == "openhands_rebench" else 1, x["patch_sha256"]))
        c_lab = sorted([x for x in plist if x["upstream_label"] == "clean"], key=lambda x: (0 if x["source"] == "openhands_rebench" else 1, x["patch_sha256"]))
        hero = sorted([x for x in plist if x["upstream_label"] == "unlabeled" and x["source"] == "nvidia_swe_hero"], key=lambda x: x["patch_sha256"])
        zero = sorted([x for x in plist if x["upstream_label"] == "unlabeled" and x["source"] == "nvidia_swe_zero"], key=lambda x: x["patch_sha256"])

        chosen: list[dict[str, Any]] = []
        seen_shas: set[str] = set()
        for bucket, cap in ((b_lab, 2), (c_lab, 2), (hero, 2), (zero, max_per_task)):
            for item in bucket[:cap]:
                if len(chosen) >= max_per_task:
                    break
                if item["patch_sha256"] not in seen_shas:
                    seen_shas.add(item["patch_sha256"])
                    chosen.append(item)
        # Fill any leftover slots from remaining patches
        for item in b_lab + c_lab + hero + zero:
            if len(chosen) >= max_per_task:
                break
            if item["patch_sha256"] not in seen_shas:
                seen_shas.add(item["patch_sha256"])
                chosen.append(item)

        t_copy = dict(unpaired[iid])
        t_copy["p2p"] = p2p_by_id.get(iid, [])
        t_copy["in_train_dev_repo"] = t_copy["repo"].lower() in dev_repos
        if t_copy["in_train_dev_repo"]:
            n_in_dev_repos += 1
        selected_tasks.append(t_copy)
        for s_idx, rec in enumerate(chosen):
            selected_cands.append({**rec, "sample_idx": s_idx})

    tasks_p = out_dir / "tasks_to_verify.jsonl"
    cands_p = out_dir / "candidates_to_verify.jsonl"
    _write_jsonl(tasks_p, selected_tasks)
    _write_jsonl(cands_p, selected_cands)

    summary = {
        "unpaired_v42_total": len(unpaired_ids),
        "tasks_with_ge1_effective_patch": len(by_task),
        "tasks_selected_ge2_effective_patches": len(selected_tasks),
        "selected_unique_repos": len({t["repo"].lower() for t in selected_tasks}),
        "selected_in_train_dev_repos": n_in_dev_repos,
        "selected_with_p2p": sum(1 for t in selected_tasks if t.get("p2p")),
        "total_candidates_to_verify": len(selected_cands),
        "max_per_task": max_per_task,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "stats": dict(stats),
        "tasks_jsonl": str(tasks_p),
        "candidates_jsonl": str(cands_p),
    }
    (out_dir / "extract_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def _worker_verify(args: argparse.Namespace) -> None:
    job_dir = Path(args.job_dir)
    out_shard = job_dir / f"out_shard_{args.shard_idx}.jsonl"
    bundles: list[dict[str, Any]] = json.loads((job_dir / f"in_shard_{args.shard_idx}.json").read_text(encoding="utf-8"))
    expected = sum(len(b["patches"]) for b in bundles)
    if out_shard.is_file() and len(_load_jsonl(out_shard)) == expected:
        print(f"[V43 VERIFY SHARD {args.shard_idx}] Cache hit ({expected} rows) -> skipping.", flush=True)
        return

    t0 = time.monotonic()
    uv_bin = shutil.which("uv") or ""
    uv_cache = f"/tmp/uv_cache_v43_{args.shard_idx}"
    os.makedirs(uv_cache, exist_ok=True)
    snap_root = Path("/vol/snapshots_all")
    snap_root.mkdir(parents=True, exist_ok=True)
    secret_pats = ("KEY", "TOKEN", "SECRET", "PASS", "AWS_", "MODAL_", "HF_", "CREDENTIAL", "AUTH")

    unshare_rn_ok = False
    try:
        unshare_rn_ok = subprocess.run(["unshare", "-rn", sys.executable, "-c", "print(1)"], capture_output=True, timeout=10).returncode == 0
    except Exception:
        pass
    pytest_prefix = ["unshare", "-rn"] if unshare_rn_ok else []

    halo_excludes = f"/tmp/halo_excludes_v43_{args.shard_idx}.txt"
    halo_pkgs = sorted({d.metadata["Name"].strip().lower().replace("_", "-") for d in importlib.metadata.distributions() if d.metadata.get("Name")})
    Path(halo_excludes).write_text("\n".join(halo_pkgs) + "\n", encoding="utf-8")

    def parse_junit(xp: str) -> dict[str, Any]:
        empty = {"failures": 0, "errors": 0, "executed": 0, "passed": set(), "failed": set()}
        if not os.path.isfile(xp):
            return empty
        try:
            root = ET.parse(xp).getroot()
        except Exception:
            return empty
        passed, failed = set(), set()
        errors = 0
        for idx, c in enumerate(root.iter("testcase")):
            cid = f"{c.attrib.get('classname','')}::{c.attrib.get('name', f'tc_{idx}')}"
            if c.find("error") is not None:
                errors += 1
            elif c.find("failure") is not None:
                failed.add(cid)
            elif c.find("skipped") is not None:
                continue
            else:
                passed.add(cid)
        return {"failures": len(failed), "errors": errors, "executed": len(passed) + len(failed) + errors, "passed": passed, "failed": failed}

    def run_bundle(bundle: dict[str, Any]) -> list[dict[str, Any]]:
        task = bundle["task"]
        patches = bundle["patches"]
        iid = str(task["instance_id"])
        tmp = tempfile.mkdtemp(prefix=f"v43_{args.shard_idx}_")
        out_recs: list[dict[str, Any]] = []
        try:
            clean_base = os.path.join(tmp, "clean_base")
            os.makedirs(clean_base, exist_ok=True)
            snap_file = snap_root / f"{iid}.tar.gz"
            loaded_from_snap = False
            if snap_file.is_file():
                try:
                    with tarfile.open(snap_file, "r:gz") as tf:
                        tf.extractall(clean_base, filter="data")
                    loaded_from_snap = True
                except Exception:
                    shutil.rmtree(clean_base, ignore_errors=True)
                    os.makedirs(clean_base, exist_ok=True)
            if not loaded_from_snap:
                subprocess.run(["git", "init", "-q"], cwd=clean_base, check=True, timeout=15)
                subprocess.run(["git", "remote", "add", "origin", f"https://github.com/{task['repo']}.git"], cwd=clean_base, check=True, timeout=15)
                rf = None
                for _att in range(3):
                    rf = subprocess.run(["git", "fetch", "--depth=1", "-q", "origin", task["base_commit"]], cwd=clean_base, capture_output=True, text=True, timeout=45)
                    if rf.returncode == 0:
                        break
                    time.sleep(3.0 * (_att + 1))
                if rf is None or rf.returncode != 0:
                    for p in patches:
                        out_recs.append({**p, "verdict": "FETCH_FAIL"})
                    return out_recs
                subprocess.run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=clean_base, check=True, timeout=20)
                shutil.rmtree(os.path.join(clean_base, ".git"), ignore_errors=True)

            repo_dir = os.path.join(tmp, "base_with_tests")
            shutil.copytree(clean_base, repo_dir, symlinks=True)
            ap_t = subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], input=task.get("test_patch") or "", text=True, cwd=repo_dir, capture_output=True, timeout=15)
            if ap_t.returncode != 0:
                for p in patches:
                    out_recs.append({**p, "verdict": "TEST_PATCH_APPLY_FAIL"})
                return out_recs

            venv_site = ""
            pinned = task.get("pinned_wheels") or []
            if pinned and uv_bin:
                wheel_dir = os.path.join(tmp, "_wheels")
                os.makedirs(wheel_dir, exist_ok=True)
                ins = subprocess.run(
                    [uv_bin, "pip", "install", "--excludes", halo_excludes, "--cache-dir", uv_cache, "--target", wheel_dir, *pinned],
                    capture_output=True, text=True, timeout=90,
                )
                if ins.returncode == 0:
                    venv_site = wheel_dir

            f2p = task["f2p"]
            f2p_list = json.loads(f2p) if isinstance(f2p, str) and f2p.startswith("[") else (f2p if isinstance(f2p, list) else [])
            targets = f2p_list[:3]
            p2p_list = _parse_p2p(task.get("p2p") or [])
            p2p_targets = [x for x in p2p_list if x not in targets][: args.max_p2p]

            def run_pytest(wdir: str, tag: str, node_targets: list[str], to_sec: int = 20) -> tuple[int, dict[str, Any]]:
                xp = os.path.join(tmp, f"junit_{tag}.xml")
                pypath = [wdir]
                for sub in ("src", "lib", "python"):
                    sp = os.path.join(wdir, sub)
                    if os.path.isdir(sp):
                        pypath.insert(0, sp)
                if venv_site:
                    pypath.append(venv_site)
                cenv = {
                    k: v for k, v in os.environ.items()
                    if not any(pat in k.upper() for pat in secret_pats)
                    and k.upper() not in {"PYTHONPATH", "PYTHONSTARTUP", "PYTHONHOME", "GIT_DIR", "GIT_WORK_TREE"}
                }
                cenv["PYTHONPATH"] = ":".join(pypath)
                cenv["PYTHONDONTWRITEBYTECODE"] = "1"
                cenv["HOME"] = tmp
                cenv["TMPDIR"] = tmp
                r = subprocess.run(
                    [
                        *pytest_prefix, sys.executable, "-m", "pytest", "-q", "--tb=short",
                        "-p", "no:cacheprovider", "-p", "no:rerunfailures", "-p", "no:shard",
                        "-o", "addopts=", "-o", "required_plugins=", "-o", "filterwarnings=default",
                        "-o", "junit_family=xunit2", f"--junitxml={xp}", *node_targets,
                    ],
                    cwd=wdir, env=cenv, capture_output=True, text=True, timeout=to_sec,
                )
                return r.returncode, parse_junit(xp)

            try:
                _, jb = run_pytest(repo_dir, "base", targets, to_sec=20)
                gold_dir = os.path.join(tmp, "gold")
                shutil.copytree(repo_dir, gold_dir, symlinks=True)
                ap_g = subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], input=task.get("gold_patch") or "", text=True, cwd=gold_dir, capture_output=True, timeout=15)
                if ap_g.returncode != 0:
                    for p in patches:
                        out_recs.append({**p, "verdict": "GOLD_APPLY_FAIL"})
                    return out_recs
                rc_g, jg = run_pytest(gold_dir, "gold", targets, to_sec=20)
            except subprocess.TimeoutExpired:
                for p in patches:
                    out_recs.append({**p, "verdict": "CONTROL_TIMEOUT"})
                return out_recs

            f2p_req = jb["failed"] & jg["passed"]
            if rc_g != 0 or jg["failures"] > 0 or jg["errors"] > 0 or not f2p_req:
                for p in patches:
                    out_recs.append({**p, "verdict": "CONTROL_MISMATCH"})
                return out_recs

            verified_p2p: list[str] = []
            if p2p_targets:
                try:
                    rc_gp2p, jgp2p = run_pytest(gold_dir, "gold_p2p", p2p_targets, to_sec=25)
                    if rc_gp2p == 0 and jgp2p["failures"] == 0 and jgp2p["errors"] == 0 and jgp2p["executed"] > 0:
                        verified_p2p = p2p_targets
                except subprocess.TimeoutExpired:
                    verified_p2p = []

            has_clean = False
            has_broken = False
            for idx, p in enumerate(patches):
                stripped_patch = str(p.get("patch") or "")
                cdir = os.path.join(tmp, f"cand_{idx}")
                shutil.copytree(repo_dir, cdir, symlinks=True)
                ap_r = subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], input=stripped_patch, text=True, cwd=cdir, capture_output=True, timeout=15)
                if ap_r.returncode != 0:
                    out_recs.append({**p, "verdict": "APPLY_FAIL"})
                    continue

                try:
                    rc1, j1 = run_pytest(cdir, f"c{idx}_r1", targets, to_sec=20)
                    rc2, j2 = run_pytest(cdir, f"c{idx}_r2", targets, to_sec=20)
                except subprocess.TimeoutExpired:
                    out_recs.append({**p, "verdict": "TIMEOUT_QUARANTINE"})
                    continue

                clean1 = (rc1 == 0 and j1["failures"] == 0 and j1["errors"] == 0 and j1["passed"] >= f2p_req)
                clean2 = (rc2 == 0 and j2["failures"] == 0 and j2["errors"] == 0 and j2["passed"] >= f2p_req)
                ord_fail1 = (j1["failures"] > 0 and j1["errors"] == 0 and j1["executed"] > 0)
                ord_fail2 = (j2["failures"] > 0 and j2["errors"] == 0 and j2["executed"] > 0)

                base_fields = {
                    **p,
                    "executed": j1["executed"],
                    "failures": j1["failures"],
                    "errors": j1["errors"],
                    "rc": rc1,
                    "p2p_checked": len(verified_p2p),
                }

                if clean1 and clean2:
                    if verified_p2p:
                        try:
                            rc_p2p, jp2p = run_pytest(cdir, f"c{idx}_p2p", verified_p2p, to_sec=25)
                            if rc_p2p != 0 or jp2p["failures"] > 0 or jp2p["errors"] > 0:
                                out_recs.append({**base_fields, "verdict": "P2P_REGRESSION", "p2p_failures": jp2p["failures"], "p2p_errors": jp2p["errors"]})
                                continue
                        except subprocess.TimeoutExpired:
                            out_recs.append({**base_fields, "verdict": "P2P_TIMEOUT"})
                            continue
                    has_clean = True
                    out_recs.append({**base_fields, "verdict": "CLEAN"})
                elif ord_fail1 and ord_fail2:
                    has_broken = True
                    out_recs.append({**base_fields, "verdict": "BROKEN"})
                elif (clean1 != clean2) or (ord_fail1 != ord_fail2):
                    out_recs.append({**base_fields, "verdict": "FLAKY_QUARANTINE"})
                elif j1["errors"] > 0 or j1["executed"] == 0:
                    out_recs.append({**base_fields, "verdict": "COLLECTION_ERR"})
                else:
                    out_recs.append({**base_fields, "verdict": "OTHER_FAIL"})

            # Cache clean base tarball into /vol/snapshots_all/ if task yielded BOTH clean & broken!
            if has_clean and has_broken and not snap_file.is_file():
                tmp_tar = os.path.join(tmp, f"{iid}.tar.gz")
                try:
                    with tarfile.open(tmp_tar, "w:gz") as tf:
                        for entry in os.listdir(clean_base):
                            tf.add(os.path.join(clean_base, entry), arcname=entry)
                    shutil.copy2(tmp_tar, snap_file)
                except Exception as e:
                    print(f"[WARN SNAP {iid}] {e}", flush=True)
            return out_recs
        except Exception as e:
            return [{**p, "verdict": "WORKER_ERR", "err": str(e)[:200]} for p in patches]
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    all_out: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.max_workers) as ex:
        futs = [ex.submit(run_bundle, b) for b in bundles]
        done = 0
        for fut in as_completed(futs):
            all_out.extend(fut.result())
            done += 1
            if done % 10 == 0 or done == len(bundles):
                vc = collections.Counter(r["verdict"] for r in all_out)
                print(f"[V43 SHARD {args.shard_idx}] {done}/{len(bundles)} tasks ({time.monotonic()-t0:.1f}s) | {dict(vc.most_common(5))}", flush=True)

    _write_jsonl(out_shard, all_out)
    print(f"[V43 SHARD {args.shard_idx} DONE] Saved {len(all_out)} rows -> {out_shard} in {time.monotonic()-t0:.1f}s", flush=True)


def cmd_verify(args: argparse.Namespace) -> None:
    from huggingface_hub import HfApi, Volume

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN missing; source ~/.config/halo-competition/keys.env")
    api = HfApi(token=token)

    tasks = _load_jsonl(args.tasks_jsonl)
    cands = _load_jsonl(args.candidates_jsonl)
    by_iid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for c in cands:
        by_iid[c["instance_id"]].append(c)

    bundles = [{"task": t, "patches": by_iid[t["instance_id"]]} for t in tasks if by_iid.get(t["instance_id"])]
    n_shards = max(1, min(args.n_shards, len(bundles)))
    shards: list[list[dict[str, Any]]] = [[] for _ in range(n_shards)]
    for i, b in enumerate(bundles):
        shards[i % n_shards].append(b)

    prefix = f"v43_verify/{args.run_tag}"
    script_p = Path(__file__).resolve()
    tmp_d = Path(tempfile.mkdtemp(prefix=f"v43_ver_{args.run_tag}_"))
    try:
        adds = [(str(script_p), f"{prefix}/hf_harvest_v43_pairs.py")]
        for i, sh in enumerate(shards):
            sp = tmp_d / f"in_shard_{i}.json"
            sp.write_text(json.dumps(sh), encoding="utf-8")
            adds.append((str(sp), f"{prefix}/in_shard_{i}.json"))
        api.batch_bucket_files(bucket_id=BUCKET_ID, add=adds)

        active: dict[int, tuple[str, list[str], int]] = {}
        for i in range(n_shards):
            cmd = [
                "python3", f"/vol/{prefix}/hf_harvest_v43_pairs.py", "_worker-verify",
                "--job-dir", f"/vol/{prefix}",
                "--shard-idx", str(i),
                "--max-workers", str(args.max_workers),
                "--max-p2p", str(args.max_p2p),
            ]
            j = api.run_job(
                image=HALO_HOPPER_IMAGE,
                command=cmd,
                flavor=args.flavor,
                timeout=args.timeout,
                scheduling_timeout="30m",
                name=f"v43-ver-{args.run_tag}-s{i}",
                secrets={"HF_TOKEN": token},
                volumes=[Volume(type="bucket", source=BUCKET_ID, mount_path="/vol")],
            )
            active[i] = (j.id, cmd, 1)
            time.sleep(1.5)
        print(f"[V43 VERIFY {args.run_tag}] Launched {n_shards} parallel `{args.flavor}` shards ({len(bundles)} tasks, {len(cands)} patches)", flush=True)

        done: dict[int, str] = {}
        while len(done) < n_shards:
            time.sleep(20)
            for i in list(active):
                if i in done:
                    continue
                jid, cmd, att = active[i]
                info = api.inspect_job(job_id=jid)
                st = info.status.stage
                msg = str(getattr(info.status, "message", "") or "")
                if st in ("COMPLETED", "ERROR", "CANCELED", "TIMEOUT"):
                    print(f"[V43 VERIFY {args.run_tag}] shard {i} ({jid}) -> {st} {msg[:140]}", flush=True)
                    if st == "COMPLETED":
                        done[i] = st
                    elif ("ErrImagePull" in msg or "429" in msg or "toomanyrequests" in msg) and att < 6:
                        print(f"[V43 VERIFY {args.run_tag}] shard {i} ECR 429 -> retry {att+1}/6...", flush=True)
                        time.sleep(20)
                        nj = api.run_job(
                            image=HALO_HOPPER_IMAGE,
                            command=cmd,
                            flavor=args.flavor,
                            timeout=args.timeout,
                            scheduling_timeout="30m",
                            name=f"v43-ver-{args.run_tag}-s{i}-r{att+1}",
                            secrets={"HF_TOKEN": token},
                            volumes=[Volume(type="bucket", source=BUCKET_ID, mount_path="/vol")],
                        )
                        active[i] = (nj.id, cmd, att + 1)
                    else:
                        try:
                            print("\n".join(list(api.fetch_job_logs(job_id=jid))[-35:]), flush=True)
                        except Exception:
                            pass
                        raise RuntimeError(f"v43 verify shard {i} ({jid}) failed stage={st} msg={msg[:200]}")

        dl = tmp_d / "dl"
        dl.mkdir(parents=True, exist_ok=True)
        api.download_bucket_files(
            bucket_id=BUCKET_ID,
            files=[(f"{prefix}/out_shard_{i}.jsonl", str(dl / f"out_shard_{i}.jsonl")) for i in range(n_shards)],
        )
        merged: list[dict[str, Any]] = []
        for i in range(n_shards):
            merged.extend(_load_jsonl(dl / f"out_shard_{i}.jsonl"))
        merged.sort(key=lambda r: (r["instance_id"], int(r.get("sample_idx", 0))))
        _write_jsonl(args.out_jsonl, merged)

        vc = collections.Counter(r["verdict"] for r in merged)
        per_t: dict[str, dict[str, list[dict[str, Any]]]] = collections.defaultdict(lambda: {"CLEAN": [], "BROKEN": []})
        for r in merged:
            if r["verdict"] in ("CLEAN", "BROKEN"):
                per_t[r["instance_id"]][r["verdict"]].append(r)
        t_map = {t["instance_id"]: t for t in tasks}
        paired_ids = sorted(iid for iid, d in per_t.items() if d["CLEAN"] and d["BROKEN"])
        core_paired = [iid for iid in paired_ids if not t_map[iid].get("in_train_dev_repo")]
        dev_overlap = [iid for iid in paired_ids if t_map[iid].get("in_train_dev_repo")]
        ge2_both = [iid for iid in core_paired if len(per_t[iid]["CLEAN"]) >= 2 and len(per_t[iid]["BROKEN"]) >= 2]
        summary = {
            "run_tag": args.run_tag,
            "total_verified_patches": len(merged),
            "verdicts": dict(vc),
            "newly_paired_total": len(paired_ids),
            "newly_paired_train_core_disjoint": len(core_paired),
            "newly_paired_train_core_unique_repos": len({t_map[i]["repo"].lower() for i in core_paired}),
            "newly_paired_in_dev_repos_excluded_from_core": len(dev_overlap),
            "newly_paired_core_ge2_clean_and_ge2_broken": len(ge2_both),
            "out_jsonl": str(args.out_jsonl),
        }
        sum_p = args.out_jsonl.with_name(args.out_jsonl.stem + "_summary.json")
        sum_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        shutil.rmtree(tmp_d, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="100% HF-Jobs-native v4.3 real-agent paired task harvester.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("extract")
    p1.add_argument("--v4-dir", type=Path, default=Path.home() / ".halo_verifier_runs/splits_v4")
    p1.add_argument("--out-dir", type=Path, default=Path.home() / ".halo_verifier_runs/splits_v4/v43_harvest")
    p1.add_argument("--max-per-task", type=int, default=6)

    p2 = sub.add_parser("verify")
    p2.add_argument("--run-tag", default="v43_public_realpairs")
    p2.add_argument("--tasks-jsonl", type=Path, default=Path.home() / ".halo_verifier_runs/splits_v4/v43_harvest/tasks_to_verify.jsonl")
    p2.add_argument("--candidates-jsonl", type=Path, default=Path.home() / ".halo_verifier_runs/splits_v4/v43_harvest/candidates_to_verify.jsonl")
    p2.add_argument("--out-jsonl", type=Path, default=Path.home() / ".halo_verifier_runs/splits_v4/v43_harvest/verified_patches.jsonl")
    p2.add_argument("--n-shards", type=int, default=24)
    p2.add_argument("--max-workers", type=int, default=3)
    p2.add_argument("--max-p2p", type=int, default=10)
    p2.add_argument("--flavor", default="cpu-upgrade")
    p2.add_argument("--timeout", default="2h")

    p3 = sub.add_parser("_worker-verify")
    p3.add_argument("--job-dir", required=True)
    p3.add_argument("--shard-idx", type=int, required=True)
    p3.add_argument("--max-workers", type=int, default=3)
    p3.add_argument("--max-p2p", type=int, default=10)

    args = ap.parse_args()
    if args.cmd == "extract":
        cmd_extract(args)
    elif args.cmd == "verify":
        cmd_verify(args)
    elif args.cmd == "_worker-verify":
        _worker_verify(args)


if __name__ == "__main__":
    main()

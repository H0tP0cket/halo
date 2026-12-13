"""$0-HF Colab High-Mem CPU (8 vCPU / 54.8 GB x86_64 Linux) Official Eval Grader.

Reuses the EXACT `grade_task_bundles(...)` + `validate_grades(...)` + `score_val_3seed_table.py`
pipeline from `hf_grade_and_regrade.py` with 100% Linux x86_64 parity and $0.00 HF credits!

Usage:
  python3 colab_cpu_grade_eval.py launch \
    --eval-tag s1_val150_s42_armc_ckpts \
    --suite val150 \
    --models "s1_armC_c6,s1_armC_c12,s1_armC_c24" \
    --seeds 42
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any


BUCKET_ID = "sidsri06/halo-runs"
VERIFIER_DIR = Path("/Users/sidsri/projects/halo-private/competition/verifier")
COLAB_BIN = Path.home() / ".local/bin/colab"

SUITES = {
    "val150": {
        "prompts_local": Path.home() / ".halo_verifier_runs/splits_v3/val_prompts_pre_plus_diff.jsonl",
        "tasks_local": Path.home() / ".halo_verifier_runs/splits_v3/val_tasks.jsonl",
    },
    "dev48": {
        "prompts_local": Path.home() / ".halo_verifier_runs/splits_v4/prompts_v4_2_unverified/train_dev_paired_p0.jsonl",
        "tasks_local": Path.home() / ".halo_verifier_runs/p0_dec12/dev/tasks.jsonl",
    },
}


def _load_hf_token() -> str:
    for line in (Path.home() / ".config/halo-competition/keys.env").read_text(encoding="utf-8").splitlines():
        if line.startswith("HF_TOKEN="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("HF_TOKEN missing")


def worker_main() -> None:
    """Runs inside Colab --high-mem CPU (8 vCPU x86_64 Linux)."""
    t0 = time.time()
    # Ensure uv + pytest + huggingface_hub
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv", "pytest", "huggingface_hub"], check=True)
    from huggingface_hub import HfApi

    tok = os.environ["HF_TOKEN"]
    bucket_id = os.environ.get("V5_BUCKET_ID", BUCKET_ID)
    prefix = os.environ["V5_GRADE_PREFIX"]
    shard_idx = int(os.environ.get("V5_SHARD_IDX", "0"))
    grade_workers = int(os.environ.get("V5_GRADE_WORKERS", "6"))

    api = HfApi(token=tok)
    job_dir = Path(f"/vol/{prefix}")
    job_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = Path("/vol/snapshots_all")
    snap_dir.mkdir(parents=True, exist_ok=True)

    # Download grade job assets (code/harness, scripts, shard json, prompts)
    dl = []
    for e in api.list_bucket_tree(bucket_id, prefix=f"{prefix}/", recursive=True):
        if getattr(e, "type", "") == "file":
            rel = e.path[len(prefix) + 1 :]
            if rel.startswith("out_shard_") or (rel.startswith("in_shard_") and rel != f"in_shard_{shard_idx}.json"):
                continue
            dst = job_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dl.append((e.path, str(dst)))
    api.download_bucket_files(bucket_id=bucket_id, files=dl)
    print(f"[COLAB CPU GRADE shard={shard_idx}] Downloaded {len(dl)} job files in {time.time()-t0:.1f}s", flush=True)

    # Download any cached snapshots for tasks in this shard (fast bucket pull vs GitHub)
    shard_spec = json.loads((job_dir / f"in_shard_{shard_idx}.json").read_text(encoding="utf-8"))
    task_groups = shard_spec["task_groups"]
    need_snaps = {f"{b['task']['instance_id']}.tar.gz" for b in task_groups}
    snap_dl = []
    try:
        for e in api.list_bucket_tree(bucket_id, prefix="snapshots_all/", recursive=False):
            name = Path(e.path).name
            if name in need_snaps:
                snap_dl.append((e.path, str(snap_dir / name)))
    except Exception:
        pass
    if snap_dl:
        api.download_bucket_files(bucket_id=bucket_id, files=snap_dl)
        print(f"[COLAB CPU GRADE shard={shard_idx}] Pulled {len(snap_dl)}/{len(need_snaps)} snapshots from bucket", flush=True)

    sys.path.insert(0, str(job_dir))
    sys.path.insert(0, str(job_dir / "code"))
    from hf_grade_and_regrade import grade_task_bundles, _load_jsonl, _write_jsonl

    prompts_p = job_dir / "prompts.jsonl"
    prompt_text_by_idx = {}
    if prompts_p.is_file():
        for pr in _load_jsonl(prompts_p):
            prompt_text_by_idx[int(pr["prompt_idx"])] = str(pr.get("user_content") or "")

    graded = grade_task_bundles(
        task_groups,
        snap_dirs=(snap_dir,),
        grader_mode="gold_and_candidate",
        check_gold_leak=True,
        prompt_text_by_idx=prompt_text_by_idx,
        shard_idx=shard_idx,
        grade_workers=grade_workers,
        offline=False,
    )
    out_p = job_dir / f"out_shard_{shard_idx}.jsonl"
    _write_jsonl(out_p, graded)
    api.batch_bucket_files(bucket_id=bucket_id, add=[(str(out_p), f"{prefix}/out_shard_{shard_idx}.jsonl")])
    print(f"[COLAB CPU GRADE shard={shard_idx}] DONE {len(graded)} rows in {time.time()-t0:.1f}s!", flush=True)


def launch_main(args: argparse.Namespace) -> None:
    from huggingface_hub import HfApi

    sys.path.insert(0, str(VERIFIER_DIR))
    from grading_cache import load_rollouts, load_tasks, validate_grades

    tok = _load_hf_token()
    api = HfApi(token=tok)
    suite = SUITES[args.suite]
    eval_prefix = f"v5_eval/{args.eval_tag}"
    out_dir = Path.home() / ".halo_verifier_runs/v5_run/evals" / args.eval_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download & merge model rollouts from HF bucket (unless --rollouts-jsonl passed)
    tags = [t.strip() for t in args.models.split(",") if t.strip()]
    seed_list = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if args.rollouts_jsonl:
        merged_p = Path(args.rollouts_jsonl)
    else:
        merged_rows = []
        for m_idx, tag in enumerate(tags):
            local_m = out_dir / f"model_{tag}.jsonl"
            api.download_bucket_files(bucket_id=BUCKET_ID, files=[(f"{eval_prefix}/model_{tag}.jsonl", str(local_m))])
            rows = [json.loads(ln) for ln in local_m.read_text(encoding="utf-8").splitlines() if ln.strip()]
            offset = m_idx * len(seed_list)
            for r in rows:
                r2 = dict(r)
                r2["sample_idx"] = int(r["sample_idx"]) + offset
                merged_rows.append(r2)
            print(f"[MERGE] {tag}: {len(rows)} rows (offset={offset})", flush=True)
        merged_p = out_dir / "merged_rollouts.jsonl"
        with merged_p.open("w", encoding="utf-8") as f:
            for r in merged_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 2. Bundle by task & upload to bucket
    tasks = load_tasks(suite["tasks_local"])
    rollouts = load_rollouts(merged_p)
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rollouts:
        by_task[r["instance_id"]].append(r)
    bundles = [{"task": tasks[iid], "rollouts": rlist} for iid, rlist in sorted(by_task.items())]
    bundles.sort(key=lambda b: (-len(b["rollouts"]), b["task"]["instance_id"]))

    n_shards = max(1, args.n_shards)
    shards: list[list[dict[str, Any]]] = [[] for _ in range(n_shards)]
    loads = [0] * n_shards
    for b in bundles:
        idx = min(range(n_shards), key=lambda i: loads[i])
        shards[idx].append(b)
        loads[idx] += len(b["rollouts"])

    prefix = f"colab_grade/{args.eval_tag}"
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"cgrade_{args.eval_tag}_"))
    try:
        adds = [
            (str(VERIFIER_DIR / "hf_grade_and_regrade.py"), f"{prefix}/hf_grade_and_regrade.py"),
            (str(VERIFIER_DIR / "artifact_cache.py"), f"{prefix}/artifact_cache.py"),
            (str(VERIFIER_DIR / "grading_cache.py"), f"{prefix}/grading_cache.py"),
            (str(suite["prompts_local"]), f"{prefix}/prompts.jsonl"),
        ]
        harness_dir = VERIFIER_DIR / "harness"
        for f in harness_dir.rglob("*.py"):
            if "__pycache__" not in f.parts:
                adds.append((str(f), f"{prefix}/code/{f.relative_to(VERIFIER_DIR).as_posix()}"))
        for f in harness_dir.rglob("*.jinja"):
            adds.append((str(f), f"{prefix}/code/{f.relative_to(VERIFIER_DIR).as_posix()}"))

        for i, sh in enumerate(shards):
            sp = tmp_dir / f"in_shard_{i}.json"
            sp.write_text(json.dumps({"task_groups": sh, "has_prompts": True}, ensure_ascii=False), encoding="utf-8")
            adds.append((str(sp), f"{prefix}/in_shard_{i}.json"))

        print(f"[COLAB CPU GRADE] Uploading {len(adds)} files ({len(rollouts)} rows across {n_shards} high-mem CPU shard(s))...", flush=True)
        api.batch_bucket_files(bucket_id=BUCKET_ID, add=adds)

        # 3. Run Colab --high-mem CPU shard(s) ($0 HF!)
        env = dict(os.environ)
        env["PATH"] = f"{Path.home()}/.local/bin:" + env.get("PATH", "")
        env["COLAB_CLI_REQUEST_TIMEOUT"] = "60"
        env["COLAB_CLI_ASSIGN_RETRIES"] = "2"
        env["COLAB_CLI_RETRY_BACKOFF"] = "6"

        for i in range(n_shards):
            log_p = out_dir / f"colab_cpu_grade_s{i}.log"
            ok = False
            for att in range(1, 5):
                sess = f"cg_{args.eval_tag[:10]}_{i}_{att}"
                cfg = f"/tmp/colab_cgrade_{args.eval_tag}_{i}.json"
                cmd = [
                    str(COLAB_BIN), "--config", cfg, "run", "--high-mem",
                    "-s", sess, "--timeout", "3600",
                    "--env", f"HF_TOKEN={tok}",
                    "--env", f"V5_BUCKET_ID={BUCKET_ID}",
                    "--env", f"V5_GRADE_PREFIX={prefix}",
                    "--env", f"V5_SHARD_IDX={i}",
                    "--env", f"V5_GRADE_WORKERS={args.grade_workers}",
                    str(Path(__file__).resolve()),
                    "worker",
                ]
                try:
                    with log_p.open("a", encoding="utf-8") as lf:
                        lf.write(f"\n=== ATTEMPT {att} sess={sess} ===\n")
                        lf.flush()
                        r = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
                finally:
                    subprocess.run(
                        [str(COLAB_BIN), "--config", cfg, "stop", "-s", sess],
                        env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
                txt = log_p.read_text(errors="replace")
                if r.returncode == 0 and f"COLAB CPU GRADE shard={i}] DONE" in txt:
                    print(f"[COLAB CPU GRADE] Shard {i} DONE on attempt {att}!", flush=True)
                    ok = True
                    break
                print(f"[COLAB CPU GRADE] Shard {i} att {att} failed rc={r.returncode}:\n{txt[-600:]}", flush=True)
                time.sleep(15)
            if not ok:
                raise RuntimeError(f"Colab CPU grade shard {i} failed")

        # 4. Download, validate & score!
        graded_rows = []
        for i in range(n_shards):
            lp = tmp_dir / f"out_shard_{i}.jsonl"
            api.download_bucket_files(bucket_id=BUCKET_ID, files=[(f"{prefix}/out_shard_{i}.jsonl", str(lp))])
            for ln in lp.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    graded_rows.append(json.loads(ln))
        validate_grades(graded_rows, rollouts, regrade=False)
        graded_rows.sort(key=lambda r: (r["prompt_idx"], r["sample_idx"]))
        graded_p = out_dir / "graded.jsonl"
        with graded_p.open("w", encoding="utf-8") as f:
            for r in graded_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[COLAB CPU GRADE] Saved {len(graded_rows)} validated grades -> {graded_p}", flush=True)

        if tags:
            specs_str = ",".join(f"{tag}={graded_p}|{tag}" for tag in tags)
            score_json = out_dir / "scorecard.json"
            subprocess.run(
                [sys.executable, str(VERIFIER_DIR / "score_val_3seed_table.py"), "--specs", specs_str, "--out-json", str(score_json)],
                check=True,
            )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "worker":
        worker_main()
        return
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("launch")
    p.add_argument("--eval-tag", required=True)
    p.add_argument("--suite", required=True, choices=list(SUITES))
    p.add_argument("--models", required=True)
    p.add_argument("--seeds", default="42")
    p.add_argument("--n-shards", type=int, default=1)
    p.add_argument("--grade-workers", type=int, default=6)
    p.add_argument("--rollouts-jsonl", default="")
    args = ap.parse_args()
    launch_main(args)


if __name__ == "__main__":
    main()

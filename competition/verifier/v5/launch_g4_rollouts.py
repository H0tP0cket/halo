"""Parallel Multi-VM Colab G4 (96 GB Blackwell) Exact-Token Rollout Launcher ($0 HF Cost!).

Splits prompts across N parallel Colab G4 VMs, uploads shards + Harmony template to HF bucket `sidsri06/halo-runs`,
runs all N G4 VMs concurrently with isolated `--config`, auto-retries transient Colab 503s, resumes seamlessly
from HF bucket checkpoints, stops every VM cleanly in `finally:`, and merges all exact-token rollouts locally.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BUCKET_ID = "sidsri06/halo-runs"
COLAB_BIN = str(Path.home() / ".local/bin/colab")
WORKER_SCRIPT = Path(__file__).with_name("colab_g4_rollout_worker.py")
HARMONY_TPL = Path(__file__).resolve().parents[1] / "harness/gpt-oss-harmony-verifier.jinja"


def load_hf_token() -> str:
    for line in (Path.home() / ".config/halo-competition/keys.env").read_text().splitlines():
        if line.strip().startswith("HF_TOKEN="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("HF_TOKEN missing")


def run_one_shard(
    shard_idx: int,
    run_tag: str,
    remote_prefix: str,
    hf_token: str,
    model_id: str,
    k_broken: int,
    k_clean: int,
    base_seed: int,
    temperature: float,
    max_tokens: int,
    concurrency: int,
    log_dir: Path,
    max_attempts: int = 8,
    timeout_s: int = 5400,
) -> tuple[int, bool, str]:
    cfg_path = f"/tmp/colab_g4_{run_tag}_s{shard_idx}.json"
    env = os.environ.copy()
    env["PATH"] = f"{Path.home() / '.local/bin'}:{env.get('PATH', '')}"
    env["COLAB_CLI_REQUEST_TIMEOUT"] = "60"
    env["COLAB_CLI_ASSIGN_RETRIES"] = "2"
    env["COLAB_CLI_RETRY_BACKOFF"] = "6"

    log_path = log_dir / f"g4_shard_{shard_idx}.log"
    for att in range(1, max_attempts + 1):
        sess = f"v5_{run_tag[:8]}_s{shard_idx}_a{att}"
        cmd = [
            COLAB_BIN, "--config", cfg_path, "run",
            "--gpu", "G4",
            "-s", sess,
            "--timeout", str(timeout_s),
            "--env", f"HF_TOKEN={hf_token}",
            "--env", f"V5_BUCKET_ID={BUCKET_ID}",
            "--env", f"V5_REMOTE_PREFIX={remote_prefix}",
            "--env", f"V5_SHARD_IDX={shard_idx}",
            "--env", f"V5_MODEL_ID={model_id}",
            "--env", f"V5_K_BROKEN={k_broken}",
            "--env", f"V5_K_CLEAN={k_clean}",
            "--env", f"V5_BASE_SEED={base_seed}",
            "--env", f"V5_TEMPERATURE={temperature}",
            "--env", f"V5_MAX_TOKENS={max_tokens}",
            "--env", f"V5_CONCURRENCY={concurrency}",
            str(WORKER_SCRIPT),
        ]
        print(f"[G4 LAUNCH shard={shard_idx}] Attempt {att}/{max_attempts} session={sess}...", flush=True)
        try:
            with log_path.open("a") as lf:
                lf.write(f"\n=== ATTEMPT {att} ({time.strftime('%H:%M:%S')}) ===\n")
                lf.flush()
                r = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout_s + 120)
            txt = log_path.read_text(errors="replace")
            if r.returncode == 0 and ("COMPLETED" in txt or "ALL DONE ALREADY" in txt):
                print(f"[G4 LAUNCH shard={shard_idx}] SUCCESS on attempt {att}!", flush=True)
                return shard_idx, True, f"ok_att{att}"
            last_line = [l for l in txt.splitlines() if l.strip()][-3:]
            print(f"[G4 LAUNCH shard={shard_idx}] Attempt {att} failed rc={r.returncode}: {' | '.join(last_line)[:220]}", flush=True)
        except Exception as e:
            print(f"[G4 LAUNCH shard={shard_idx}] Attempt {att} exception: {e}", flush=True)
        finally:
            try:
                subprocess.run(
                    [COLAB_BIN, "--config", cfg_path, "stop", "-s", sess],
                    env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30,
                )
            except Exception:
                pass
        # Stagger retry backoff on transient Colab 503
        time.sleep(min(45, 10 + att * 5 + shard_idx * 3))
    return shard_idx, False, "exhausted_attempts"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-tag", required=True)
    ap.add_argument("--prompts-jsonl", required=True)
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--model-id", default="unsloth/gpt-oss-20b-BF16")
    ap.add_argument("--n-shards", type=int, default=4)
    ap.add_argument("--k-broken", type=int, default=6)
    ap.add_argument("--k-clean", type=int, default=4)
    ap.add_argument("--base-seed", type=int, default=42)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--concurrency", type=int, default=48)
    args = ap.parse_args()

    from huggingface_hub import HfApi

    hf_token = load_hf_token()
    api = HfApi(token=hf_token)

    prompts = [json.loads(l) for l in Path(args.prompts_jsonl).open() if l.strip()]
    n_shards = min(args.n_shards, max(1, len(prompts)))
    # Round-robin balance broken & clean across shards
    shards: list[list[dict]] = [[] for _ in range(n_shards)]
    for i, p in enumerate(prompts):
        shards[i % n_shards].append(p)

    stage_dir = Path.home() / ".halo_verifier_runs/v5_run/rollout_stage" / args.run_tag
    stage_dir.mkdir(parents=True, exist_ok=True)
    log_dir = stage_dir / "logs"
    log_dir.mkdir(exist_ok=True)

    upload_files = [(str(HARMONY_TPL), f"v5_rollouts/{args.run_tag}/gpt-oss-harmony-verifier.jinja")]
    for idx, sh in enumerate(shards):
        sp = stage_dir / f"prompts_shard_{idx}.jsonl"
        with sp.open("w") as f:
            for r in sh:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        upload_files.append((str(sp), f"v5_rollouts/{args.run_tag}/prompts_shard_{idx}.jsonl"))

    remote_prefix = f"v5_rollouts/{args.run_tag}"
    print(f"[G4 LAUNCH] Uploading {len(prompts)} prompts across {n_shards} G4 shards to {BUCKET_ID}/{remote_prefix}...", flush=True)
    api.batch_bucket_files(bucket_id=BUCKET_ID, add=upload_files)

    t0 = time.time()
    results = {}
    with ThreadPoolExecutor(max_workers=n_shards) as ex:
        futs = []
        for idx in range(n_shards):
            # Slight 4s stagger so simultaneous Colab allocations don't collide
            if idx > 0:
                time.sleep(4)
            futs.append(ex.submit(
                run_one_shard,
                idx, args.run_tag, remote_prefix, hf_token, args.model_id,
                args.k_broken, args.k_clean, args.base_seed, args.temperature,
                args.max_tokens, args.concurrency, log_dir,
            ))
        for fut in as_completed(futs):
            idx, ok, msg = fut.result()
            results[idx] = (ok, msg)

    # Download & merge all completed shards
    dl_dir = stage_dir / "outputs"
    dl_dir.mkdir(exist_ok=True)
    all_rows = []
    for idx in range(n_shards):
        rpath = f"{remote_prefix}/rollouts_shard_{idx}.jsonl"
        lpath = dl_dir / f"rollouts_shard_{idx}.jsonl"
        try:
            api.download_bucket_files(bucket_id=BUCKET_ID, files=[(rpath, str(lpath))])
            for ln in lpath.read_text().splitlines():
                if ln.strip():
                    all_rows.append(json.loads(ln))
        except Exception as e:
            print(f"[WARN] shard {idx} download failed: {e}", flush=True)

    # Deduplicate by (prompt_idx, sample_idx)
    seen = {}
    for r in all_rows:
        seen[(int(r["prompt_idx"]), int(r["sample_idx"]))] = r
    merged = [seen[k] for k in sorted(seen)]

    out_p = Path(args.out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w") as f:
        for r in merged:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "run_tag": args.run_tag,
        "model_id": args.model_id,
        "n_prompts": len(prompts),
        "n_rollouts_merged": len(merged),
        "shard_status": {str(k): v for k, v in sorted(results.items())},
        "truncated": sum(1 for r in merged if r.get("is_truncated")),
        "abstain": sum(1 for r in merged if r.get("is_abstain")),
        "has_call_token": sum(1 for r in merged if r.get("has_call_token")),
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n=== G4 ROLLOUTS COMPLETE ({args.run_tag}) ===\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()

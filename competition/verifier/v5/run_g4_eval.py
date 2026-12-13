"""Host Orchestrator for $0-HF Colab G4 Locked Evaluation + HF CPU Grading + 9-Metric Scorecard.

Usage example:
  python3 run_g4_eval.py \
    --eval-tag s1_val150_s42 \
    --suite val150 \
    --seeds 42 \
    --models-spec "s1_armA=/vol/adapters/v5_s1_arm_a_grpo/final,s1_armB=/vol/adapters/v5_s1_arm_b_contrast/final,s1_armC=/vol/adapters/v5_s1_arm_c_sft_nat/final,s1_armD=/vol/adapters/v5_s1_arm_d_sft_front/final"
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi


BUCKET_ID = "sidsri06/halo-runs"
ASSETS_PREFIX = "v5_eval_assets"
VERIFIER_DIR = Path("/Users/sidsri/projects/halo-private/competition/verifier")
COLAB_SCRIPT = VERIFIER_DIR / "v5/colab_g4_eval.py"
COLAB_BIN = Path.home() / ".local/bin/colab"

SUITES = {
    "val150": {
        "prompts_local": Path.home() / ".halo_verifier_runs/splits_v3/val_prompts_pre_plus_diff.jsonl",
        "tasks_local": Path.home() / ".halo_verifier_runs/splits_v3/val_tasks.jsonl",
        "prompts_rel": f"{ASSETS_PREFIX}/val_prompts_pre_plus_diff.jsonl",
    },
    "dev48": {
        "prompts_local": Path.home() / ".halo_verifier_runs/splits_v4/prompts_v4_2_unverified/train_dev_paired_p0.jsonl",
        "tasks_local": Path.home() / ".halo_verifier_runs/p0_dec12/dev/tasks.jsonl",
        "prompts_rel": f"{ASSETS_PREFIX}/train_dev_paired_p0.jsonl",
    },
}


def _load_hf_token() -> str:
    env_p = Path.home() / ".config/halo-competition/keys.env"
    for line in env_p.read_text(encoding="utf-8").splitlines():
        if line.startswith("HF_TOKEN="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("HF_TOKEN missing")


def sync_assets(api: HfApi) -> None:
    uploads = [
        (str(VERIFIER_DIR / "vllm_eval_runner.py"), f"{ASSETS_PREFIX}/vllm_eval_runner.py"),
        (str(VERIFIER_DIR / "peft_merge_fast.py"), f"{ASSETS_PREFIX}/peft_merge_fast.py"),
        (str(VERIFIER_DIR / "artifact_cache.py"), f"{ASSETS_PREFIX}/artifact_cache.py"),
        (str(VERIFIER_DIR / "rollout_capture.py"), f"{ASSETS_PREFIX}/rollout_capture.py"),
        (str(VERIFIER_DIR / "harness/gpt-oss-harmony-verifier.jinja"), f"{ASSETS_PREFIX}/gpt-oss-harmony-verifier.jinja"),
        (str(SUITES["val150"]["prompts_local"]), SUITES["val150"]["prompts_rel"]),
        (str(SUITES["dev48"]["prompts_local"]), SUITES["dev48"]["prompts_rel"]),
    ]
    api.batch_bucket_files(bucket_id=BUCKET_ID, add=uploads)
    print(f"[ASSETS] Synced {len(uploads)} eval assets -> hf://buckets/{BUCKET_ID}/{ASSETS_PREFIX}/", flush=True)


def run_colab_g4(
    tok: str,
    eval_tag: str,
    eval_prefix: str,
    prompts_rel: str,
    models_spec: str,
    seeds: str,
    max_new_tokens: int,
    concurrency: int,
    timeout_s: int,
    log_path: Path,
) -> None:
    cfg = f"/tmp/colab_eval_{eval_tag}.json"
    env = dict(os.environ)
    env["PATH"] = f"{Path.home()}/.local/bin:" + env.get("PATH", "")
    env["COLAB_CLI_REQUEST_TIMEOUT"] = "60"
    env["COLAB_CLI_ASSIGN_RETRIES"] = "2"
    env["COLAB_CLI_RETRY_BACKOFF"] = "6"

    for att in range(1, 7):
        sess = f"ev_{eval_tag[:12]}_{att}"
        print(f"[G4 EVAL ATTEMPT {att}] session={sess} eval_prefix={eval_prefix}", flush=True)
        cmd = [
            str(COLAB_BIN), "--config", cfg, "run", "--gpu", "G4",
            "-s", sess, "--timeout", str(timeout_s),
            "--env", f"HF_TOKEN={tok}",
            "--env", f"V5_BUCKET_ID={BUCKET_ID}",
            "--env", f"V5_EVAL_PREFIX={eval_prefix}",
            "--env", f"V5_ASSETS_PREFIX={ASSETS_PREFIX}",
            "--env", f"V5_PROMPTS_REL={prompts_rel}",
            "--env", f"V5_MODELS_SPEC={models_spec}",
            "--env", f"V5_SEEDS={seeds}",
            "--env", f"V5_MAX_NEW_TOKENS={max_new_tokens}",
            "--env", f"V5_CONCURRENCY={concurrency}",
            str(COLAB_SCRIPT),
        ]
        try:
            with log_path.open("a", encoding="utf-8") as lf:
                lf.write(f"\n=== [G4 EVAL ATTEMPT {att} sess={sess}] ===\n")
                lf.flush()
                res = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        finally:
            subprocess.run(
                [str(COLAB_BIN), "--config", cfg, "stop", "-s", sess],
                env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        txt = log_path.read_text(encoding="utf-8", errors="replace")
        if res.returncode == 0 and f"G4 EVAL COMPLETE ({eval_prefix})" in txt:
            print(f"[G4 EVAL SUCCESS on attempt {att}]", flush=True)
            return
        print(f"[G4 EVAL attempt {att} failed rc={res.returncode}] tail:\n{txt[-800:]}", flush=True)
        time.sleep(15)
    raise RuntimeError(f"Colab G4 eval {eval_tag} failed after 6 attempts")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-tag", required=True)
    ap.add_argument("--suite", required=True, choices=list(SUITES))
    ap.add_argument("--models-spec", required=True)
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--max-new-tokens", type=int, default=3072)
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--timeout", type=int, default=5400)
    ap.add_argument("--grade-shards", type=int, default=64)
    ap.add_argument("--skip-assets", action="store_true")
    ap.add_argument("--sync-assets-only", action="store_true")
    ap.add_argument("--skip-gen", action="store_true")
    args = ap.parse_args()

    tok = _load_hf_token()
    api = HfApi(token=tok)
    if not args.skip_assets:
        sync_assets(api)
    if args.sync_assets_only:
        return

    suite = SUITES[args.suite]
    eval_prefix = f"v5_eval/{args.eval_tag}"
    out_dir = Path.home() / ".halo_verifier_runs/v5_run/evals" / args.eval_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "g4_eval.log"

    if not args.skip_gen:
        run_colab_g4(
            tok, args.eval_tag, eval_prefix, suite["prompts_rel"],
            args.models_spec, args.seeds, args.max_new_tokens,
            args.concurrency, args.timeout, log_path,
        )

    # Download each model_{tag}.jsonl and merge with unique sample_idx offsets per model
    specs = [tuple(x.split("=", 1)) for x in args.models_spec.split(",") if "=" in x]
    seed_list = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    merged_rows = []
    for m_idx, (tag, _) in enumerate(specs):
        local_m = out_dir / f"model_{tag}.jsonl"
        api.download_bucket_files(
            bucket_id=BUCKET_ID,
            files=[(f"{eval_prefix}/model_{tag}.jsonl", str(local_m))],
        )
        rows = [json.loads(ln) for ln in local_m.read_text(encoding="utf-8").splitlines() if ln.strip()]
        offset = m_idx * len(seed_list)
        for r in rows:
            r2 = dict(r)
            r2["sample_idx"] = int(r["sample_idx"]) + offset
            merged_rows.append(r2)
        print(f"[MERGED] {tag}: {len(rows)} rows (sample_idx offset={offset})", flush=True)

    merged_p = out_dir / "merged_rollouts.jsonl"
    with merged_p.open("w", encoding="utf-8") as f:
        for r in merged_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[MERGED TOTAL] {len(merged_rows)} rows -> {merged_p}", flush=True)

    # Run official HF CPU grader (`hf_grade_and_regrade.py grade`)
    graded_p = out_dir / "graded.jsonl"
    env = dict(os.environ, HF_TOKEN=tok)
    grade_cmd = [
        sys.executable, "-u", str(VERIFIER_DIR / "hf_grade_and_regrade.py"), "grade",
        "--run-tag", f"grade_{args.eval_tag}",
        "--rollouts-jsonl", str(merged_p),
        "--tasks-jsonl", str(suite["tasks_local"]),
        "--prompts-jsonl", str(suite["prompts_local"]),
        "--out-jsonl", str(graded_p),
        "--grader-mode", "gold_and_candidate",
        "--n-shards", str(args.grade_shards),
        "--flavor", "cpu-upgrade",
        "--timeout", "45m",
    ]
    print(f"[GRADE] Launching official HF CPU grader ({args.grade_shards} shards)...", flush=True)
    subprocess.run(grade_cmd, env=env, check=True)

    # Print exact 9-metric scorecard via score_val_3seed_table.py!
    specs_str = ",".join(f"{tag}={graded_p}|{tag}" for tag, _ in specs)
    score_json = out_dir / "scorecard.json"
    score_cmd = [
        sys.executable, str(VERIFIER_DIR / "score_val_3seed_table.py"),
        "--specs", specs_str,
        "--out-json", str(score_json),
    ]
    subprocess.run(score_cmd, env=env, check=True)


if __name__ == "__main__":
    main()

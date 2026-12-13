"""Launch & monitor Stage 1 Wave 1 (Arms A, B, C, D) in parallel on HF H200.

Staggers submissions by 45s to avoid ECR 429 pull throttling, persists job IDs to
`~/.halo_verifier_runs/v5_run/stage1_arms/wave1_jobs.json`, and waits until all 4
reach terminal status (auto-retrying once if a job fails in <180s due to transient ECR pull error).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi


ROOT = Path.home() / ".halo_verifier_runs/v5_run/stage1_arms"
TRAINER = Path("/Users/sidsri/projects/halo-private/competition/verifier/hf_train_halo.py")
SPLIT = ROOT / "v5_stage1_split.json"
JOBS_JSON = ROOT / "wave1_jobs.json"


def _load_hf_token() -> str:
    env_p = Path.home() / ".config/halo-competition/keys.env"
    for line in env_p.read_text(encoding="utf-8").splitlines():
        if line.startswith("HF_TOKEN="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("HF_TOKEN not found in keys.env")


ARMS = [
    {
        "arm": "A",
        "run_tag": "v5_s1_arm_a_grpo",
        "cmd": [
            sys.executable, str(TRAINER), "launch-grpo",
            "--dataset-jsonl", str(ROOT / "arm_a_grpo_clean.jsonl"),
            "--split-manifest", str(SPLIT),
            "--run-tag", "v5_s1_arm_a_grpo",
            "--lora-scope", "attn_only", "--lora-r", "64", "--lora-alpha", "128",
            "--lr", "1e-5", "--kl-beta", "0.04",
            "--advantage-method", "z_norm", "--loss-type", "grpo",
            "--pg-formulation", "prob_weighted",
            "--epochs", "1", "--grad-accum", "8", "--warmup-steps", "5",
            "--max-prompt-length", "22528", "--max-completion-length", "3072",
            "--seed", "42", "--timeout", "90m",
        ],
    },
    {
        "arm": "B",
        "run_tag": "v5_s1_arm_b_contrast",
        "cmd": [
            sys.executable, str(TRAINER), "launch-grpo",
            "--dataset-jsonl", str(ROOT / "arm_b_grpo_contrast.jsonl"),
            "--split-manifest", str(SPLIT),
            "--run-tag", "v5_s1_arm_b_contrast",
            "--lora-scope", "attn_only", "--lora-r", "64", "--lora-alpha", "128",
            "--lr", "1e-5", "--kl-beta", "0.04",
            "--advantage-method", "z_norm", "--loss-type", "dr_grpo",
            "--pg-formulation", "prob_weighted",
            "--epochs", "1", "--grad-accum", "8", "--warmup-steps", "5",
            "--max-prompt-length", "22528", "--max-completion-length", "3072",
            "--seed", "42", "--timeout", "90m",
        ],
    },
    {
        "arm": "C",
        "run_tag": "v5_s1_arm_c_sft_nat",
        "cmd": [
            sys.executable, str(TRAINER), "launch-self-distill",
            "--dataset-jsonl", str(ROOT / "arm_c_sft_native.jsonl"),
            "--split-manifest", str(SPLIT),
            "--admission-summary", str(ROOT / "arm_c_admission.json"),
            "--run-tag", "v5_s1_arm_c_sft_nat",
            "--sdpg-beta-base", "0.0", "--reference-kl-coef", "0.0",
            "--lora-scope", "attn_only", "--lora-r", "64", "--lora-alpha", "128",
            "--lr", "1e-5", "--epochs", "1", "--grad-accum", "8", "--warmup-steps", "5",
            "--max-length", "28672", "--save-quarters",
            "--seed", "42", "--timeout", "60m",
        ],
    },
    {
        "arm": "D",
        "run_tag": "v5_s1_arm_d_sft_front",
        "cmd": [
            sys.executable, str(TRAINER), "launch-self-distill",
            "--dataset-jsonl", str(ROOT / "arm_d_sft_frontier.jsonl"),
            "--split-manifest", str(SPLIT),
            "--admission-summary", str(ROOT / "arm_d_admission.json"),
            "--run-tag", "v5_s1_arm_d_sft_front",
            "--sdpg-beta-base", "0.0", "--reference-kl-coef", "0.0",
            "--lora-scope", "attn_only", "--lora-r", "64", "--lora-alpha", "128",
            "--lr", "1e-5", "--epochs", "1", "--grad-accum", "8", "--warmup-steps", "5",
            "--max-length", "28672", "--save-quarters",
            "--seed", "42", "--timeout", "60m",
        ],
    },
]


def _submit(arm_spec: dict, env: dict) -> dict:
    print(f"[LAUNCH Arm {arm_spec['arm']}] {arm_spec['run_tag']}...", flush=True)
    res = subprocess.run(arm_spec["cmd"], env=env, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout[-2000:], flush=True)
        print(res.stderr[-2000:], flush=True)
        raise RuntimeError(f"Failed to submit Arm {arm_spec['arm']}: rc={res.returncode}")
    # Parse trailing JSON block emitted by hf_train_halo.py
    idx = res.stdout.rfind("{")
    info = json.loads(res.stdout[idx:])
    info["arm"] = arm_spec["arm"]
    info["submitted_at"] = time.time()
    info["retries"] = 0
    print(f"  -> SUBMITTED job_id={info['job_id']} url={info['url']}", flush=True)
    return info


def main() -> None:
    tok = _load_hf_token()
    env = dict(os.environ, HF_TOKEN=tok)
    api = HfApi(token=tok)

    state: dict[str, dict] = {}
    for i, spec in enumerate(ARMS):
        if i > 0:
            time.sleep(45)
        info = _submit(spec, env)
        state[spec["arm"]] = info
        JOBS_JSON.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

    spec_by_arm = {s["arm"]: s for s in ARMS}
    print("\n[MONITOR] All 4 Stage 1 Wave 1 arms submitted. Polling every 30s...", flush=True)
    while True:
        time.sleep(30)
        statuses = {}
        all_done = True
        for arm, info in sorted(state.items()):
            if info.get("terminal"):
                statuses[arm] = info["stage"]
                continue
            try:
                j = api.inspect_job(job_id=info["job_id"], namespace="sidsri06")
                stage = getattr(j.status, "stage", str(j.status))
            except Exception as e:
                statuses[arm] = f"POLL_ERR({type(e).__name__})"
                all_done = False
                continue
            info["stage"] = stage
            statuses[arm] = stage
            if stage in ("COMPLETED", "ERROR", "CANCELED", "TIMEOUT"):
                elapsed = time.time() - info["submitted_at"]
                if stage == "ERROR" and elapsed < 240 and info.get("retries", 0) < 1:
                    print(f"[RETRY Arm {arm}] Early ERROR ({elapsed:.0f}s) on {info['job_id']} — retrying once...", flush=True)
                    try:
                        logs = list(api.fetch_job_logs(job_id=info["job_id"], namespace="sidsri06"))
                        print("  Last logs:", "\n  ".join(logs[-8:]), flush=True)
                    except Exception:
                        pass
                    time.sleep(15)
                    new_info = _submit(spec_by_arm[arm], env)
                    new_info["retries"] = info.get("retries", 0) + 1
                    new_info["prev_job_id"] = info["job_id"]
                    state[arm] = new_info
                    all_done = False
                else:
                    info["terminal"] = True
                    info["finished_at"] = time.time()
                    info["elapsed_s"] = round(elapsed, 1)
                    if stage != "COMPLETED":
                        try:
                            logs = list(api.fetch_job_logs(job_id=info["job_id"], namespace="sidsri06"))
                            (ROOT / f"arm_{arm.lower()}_error.log").write_text("\n".join(logs[-120:]), encoding="utf-8")
                            print(f"[Arm {arm} FAILED stage={stage}] saved tail log", flush=True)
                        except Exception:
                            pass
            else:
                all_done = False

        JOBS_JSON.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        print(f"[{time.strftime('%H:%M:%S')}] " + " | ".join(f"{k}:{v}" for k, v in statuses.items()), flush=True)
        if all_done:
            break

    print("\n=== STAGE 1 WAVE 1 COMPLETE ===", flush=True)
    print(json.dumps({k: {"job_id": v["job_id"], "stage": v.get("stage"), "elapsed_s": v.get("elapsed_s")} for k, v in state.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()

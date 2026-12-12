"""Modal 1x H200 (vLLM) Locked-Contract Val Parity Evaluator for Base, K16, and Archived Checkpoints.

Runs `vllm_eval_runner.py` inside `public.ecr.aws/whitecircle/halo:vllm-0.32.0` (.entrypoint([])),
persisting each model's rollouts immediately to `/vol/val_parity_vllm/{run_tag}/model_{tag}.jsonl`
with periodic `vol.commit()`, and downloading `merged_rollouts.jsonl` + `telemetry.json` locally.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"
VOL_NAME = "halo-verifier-vol"

app = modal.App("halo-verifier-vllm-eval-val")
image = modal.Image.from_registry(VLLM_IMAGE).entrypoint([])
if modal.is_local():
    for filename in ("artifact_cache.py", "rollout_capture.py", "peft_merge_fast.py"):
        image = image.add_local_file(str(Path(__file__).with_name(filename)), remote_path=f"/workspace/{filename}")
    image = (
        image.add_local_file(
            str(Path(__file__).resolve().parent / "vllm_eval_runner.py"),
            remote_path="/workspace/vllm_eval_runner.py",
        )
        .add_local_file(
            str(Path(__file__).resolve().parent / "harness" / "gpt-oss-harmony-verifier.jinja"),
            remote_path="/workspace/gpt-oss-harmony-verifier.jinja",
        )
        .add_local_file(
            str(Path.home() / ".halo_verifier_runs" / "splits_v3" / "val_prompts_pre_plus_diff.jsonl"),
            remote_path="/workspace/val_prompts_pre_plus_diff.jsonl",
        )
    )

vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)


@app.function(
    image=image,
    gpu="H200:1",
    cpu=8.0,
    memory=65536,
    timeout=3600,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("hf-token")],
)
def run_val_parity(
    run_tag: str = "val_p0_parity_s42",
    models_spec: str = "base=unsloth/gpt-oss-20b-BF16,k16=/vol/checkpoints/grpo_diff_k16_bal,s1_mix=/vol/checkpoints/s1_self_plus_ds_k2",
    prompts_path: str = "/workspace/val_prompts_pre_plus_diff.jsonl",
    max_new_tokens: int = 3072,
    thinking_token_budget: int = 0,
    seeds: str = "42",
    concurrency: int = 96,
) -> dict[str, object]:
    vol.reload()
    out_dir = Path(f"/vol/val_parity_vllm/{run_tag}")
    out_dir.mkdir(parents=True, exist_ok=True)
    os.makedirs("/vol/hf_cache", exist_ok=True)

    env = dict(os.environ)
    env["HF_HOME"] = "/vol/hf_cache"

    stop_evt = threading.Event()

    def _periodic_commit() -> None:
        while not stop_evt.wait(45.0):
            try:
                vol.commit()
            except Exception:
                pass

    t_comm = threading.Thread(target=_periodic_commit, daemon=True)
    t_comm.start()

    cmd = [
        sys.executable,
        "/workspace/vllm_eval_runner.py",
        "--models-spec", models_spec,
        "--prompts-jsonl", prompts_path,
        "--template-path", "/workspace/gpt-oss-harmony-verifier.jinja",
        "--out-dir", str(out_dir),
        "--max-new-tokens", str(max_new_tokens),
        "--thinking-token-budget", str(thinking_token_budget),
        "--seeds", seeds,
        "--concurrency", str(concurrency),
    ]
    t0 = time.monotonic()
    try:
        subprocess.run(cmd, env=env, check=True)
    finally:
        stop_evt.set()
        t_comm.join(timeout=5.0)
        vol.commit()

    telem_p = out_dir / "telemetry.json"
    telem = json.loads(telem_p.read_text(encoding="utf-8")) if telem_p.is_file() else {}
    telem["total_container_sec"] = round(time.monotonic() - t0, 2)
    telem["remote_out_dir"] = str(out_dir)
    return telem


@app.local_entrypoint()
def main(
    run_tag: str = "val_p0_parity_s42",
    models_spec: str = "base=unsloth/gpt-oss-20b-BF16,k16=/vol/checkpoints/grpo_diff_k16_bal,s1_mix=/vol/checkpoints/s1_self_plus_ds_k2",
    prompts_jsonl: str = "",
    max_new_tokens: int = 3072,
    thinking_token_budget: int = 0,
    seeds: str = "42",
    concurrency: int = 96,
    local_out_dir: str = str(Path.home() / ".halo_verifier_runs" / "splits_v4" / "val_parity_vllm"),
) -> None:
    remote_prompts = "/workspace/val_prompts_pre_plus_diff.jsonl"
    if prompts_jsonl:
        lp = Path(prompts_jsonl).expanduser().resolve()
        if not lp.is_file():
            raise FileNotFoundError(lp)
        vol_rel = f"val_parity_vllm/{run_tag}/input_prompts.jsonl"
        subprocess.run(
            [str(Path(sys.executable).parent / "modal"), "volume", "put", "--force", VOL_NAME, str(lp), vol_rel],
            check=True,
        )
        remote_prompts = f"/vol/{vol_rel}"

    telem = run_val_parity.remote(
        run_tag=run_tag,
        models_spec=models_spec,
        prompts_path=remote_prompts,
        max_new_tokens=max_new_tokens,
        thinking_token_budget=thinking_token_budget,
        seeds=seeds,
        concurrency=concurrency,
    )
    print(json.dumps(telem, indent=2), flush=True)

    out_d = Path(local_out_dir) / run_tag
    out_d.mkdir(parents=True, exist_ok=True)
    for fname in ("merged_rollouts.jsonl", "telemetry.json"):
        dest = out_d / fname
        if dest.exists():
            dest.unlink()
        subprocess.run(
            [str(Path(sys.executable).parent / "modal"), "volume", "get", VOL_NAME, f"val_parity_vllm/{run_tag}/{fname}", str(dest)],
            check=True,
        )
    print(f"Downloaded Val parity rollouts + telemetry -> {out_d}", flush=True)

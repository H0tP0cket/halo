"""Colab G4 (96 GB Blackwell) Locked-Contract vLLM Evaluator ($0 HF GPU cost).

Runs the EXACT `vllm_eval_runner.py` + `peft_merge_fast.py` + `rollout_capture.py` contract
on Colab G4 for one or more models (`tag=adapter_or_base,...`), downloading adapters into
`/vol/adapters/...` (supporting arbitrary chained adapters via `parent_adapter_chain.json`),
and uploading each `model_{tag}.jsonl` incrementally back to HF bucket `sidsri06/halo-runs`.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def _ensure_deps() -> None:
    try:
        import vllm  # noqa: F401
        import safetensors  # noqa: F401
        import huggingface_hub  # noqa: F401
        import transformers  # noqa: F401
        return
    except Exception:
        pass
    print("[G4 EVAL] Installing vllm / safetensors / huggingface_hub...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "vllm", "safetensors", "huggingface_hub"],
        check=True,
    )


def _download_bucket_dir(api, bucket_id: str, remote_dir: str, local_dir: Path) -> None:
    prefix = remote_dir.rstrip("/") + "/"
    entries = list(api.list_bucket_tree(bucket_id, prefix=prefix, recursive=True))
    files = []
    for e in entries:
        if getattr(e, "type", "") == "file":
            rel = e.path[len(prefix):]
            dst = local_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            files.append((e.path, str(dst)))
    if not files:
        raise FileNotFoundError(f"No files found in bucket {bucket_id} under {prefix}")
    api.download_bucket_files(bucket_id=bucket_id, files=files)
    print(f"[BUCKET DL] {len(files)} files from {prefix} -> {local_dir}", flush=True)


def _download_adapter_with_parents(api, bucket_id: str, vol_path: str) -> str:
    """If `vol_path` starts with `/vol/`, download it (and any `/vol/` ancestors) onto local `/vol/...`."""
    if not vol_path.startswith("/vol/"):
        return vol_path
    remote_rel = vol_path[len("/vol/"):].strip("/")
    local_dir = Path(vol_path)
    if not (local_dir / "adapter_config.json").is_file():
        _download_bucket_dir(api, bucket_id, remote_rel, local_dir)
    chain_f = local_dir / "parent_adapter_chain.json"
    if chain_f.is_file():
        for anc in json.loads(chain_f.read_text(encoding="utf-8")):
            if isinstance(anc, str) and anc.startswith("/vol/"):
                _download_adapter_with_parents(api, bucket_id, anc)
    return str(local_dir)


def main() -> None:
    t0 = time.time()
    os.environ.setdefault("HF_HOME", "/content/hf_cache")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    _ensure_deps()

    from huggingface_hub import HfApi

    tok = os.environ["HF_TOKEN"]
    bucket_id = os.environ.get("V5_BUCKET_ID", "sidsri06/halo-runs")
    eval_prefix = os.environ["V5_EVAL_PREFIX"]         # e.g. v5_eval/s1_val150_s42
    assets_prefix = os.environ.get("V5_ASSETS_PREFIX", "v5_eval_assets")
    prompts_rel = os.environ["V5_PROMPTS_REL"]         # e.g. v5_eval_assets/val_prompts_pre_plus_diff.jsonl
    models_spec = os.environ["V5_MODELS_SPEC"]         # e.g. ArmA=/vol/adapters/v5_s1_arm_a_grpo/final,...
    seeds = os.environ.get("V5_SEEDS", "42")
    max_new_tokens = os.environ.get("V5_MAX_NEW_TOKENS", "3072")
    concurrency = os.environ.get("V5_CONCURRENCY", "48")

    api = HfApi(token=tok)
    work = Path("/content/g4_eval_work")
    code_dir = work / "code"
    out_dir = work / "out"
    code_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download runner code + template + prompts
    code_files = [
        "vllm_eval_runner.py",
        "peft_merge_fast.py",
        "artifact_cache.py",
        "rollout_capture.py",
        "gpt-oss-harmony-verifier.jinja",
    ]
    dl_list = [(f"{assets_prefix}/{fn}", str(code_dir / fn)) for fn in code_files]
    prompts_local = work / "prompts.jsonl"
    dl_list.append((prompts_rel, str(prompts_local)))
    api.download_bucket_files(bucket_id=bucket_id, files=dl_list)

    # 2. Check already-uploaded model outputs in bucket (resume support)
    existing = set()
    try:
        for e in api.list_bucket_tree(bucket_id, prefix=f"{eval_prefix}/", recursive=True):
            if getattr(e, "type", "") == "file":
                existing.add(Path(e.path).name)
    except Exception:
        pass

    specs = [tuple(x.split("=", 1)) for x in models_spec.split(",") if "=" in x]
    print(f"[G4 EVAL] Starting {len(specs)} model(s) | seeds={seeds} | max_tok={max_new_tokens} | existing={sorted(existing)}", flush=True)

    for tag, mref in specs:
        out_name = f"model_{tag}.jsonl"
        if out_name in existing:
            print(f"[G4 EVAL] SKIP {tag} — {eval_prefix}/{out_name} already exists in bucket.", flush=True)
            continue
        t_m = time.time()
        local_ref = _download_adapter_with_parents(api, bucket_id, mref)
        m_out_dir = out_dir / tag
        if m_out_dir.exists():
            shutil.rmtree(m_out_dir)
        m_out_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable, "-u", str(code_dir / "vllm_eval_runner.py"),
            "--models-spec", f"{tag}={local_ref}",
            "--prompts-jsonl", str(prompts_local),
            "--template-path", str(code_dir / "gpt-oss-harmony-verifier.jinja"),
            "--out-dir", str(m_out_dir),
            "--seeds", seeds,
            "--max-new-tokens", str(max_new_tokens),
            "--concurrency", str(concurrency),
            "--parser-plugin", "/nonexistent_colab_no_plugin",
        ]
        print(f"\n[G4 EVAL] === Running {tag} ({local_ref}) ===", flush=True)
        res = subprocess.run(cmd)
        if res.returncode != 0:
            raise RuntimeError(f"vllm_eval_runner.py failed for {tag} rc={res.returncode}")

        # Upload model output + telemetry immediately to bucket
        up_files = [
            (str(m_out_dir / f"model_{tag}.jsonl"), f"{eval_prefix}/model_{tag}.jsonl"),
            (str(m_out_dir / "telemetry.json"), f"{eval_prefix}/telemetry_{tag}.json"),
        ]
        api.batch_bucket_files(bucket_id=bucket_id, add=up_files)
        print(f"[G4 EVAL] Uploaded {tag} in {time.time()-t_m:.1f}s -> {eval_prefix}/model_{tag}.jsonl", flush=True)

    print(f"\n=== G4 EVAL COMPLETE ({eval_prefix}) in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

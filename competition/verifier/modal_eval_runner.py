"""Modal 1x B200 Runner for `eval_submission.py` (cold-container benchmark, Val ladder, and final Test).

Uses the exact competition Docker image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`,
reads `/vol/splits_v2` (and `/vol/checkpoints`), and persists every evaluation JSON to `/vol/evals/`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VOL_NAME = "halo-verifier-vol"

app = modal.App("halo-verifier-eval-b200")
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
    gpu="B200:1",
    cpu=8.0,
    memory=98304,
    timeout=7200,
    volumes={"/vol": vol},
)
def run_eval_b200(
    model_id: str,
    run_tag: str,
    split_prefix: str = "val",
    arm: str = "diff_issue_first",
    seeds: list[int] | None = None,
    batch_size: int = 48,
    prefill_chunk: int = 4,
    max_new_tokens: int = 3072,
    temperature: float = 0.6,
    top_p: float = 0.95,
    reasoning_effort: str = "medium",
    limit_tasks: int | None = None,
    verify_greedy_parity: bool = False,
) -> dict[str, Any]:
    import os
    import time

    vol.reload()
    os.environ["HF_HOME"] = "/vol/hf_cache"
    os.environ["HF_DATASETS_CACHE"] = "/vol/hf_cache/datasets"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.makedirs("/vol/evals", exist_ok=True)

    # Optional 4-prompt bitwise greedy parity check between our fast loop & stock HF `model.generate()`
    parity_info: dict[str, Any] | None = None
    if verify_greedy_parity:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        sys.path.insert(0, "/workspace/competition/verifier")
        import eval_submission as es

        prompts = [
            json.loads(ln)
            for ln in Path(f"/vol/splits_v2/{split_prefix}_prompts_{'diff' if arm == 'diff_issue_first' else 'none'}.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[:4]
        ]
        tpl = Path("/workspace/jinja-templates/gpt-oss/gpt-oss-harmony.jinja").read_text(encoding="utf-8")
        tok = AutoTokenizer.from_pretrained(model_id)
        tok.chat_template = tpl
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        stop_ids = [tok.eos_token_id]
        for st in ("<|return|>", "<|call|>"):
            tid = tok.convert_tokens_to_ids(st)
            if isinstance(tid, int) and tid >= 0 and tid not in stop_ids:
                stop_ids.append(tid)
        rendered = [
            tok.apply_chat_template(
                [{"role": "system", "content": p["system_content"]}, {"role": "user", "content": p["user_content"]}],
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort=reasoning_effort,
            )
            for p in prompts
        ]
        m = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, attn_implementation="flash_attention_4", device_map="cuda:0")
        m.eval()
        fast_bs1 = es.generate_batch_fast(
            m, tok, rendered, batch_size=1, prefill_chunk=1, max_new_tokens=128, temperature=0.0, top_p=1.0, seed=42, stop_ids=stop_ids
        )
        fast_bs4 = es.generate_batch_fast(
            m, tok, rendered, batch_size=4, prefill_chunk=2, max_new_tokens=128, temperature=0.0, top_p=1.0, seed=42, stop_ids=stop_ids
        )
        hf_texts = []
        for rtxt in rendered:
            enc = tok(rtxt, return_tensors="pt", add_special_tokens=False).to("cuda:0")
            with torch.inference_mode():
                g = m.generate(**enc, max_new_tokens=128, do_sample=False, eos_token_id=stop_ids, pad_token_id=tok.pad_token_id)
            hf_texts.append(tok.decode(g[0][enc["input_ids"].shape[1]:], skip_special_tokens=False))

        def _cmp(outs_a, outs_b):
            ex = sum(1 for a, b in zip(outs_a, outs_b) if a == b)
            fracs = []
            for a, b in zip(outs_a, outs_b):
                same = 0
                for ca, cb in zip(a, b):
                    if ca == cb:
                        same += 1
                    else:
                        break
                fracs.append(round(same / max(1, min(len(a), len(b))), 4))
            return {"exact_4": ex, "prefix_fracs": fracs}

        parity_info = {
            "fast_bs1_vs_hf_bs1": _cmp([x["raw_text"] for x in fast_bs1], hf_texts),
            "fast_bs4_vs_hf_bs1": _cmp([x["raw_text"] for x in fast_bs4], hf_texts),
        }
        print(f"[FAST-LOOP GREEDY PARITY] {json.dumps(parity_info)}", flush=True)
        del m
        torch.cuda.empty_cache()

    use_seeds = seeds or [42, 43, 44]
    out_file = f"/vol/evals/{run_tag}.json"
    cmd = [
        sys.executable,
        "/workspace/competition/verifier/eval_submission.py",
        "--model", model_id,
        "--local-dir", "/vol/splits_v2",
        "--split-prefix", split_prefix,
        "--arm", arm,
        "--seeds", *[str(s) for s in use_seeds],
        "--batch-size", str(batch_size),
        "--prefill-chunk", str(prefill_chunk),
        "--max-new-tokens", str(max_new_tokens),
        "--temperature", str(temperature),
        "--top-p", str(top_p),
        "--reasoning-effort", reasoning_effort,
        "--grade-workers", "8",
        "--out", out_file,
    ]
    if limit_tasks is not None:
        cmd.extend(["--limit-tasks", str(limit_tasks)])

    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd="/workspace", check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"eval_submission.py failed with rc={proc.returncode}")

    payload = json.loads(Path(out_file).read_text(encoding="utf-8"))
    if parity_info is not None:
        payload["fast_loop_greedy_parity"] = parity_info
        Path(out_file).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    vol.commit()

    # Return compact summary (keep full per-record JSON on /vol/evals/)
    res = payload.get("result", {})
    return {
        "run_tag": run_tag,
        "vol_path": out_file,
        "wall_sec": round(time.monotonic() - t0, 2),
        "fast_loop_greedy_parity": parity_info,
        "model_id": res.get("model_id"),
        "timing_sec": res.get("timing_sec"),
        "sandbox_net_backend": res.get("sandbox_net_backend"),
        "overall": res.get("overall"),
        "slices": res.get("slices"),
    }


@app.local_entrypoint()
def main(
    model_id: str = "openai/gpt-oss-20b",
    run_tag: str = "bench_base_val20",
    split_prefix: str = "val",
    arm: str = "diff_issue_first",
    seeds: str = "42",
    batch_size: int = 48,
    prefill_chunk: int = 4,
    max_new_tokens: int = 3072,
    limit_tasks: int = 20,
    verify_greedy_parity: bool = True,
) -> None:
    seed_list = [int(x.strip()) for x in seeds.split(",") if x.strip()]
    out = run_eval_b200.remote(
        model_id=model_id,
        run_tag=run_tag,
        split_prefix=split_prefix,
        arm=arm,
        seeds=seed_list,
        batch_size=batch_size,
        prefill_chunk=prefill_chunk,
        max_new_tokens=max_new_tokens,
        limit_tasks=limit_tasks if limit_tasks > 0 else None,
        verify_greedy_parity=verify_greedy_parity,
    )
    local_out = Path.home() / ".halo_verifier_runs" / "evals" / f"{run_tag}.json"
    local_out.parent.mkdir(parents=True, exist_ok=True)
    local_out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))

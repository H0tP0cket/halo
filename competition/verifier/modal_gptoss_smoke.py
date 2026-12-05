"""Modal 1x B200 smoke test inside public.ecr.aws/whitecircle/halo:blackwell-1.3.0.

Verifies end-to-end before any real GPU training spend:
  A. 20-prompt Harmony parity generation on `unsloth/gpt-oss-20b-BF16` using Halo's exact
     `jinja-templates/gpt-oss/gpt-oss-harmony.jinja` (saves raw & extracted final-channel outputs).
  B. 10-step Halo 1.3.0 SFT LoRA (r=64, attention + MoE experts, `reset_sinks: false`,
     `attn_implementation: flash_attention_4`, `merge_expert_lora_on_save: true`) via
     `scripts/training/sft.py` -> verifies finite loss, merged save, and stock HF reload!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VOL_NAME = "halo-verifier-vol"

app = modal.App("halo-gptoss-b200-smoke")
image = modal.Image.from_registry(HALO_IMAGE)
if modal.is_local():
    image = image.add_local_dir(
        str(Path(__file__).resolve().parents[2]),
        remote_path="/workspace",
        ignore=[".git", ".git/**", "checkpoints", "checkpoints/**", "*.log", "__pycache__", "**/__pycache__/**"],
    )
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)


def _extract_harmony_final(decoded: str) -> tuple[str, str, bool]:
    """Split Harmony output into (analysis_text, final_text, has_final_channel).

    NEVER returns raw analysis-channel text as final_text when `<|channel|>final<|message|>` is absent!
    """
    final_marker = "<|channel|>final<|message|>"
    analysis_marker = "<|channel|>analysis<|message|>"
    if final_marker in decoded:
        pre, post = decoded.rsplit(final_marker, 1)
        for stop_tok in ("<|return|>", "<|end|>", "<|call|>"):
            if stop_tok in post:
                post = post.split(stop_tok, 1)[0]
        analysis = pre.split(analysis_marker, 1)[1].split("<|end|>", 1)[0] if analysis_marker in pre else ""
        return analysis.strip(), post.strip(), True
    if analysis_marker in decoded:
        analysis = decoded.split(analysis_marker, 1)[1]
        for stop_tok in ("<|return|>", "<|end|>", "<|call|>"):
            if stop_tok in analysis:
                analysis = analysis.split(stop_tok, 1)[0]
        return analysis.strip(), "", False
    return "", "", False


@app.function(
    image=image,
    gpu="B200:1",
    cpu=8.0,
    memory=98304,
    timeout=2400,
    volumes={"/vol": vol},
)
def run_parity_and_sft_smoke(
    parity_prompts: list[dict[str, Any]],
    sft_smoke_rows: list[dict[str, Any]],
    model_id: str = "unsloth/gpt-oss-20b-BF16",
) -> dict[str, Any]:
    import gc
    import math
    import os
    import re
    import shutil
    import subprocess
    import sys
    import time

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.monotonic()
    os.environ["HF_HOME"] = "/vol/hf_cache"
    os.environ["HF_DATASETS_CACHE"] = "/vol/hf_cache/datasets"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.makedirs("/vol/hf_cache", exist_ok=True)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    gpu_mem_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1) if torch.cuda.is_available() else 0.0
    print(f"[GPU] {gpu_name} ({gpu_mem_gb} GiB) | torch={torch.__version__} | model={model_id}", flush=True)

    harmony_tpl_path = Path("/workspace/jinja-templates/gpt-oss/gpt-oss-harmony.jinja")
    harmony_tpl = harmony_tpl_path.read_text(encoding="utf-8")

    # --- PART A: 20-prompt Harmony parity generation (batched BS=4 for fast B200 execution) ---
    print(f"[PART A] Loading {model_id} in bf16 for {len(parity_prompts)}-prompt Harmony parity...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.chat_template = harmony_tpl
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_4",
        device_map="cuda:0",
    )
    vol.commit()  # Persist 40 GB BF16 HF cache to /vol immediately so future runs load in ~8s!
    model.eval()
    stop_ids = [tok.eos_token_id]
    for st in ("<|return|>", "<|call|>"):
        tid = tok.convert_tokens_to_ids(st)
        if isinstance(tid, int) and tid >= 0 and tid not in stop_ids:
            stop_ids.append(tid)

    max_new = 2560
    batch_size = 2
    parity_outputs: list[dict[str, Any]] = []
    for start in range(0, len(parity_prompts), batch_size):
        batch = parity_prompts[start : start + batch_size]
        rendered_batch = [
            tok.apply_chat_template(
                [
                    {"role": "system", "content": item["system_content"]},
                    {"role": "user", "content": item["user_content"]},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for item in batch
        ]
        enc = tok(rendered_batch, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
        padded_in_len = int(enc["input_ids"].shape[1])
        t_gen = time.monotonic()
        with torch.inference_mode():
            out_ids = model.generate(
                **enc,
                max_new_tokens=max_new,
                do_sample=True,
                temperature=0.6,
                top_p=0.95,
                eos_token_id=stop_ids,
                pad_token_id=tok.pad_token_id,
            )
        batch_elapsed = round(time.monotonic() - t_gen, 2)
        for bi, item in enumerate(batch):
            real_in_len = int(enc["attention_mask"][bi].sum().item())
            gen_ids = out_ids[bi][padded_in_len:]
            # Trim trailing pad tokens after EOS
            gen_list = gen_ids.tolist()
            while gen_list and gen_list[-1] == tok.pad_token_id and len(gen_list) > 1 and gen_list[-2] in stop_ids:
                gen_list.pop()
            raw_dec = tok.decode(gen_list, skip_special_tokens=False)
            analysis_txt, final_txt, has_final = _extract_harmony_final(raw_dec)
            out_len = len(gen_list)
            parity_outputs.append({
                "prompt_idx": item["prompt_idx"],
                "instance_id": item["instance_id"],
                "candidate_is_clean": bool(item["candidate_is_clean"]),
                "input_tokens": real_in_len,
                "output_tokens": out_len,
                "truncated": out_len >= max_new,
                "has_final_channel": has_final,
                "analysis_chars": len(analysis_txt),
                "final_text": final_txt,
                "raw_decoded": raw_dec[:12000],
                "elapsed_sec": batch_elapsed,
            })
        n_fin = sum(1 for x in parity_outputs if x["has_final_channel"])
        print(
            f"[PART A] Generated {len(parity_outputs)}/{len(parity_prompts)} | has_final={n_fin}/{len(parity_outputs)} | batch={batch_elapsed}s",
            flush=True,
        )

    # Checkpoint Part A to persistent volume BEFORE Part B so parity results are NEVER lost!
    Path("/vol/smoke_b200_partA.json").write_text(
        json.dumps({"model_id": model_id, "parity_outputs": parity_outputs}, indent=2),
        encoding="utf-8",
    )
    vol.commit()

    # Free GPU completely before Halo SFT subprocess!
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # --- PART B: 10-step Halo 1.3.0 SFT LoRA (r=64, reset_sinks: false, merge_expert_lora_on_save: true) ---
    print("[PART B] Launching 10-step Halo 1.3.0 SFT LoRA smoke test...", flush=True)
    smoke_data_path = Path("/tmp/smoke_sft_data.jsonl")
    smoke_data_path.write_text(
        "\n".join(json.dumps(r) for r in sft_smoke_rows) + "\n",
        encoding="utf-8",
    )
    # Write smoke checkpoint to fast local NVMe SSD (NOT network /vol) so merged 40 GB save is fast!
    smoke_ckpt_dir = Path("/tmp/smoke_sft_ckpt")
    if smoke_ckpt_dir.exists():
        shutil.rmtree(smoke_ckpt_dir, ignore_errors=True)

    smoke_yaml = f"""
model_name_or_path: {model_id}
reset_sinks: false
attn_implementation: flash_attention_4
moe_balancing: none

use_peft: true
lora_r: 64
lora_alpha: 128
lora_dropout: 0.0
lora_target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj
  - gate_up_proj
  - down_proj
merge_expert_lora_on_save: true

dataset:
  - {smoke_data_path}
conversation_field: messages
chat_template: {harmony_tpl_path}
force_chat_template: true
assistant_message_template: "<|start|>assistant"
train_on_completions_only: true
dataset_num_proc: 4

packing: false
max_length: 8192
per_device_train_batch_size: 1
gradient_accumulation_steps: 2
gradient_checkpointing: true
max_steps: 10
learning_rate: 5.0e-05
lr_scheduler_type: cosine
warmup_steps: 2
logging_steps: 1
save_strategy: steps
save_steps: 10
save_total_limit: 1
save_only_model: true
eval_strategy: "no"
report_to: none
output_dir: {smoke_ckpt_dir}
seed: 42
""".strip() + "\n"
    smoke_yaml_path = Path("/tmp/smoke_sft.yaml")
    smoke_yaml_path.write_text(smoke_yaml, encoding="utf-8")

    sft_t0 = time.monotonic()
    sft_rc = -1
    sft_out = ""
    sft_timed_out = False
    try:
        sft_proc = subprocess.run(
            [sys.executable, "/workspace/scripts/training/sft.py", str(smoke_yaml_path)],
            cwd="/workspace",
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
            capture_output=True,
            text=True,
            timeout=1200,
        )
        sft_rc = sft_proc.returncode
        sft_out = sft_proc.stdout + "\n" + sft_proc.stderr
    except subprocess.TimeoutExpired as exc:
        sft_timed_out = True
        sft_rc = -9
        sft_out = f"{exc.stdout or ''}\n{exc.stderr or ''}\nTIMEOUT_EXPIRED_1200S"
    sft_elapsed = round(time.monotonic() - sft_t0, 1)
    sft_tail = sft_out[-4000:]
    print(f"[PART B] sft.py rc={sft_rc} timed_out={sft_timed_out} in {sft_elapsed}s", flush=True)

    # Extract exact per-step losses from trainer_state.json first (immune to Transformers quoted-string formatting!),
    # falling back to quoted-float regex on stdout/stderr.
    losses: list[float] = []
    ckpt_candidates = sorted(smoke_ckpt_dir.glob("checkpoint-*")) if smoke_ckpt_dir.exists() else []
    for ts_parent in ckpt_candidates + [smoke_ckpt_dir]:
        ts_path = ts_parent / "trainer_state.json"
        if ts_path.is_file():
            try:
                ts = json.loads(ts_path.read_text(encoding="utf-8"))
                for entry in ts.get("log_history", []):
                    if "loss" in entry:
                        losses.append(float(entry["loss"]))
                if losses:
                    break
            except Exception:
                pass
    if not losses:
        for m in re.finditer(r"['\"]loss['\"]\s*:\s*['\"]?([+-]?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?|nan|inf|-inf)['\"]?", sft_out, re.IGNORECASE):
            try:
                losses.append(float(m.group(1)))
            except ValueError:
                pass
    losses_all_finite = bool(losses) and all(math.isfinite(x) for x in losses)

    # Check merged checkpoint reload!
    reload_ok = False
    reload_has_final = False
    reload_sample = ""
    merged_dir = None
    for cand in ckpt_candidates + [smoke_ckpt_dir]:
        if (cand / "config.json").is_file() and (any(cand.glob("*.safetensors")) or (cand / "model.safetensors.index.json").is_file()):
            merged_dir = cand
            break
        if (cand / "merged" / "config.json").is_file():
            merged_dir = cand / "merged"
            break

    if sft_rc == 0 and merged_dir is not None:
        print(f"[PART B] Verifying stock HF reload from {merged_dir}...", flush=True)
        try:
            m2 = AutoModelForCausalLM.from_pretrained(
                str(merged_dir),
                dtype=torch.bfloat16,
                attn_implementation="flash_attention_4",
                device_map="cuda:0",
            )
            m2.eval()
            test_msgs = [
                {"role": "system", "content": "Output ONE standalone pytest test inside a ```python block."},
                {"role": "user", "content": "Write a tiny pytest test function `def test_add():` asserting `2 + 2 == 4`."},
            ]
            ren = tok.apply_chat_template(test_msgs, tokenize=False, add_generation_prompt=True)
            e2 = tok(ren, return_tensors="pt", add_special_tokens=False).to("cuda:0")
            with torch.inference_mode():
                o2 = m2.generate(**e2, max_new_tokens=256, do_sample=False, eos_token_id=stop_ids, pad_token_id=tok.pad_token_id)
            raw_r = tok.decode(o2[0][e2["input_ids"].shape[1]:], skip_special_tokens=False)
            _, reload_sample, reload_has_final = _extract_harmony_final(raw_r)
            reload_ok = bool(reload_has_final and "def test_" in reload_sample)
            del m2
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as exc:
            reload_sample = f"RELOAD_ERR:{type(exc).__name__}:{exc}"

    if smoke_ckpt_dir.exists():
        shutil.rmtree(smoke_ckpt_dir, ignore_errors=True)

    sft_passed = (
        sft_rc == 0
        and not sft_timed_out
        and len(losses) >= 10
        and losses_all_finite
        and merged_dir is not None
        and reload_ok
    )

    result = {
        "gpu_name": gpu_name,
        "gpu_mem_gb": gpu_mem_gb,
        "model_id": model_id,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "parity_count": len(parity_outputs),
        "parity_has_final_count": sum(1 for x in parity_outputs if x["has_final_channel"]),
        "parity_outputs": parity_outputs,
        "sft_smoke": {
            "passed": sft_passed,
            "returncode": sft_rc,
            "timed_out": sft_timed_out,
            "elapsed_sec": sft_elapsed,
            "losses": losses,
            "losses_all_finite": losses_all_finite,
            "merged_dir_found": str(merged_dir) if merged_dir else "",
            "reload_ok": reload_ok,
            "reload_has_final_channel": reload_has_final,
            "reload_sample": reload_sample[:300],
            "log_tail": sft_tail,
        },
    }
    Path("/vol/smoke_b200_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    vol.commit()
    return result


@app.local_entrypoint()
def main(
    prompts_jsonl: str,
    out_path: str = "/tmp/halo_verifier_runs/smoke_b200_result.json",
    n_parity: int = 20,
) -> None:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from harness.context_pack import SYSTEM_PROMPT_TEST_VERIFIER

    rows = [json.loads(ln) for ln in Path(prompts_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
    parity = []
    for r in rows[:n_parity]:
        parity.append({
            "prompt_idx": r["prompt_idx"],
            "instance_id": r["instance_id"],
            "candidate_is_clean": bool(r["candidate_is_clean"]),
            "system_content": SYSTEM_PROMPT_TEST_VERIFIER,
            "user_content": r["user_content"],
        })

    # Tiny 16-row synthetic format-smoke SFT set (NEVER real Dev/Eval tasks, strictly to test 10 optimizer steps!)
    smoke_rows = []
    for i in range(16):
        smoke_rows.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_TEST_VERIFIER},
                {"role": "user", "content": f"Issue #{i}: add(a, b) returns a - b instead of a + b.\n```python\ndef add(a, b):\n    return a + b\n```"},
                {
                    "role": "assistant",
                    "thinking": f"Need a behavioral test verifying add({i}, 2) == {i + 2}.",
                    "content": f"```python\ndef test_add_{i}():\n    assert add({i}, 2) == {i + 2}\n```",
                },
            ]
        })

    res = run_parity_and_sft_smoke.remote(parity_prompts=parity, sft_smoke_rows=smoke_rows)
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({
        "gpu_name": res["gpu_name"],
        "elapsed_sec": res["elapsed_sec"],
        "parity_count": res["parity_count"],
        "parity_has_final_count": res["parity_has_final_count"],
        "sft_passed": res["sft_smoke"]["passed"],
        "sft_rc": res["sft_smoke"]["returncode"],
        "sft_losses": res["sft_smoke"]["losses"],
        "reload_ok": res["sft_smoke"]["reload_ok"],
        "saved_to": str(out_p),
    }, indent=2))
    if not res["sft_smoke"]["passed"]:
        raise RuntimeError(
            f"B200 SFT smoke FAILED: rc={res['sft_smoke']['returncode']} "
            f"losses={res['sft_smoke']['losses']} merged={res['sft_smoke']['merged_dir_found']!r} "
            f"reload_ok={res['sft_smoke']['reload_ok']} | tail={res['sft_smoke']['log_tail'][-600:]}"
        )

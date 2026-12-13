"""$0-HF Colab G4 Combined Probe + Gate 2 Script:
  1. FlexAttention G4 LoRA Training Probe (~2-3 min):
     Tests whether `unsloth/gpt-oss-20b-BF16` trains cleanly on Colab G4 (96 GB Blackwell)
     with `attn_implementation="flex_attention"` + LoRA r=64/alpha=128 attn_only +
     gradient checkpointing + `disable_adapter()` reference logprobs (needed for exact
     $0-HF Colab G4 GRPO & SDPG training for Gates 3, 4, 5!).
  2. Gate 2 — Free Quarter-Checkpoint Selection for Arm C (~25 min):
     Evaluates already-trained `v5_s1_arm_c_sft_nat` quarter checkpoints
     (`checkpoint-6` ~0.25ep, `checkpoint-12` ~0.50ep, `checkpoint-24` ~0.92ep)
     on locked `Val150` Seed 42 using exact `vllm_eval_runner.py` parity and uploads
     each `model_{tag}.jsonl` to `sidsri06/halo-runs/v5_eval/s1_val150_s42_armc_ckpts/`.
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path


def _ensure_deps() -> None:
    need = []
    for mod, pkg in [
        ("vllm", "vllm"),
        ("peft", "peft"),
        ("safetensors", "safetensors"),
        ("huggingface_hub", "huggingface_hub"),
    ]:
        try:
            __import__(mod)
        except Exception:
            need.append(pkg)
    if need:
        print(f"[G4 FLEX+G2] Installing {need}...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True)


def run_flex_train_probe(model_id: str) -> dict:
    t0 = time.time()
    print("\n================ FLEX_ATTENTION G4 LORA TRAIN PROBE ================", flush=True)
    res: dict = {"flex_train_ok": False, "tested_impls": []}
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    torch._dynamo.config.cache_size_limit = 256
    torch._dynamo.config.recompile_limit = 256

    for impl in ("flex_attention", "eager"):
        res["tested_impls"].append(impl)
        print(f"[FLEX PROBE] Trying attn_implementation={impl!r} on {torch.cuda.get_device_name(0)}...", flush=True)
        model = None
        try:
            torch.cuda.reset_peak_memory_stats()
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=torch.bfloat16,
                attn_implementation=impl,
                low_cpu_mem_usage=True,
                device_map="cuda:0",
            )
            model.config.use_cache = False
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            lcfg = LoraConfig(
                r=64, lora_alpha=128, lora_dropout=0.0, bias="none",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, lcfg)
            model.train()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)

            # Test realistic long verifier sequence (12,288 tokens) + ref logprobs via disable_adapter()!
            step_times = []
            losses = []
            for st in range(2):
                ts = time.time()
                seq_len = 8192 if st == 0 else 12288
                x = torch.randint(100, 50000, (1, seq_len), device="cuda:0")
                opt.zero_grad(set_to_none=True)
                # Reference forward (for GRPO / SDPG KL anchor — zero extra VRAM copy!)
                with torch.no_grad(), model.disable_adapter():
                    ref_out = model(input_ids=x, use_cache=False)
                    ref_last = ref_out.logits[:, -64:, :].detach()
                    del ref_out
                # Policy forward + backward
                out = model(input_ids=x, labels=x, use_cache=False)
                loss = out.loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                torch.cuda.synchronize()
                step_times.append(round(time.time() - ts, 2))
                losses.append(round(float(loss.item()), 4))
                del out, ref_last, x

            peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            res.update({
                "flex_train_ok": True,
                "winning_attn_impl": impl,
                "step_times_s_8k_12k": step_times,
                "losses": losses,
                "peak_vram_gb": peak_gb,
                "elapsed_s": round(time.time() - t0, 1),
            })
            print(f"[FLEX PROBE] SUCCESS! {json.dumps(res)}", flush=True)
            break
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:280]}"
            print(f"[FLEX PROBE] impl={impl!r} FAILED: {err}\n{traceback.format_exc()[-900:]}", flush=True)
            res[f"err_{impl}"] = err
        finally:
            try:
                del model
            except Exception:
                pass
            gc.collect()
            torch.cuda.empty_cache()

    return res


def main() -> None:
    t0 = time.time()
    os.environ.setdefault("HF_HOME", "/content/hf_cache")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    _ensure_deps()

    from huggingface_hub import HfApi

    tok = os.environ["HF_TOKEN"]
    bucket_id = os.environ.get("V5_BUCKET_ID", "sidsri06/halo-runs")
    eval_prefix = os.environ.get("V5_EVAL_PREFIX", "v5_eval/s1_val150_s42_armc_ckpts")
    api = HfApi(token=tok)

    # 1. Run FlexAttention training probe first (reuses cached unsloth/gpt-oss-20b-BF16 for Gate 2!)
    probe_res = run_flex_train_probe("unsloth/gpt-oss-20b-BF16")
    probe_p = Path("/content/flex_train_probe.json")
    probe_p.write_text(json.dumps(probe_res, indent=2) + "\n", encoding="utf-8")
    api.batch_bucket_files(
        bucket_id=bucket_id,
        add=[(str(probe_p), f"{eval_prefix}/flex_train_probe.json")],
    )

    # 2. Immediately run Gate 2 (`Arm C` quarter checkpoints: ckpt-6, ckpt-12, ckpt-24 on Val150 Seed 42)
    print("\n================ GATE 2: ARM C QUARTER CHECKPOINTS (Val150 s42) ================", flush=True)
    os.environ["V5_EVAL_PREFIX"] = eval_prefix
    os.environ["V5_ASSETS_PREFIX"] = "v5_eval_assets"
    os.environ["V5_PROMPTS_REL"] = "v5_eval_assets/val_prompts_pre_plus_diff.jsonl"
    os.environ["V5_MODELS_SPEC"] = (
        "s1_armC_c6=/vol/adapters/v5_s1_arm_c_sft_nat/checkpoint-6,"
        "s1_armC_c12=/vol/adapters/v5_s1_arm_c_sft_nat/checkpoint-12,"
        "s1_armC_c24=/vol/adapters/v5_s1_arm_c_sft_nat/checkpoint-24"
    )
    os.environ["V5_SEEDS"] = "42"
    os.environ["V5_MAX_NEW_TOKENS"] = "3072"
    os.environ["V5_CONCURRENCY"] = "48"

    # Download colab_g4_eval.py from assets and execute
    runner_p = Path("/content/colab_g4_eval.py")
    api.download_bucket_files(bucket_id=bucket_id, files=[("v5_eval_assets/colab_g4_eval.py", str(runner_p))])
    res = subprocess.run([sys.executable, "-u", str(runner_p)])
    if res.returncode != 0:
        raise RuntimeError(f"Gate 2 colab_g4_eval.py failed rc={res.returncode}")

    print(f"\n=== FLEX PROBE + GATE 2 COMPLETE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

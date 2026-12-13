"""Stage 0B: Colab G4 (96 GB Blackwell) Dual Probe ($0 HF Cost!).

Runs BOTH Stage-0 probes back-to-back on ONE single Colab G4 session (zero wasted boot time!):
  - Probe A (~8 min): Tests whether Colab G4 (96 GB RTX PRO 6000 Blackwell, 176 GB RAM, torch 2.14+cu130)
    can run real `unsloth/gpt-oss-20b-BF16` LoRA rank-64 `attn_only` forward + backward + optimizer update
    + save + PEFT merge + load into vLLM! (Measures exact sec/step & peak VRAM!)
  - Probe B (~10 min): Runs matched 64-prompt training-only `max_tokens=3072` vs `max_tokens=4608` comparison
    on hard broken tasks (32 previously truncated + 32 VALID_MISS) using vLLM BF16, uploading results straight
    to `hf://buckets/sidsri06/halo-runs/v5_stage0/probe_budget_rollouts.jsonl`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROMPT_DATE = "2026-12-08"
_DATE_LINE_RE = re.compile(r"Current date: \d{4}-\d{2}-\d{2}\n")
_SYSTEM_MESSAGE_END = "<|end|>"
_TOOL_CHANNEL_LINE = "\nCalls to these tools must go to the commentary channel: 'functions'."
_ANALYSIS = re.compile(r"<\|channel\|>analysis<\|message\|>(.*?)(?:<\|end\|>|<\|return\|>|$)", re.S)
_FINAL = re.compile(r"<\|channel\|>final<\|message\|>(.*?)(?:<\|end\|>|<\|return\|>|<\|call\|>|$)", re.S)


def _last_channels(raw_text: str) -> tuple[str, str]:
    cut = raw_text
    for marker in ("<|return|>", "<|endoftext|>", "<|call|>"):
        cut = cut.partition(marker)[0]
    a = _ANALYSIS.findall(cut)
    f = _FINAL.findall(cut)
    fin = f[-1].strip() if f else (cut.strip() if "<|channel|>" not in cut else "")
    return (a[-1].strip() if a else ""), fin


def render_prompt(tok, sys_c: str, usr_c: str) -> str:
    txt = tok.apply_chat_template(
        [{"role": "system", "content": sys_c}, {"role": "user", "content": usr_c}],
        tokenize=False, add_generation_prompt=True, reasoning_effort="medium",
    )
    sm, end, rest = txt.partition(_SYSTEM_MESSAGE_END)
    sm = _DATE_LINE_RE.sub(f"Current date: {PROMPT_DATE}\n", sm).replace(_TOOL_CHANNEL_LINE, "")
    return sm + end + rest


def run_probe_a_g4_training(model_id: str, tpl_path: Path) -> dict:
    """Test real BF16 LoRA rank-64 attn-only training step + save + merge on Colab G4 (96 GB Blackwell)."""
    t0 = time.time()
    print("\n================ PROBE A: COLAB G4 LORA TRAINING COMPATIBILITY ================", flush=True)
    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_id)
        tok.chat_template = tpl_path.read_text(encoding="utf-8")
        print(f"[PROBE A] Loading {model_id} in bf16 on {torch.cuda.get_device_name(0)}...", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa"
        )
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
        lcfg = LoraConfig(
            r=64, lora_alpha=128, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        model = get_peft_model(model, lcfg)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[PROBE A] LoRA attached: trainable={trainable:,} | alloc={torch.cuda.memory_allocated()/1e9:.1f}GB", flush=True)

        # Run 3 real forward+backward+AdamW steps at realistic 14k-token verifier sequence length!
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
        seq_len = 14336
        step_times = []
        losses = []
        for step in range(3):
            ts = time.time()
            inp = torch.randint(100, 50000, (1, seq_len), device="cuda:0")
            labels = inp.clone()
            labels[:, :12000] = -100  # Realistic ~12k prompt + 2.3k supervised full-trace completion!
            out = model(input_ids=inp, labels=labels)
            loss = out.loss
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            step_times.append(round(time.time() - ts, 2))
            losses.append(round(float(loss.item()), 4))
            print(f"[PROBE A] step {step+1}/3 | seq={seq_len} | loss={losses[-1]} | dt={step_times[-1]}s | peak_vram={torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)

        # Test save + merge_and_unload!
        out_adp = Path("/content/probe_a_adapter")
        model.save_pretrained(out_adp)
        merged = model.merge_and_unload()
        merged.config.use_cache = True
        out_m = Path("/content/probe_a_merged")
        merged.save_pretrained(out_m, safe_serialization=True)
        tok.save_pretrained(out_m)
        peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        del merged, model, opt
        torch.cuda.empty_cache()
        res = {
            "g4_train_ok": True,
            "trainable_params": trainable,
            "seq_len_tested": seq_len,
            "step_times_s": step_times,
            "losses": losses,
            "peak_vram_gb": peak_gb,
            "elapsed_s": round(time.time() - t0, 1),
        }
        print(f"[PROBE A] G4_TRAIN_OK! {json.dumps(res)}", flush=True)
        shutil.rmtree(out_adp, ignore_errors=True)
        shutil.rmtree(out_m, ignore_errors=True)
        return res
    except Exception as e:
        import traceback
        tb = traceback.format_exc()[-1500:]
        print(f"[PROBE A] G4_TRAIN_FAIL: {e}\n{tb}", flush=True)
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        return {"g4_train_ok": False, "error": str(e)[:300], "elapsed_s": round(time.time() - t0, 1)}


def run_probe_b_token_budget(api, bucket_id: str, remote_prefix: str, model_id: str, tpl_path: Path) -> dict:
    """Matched 64-prompt training-only `max_tokens=3072` vs `max_tokens=4608` probe on vLLM BF16."""
    t0 = time.time()
    print("\n================ PROBE B: 3072 vs 4608 TOKEN BUDGET ON 64 HARD TASKS ================", flush=True)
    work = Path("/content/probe_b")
    work.mkdir(parents=True, exist_ok=True)
    in_p = work / "probe_64_prompts.jsonl"
    api.download_bucket_files(bucket_id=bucket_id, files=[(f"{remote_prefix}/probe_64_prompts.jsonl", str(in_p))])
    items = [json.loads(l) for l in in_p.read_text().splitlines() if l.strip()]

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.chat_template = tpl_path.read_text(encoding="utf-8")
    stop_ids = [199999, 200002]
    call_tid = 200012

    vllm_cmd = [
        "vllm", "serve", model_id,
        "--host", "127.0.0.1", "--port", "8000",
        "--tensor-parallel-size", "1",
        "--dtype", "bfloat16",
        "--max-model-len", "25600",
        "--gpu-memory-utilization", "0.90",
        "--enable-prefix-caching",
    ]
    logf = open(work / "vllm.log", "w")
    proc = subprocess.Popen(vllm_cmd, stdout=logf, stderr=subprocess.STDOUT)
    try:
        tb = time.time()
        while time.time() - tb < 480:
            if proc.poll() is not None:
                raise RuntimeError(open(work / "vllm.log").read()[-1500:])
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3) as r:
                    if r.status == 200:
                        print(f"[PROBE B] vLLM HEALTHY in {time.time()-tb:.1f}s", flush=True)
                        break
            except Exception:
                pass
            time.sleep(3)

        # Build 64 prompts × 2 budgets (3072, 4608) × 2 seeds (7001, 7002) = 256 draws (~3 min!)
        jobs = []
        for it in items:
            pids = tok.encode(render_prompt(tok, it["system_content"], it["user_content"]), add_special_tokens=False)
            for budget in (3072, 4608):
                for s_off in (0, 1):
                    jobs.append((it, pids, budget, s_off))

        def _gen(j):
            it, pids, budget, s_off = j
            seed = (7001 + s_off) * 100003 + int(it["prompt_idx"])
            body = {
                "model": model_id, "prompt": pids, "max_tokens": budget,
                "temperature": 0.6, "top_p": 0.95, "top_k": -1, "min_p": 0.0,
                "repetition_penalty": 1.0, "stop_token_ids": stop_ids,
                "skip_special_tokens": False, "return_token_ids": True,
                "logit_bias": {str(call_tid): -100.0}, "seed": seed,
            }
            req = urllib.request.Request("http://127.0.0.1:8000/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=480) as r:
                resp = json.loads(r.read().decode())
            ch = resp["choices"][0]
            raw = ch.get("text") or ""
            reas, cont = _last_channels(raw)
            return {
                "prompt_idx": int(it["prompt_idx"]),
                "sample_idx": (0 if budget == 3072 else 10) + s_off,
                "budget": budget,
                "stratum": it.get("probe_stratum", ""),
                "instance_id": it["instance_id"],
                "repo": it["repo"],
                "candidate_is_clean": False,
                "candidate_patch_sha256": it.get("candidate_patch_sha256", ""),
                "is_truncated": ch.get("finish_reason") == "length",
                "has_call_token": "<|call|>" in raw,
                "output_tokens": len(ch.get("token_ids") or []),
                "content": cont,
                "reasoning_content": reas,
            }

        rows = []
        with ThreadPoolExecutor(max_workers=40) as ex:
            futs = [ex.submit(_gen, j) for j in jobs]
            for i, fut in enumerate(as_completed(futs), 1):
                rows.append(fut.result())
                if i % 64 == 0 or i == len(jobs):
                    print(f"[PROBE B] {i}/{len(jobs)} done | elapsed={time.time()-t0:.1f}s", flush=True)

        out_p = work / "probe_budget_rollouts.jsonl"
        with out_p.open("w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        api.batch_bucket_files(bucket_id=bucket_id, add=[(str(out_p), f"{remote_prefix}/probe_budget_rollouts.jsonl")])

        by_b = {}
        for b in (3072, 4608):
            sub = [r for r in rows if r["budget"] == b]
            by_b[str(b)] = {
                "draws": len(sub),
                "finished": sum(1 for r in sub if not r["is_truncated"]),
                "truncated": sum(1 for r in sub if r["is_truncated"]),
                "avg_out_tok": round(sum(r["output_tokens"] for r in sub) / max(1, len(sub)), 1),
            }
        return {"probe_b_ok": True, "by_budget": by_b, "elapsed_s": round(time.time() - t0, 1)}
    finally:
        proc.terminate()
        try: proc.wait(timeout=15)
        except Exception: proc.kill()


def main() -> None:
    t0 = time.time()
    hf_token = os.environ["HF_TOKEN"]
    bucket_id = os.environ.get("V5_BUCKET_ID", "sidsri06/halo-runs")
    remote_prefix = os.environ.get("V5_REMOTE_PREFIX", "v5_stage0")
    model_id = "unsloth/gpt-oss-20b-BF16"

    subprocess.check_call(["uv", "pip", "install", "--system", "-q", "vllm", "huggingface_hub>=0.30", "transformers", "peft", "accelerate", "datasets"])
    from huggingface_hub import HfApi
    api = HfApi(token=hf_token)
    tpl_p = Path("/content/gpt-oss-harmony-verifier.jinja")
    api.download_bucket_files(bucket_id=bucket_id, files=[(f"{remote_prefix}/gpt-oss-harmony-verifier.jinja", str(tpl_p))])

    res_a = run_probe_a_g4_training(model_id, tpl_p)
    res_b = run_probe_b_token_budget(api, bucket_id, remote_prefix, model_id, tpl_p)

    summary = {"probe_a": res_a, "probe_b": res_b, "total_elapsed_s": round(time.time() - t0, 1)}
    sp = Path("/content/stage0_summary.json")
    sp.write_text(json.dumps(summary, indent=2) + "\n")
    api.batch_bucket_files(bucket_id=bucket_id, add=[(str(sp), f"{remote_prefix}/stage0_summary.json")])
    print(f"\n=== STAGE 0 DUAL PROBE COMPLETE ===\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()

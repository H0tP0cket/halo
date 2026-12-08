"""Modal 1x B200 Rerun-Contract Probe inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.

Measures with hard numbers before building `eval_submission.py` or starting full training:
  1. Official `openai/gpt-oss-20b` (MXFP4) vs `unsloth/gpt-oss-20b-BF16`:
     - Exact cold load time on 1x B200
     - 10-prompt next-token logit equivalence (mean/max |diff|, top-1 agreement) + greedy 128-token exact match
  2. Batched `flash_attention_4` throughput on 32 real Dev prompts (length-sorted, BS=8 and BS=16, max_new_tokens=2048)
     -> exact projection for 80-task (160-prompt) x 3-seed judge rerun wall-clock!
  3. Plain-Docker seccomp fallback verification (`unshare -rn` vs `python_sitecustomize_only` on all 5 sentinels).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VOL_NAME = "halo-verifier-vol"

app = modal.App("halo-gptoss-rerun-probe")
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
    timeout=1800,
    volumes={"/vol": vol},
)
def run_probe(prompts_32: list[dict[str, Any]]) -> dict[str, Any]:
    import gc
    import importlib.util
    import os
    import sys
    import time

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.monotonic()
    os.environ["HF_HOME"] = "/vol/hf_cache"
    os.environ["HF_DATASETS_CACHE"] = "/vol/hf_cache/datasets"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.makedirs("/vol/hf_cache", exist_ok=True)

    has_vllm = importlib.util.find_spec("vllm") is not None
    has_sglang = importlib.util.find_spec("sglang") is not None
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[PROBE] GPU={gpu_name} | vllm={has_vllm} | sglang={has_sglang}", flush=True)

    # --- CHECK 3: Sentinel identity across unshare -rn vs python_sitecustomize_only ---
    sys.path.insert(0, "/workspace/competition/verifier")
    from harness.env_provisioner import EnvProvisioner
    from harness.grader import run_five_sentinels

    sentinel_parity: dict[str, Any] = {}
    for mode_name, force_py_only in (("linux_unshare_rn", False), ("python_sitecustomize_only", True)):
        prov = EnvProvisioner(python_bin=sys.executable)
        if force_py_only:
            prov._net_backend = "python_sitecustomize_only"
        sent = run_five_sentinels(prov)
        sentinel_parity[mode_name] = {
            "backend": prov._net_backend,
            "all_passed": sent["all_passed"],
            "sentinels": {k: v.get("actual_tier") for k, v in sent["sentinels"].items()},
        }
    print(f"[SENTINELS] {json.dumps(sentinel_parity)}", flush=True)

    # --- Render prompts with official Harmony template ---
    harmony_tpl = Path("/workspace/jinja-templates/gpt-oss/gpt-oss-harmony.jinja").read_text(encoding="utf-8")
    tok = AutoTokenizer.from_pretrained("unsloth/gpt-oss-20b-BF16")
    tok.chat_template = harmony_tpl
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    rendered_all = [
        tok.apply_chat_template(
            [{"role": "system", "content": it["system_content"]}, {"role": "user", "content": it["user_content"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for it in prompts_32
    ]
    stop_ids = [tok.eos_token_id]
    for st in ("<|return|>", "<|call|>"):
        tid = tok.convert_tokens_to_ids(st)
        if isinstance(tid, int) and tid >= 0 and tid not in stop_ids:
            stop_ids.append(tid)

    # --- CHECK 1A: Load unsloth/gpt-oss-20b-BF16 (cached on /vol) ---
    t0 = time.monotonic()
    m_unsloth = AutoModelForCausalLM.from_pretrained(
        "unsloth/gpt-oss-20b-BF16",
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_4",
        device_map="cuda:0",
    )
    unsloth_load_sec = round(time.monotonic() - t0, 2)
    m_unsloth.eval()
    print(f"[LOAD] unsloth/gpt-oss-20b-BF16 loaded in {unsloth_load_sec}s", flush=True)

    # 10-prompt logits + greedy 128 tokens on unsloth
    unsloth_logits: list[torch.Tensor] = []
    unsloth_greedy: list[list[int]] = []
    for rtxt in rendered_all[:10]:
        enc = tok(rtxt, return_tensors="pt", add_special_tokens=False).to("cuda:0")
        with torch.inference_mode():
            out = m_unsloth(**enc)
            unsloth_logits.append(out.logits[0, -1, :].float().cpu())
            g = m_unsloth.generate(**enc, max_new_tokens=128, do_sample=False, eos_token_id=stop_ids, pad_token_id=tok.pad_token_id)
            unsloth_greedy.append(g[0][enc["input_ids"].shape[1]:].tolist())

    # --- CHECK 2: Throughput benchmark (32 real length-sorted prompts at BS=8 and BS=16) ---
    tok_lens = [len(tok.encode(r, add_special_tokens=False)) for r in rendered_all]
    order = sorted(range(len(rendered_all)), key=lambda i: tok_lens[i])
    sorted_prompts = [rendered_all[i] for i in order]

    speed_bench: dict[str, Any] = {}
    for bs in (8, 16, 32):
        t_b0 = time.monotonic()
        total_in = 0
        total_out = 0
        oom = False
        try:
            for st in range(0, len(sorted_prompts), bs):
                batch = sorted_prompts[st : st + bs]
                enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
                pin = int(enc["input_ids"].shape[1])
                total_in += int(enc["attention_mask"].sum().item())
                with torch.inference_mode():
                    outs = m_unsloth.generate(
                        **enc,
                        max_new_tokens=2048,
                        do_sample=True,
                        temperature=0.6,
                        top_p=0.95,
                        eos_token_id=stop_ids,
                        pad_token_id=tok.pad_token_id,
                    )
                for bi in range(len(batch)):
                    gl = outs[bi][pin:].tolist()
                    while gl and gl[-1] == tok.pad_token_id and len(gl) > 1 and gl[-2] in stop_ids:
                        gl.pop()
                    total_out += len(gl)
        except torch.OutOfMemoryError:
            oom = True
            torch.cuda.empty_cache()
        el = round(time.monotonic() - t_b0, 2)
        speed_bench[f"bs{bs}"] = {
            "oom": oom,
            "elapsed_sec_32prompts": el,
            "total_in_tokens": total_in,
            "total_out_tokens": total_out,
            "out_toks_per_sec": round(total_out / max(0.1, el), 1) if not oom else 0.0,
            "proj_minutes_480gens": round((el / 32.0) * 480.0 / 60.0, 2) if not oom else None,
        }
        print(f"[SPEED bs={bs}] {json.dumps(speed_bench[f'bs{bs}'])}", flush=True)

    del m_unsloth
    gc.collect()
    torch.cuda.empty_cache()

    # --- CHECK 1B: Load official `openai/gpt-oss-20b` (MXFP4) and compare logits + greedy ---
    official_parity: dict[str, Any] = {}
    t_off = time.monotonic()
    try:
        m_off = AutoModelForCausalLM.from_pretrained(
            "openai/gpt-oss-20b",
            dtype=torch.bfloat16,
            attn_implementation="flash_attention_4",
            device_map="cuda:0",
        )
        off_load_sec = round(time.monotonic() - t_off, 2)
        vol.commit()
        m_off.eval()
        print(f"[LOAD] official openai/gpt-oss-20b loaded in {off_load_sec}s", flush=True)

        max_diffs: list[float] = []
        mean_diffs: list[float] = []
        top1_matches = 0
        greedy_exact_matches = 0
        greedy_prefix_match_fracs: list[float] = []

        for idx, rtxt in enumerate(rendered_all[:10]):
            enc = tok(rtxt, return_tensors="pt", add_special_tokens=False).to("cuda:0")
            with torch.inference_mode():
                out = m_off(**enc)
                ol = out.logits[0, -1, :].float().cpu()
                diff = (ol - unsloth_logits[idx]).abs()
                max_diffs.append(float(diff.max().item()))
                mean_diffs.append(float(diff.mean().item()))
                if int(ol.argmax().item()) == int(unsloth_logits[idx].argmax().item()):
                    top1_matches += 1
                g = m_off.generate(**enc, max_new_tokens=128, do_sample=False, eos_token_id=stop_ids, pad_token_id=tok.pad_token_id)
                g_off = g[0][enc["input_ids"].shape[1]:].tolist()
                g_un = unsloth_greedy[idx]
                if g_off == g_un:
                    greedy_exact_matches += 1
                ml = min(len(g_off), len(g_un))
                same = 0
                for a, b in zip(g_off[:ml], g_un[:ml]):
                    if a == b:
                        same += 1
                    else:
                        break
                greedy_prefix_match_fracs.append(round(same / max(1, ml), 4))

        official_parity = {
            "ok": True,
            "official_load_sec": off_load_sec,
            "unsloth_load_sec": unsloth_load_sec,
            "max_abs_logit_diff": round(max(max_diffs), 6),
            "mean_abs_logit_diff": round(sum(mean_diffs) / len(mean_diffs), 6),
            "top1_match_10": top1_matches,
            "greedy_128_exact_match_10": greedy_exact_matches,
            "greedy_prefix_match_fracs": greedy_prefix_match_fracs,
        }
        del m_off
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as exc:
        official_parity = {
            "ok": False,
            "elapsed_sec": round(time.monotonic() - t_off, 2),
            "error": f"{type(exc).__name__}:{exc}",
        }
    print(f"[OFFICIAL PARITY] {json.dumps(official_parity)}", flush=True)

    result = {
        "gpu_name": gpu_name,
        "has_vllm": has_vllm,
        "has_sglang": has_sglang,
        "elapsed_sec": round(time.monotonic() - t_start, 1),
        "sentinel_parity": sentinel_parity,
        "speed_bench": speed_bench,
        "official_parity": official_parity,
    }
    Path("/vol/rerun_probe_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    vol.commit()
    return result


@app.local_entrypoint()
def main(
    prompts_jsonl: str,
    out_path: str = str(Path.home() / ".halo_verifier_runs" / "rerun_probe_result.json"),
) -> None:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from harness.context_pack import SYSTEM_PROMPT_TEST_VERIFIER

    rows = [json.loads(ln) for ln in Path(prompts_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
    p32 = [
        {
            "prompt_idx": r["prompt_idx"],
            "instance_id": r["instance_id"],
            "system_content": SYSTEM_PROMPT_TEST_VERIFIER,
            "user_content": r["user_content"],
        }
        for r in rows[:32]
    ]
    res = run_probe.remote(prompts_32=p32)
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))

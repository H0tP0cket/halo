"""Frozen `openai/gpt-oss-20b` Dual Perplexity & ReDiST Functional Recovery Scorer on Modal 1x B200.

Gate G2 evaluation script (strictly standalone, zero edits to existing files):
  1. Exact Harmony rendering via `gpt-oss-harmony-verifier.jinja` (`reasoning_effort=medium`,
     pinned `Current date: 2026-12-08`).
  2. Single forward pass per row (`torch.inference_mode()`, `flash_attention_4`, `logits_to_keep=comp_len+1`)
     computing:
       - `trace_nll` / `trace_ppl`: mean NLL of `analysis` tokens | `prompt` (style native-ness)
       - `final_nll` / `final_ppl`: mean NLL of locked winning `final` pytest tokens | `prompt + analysis`
       - `final_nll_no_cot`: baseline mean NLL of locked `final` tokens | `prompt` (empty analysis)
       - `cot_gain_nll = final_nll_no_cot - final_nll`: how much `analysis` lowers surprise of winning code
  3. TRUE ReDiST Functional Recovery (`run_functional_recovery=True`):
       - Prefills `prompt + <|channel|>analysis<|message|>{analysis}<|end|><|start|>assistant<|channel|>final<|message|>`
       - Greedily decodes up to `recovery_max_new_tokens` of `final` pytest code from frozen Base `20B`
       - Outputs recovered rollouts ready for sandbox grading via `modal_grade_rollouts.py`.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import modal

_VERIFIER_DIR = Path(__file__).resolve().parent if modal.is_local() else Path("/workspace/competition/verifier")
if str(_VERIFIER_DIR) not in sys.path:
    sys.path.insert(0, str(_VERIFIER_DIR))

from harness.harmony_prompt import (  # noqa: E402
    CONTAINER_VERIFIER_HARMONY_TEMPLATE_PATH,
    render_verifier_prompt,
)

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VOL_NAME = "halo-verifier-vol"

app = modal.App("halo-verifier-score-redist")
image = modal.Image.from_registry(HALO_IMAGE)
if modal.is_local():
    image = image.add_local_dir(
        str(Path(__file__).resolve().parents[2]),
        remote_path="/workspace",
        ignore=[".git", ".git/**", "checkpoints", "checkpoints/**", "*.log", "__pycache__", "**/__pycache__/**"],
    )
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)


def _strip_stop_markers(raw_text: str) -> str:
    cut = raw_text
    for marker in ("<|return|>", "<|endoftext|>", "<|end|>", "<|call|>"):
        if marker in cut:
            cut = cut.split(marker, 1)[0]
    return cut.strip()


@app.function(
    image=image,
    gpu="B200:1",
    cpu=8.0,
    memory=98304,
    timeout=1800,
    volumes={"/vol": vol},
)
def score_redist_b200(
    rows: list[dict[str, Any]],
    model_path: str = "openai/gpt-oss-20b",
    reasoning_effort: str = "medium",
    run_functional_recovery: bool = True,
    recovery_max_new_tokens: int = 768,
    recovery_batch_size: int = 16,
    recovery_prefill_chunk: int = 4,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/workspace/competition/verifier")
    import eval_submission as es

    vol.reload()
    t0 = time.monotonic()
    os.environ["HF_HOME"] = "/vol/hf_cache"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    tpl_text = Path(CONTAINER_VERIFIER_HARMONY_TEMPLATE_PATH).read_text(encoding="utf-8")
    tok = AutoTokenizer.from_pretrained(model_path)
    tok.chat_template = tpl_text
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    stop_ids: list[int] = []
    eos_raw = tok.eos_token_id
    if isinstance(eos_raw, int) and eos_raw >= 0:
        stop_ids.append(eos_raw)
    elif isinstance(eos_raw, (list, tuple)):
        for tid in eos_raw:
            if isinstance(tid, int) and tid >= 0 and tid not in stop_ids:
                stop_ids.append(tid)
    for st in ("<|return|>", "<|call|>", "<|end|>"):
        tid = tok.convert_tokens_to_ids(st)
        if isinstance(tid, int) and tid >= 0 and tid not in stop_ids:
            stop_ids.append(tid)

    t_load0 = time.monotonic()
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_4",
        device_map="cuda:0",
    )
    model.eval()
    load_sec = round(time.monotonic() - t_load0, 2)
    print(f"[SCORE_REDIST] Loaded frozen {model_path} in {load_sec}s on {torch.cuda.get_device_name(0)}", flush=True)

    a_hdr_str = "<|channel|>analysis<|message|>"
    f_hdr_str = "<|end|><|start|>assistant<|channel|>final<|message|>"
    ret_str = "<|return|>"
    a_hdr_ids = tok.encode(a_hdr_str, add_special_tokens=False)
    f_hdr_ids = tok.encode(f_hdr_str, add_special_tokens=False)
    ret_ids = tok.encode(ret_str, add_special_tokens=False)

    def _score_single(
        system_content: str,
        user_content: str,
        analysis_text: str,
        final_text: str,
    ) -> dict[str, Any]:
        prompt_text = render_verifier_prompt(
            tok, system_content, user_content, reasoning_effort=reasoning_effort
        )
        full_text = prompt_text + a_hdr_str + analysis_text + f_hdr_str + final_text + ret_str

        # Verify byte-identical alignment with official chat template
        tpl_full = tok.apply_chat_template(
            [
                {"role": "system", "content": system_content},
                {"role": "user", "content": user_content},
                {"role": "assistant", "thinking": analysis_text, "content": final_text},
            ],
            tokenize=False,
            add_generation_prompt=False,
            reasoning_effort=reasoning_effort,
        )
        assert full_text == tpl_full, (
            f"Harmony template mismatch! manual_len={len(full_text)} vs tpl_len={len(tpl_full)}"
        )

        p_ids = tok.encode(prompt_text, add_special_tokens=False)
        a_body_ids = tok.encode(analysis_text, add_special_tokens=False) if analysis_text else []
        f_body_ids = tok.encode(final_text, add_special_tokens=False) if final_text else []
        expected_ids = p_ids + a_hdr_ids + a_body_ids + f_hdr_ids + f_body_ids + ret_ids
        full_ids = tok.encode(full_text, add_special_tokens=False)

        exact_concat = (full_ids == expected_ids)
        if exact_concat:
            p_len = len(p_ids)
            a_start = len(a_hdr_ids)
            a_end = a_start + len(a_body_ids)
            f_start = a_end + len(f_hdr_ids)
            f_end = f_start + len(f_body_ids)
        else:
            # Fallback using exact prefix lengths (still aligned at special-token boundaries)
            p_len = len(p_ids)
            prefix_a_hdr = len(tok.encode(prompt_text + a_hdr_str, add_special_tokens=False))
            prefix_a_end = len(tok.encode(prompt_text + a_hdr_str + analysis_text, add_special_tokens=False))
            prefix_f_hdr = len(tok.encode(prompt_text + a_hdr_str + analysis_text + f_hdr_str, add_special_tokens=False))
            prefix_f_end = len(tok.encode(prompt_text + a_hdr_str + analysis_text + f_hdr_str + final_text, add_special_tokens=False))
            a_start = prefix_a_hdr - p_len
            a_end = prefix_a_end - p_len
            f_start = prefix_f_hdr - p_len
            f_end = prefix_f_end - p_len

        comp_ids = full_ids[p_len:]
        comp_len = len(comp_ids)
        assert comp_len > 0

        inp = torch.tensor([full_ids], device="cuda:0", dtype=torch.long)
        tgt = torch.tensor(comp_ids, device="cuda:0", dtype=torch.long)
        with torch.inference_mode():
            out = model(
                input_ids=inp,
                use_cache=False,
                logits_to_keep=comp_len + 1,
            )
            # logits[:, :-1, :] predicts comp_ids[0..comp_len-1]
            pred_logits = out.logits[0, :-1, :].float()
            tok_nll = F.cross_entropy(pred_logits, tgt, reduction="none")
            del out, pred_logits, inp, tgt

        an_slice = tok_nll[a_start:a_end]
        fn_slice = tok_nll[f_start:f_end]
        fn_ret_slice = tok_nll[f_start:]

        trace_nll = float(an_slice.mean().item()) if an_slice.numel() > 0 else None
        final_nll = float(fn_slice.mean().item()) if fn_slice.numel() > 0 else None
        final_with_ret_nll = float(fn_ret_slice.mean().item()) if fn_ret_slice.numel() > 0 else None
        full_comp_nll = float(tok_nll.mean().item())

        return {
            "prompt_tokens_20b": p_len,
            "trace_tokens_20b": int(an_slice.numel()),
            "final_tokens_20b": int(fn_slice.numel()),
            "comp_tokens_20b": comp_len,
            "total_seq_tokens_20b": len(full_ids),
            "exact_token_concat": exact_concat,
            "trace_nll": round(trace_nll, 6) if trace_nll is not None else None,
            "trace_ppl": round(math.exp(min(trace_nll, 20.0)), 4) if trace_nll is not None else None,
            "final_nll": round(final_nll, 6) if final_nll is not None else None,
            "final_ppl": round(math.exp(min(final_nll, 20.0)), 4) if final_nll is not None else None,
            "final_with_ret_nll": round(final_with_ret_nll, 6) if final_with_ret_nll is not None else None,
            "full_comp_nll": round(full_comp_nll, 6),
        }

    # 1. Score no-CoT baseline once per unique (prompt_idx, final_text)
    t_nll0 = time.monotonic()
    no_cot_cache: dict[tuple[int, str], float | None] = {}
    for row in rows:
        key = (int(row["prompt_idx"]), str(row["final_text"]))
        if key not in no_cot_cache:
            res_nc = _score_single(
                row["system_content"],
                row["user_content"],
                "",
                str(row["final_text"]),
            )
            no_cot_cache[key] = res_nc["final_nll"]
    print(f"[SCORE_REDIST] Scored {len(no_cot_cache)} unique no-CoT baselines in {time.monotonic() - t_nll0:.1f}s", flush=True)

    # 2. Score all candidate rows (trace_nll + final_nll)
    scored_rows: list[dict[str, Any]] = []
    prefill_texts: list[str] = []
    for idx, row in enumerate(rows, 1):
        sc = _score_single(
            row["system_content"],
            row["user_content"],
            str(row["analysis_text"]),
            str(row["final_text"]),
        )
        key = (int(row["prompt_idx"]), str(row["final_text"]))
        nc_nll = no_cot_cache.get(key)
        cot_gain = round(nc_nll - sc["final_nll"], 6) if (nc_nll is not None and sc["final_nll"] is not None) else None
        out_r = {
            "row_id": row.get("row_id", f"{row['condition']}_{row['prompt_idx']}"),
            "condition": row["condition"],
            "prompt_idx": int(row["prompt_idx"]),
            "instance_id": row["instance_id"],
            "repo": row["repo"],
            "slice_tag": row.get("slice_tag", ""),
            "candidate_is_clean": bool(row["candidate_is_clean"]),
            "candidate_patch_sha256": row.get("candidate_patch_sha256", ""),
            "pack_sha256": row.get("pack_sha256", ""),
            "source_teacher": row.get("source_teacher", ""),
            **sc,
            "final_nll_no_cot": round(nc_nll, 6) if nc_nll is not None else None,
            "cot_gain_nll": cot_gain,
        }
        scored_rows.append(out_r)

        if run_functional_recovery:
            p_txt = render_verifier_prompt(
                tok, row["system_content"], row["user_content"], reasoning_effort=reasoning_effort
            )
            prefill_texts.append(p_txt + a_hdr_str + str(row["analysis_text"]) + f_hdr_str)

        if idx % 20 == 0 or idx == len(rows):
            print(f"[SCORE_REDIST] NLL scored {idx}/{len(rows)} rows ({time.monotonic() - t_nll0:.1f}s)", flush=True)

    torch.cuda.empty_cache()
    nll_sec = round(time.monotonic() - t_nll0, 2)

    # 3. TRUE ReDiST Functional Recovery: greedy decode `final` from frozen Base 20B conditioned on `analysis`
    rec_sec = 0.0
    if run_functional_recovery and prefill_texts:
        t_rec0 = time.monotonic()
        gens = es.generate_batch_fast(
            model,
            tok,
            prefill_texts,
            batch_size=recovery_batch_size,
            prefill_chunk=recovery_prefill_chunk,
            max_new_tokens=recovery_max_new_tokens,
            temperature=0.0,
            top_p=1.0,
            seed=42,
            stop_ids=stop_ids,
        )
        rec_sec = round(time.monotonic() - t_rec0, 2)
        for out_r, g in zip(scored_rows, gens):
            rec_final = _strip_stop_markers(str(g.get("raw_text") or ""))
            out_r["recovered_final_text"] = rec_final
            out_r["recovered_output_tokens"] = int(g.get("output_tokens") or 0)
            out_r["recovered_truncated"] = bool(g.get("hit_max_tokens"))
        print(f"[SCORE_REDIST] Functional recovery greedy decode ({len(gens)} rows) done in {rec_sec}s", flush=True)

    return {
        "model_path": model_path,
        "reasoning_effort": reasoning_effort,
        "n_rows": len(scored_rows),
        "load_sec": load_sec,
        "nll_sec": nll_sec,
        "recovery_sec": rec_sec,
        "total_sec": round(time.monotonic() - t0, 2),
        "scored_rows": scored_rows,
    }


@app.local_entrypoint()
def main(
    in_jsonl: str,
    out_json: str,
    model_path: str = "openai/gpt-oss-20b",
    reasoning_effort: str = "medium",
    run_functional_recovery: bool = True,
    recovery_max_new_tokens: int = 768,
    recovery_batch_size: int = 16,
) -> None:
    in_p = Path(in_jsonl)
    rows = [json.loads(ln) for ln in in_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"[LOCAL] Sending {len(rows)} rows from {in_p} to Modal B200 frozen {model_path} scorer...", flush=True)
    res = score_redist_b200.remote(
        rows=rows,
        model_path=model_path,
        reasoning_effort=reasoning_effort,
        run_functional_recovery=run_functional_recovery,
        recovery_max_new_tokens=recovery_max_new_tokens,
        recovery_batch_size=recovery_batch_size,
    )
    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "saved_to": str(out_p),
                "n_rows": res["n_rows"],
                "load_sec": res["load_sec"],
                "nll_sec": res["nll_sec"],
                "recovery_sec": res["recovery_sec"],
                "total_sec": res["total_sec"],
            },
            indent=2,
        ),
        flush=True,
    )

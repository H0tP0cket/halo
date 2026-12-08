"""Modal 1x B200 Training & On-Policy Rollout Runner for Halo 1.3.0 (`ft-gpt-oss`).

Implements all blind-audit fixes cleanly on top of 100% stock Halo 1.3.0 scripts:
  1. `train_sft_b200`: Pre-bakes a Halo-native preprocessed Arrow dataset (`input_ids`, `attention_mask`,
     `labels`, `metadata.json`) masking ONLY prompt tokens to `-100` so stock `scripts/training/sft.py`
     trains 100% of Harmony `analysis` + `final` + `<|return|>` tokens (fixing Halo's PADDED_SPAN_POLICY
     CoT-masking bug), with `reset_sinks: false`, `moe_balancing: none`, `max_length: 28672`,
     `flash_attention_4`, `LoRA r=64 alpha=128` (`q/k/v/o/gate_up/down`), `merge_expert_lora_on_save: true`.
  2. `generate_onpolicy_rollouts_b200`: Generates K=12/16 on-policy rollouts from any merged checkpoint
     on 1x B200 using our verified `eval_submission.generate_batch_fast` (BS=60, `logits_to_keep=1`,
     active-row KV compaction).
  3. `train_offline_grpo_b200`: Runs stock `scripts/training/grpo/offline.py` with `kl_beta: 0.04`,
     `advantage_method: z_norm`, `loss_type: dapo`, `moe_balancing: none`, `reset_sinks: false`,
     `chat_template: gpt-oss-harmony.jinja`, `force_chat_template: true`, `max_prompt_length: 24576`,
     `max_completion_length: 4096`, `lr: 5e-6`, `LoRA r=64 alpha=128`, `merge_expert_lora_on_save: true`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VOL_NAME = "halo-verifier-vol"

app = modal.App("halo-verifier-train-b200")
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
    timeout=10800,
    volumes={"/vol": vol},
)
def train_sft_b200(
    sft_rows_jsonl_vol_path: str,
    run_tag: str,
    base_model: str = "openai/gpt-oss-20b",
    learning_rate: float = 5e-5,
    num_train_epochs: float = 2.0,
    grad_accum: int = 8,
    max_length: int = 28672,
    reasoning_effort: str = "medium",
    seed: int = 42,
    val_holdout_frac: float = 0.05,
) -> dict[str, Any]:
    import random
    import torch
    from datasets import Dataset, DatasetDict
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/workspace")
    from halo.data.chat_render import resolve_final_turn_closers
    from halo.data.preprocessed.metadata import PreprocessedDatasetMetadata, PreprocessingConfig
    from halo.data.turn_markers import resolve_eos_token_ids
    from halo.model_loading.model_preparation import find_generation_config
    from halo.model_loading.tokenizer_setup import load_chat_template

    vol.reload()
    t0 = time.monotonic()
    os.environ["HF_HOME"] = "/vol/hf_cache"
    os.environ["HF_DATASETS_CACHE"] = "/vol/hf_cache/datasets"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    harmony_tpl_path = "/workspace/jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
    harmony_tpl_text = load_chat_template(harmony_tpl_path)

    tok = AutoTokenizer.from_pretrained(base_model)
    tok.chat_template = harmony_tpl_text
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    hf_cfg = AutoConfig.from_pretrained(base_model)
    gen_cfg = find_generation_config(base_model)
    eos_ids = resolve_eos_token_ids(tok, hf_cfg, gen_cfg)
    closers = resolve_final_turn_closers(tok, eos_ids, template_owner=tok)

    raw_rows = [json.loads(ln) for ln in Path(sft_rows_jsonl_vol_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not raw_rows:
        raise ValueError(f"Empty SFT dataset at {sft_rows_jsonl_vol_path}")

    # Pre-bake exact prompt-masked labels unmasking 100% of Harmony analysis + final + <|return|>!
    baked: list[dict[str, Any]] = []
    dropped_too_long = 0
    dropped_prefix_mismatch = 0
    unmasked_counts: list[int] = []
    for row in raw_rows:
        msgs = row["messages"]
        assert len(msgs) == 3 and msgs[0]["role"] == "system" and msgs[1]["role"] == "user" and msgs[2]["role"] == "assistant"
        asst = dict(msgs[2])
        # Enforce non-None str for `thinking` when present (prevents PyArrow None TypeError!)
        if "thinking" in asst:
            asst["thinking"] = str(asst["thinking"] or "")
        asst["content"] = str(asst.get("content") or "")

        prompt_ids = tok.apply_chat_template(
            msgs[:2],
            tokenize=True,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
        )
        full_ids = tok.apply_chat_template(
            [msgs[0], msgs[1], asst],
            tokenize=True,
            add_generation_prompt=False,
            reasoning_effort=reasoning_effort,
        )
        # Ensure list[int] (Transformers 5.x can return BatchEncoding/list)
        if not isinstance(prompt_ids, list):
            prompt_ids = list(prompt_ids["input_ids"])
        if not isinstance(full_ids, list):
            full_ids = list(full_ids["input_ids"])

        if len(full_ids) > max_length:
            dropped_too_long += 1
            continue
        if full_ids[: len(prompt_ids)] != prompt_ids:
            dropped_prefix_mismatch += 1
            continue
        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
        unmasked = sum(1 for x in labels if x != -100)
        if unmasked < 5:
            continue
        unmasked_counts.append(unmasked)
        baked.append({
            "input_ids": full_ids,
            "attention_mask": [1] * len(full_ids),
            "labels": labels,
        })

    if not baked:
        raise RuntimeError(f"0 rows survived SFT baking (too_long={dropped_too_long}, mismatch={dropped_prefix_mismatch})")

    mean_unmasked = round(sum(unmasked_counts) / len(unmasked_counts), 1)
    min_unmasked = min(unmasked_counts)
    max_unmasked = max(unmasked_counts)
    print(
        f"[SFT BAKE {run_tag}] kept={len(baked)}/{len(raw_rows)} (too_long={dropped_too_long}, mismatch={dropped_prefix_mismatch}) | "
        f"unmasked_tokens/row: min={min_unmasked}, mean={mean_unmasked}, max={max_unmasked}",
        flush=True,
    )
    # Sample decoded unmasked span check (verifies analysis + final BOTH unmasked!)
    sample0 = baked[0]
    unmasked_ids0 = [tid for tid, lb in zip(sample0["input_ids"], sample0["labels"]) if lb != -100]
    sample_dec0 = tok.decode(unmasked_ids0, skip_special_tokens=False)
    print(f"[SFT BAKE SAMPLE0 UNMASKED ({len(unmasked_ids0)} tok)] {sample_dec0[:320]!r} ... {sample_dec0[-160:]!r}", flush=True)

    rng = random.Random(seed)
    rng.shuffle(baked)
    n_eval = max(2, min(32, int(round(len(baked) * val_holdout_frac))))
    eval_split = baked[:n_eval]
    train_split = baked[n_eval:]

    baked_dir = Path(f"/tmp/baked_sft_{run_tag}")
    if baked_dir.exists():
        shutil.rmtree(baked_dir)
    baked_dir.mkdir(parents=True, exist_ok=True)
    dd = DatasetDict({"train": Dataset.from_list(train_split), "test": Dataset.from_list(eval_split)})
    dd.save_to_disk(str(baked_dir))

    prep_cfg = PreprocessingConfig(
        model_name_or_path=base_model,
        max_length=max_length,
        conversation_field="messages",
        chat_template=harmony_tpl_text,
        train_on_completions_only=True,
        assistant_message_template="<|start|>assistant",
        pack_sequences=False,
        num_shards=1,
        mode="chat",
    )
    meta = PreprocessedDatasetMetadata(
        model_name=base_model,
        tokenizer_vocab_size=len(tok),
        rendered_chat_template=harmony_tpl_text,
        eos_token_ids=sorted(eos_ids),
        final_turn_closer_ids=closers,
        max_length=max_length,
        packed=False,
        packing_strategy=None,
        train_on_completions_only=True,
        is_vlm=False,
        has_pixel_values=False,
        num_shards=1,
        total_train_examples=len(train_split),
        total_test_examples=len(eval_split),
        config=asdict(prep_cfg),
    )
    (baked_dir / "metadata.json").write_text(json.dumps(asdict(meta), indent=2), encoding="utf-8")

    # Train on fast local NVMe SSD, then copy merged BF16 checkpoint to /vol/checkpoints/<run_tag>
    local_ckpt = Path(f"/tmp/ckpt_sft_{run_tag}")
    if local_ckpt.exists():
        shutil.rmtree(local_ckpt)

    cfg_yaml = f"""
model_name_or_path: {base_model}
reset_sinks: false
attn_implementation: flash_attention_4
moe_balancing: none

use_peft: true
lora_r: 64
lora_alpha: 128
lora_dropout: 0.05
lora_target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj
  - gate_up_proj
  - down_proj
merge_expert_lora_on_save: true

dataset: {baked_dir}
conversation_field: messages
chat_template: {harmony_tpl_path}
force_chat_template: true
assistant_message_template: "<|start|>assistant"
train_on_completions_only: true
dataset_num_proc: 4

packing: false
max_length: {max_length}
per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: {grad_accum}
gradient_checkpointing: true
num_train_epochs: {num_train_epochs}
learning_rate: {learning_rate}
weight_decay: 0.01
lr_scheduler_type: cosine
warmup_steps: 5
logging_steps: 1
save_strategy: epoch
save_total_limit: 1
save_only_model: true
eval_strategy: epoch
report_to: none
output_dir: {local_ckpt}
seed: {seed}
""".strip() + "\n"
    yaml_path = Path(f"/tmp/sft_{run_tag}.yaml")
    yaml_path.write_text(cfg_yaml, encoding="utf-8")

    t_tr0 = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "/workspace/scripts/training/sft.py", str(yaml_path)],
        cwd="/workspace",
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
        check=False,
    )
    train_sec = round(time.monotonic() - t_tr0, 2)
    if proc.returncode != 0:
        raise RuntimeError(f"Halo SFT failed for {run_tag} with rc={proc.returncode}")

    # Locate final saved checkpoint (either root output_dir or latest checkpoint-* subdir)
    src_ckpt = local_ckpt
    if not (src_ckpt / "config.json").is_file():
        subs = sorted(local_ckpt.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        if not subs:
            raise FileNotFoundError(f"No merged checkpoint found under {local_ckpt}")
        src_ckpt = subs[-1]

    # Quick 1-prompt reload sanity check on merged BF16 model
    m_check = AutoModelForCausalLM.from_pretrained(str(src_ckpt), dtype=torch.bfloat16, attn_implementation="flash_attention_4", device_map="cuda:0")
    m_check.eval()
    probe_txt = tok.apply_chat_template(
        [{"role": "system", "content": "Output ONE pytest test."}, {"role": "user", "content": "Test `add(1, 2) == 3`."}],
        tokenize=False, add_generation_prompt=True, reasoning_effort=reasoning_effort,
    )
    enc = tok(probe_txt, return_tensors="pt", add_special_tokens=False).to("cuda:0")
    with torch.inference_mode():
        g = m_check.generate(**enc, max_new_tokens=96, do_sample=False, pad_token_id=tok.pad_token_id)
    reload_sample = tok.decode(g[0][enc["input_ids"].shape[1] :], skip_special_tokens=False)
    del m_check
    torch.cuda.empty_cache()

    vol_ckpt = Path(f"/vol/checkpoints/{run_tag}")
    if vol_ckpt.exists():
        shutil.rmtree(vol_ckpt)
    vol_ckpt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_ckpt, vol_ckpt)
    (vol_ckpt / "halo_sft_recipe.yaml").write_text(cfg_yaml, encoding="utf-8")
    vol.commit()

    return {
        "run_tag": run_tag,
        "vol_ckpt": str(vol_ckpt),
        "train_examples": len(train_split),
        "eval_examples": len(eval_split),
        "dropped_too_long": dropped_too_long,
        "mean_unmasked_tokens_per_row": mean_unmasked,
        "min_unmasked_tokens_per_row": min_unmasked,
        "max_unmasked_tokens_per_row": max_unmasked,
        "sample0_unmasked_preview": sample_dec0[:240],
        "train_sec": train_sec,
        "total_sec": round(time.monotonic() - t0, 2),
        "reload_sample": reload_sample[:240],
    }


@app.function(
    image=image,
    gpu="B200:1",
    cpu=8.0,
    memory=98304,
    timeout=10800,
    volumes={"/vol": vol},
)
def generate_onpolicy_rollouts_b200(
    model_path_or_id: str,
    prompts_jsonl_vol_path: str,
    out_vol_path: str,
    k: int = 12,
    batch_size: int = 60,
    prefill_chunk: int = 4,
    max_new_tokens: int = 3072,
    temperature: float = 0.6,
    top_p: float = 0.95,
    reasoning_effort: str = "medium",
    base_seed: int = 1000,
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/workspace/competition/verifier")
    import eval_submission as es

    vol.reload()
    t0 = time.monotonic()
    os.environ["HF_HOME"] = "/vol/hf_cache"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    prompts = [json.loads(ln) for ln in Path(prompts_jsonl_vol_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    tpl = Path("/workspace/jinja-templates/gpt-oss/gpt-oss-harmony.jinja").read_text(encoding="utf-8")
    tok = AutoTokenizer.from_pretrained(model_path_or_id)
    tok.chat_template = tpl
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

    model = AutoModelForCausalLM.from_pretrained(
        model_path_or_id,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_4",
        device_map="cuda:0",
    )
    model.eval()

    out_p = Path(out_vol_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    total_rows = 0
    trunc_rows = 0
    with out_p.open("w", encoding="utf-8") as fh:
        for si in range(k):
            gens = es.generate_batch_fast(
                model,
                tok,
                rendered,
                batch_size=batch_size,
                prefill_chunk=prefill_chunk,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=base_seed + si,
                stop_ids=stop_ids,
            )
            for g in gens:
                p = prompts[g["prompt_idx"]]
                rec = {
                    "prompt_idx": int(p["prompt_idx"]),
                    "sample_idx": si,
                    "seed": base_seed + si,
                    "instance_id": p["instance_id"],
                    "repo": p["repo"],
                    "arm": p.get("arm", "diff_issue_first"),
                    "candidate_is_clean": bool(p["candidate_is_clean"]),
                    "candidate_patch_sha256": p.get("candidate_patch_sha256", ""),
                    "pack_sha256": p.get("pack_sha256", ""),
                    "model": model_path_or_id,
                    "ok": True,
                    "finish_reason": "length" if g["hit_max_tokens"] else "stop",
                    "truncated_length": bool(g["hit_max_tokens"]),
                    "is_truncated": bool(g["is_truncated"]),
                    "input_tokens": g["input_tokens"],
                    "output_tokens": g["output_tokens"],
                    "reasoning_content": g["analysis_text"],
                    "content": g["final_text"],
                    "raw_text": g["raw_text"],
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                total_rows += 1
                if g["is_truncated"]:
                    trunc_rows += 1
            fh.flush()
            vol.commit()

    return {
        "model": model_path_or_id,
        "out_vol_path": str(out_p),
        "n_prompts": len(prompts),
        "k": k,
        "total_rows": total_rows,
        "truncated_rows": trunc_rows,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }


@app.function(
    image=image,
    gpu="B200:1",
    cpu=8.0,
    memory=98304,
    timeout=10800,
    volumes={"/vol": vol},
)
def train_offline_grpo_b200(
    grpo_jsonl_vol_path: str,
    init_model_path: str,
    run_tag: str,
    kl_beta: float = 0.04,
    advantage_method: str = "z_norm",
    loss_type: str = "grpo",
    pg_formulation: str = "reinforce",
    min_log_prob: float = -3.0,
    initial_min_log_prob: float = 0.0,
    best_completion_emphasis: float = 0.0,
    learning_rate: float = 1e-5,
    num_train_epochs: float = 1.0,
    grad_accum: int = 8,
    max_prompt_length: int = 24576,
    max_completion_length: int = 4096,
    seed: int = 42,
) -> dict[str, Any]:
    vol.reload()
    t0 = time.monotonic()
    os.environ["HF_HOME"] = "/vol/hf_cache"
    os.environ["HF_DATASETS_CACHE"] = "/vol/hf_cache/datasets"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    harmony_tpl_path = "/workspace/jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
    local_ckpt = Path(f"/tmp/ckpt_grpo_{run_tag}")
    if local_ckpt.exists():
        shutil.rmtree(local_ckpt)

    init_mlp_line = f"initial_min_log_prob: {initial_min_log_prob}\n" if initial_min_log_prob < 0.0 else ""
    bce_line = f"best_completion_emphasis: {best_completion_emphasis}\n" if best_completion_emphasis > 1.0 else ""

    cfg_yaml = f"""
model_name_or_path: {init_model_path}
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
  - {grpo_jsonl_vol_path}
test_size: 0.05
chat_template: {harmony_tpl_path}
force_chat_template: true

advantage_method: {advantage_method}
loss_type: {loss_type}
policy_gradient_formulation: {pg_formulation}
kl_beta: {kl_beta}
min_log_prob: {min_log_prob}
{init_mlp_line}{bce_line}drop_degenerate_groups: true
use_chunked_grpo_logprobs: true

max_prompt_length: {max_prompt_length}
max_completion_length: {max_completion_length}
per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: {grad_accum}
gradient_checkpointing: true
num_train_epochs: {num_train_epochs}
learning_rate: {learning_rate}
weight_decay: 0.01
lr_scheduler_type: cosine
warmup_steps: 5
logging_steps: 1
logging_first_step: true
save_strategy: epoch
save_total_limit: 1
save_only_model: true
eval_strategy: epoch
report_to: none
remove_unused_columns: false
dataloader_drop_last: true
output_dir: {local_ckpt}
seed: {seed}
""".strip() + "\n"
    yaml_path = Path(f"/tmp/grpo_{run_tag}.yaml")
    yaml_path.write_text(cfg_yaml, encoding="utf-8")

    t_tr0 = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "/workspace/scripts/training/grpo/offline.py", str(yaml_path)],
        cwd="/workspace",
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
        check=False,
    )
    train_sec = round(time.monotonic() - t_tr0, 2)
    if proc.returncode != 0:
        raise RuntimeError(f"Halo Offline GRPO failed for {run_tag} with rc={proc.returncode}")

    src_ckpt = local_ckpt
    if not (src_ckpt / "config.json").is_file():
        subs = sorted(local_ckpt.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        if not subs:
            raise FileNotFoundError(f"No merged GRPO checkpoint found under {local_ckpt}")
        src_ckpt = subs[-1]

    vol_ckpt = Path(f"/vol/checkpoints/{run_tag}")
    if vol_ckpt.exists():
        shutil.rmtree(vol_ckpt)
    vol_ckpt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_ckpt, vol_ckpt)
    (vol_ckpt / "halo_grpo_recipe.yaml").write_text(cfg_yaml, encoding="utf-8")
    vol.commit()

    return {
        "run_tag": run_tag,
        "init_model_path": init_model_path,
        "vol_ckpt": str(vol_ckpt),
        "kl_beta": kl_beta,
        "advantage_method": advantage_method,
        "loss_type": loss_type,
        "train_sec": train_sec,
        "total_sec": round(time.monotonic() - t0, 2),
    }


@app.local_entrypoint()
def main(
    action: str = "sft",
    data_vol_path: str = "",
    run_tag: str = "",
    model_path: str = "openai/gpt-oss-20b",
    out_vol_path: str = "",
    lr: float = 5e-5,
    epochs: float = 2.0,
    kl_beta: float = 0.04,
    loss_type: str = "grpo",
    advantage_method: str = "z_norm",
    pg_formulation: str = "reinforce",
    min_log_prob: float = -3.0,
    initial_min_log_prob: float = 0.0,
    best_completion_emphasis: float = 0.0,
    k: int = 12,
) -> None:
    if action == "sft":
        res = train_sft_b200.remote(
            sft_rows_jsonl_vol_path=data_vol_path,
            run_tag=run_tag,
            base_model=model_path,
            learning_rate=lr,
            num_train_epochs=epochs,
        )
    elif action == "rollouts":
        res = generate_onpolicy_rollouts_b200.remote(
            model_path_or_id=model_path,
            prompts_jsonl_vol_path=data_vol_path,
            out_vol_path=out_vol_path,
            k=k,
        )
    elif action == "grpo":
        res = train_offline_grpo_b200.remote(
            grpo_jsonl_vol_path=data_vol_path,
            init_model_path=model_path,
            run_tag=run_tag,
            kl_beta=kl_beta,
            advantage_method=advantage_method,
            loss_type=loss_type,
            pg_formulation=pg_formulation,
            min_log_prob=min_log_prob,
            initial_min_log_prob=initial_min_log_prob,
            best_completion_emphasis=best_completion_emphasis,
            learning_rate=lr,
            num_train_epochs=epochs,
        )
    else:
        raise ValueError(f"Unknown action: {action}")
    out_local = Path.home() / ".halo_verifier_runs" / "train_logs" / f"{run_tag or action}.json"
    out_local.parent.mkdir(parents=True, exist_ok=True)
    out_local.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))

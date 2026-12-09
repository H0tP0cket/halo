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
     `chat_template: gpt-oss-harmony-verifier.jinja`, `force_chat_template: true`, `max_prompt_length: 24576`,
     `max_completion_length: 4096`, `lr: 5e-6`, `LoRA r=64 alpha=128`, `merge_expert_lora_on_save: true`.
  4. `train_dpo_b200`: Runs stock `scripts/training/preference/dpo.py` with byte-for-byte Harmony
     pre-flight verification, `reset_sinks: false`, `router_aux_loss_coef: 0.001`, `flash_attention_4`,
     `loss_type: ["sigmoid", "sft"]`, `loss_weights: [1.0, 0.5]`, `beta: 0.1`, `max_length: 24576`,
     `use_peft: true` (mixed attention+expert LoRA with EP-aware `disable_adapter()` implicit reference
     and `merge_expert_lora_on_save: true`), and `enable_efficiency_metrics: true` VRAM tracking.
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

_VERIFIER_DIR = Path(__file__).resolve().parent if modal.is_local() else Path("/workspace/competition/verifier")
if str(_VERIFIER_DIR) not in sys.path:
    sys.path.insert(0, str(_VERIFIER_DIR))

from harness.harmony_prompt import (  # noqa: E402
    CONTAINER_VERIFIER_HARMONY_TEMPLATE_PATH,
    render_verifier_prompt,
)

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VOL_NAME = "halo-verifier-vol"
DEFAULT_TRAIN_HYPERPARAMS: dict[str, tuple[float, float, int]] = {
    "sft": (5e-5, 2.0, 8),
    "grpo": (1e-5, 1.0, 8),
    "dpo": (5e-6, 2.0, 16),
}


def resolve_train_hyperparams(
    action: str,
    lr: float | None,
    epochs: float | None,
    grad_accum: int | None,
) -> tuple[float, float, int]:
    """Resolve action-specific training defaults so SFT defaults never leak into GRPO."""
    if action not in DEFAULT_TRAIN_HYPERPARAMS:
        raise ValueError(f"Unknown training action for hyperparams: {action!r}")
    default_lr, default_epochs, default_grad_accum = DEFAULT_TRAIN_HYPERPARAMS[action]
    return (
        default_lr if lr is None else float(lr),
        default_epochs if epochs is None else float(epochs),
        default_grad_accum if grad_accum is None else int(grad_accum),
    )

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

    harmony_tpl_path = CONTAINER_VERIFIER_HARMONY_TEMPLATE_PATH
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
    probe_txt = render_verifier_prompt(
        tok,
        "Output ONE pytest test.",
        "Test `add(1, 2) == 3`.",
        reasoning_effort=reasoning_effort,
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
        "learning_rate": learning_rate,
        "num_train_epochs": num_train_epochs,
        "grad_accum": grad_accum,
        "harmony_template": harmony_tpl_path,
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
    tpl = Path(CONTAINER_VERIFIER_HARMONY_TEMPLATE_PATH).read_text(encoding="utf-8")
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
        render_verifier_prompt(tok, p["system_content"], p["user_content"], reasoning_effort=reasoning_effort)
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
                    "sampling": {
                        "temperature": temperature,
                        "top_p": top_p,
                        "max_tokens": max_new_tokens,
                        "reasoning_effort": reasoning_effort,
                        "reasoning_max_tokens": None,
                    },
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

    harmony_tpl_path = CONTAINER_VERIFIER_HARMONY_TEMPLATE_PATH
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
        "learning_rate": learning_rate,
        "num_train_epochs": num_train_epochs,
        "grad_accum": grad_accum,
        "kl_beta": kl_beta,
        "advantage_method": advantage_method,
        "loss_type": loss_type,
        "pg_formulation": pg_formulation,
        "best_completion_emphasis": best_completion_emphasis,
        "min_log_prob": min_log_prob,
        "initial_min_log_prob": initial_min_log_prob,
        "max_prompt_length": max_prompt_length,
        "max_completion_length": max_completion_length,
        "harmony_template": harmony_tpl_path,
        "train_sec": train_sec,
        "total_sec": round(time.monotonic() - t0, 2),
    }


def _parse_trainer_log_dicts(lines: list[str]) -> list[dict[str, Any]]:
    """Extract HF/TRL per-step metric dicts from captured trainer stdout/run.log lines."""
    import ast
    import re

    out: list[dict[str, Any]] = []
    dict_re = re.compile(r"\{[^{}]*'loss'[^{}]*\}|\{[^{}]*'eval_loss'[^{}]*\}")
    for ln in lines:
        for m in dict_re.finditer(ln):
            raw = m.group(0)
            try:
                parsed = ast.literal_eval(raw)
            except Exception:
                continue
            if isinstance(parsed, dict):
                out.append(parsed)
    return out


@app.function(
    image=image,
    gpu="B200:1",
    cpu=8.0,
    memory=98304,
    timeout=10800,
    volumes={"/vol": vol},
)
def train_dpo_b200(
    dpo_jsonl_vol_path: str,
    run_tag: str,
    base_model: str = "openai/gpt-oss-20b",
    loss_types: list[str] | None = None,
    loss_weights: list[float] | None = None,
    beta: float = 0.1,
    learning_rate: float = 5e-6,
    num_train_epochs: float = 2.0,
    max_steps: int = -1,
    grad_accum: int = 16,
    max_length: int = 24576,
    warmup_steps: int = 5,
    router_aux_loss_coef: float = 0.001,
    lora_target_modules: list[str] | None = None,
    lora_r: int = 64,
    lora_alpha: int = 128,
    precompute_ref_log_probs: bool = False,
    save_strategy: str = "epoch",
    eval_strategy: str = "epoch",
    test_size: float = 0.05,
    reasoning_effort: str = "medium",
    seed: int = 42,
) -> dict[str, Any]:
    import math
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/workspace")
    from halo.data.pipeline.preferences import render_preference_row, tokenize_preference_row
    from halo.data.turn_markers import resolve_eos_token_ids
    from halo.model_loading.model_preparation import find_generation_config
    from halo.model_loading.tokenizer_setup import load_chat_template

    vol.reload()
    t0 = time.monotonic()
    os.environ["HF_HOME"] = "/vol/hf_cache"
    os.environ["HF_DATASETS_CACHE"] = "/vol/hf_cache/datasets"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    use_loss_types = list(loss_types or ["sigmoid", "sft"])
    use_loss_weights = [float(w) for w in (loss_weights if loss_weights is not None else [1.0, 0.5])]
    if len(use_loss_types) != len(use_loss_weights):
        raise ValueError(f"loss_types ({use_loss_types}) and loss_weights ({use_loss_weights}) length mismatch")
    use_lora_targets = list(
        lora_target_modules or ["q_proj", "k_proj", "v_proj", "o_proj", "gate_up_proj", "down_proj"]
    )
    expert_proj_names = {"gate_proj", "up_proj", "down_proj", "gate_up_proj", "experts"}
    has_expert_lora = any(t in expert_proj_names for t in use_lora_targets)

    harmony_tpl_path = CONTAINER_VERIFIER_HARMONY_TEMPLATE_PATH
    harmony_tpl_text = load_chat_template(harmony_tpl_path)

    # --- Pre-flight Harmony byte-for-byte + token-ID parity & length verification ---
    raw_rows = [
        json.loads(ln)
        for ln in Path(dpo_jsonl_vol_path).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if not raw_rows:
        raise ValueError(f"Empty DPO dataset at {dpo_jsonl_vol_path}")

    tok = AutoTokenizer.from_pretrained(base_model)
    tok.chat_template = harmony_tpl_text
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    hf_cfg = AutoConfig.from_pretrained(base_model)
    gen_cfg = find_generation_config(base_model)
    eos_ids = resolve_eos_token_ids(tok, hf_cfg, gen_cfg)

    # Pick up to 2 diverse rows (1 broken + 1 clean when available) for strict Harmony parity audit
    audit_indices: list[int] = []
    for i, r in enumerate(raw_rows):
        if not r.get("candidate_is_clean", False):
            audit_indices.append(i)
            break
    for i, r in enumerate(raw_rows):
        if r.get("candidate_is_clean", False) and i not in audit_indices:
            audit_indices.append(i)
            break
    for i in range(len(raw_rows)):
        if len(audit_indices) >= 2:
            break
        if i not in audit_indices:
            audit_indices.append(i)

    parity_checks: list[dict[str, Any]] = []
    for idx in audit_indices:
        r = raw_rows[idx]
        rendered = render_preference_row(
            {"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]},
            tok,
        )
        toked = tokenize_preference_row(
            rendered,
            tok,
            max_prompt_length=None,
            max_completion_length=None,
            truncation_mode="keep_start",
            eos_token_ids=eos_ids,
        )
        sys_txt = r["prompt"][0]["content"]
        usr_txt = r["prompt"][1]["content"]
        ch_msg = r["chosen"][0]
        eval_prompt = render_verifier_prompt(tok, sys_txt, usr_txt, reasoning_effort=reasoning_effort)
        eval_full = (
            eval_prompt
            + "<|channel|>analysis<|message|>"
            + ch_msg["thinking"]
            + "<|end|><|start|>assistant<|channel|>final<|message|>"
            + ch_msg["content"]
            + "<|return|>"
        )
        dpo_full = rendered["prompt"] + rendered["chosen"]
        eval_ids = tok(eval_full, add_special_tokens=False)["input_ids"]
        dpo_ids = toked["prompt_input_ids"] + toked["chosen_input_ids"]

        if dpo_full != eval_full:
            raise AssertionError(f"DPO Harmony string parity FAILED on row {idx}")
        if dpo_ids != eval_ids:
            raise AssertionError(f"DPO Harmony token-ID parity FAILED on row {idx}")
        if "Current date: 2026-12-08\n\n" not in rendered["prompt"]:
            raise AssertionError("Pinned Current date: 2026-12-08 missing from rendered DPO prompt")
        if f"Reasoning: {reasoning_effort}\n\n" not in rendered["prompt"]:
            raise AssertionError(f"Reasoning: {reasoning_effort} missing from rendered DPO prompt")
        if "commentary channel: 'functions'" in rendered["prompt"]:
            raise AssertionError("Unexpected tool commentary-channel line in rendered DPO prompt")
        # Verify single terminator (no double EOS) and no double BOS
        ch_ids = toked["chosen_input_ids"]
        rj_ids = toked["rejected_input_ids"]
        if ch_ids[-1] not in eos_ids or (len(ch_ids) >= 2 and ch_ids[-2] in eos_ids):
            raise AssertionError(f"Unexpected EOS tail on chosen_ids: {ch_ids[-4:]}")
        if rj_ids[-1] not in eos_ids or (len(rj_ids) >= 2 and rj_ids[-2] in eos_ids):
            raise AssertionError(f"Unexpected EOS tail on rejected_ids: {rj_ids[-4:]}")

        parity_checks.append({
            "row_idx": idx,
            "prompt_idx": r.get("prompt_idx"),
            "slice": r.get("slice"),
            "string_exact_match": True,
            "token_ids_exact_match": True,
            "prompt_tokens": len(toked["prompt_input_ids"]),
            "chosen_tokens": len(ch_ids),
            "rejected_tokens": len(rj_ids),
            "chosen_head_decoded": tok.decode(ch_ids[:12], skip_special_tokens=False),
            "chosen_tail_decoded": tok.decode(ch_ids[-8:], skip_special_tokens=False),
        })

    # Exact tokenizer length scan across ALL rows
    exact_prompt_lens: list[int] = []
    exact_chosen_lens: list[int] = []
    exact_rejected_lens: list[int] = []
    exact_total_lens: list[int] = []
    for r in raw_rows:
        rendered = render_preference_row(
            {"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]},
            tok,
        )
        toked = tokenize_preference_row(
            rendered,
            tok,
            max_prompt_length=None,
            max_completion_length=None,
            truncation_mode="keep_start",
            eos_token_ids=eos_ids,
        )
        pl = len(toked["prompt_input_ids"])
        cl = len(toked["chosen_input_ids"])
        rl = len(toked["rejected_input_ids"])
        exact_prompt_lens.append(pl)
        exact_chosen_lens.append(cl)
        exact_rejected_lens.append(rl)
        exact_total_lens.append(pl + max(cl, rl))

    exact_over_max = sum(1 for x in exact_total_lens if x > max_length)
    exact_prompt_ge_max = sum(1 for x in exact_prompt_lens if x >= max_length)
    print(
        f"[DPO PREFLIGHT {run_tag}] rows={len(raw_rows)} | harmony_parity=PASS ({len(parity_checks)} rows) | "
        f"exact_max_prompt={max(exact_prompt_lens)} exact_max_chosen={max(exact_chosen_lens)} "
        f"exact_max_rejected={max(exact_rejected_lens)} exact_max_total={max(exact_total_lens)} | "
        f"over_max_length({max_length})={exact_over_max} prompt_ge_max={exact_prompt_ge_max}",
        flush=True,
    )
    if exact_prompt_ge_max > 0:
        raise RuntimeError(f"{exact_prompt_ge_max} rows have prompt_tokens >= max_length={max_length}")

    # Free tokenizer objects before spawning dpo.py subprocess
    del tok

    local_ckpt = Path(f"/tmp/ckpt_dpo_{run_tag}")
    if local_ckpt.exists():
        shutil.rmtree(local_ckpt)

    lora_targets_yaml = "\n".join(f"  - {m}" for m in use_lora_targets)
    loss_types_yaml = "\n".join(f"  - {lt}" for lt in use_loss_types)
    loss_weights_yaml = "\n".join(f"  - {lw}" for lw in use_loss_weights)
    merge_line = "merge_expert_lora_on_save: true\n" if has_expert_lora else ""
    test_size_line = f"test_size: {test_size}\n" if (eval_strategy != "no" and test_size > 0.0) else ""
    max_steps_line = f"max_steps: {max_steps}\n" if max_steps > 0 else ""
    save_extras = "save_total_limit: 1\nsave_only_model: true\n" if save_strategy != "no" else ""

    cfg_yaml = f"""
model_name_or_path: {base_model}
model_init_kwargs:
  router_aux_loss_coef: {router_aux_loss_coef}
reset_sinks: false
attn_implementation: flash_attention_4
moe_balancing: auto

use_peft: true
lora_r: {lora_r}
lora_alpha: {lora_alpha}
lora_dropout: 0.0
lora_target_modules:
{lora_targets_yaml}
{merge_line}
dataset:
  - {dpo_jsonl_vol_path}
{test_size_line}chat_template: {harmony_tpl_path}
force_chat_template: true
generate_eval_examples: false

beta: {beta}
loss_type:
{loss_types_yaml}
loss_weights:
{loss_weights_yaml}
precompute_ref_log_probs: {"true" if precompute_ref_log_probs else "false"}

max_length: {max_length}
per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: {grad_accum}
gradient_checkpointing: true
enable_efficiency_metrics: true
num_train_epochs: {num_train_epochs}
{max_steps_line}learning_rate: {learning_rate}
weight_decay: 0.01
lr_scheduler_type: cosine
warmup_steps: {warmup_steps}
logging_steps: 1
logging_first_step: true
save_strategy: {save_strategy}
{save_extras}eval_strategy: {eval_strategy}
report_to: none
dataloader_num_workers: 2
output_dir: {local_ckpt}
seed: {seed}
""".strip() + "\n"

    yaml_path = Path(f"/tmp/dpo_{run_tag}.yaml")
    yaml_path.write_text(cfg_yaml, encoding="utf-8")

    t_tr0 = time.monotonic()
    captured_lines: list[str] = []
    proc = subprocess.Popen(
        [sys.executable, "/workspace/scripts/training/preference/dpo.py", str(yaml_path)],
        cwd="/workspace",
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for ln in proc.stdout:
        sys.stdout.write(ln)
        sys.stdout.flush()
        captured_lines.append(ln.rstrip("\n"))
    rc = proc.wait()
    train_sec = round(time.monotonic() - t_tr0, 2)

    run_log_path = local_ckpt / "log" / "run.log"
    if run_log_path.is_file():
        log_lines = run_log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    else:
        log_lines = captured_lines

    step_logs = _parse_trainer_log_dicts(captured_lines + log_lines)
    # Deduplicate consecutive identical step logs (stdout + run.log)
    dedup_logs: list[dict[str, Any]] = []
    seen_log_keys: set[tuple[Any, ...]] = set()
    for d in step_logs:
        k = (d.get("epoch"), d.get("loss"), d.get("eval_loss"), d.get("rewards/margins"))
        if k not in seen_log_keys:
            seen_log_keys.add(k)
            dedup_logs.append(d)

    train_step_logs = [d for d in dedup_logs if "loss" in d]
    eval_step_logs = [d for d in dedup_logs if "eval_loss" in d]

    peak_mem_vals = [
        float(v)
        for d in dedup_logs
        for key in ("training_peak_allocated_gb", "peak_allocated_gb")
        if (v := d.get(key)) is not None
    ]
    max_peak_vram_gb = round(max(peak_mem_vals), 2) if peak_mem_vals else None

    required_finite_keys = ("loss", "logps/chosen", "logps/rejected", "rewards/margins", "rewards/accuracies")
    non_finite_issues: list[str] = []
    for idx, d in enumerate(train_step_logs):
        for rk in required_finite_keys:
            if rk in d:
                val = d[rk]
                try:
                    fval = float(val)
                except (TypeError, ValueError):
                    fval = float("nan")
                if not math.isfinite(fval):
                    non_finite_issues.append(f"step_log[{idx}].{rk}={val!r}")

    drop_log_lines = [
        ln.strip()
        for ln in (captured_lines + log_lines)
        if any(tok in ln.lower() for tok in ("filtered out", "dropped", "keep_start cut", "empty or blank"))
        and "halo.entrypoints.data_setup" not in ln
        and len(ln) < 500
    ]
    # Deduplicate drop log lines while preserving order
    drop_log_lines = list(dict.fromkeys(drop_log_lines))

    if rc != 0:
        tail = "\n".join(captured_lines[-80:])
        raise RuntimeError(
            f"Halo DPO failed for {run_tag} with rc={rc} (train_sec={train_sec}, peak_vram_gb={max_peak_vram_gb})\n"
            f"--- TAIL ---\n{tail}"
        )

    vol_ckpt_str = ""
    reload_sample = ""
    reload_has_analysis = False
    reload_has_final = False

    if save_strategy != "no":
        src_ckpt = local_ckpt
        if not (src_ckpt / "config.json").is_file():
            subs = sorted(local_ckpt.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
            if not subs:
                raise FileNotFoundError(f"No merged DPO checkpoint found under {local_ckpt}")
            src_ckpt = subs[-1]

        # Reload sanity check on merged BF16 checkpoint confirming clean Harmony analysis + final output
        tok_check = AutoTokenizer.from_pretrained(str(src_ckpt))
        tok_check.chat_template = harmony_tpl_text
        if tok_check.pad_token_id is None:
            tok_check.pad_token = tok_check.eos_token
        m_check = AutoModelForCausalLM.from_pretrained(
            str(src_ckpt),
            dtype=torch.bfloat16,
            attn_implementation="flash_attention_4",
            device_map="cuda:0",
        )
        m_check.eval()
        probe_txt = render_verifier_prompt(
            tok_check,
            "You are a Python pytest expert. Output ONE concise pytest test function inside a ```python``` fence.",
            "Write a short pytest test checking that `add(1, 2) == 3` where `def add(a, b): return a + b`.",
            reasoning_effort=reasoning_effort,
        )
        enc = tok_check(probe_txt, return_tensors="pt", add_special_tokens=False).to("cuda:0")
        stop_ids = [tid for tid in (tok_check.eos_token_id, tok_check.convert_tokens_to_ids("<|return|>")) if isinstance(tid, int) and tid >= 0]
        with torch.inference_mode():
            g = m_check.generate(
                **enc,
                max_new_tokens=384,
                do_sample=False,
                eos_token_id=stop_ids,
                pad_token_id=tok_check.pad_token_id,
            )
        reload_sample = tok_check.decode(g[0][enc["input_ids"].shape[1] :], skip_special_tokens=False)
        reload_has_analysis = "<|channel|>analysis<|message|>" in reload_sample
        reload_has_final = "<|channel|>final<|message|>" in reload_sample
        print(
            f"[DPO RELOAD SANITY {run_tag}] has_analysis={reload_has_analysis} has_final={reload_has_final} "
            f"sample={reload_sample[:400]!r}",
            flush=True,
        )
        del m_check, tok_check
        torch.cuda.empty_cache()

        vol_ckpt = Path(f"/vol/checkpoints/{run_tag}")
        if vol_ckpt.exists():
            shutil.rmtree(vol_ckpt)
        vol_ckpt.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_ckpt, vol_ckpt)
        (vol_ckpt / "halo_dpo_recipe.yaml").write_text(cfg_yaml, encoding="utf-8")
        vol.commit()
        vol_ckpt_str = str(vol_ckpt)

    return {
        "run_tag": run_tag,
        "base_model": base_model,
        "vol_ckpt": vol_ckpt_str,
        "dpo_jsonl_vol_path": dpo_jsonl_vol_path,
        "loss_types": use_loss_types,
        "loss_weights": use_loss_weights,
        "beta": beta,
        "learning_rate": learning_rate,
        "num_train_epochs": num_train_epochs,
        "max_steps": max_steps,
        "grad_accum": grad_accum,
        "max_length": max_length,
        "router_aux_loss_coef": router_aux_loss_coef,
        "lora_target_modules": use_lora_targets,
        "has_expert_lora": has_expert_lora,
        "precompute_ref_log_probs": precompute_ref_log_probs,
        "save_strategy": save_strategy,
        "eval_strategy": eval_strategy,
        "harmony_template": harmony_tpl_path,
        "preflight": {
            "total_rows": len(raw_rows),
            "exact_max_prompt_tokens": max(exact_prompt_lens),
            "exact_max_chosen_tokens": max(exact_chosen_lens),
            "exact_max_rejected_tokens": max(exact_rejected_lens),
            "exact_max_total_tokens": max(exact_total_lens),
            "exact_rows_over_max_length": exact_over_max,
            "exact_rows_prompt_ge_max_length": exact_prompt_ge_max,
            "parity_checks": parity_checks,
        },
        "max_peak_vram_gb": max_peak_vram_gb,
        "all_metrics_finite": len(non_finite_issues) == 0 and len(train_step_logs) > 0,
        "non_finite_issues": non_finite_issues,
        "drop_log_lines": drop_log_lines,
        "num_train_step_logs": len(train_step_logs),
        "train_step_logs": train_step_logs,
        "eval_step_logs": eval_step_logs,
        "reload_has_analysis": reload_has_analysis,
        "reload_has_final": reload_has_final,
        "reload_sample": reload_sample[:500],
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
    lr: float | None = None,
    epochs: float | None = None,
    grad_accum: int | None = None,
    kl_beta: float = 0.04,
    loss_type: str = "grpo",
    advantage_method: str = "z_norm",
    pg_formulation: str = "reinforce",
    min_log_prob: float = -3.0,
    initial_min_log_prob: float = 0.0,
    best_completion_emphasis: float = 0.0,
    k: int = 12,
    dpo_beta: float = 0.1,
    dpo_loss_types: str = "sigmoid,sft",
    dpo_loss_weights: str = "1.0,0.5",
    dpo_max_length: int = 24576,
    dpo_max_steps: int = -1,
    dpo_warmup_steps: int = 5,
    dpo_router_aux_loss_coef: float = 0.001,
    dpo_lora_targets: str = "q_proj,k_proj,v_proj,o_proj,gate_up_proj,down_proj",
    dpo_precompute_ref: bool = False,
    dpo_save_strategy: str = "epoch",
    dpo_eval_strategy: str = "epoch",
    dpo_test_size: float = 0.05,
) -> None:
    if action == "sft":
        resolved_lr, resolved_epochs, resolved_grad_accum = resolve_train_hyperparams(
            action, lr, epochs, grad_accum
        )
        res = train_sft_b200.remote(
            sft_rows_jsonl_vol_path=data_vol_path,
            run_tag=run_tag,
            base_model=model_path,
            learning_rate=resolved_lr,
            num_train_epochs=resolved_epochs,
            grad_accum=resolved_grad_accum,
        )
    elif action == "rollouts":
        res = generate_onpolicy_rollouts_b200.remote(
            model_path_or_id=model_path,
            prompts_jsonl_vol_path=data_vol_path,
            out_vol_path=out_vol_path,
            k=k,
        )
    elif action == "grpo":
        resolved_lr, resolved_epochs, resolved_grad_accum = resolve_train_hyperparams(
            action, lr, epochs, grad_accum
        )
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
            learning_rate=resolved_lr,
            num_train_epochs=resolved_epochs,
            grad_accum=resolved_grad_accum,
        )
    elif action == "dpo":
        resolved_lr, resolved_epochs, resolved_grad_accum = resolve_train_hyperparams(
            action, lr, epochs, grad_accum
        )
        parsed_loss_types = [x.strip() for x in dpo_loss_types.split(",") if x.strip()]
        parsed_loss_weights = [float(x.strip()) for x in dpo_loss_weights.split(",") if x.strip()]
        parsed_lora_targets = [x.strip() for x in dpo_lora_targets.split(",") if x.strip()]
        res = train_dpo_b200.remote(
            dpo_jsonl_vol_path=data_vol_path,
            run_tag=run_tag,
            base_model=model_path,
            loss_types=parsed_loss_types,
            loss_weights=parsed_loss_weights,
            beta=dpo_beta,
            learning_rate=resolved_lr,
            num_train_epochs=resolved_epochs,
            max_steps=dpo_max_steps,
            grad_accum=resolved_grad_accum,
            max_length=dpo_max_length,
            warmup_steps=dpo_warmup_steps,
            router_aux_loss_coef=dpo_router_aux_loss_coef,
            lora_target_modules=parsed_lora_targets,
            precompute_ref_log_probs=dpo_precompute_ref,
            save_strategy=dpo_save_strategy,
            eval_strategy=dpo_eval_strategy,
            test_size=dpo_test_size,
        )
    else:
        raise ValueError(f"Unknown action: {action}")
    out_local = Path.home() / ".halo_verifier_runs" / "train_logs" / f"{run_tag or action}.json"
    out_local.parent.mkdir(parents=True, exist_ok=True)
    out_local.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))

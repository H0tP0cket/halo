"""HF Jobs 1x H200 (`halo:hopper-1.3.0`) Launcher & In-Container Runner for Offline GRPO and Self-Distillation.

Designed for `$149` HF prepaid credits + private HF Bucket `sidsri06/halo-runs` + private HF Model Hub export
so Modal 1x H200 vLLM can pull merged BF16 checkpoints (`use_cache: true`) directly at datacenter speed.

Modes:
  - `launch-grpo`: Uploads GRPO JSONL + verifier Harmony template + this script to HF Bucket, launches detached
    `h200` HF Job running `scripts/training/grpo/offline.py` with strict repo-disjoint internal eval split,
    `flex_attention` + `reset_sinks: false` + `moe_balancing: none` + `31.85M` attn-only LoRA (`r=64, alpha=128`),
    `prob_weighted` + `kl_beta=0.04` + `z_norm` + `loss_type=grpo`, patches `use_cache=True`, and uploads
    the merged BF16 model to `sidsri06/<hub_repo_name>`.
  - `launch-self-distill`: Same repo-disjoint split & Hopper H200 settings for `scripts/training/distillation/self_distill.py`,
    toggling ONLY `sdpg_beta_base` (`0.0` vs nonzero) with `reference_kl_coef` fixed, saving & exporting checkpoints
    at `0.25 / 0.5 / 1.0` epochs.
  - `_incontainer-grpo` / `_incontainer-self-distill`: Internal container entrypoints invoked inside the HF Job.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any


HALO_HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
BUCKET_ID = "sidsri06/halo-runs"


def _ensure_use_cache_true(ckpt_dir: Path) -> list[str]:
    updated: list[str] = []
    for fname in ("config.json", "generation_config.json"):
        fp = ckpt_dir / fname
        if not fp.is_file():
            continue
        data = json.loads(fp.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            continue
        changed = False
        if data.get("use_cache") is not True:
            data["use_cache"] = True
            changed = True
        tc = data.get("text_config")
        if isinstance(tc, dict) and "use_cache" in tc and tc.get("use_cache") is not True:
            tc["use_cache"] = True
            changed = True
        if changed:
            fp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            updated.append(fname)
    if updated:
        print(f"[USE_CACHE FIX] Set use_cache=True in {ckpt_dir}: {', '.join(updated)}", flush=True)
    return updated


def _repo_disjoint_split(rows: list[dict[str, Any]], *, eval_frac: float = 0.05, seed: int = 42) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        rk = str(r.get("repo") or r.get("task_id") or r.get("instance_id") or "").strip().lower()
        by_repo[rk].append(r)
    repos = sorted(by_repo)
    rng = random.Random(seed)
    rng.shuffle(repos)
    n_eval = max(1, int(round(len(repos) * eval_frac))) if len(repos) >= 2 else 0
    eval_repos = set(repos[:n_eval])
    train_rows = [r for rk in repos[n_eval:] for r in by_repo[rk]]
    eval_rows = [r for rk in repos[:n_eval] for r in by_repo[rk]]
    rng.shuffle(train_rows)
    assert not ({str(r.get("repo", "")).lower() for r in train_rows} & {str(r.get("repo", "")).lower() for r in eval_rows}), (
        "Repo overlap detected in internal eval split!"
    )
    print(
        f"[SPLIT] repo-disjoint train={len(train_rows)} ({len(repos)-n_eval} repos) | "
        f"eval={len(eval_rows)} ({n_eval} repos)",
        flush=True,
    )
    return train_rows, eval_rows


def _lora_modules_yaml(lora_scope: str) -> tuple[str, bool]:
    if lora_scope == "attn_only":
        mods = ["q_proj", "k_proj", "v_proj", "o_proj"]
        has_exp = False
    elif lora_scope == "all_linear":
        mods = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_up_proj", "down_proj"]
        has_exp = True
    else:
        raise ValueError(f"Unsupported lora_scope={lora_scope!r}")
    return "lora_target_modules:\n" + "\n".join(f"  - {m}" for m in mods), has_exp


def _maybe_merge_peft_to_bf16(src_ckpt: Path, base_model_id: str, out_dir: Path) -> Path:
    """If Halo saved a PEFT adapter (adapter_config.json without config.json), merge into full BF16 + use_cache=True."""
    if (src_ckpt / "config.json").is_file() or not (src_ckpt / "adapter_config.json").is_file():
        return src_ckpt
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[MERGE PEFT] Merging adapter {src_ckpt} onto {base_model_id} -> {out_dir}...", flush=True)
    t0 = time.monotonic()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    peft_m = PeftModel.from_pretrained(base, str(src_ckpt))
    merged = peft_m.merge_and_unload()
    merged.config.use_cache = True
    if getattr(merged, "generation_config", None) is not None:
        merged.generation_config.use_cache = True
    merged.save_pretrained(str(out_dir), safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(str(src_ckpt) if (src_ckpt / "tokenizer_config.json").is_file() else base_model_id)
    tok.save_pretrained(str(out_dir))
    for extra in ("chat_template.jinja", "halo_recipe.yaml", "trainer_state.json", "training_provenance.json"):
        if (src_ckpt / extra).is_file() and not (out_dir / extra).is_file():
            shutil.copy2(src_ckpt / extra, out_dir / extra)
    _ensure_use_cache_true(out_dir)
    print(f"[MERGE PEFT] Done -> {out_dir} in {time.monotonic() - t0:.1f}s", flush=True)
    return out_dir


def _upload_ckpt_to_hub(ckpt_dir: Path, hub_repo_id: str) -> None:
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN missing inside container for Hub checkpoint upload")
    api = HfApi(token=token)
    api.create_repo(repo_id=hub_repo_id, repo_type="model", private=True, exist_ok=True)
    print(f"[HUB UPLOAD] Uploading {ckpt_dir} -> {hub_repo_id} (private)...", flush=True)
    t0 = time.monotonic()
    api.upload_folder(
        folder_path=str(ckpt_dir),
        repo_id=hub_repo_id,
        repo_type="model",
        ignore_patterns=["optimizer.pt", "scheduler.pt", "rng_state*.pth", "*.bin.tmp"],
    )
    print(f"[HUB UPLOAD] Done -> {hub_repo_id} in {time.monotonic() - t0:.1f}s", flush=True)


def _save_adapter_to_bucket(src_ckpt: Path, bucket_dst: Path, parent_chain: list[str] | None = None) -> None:
    if bucket_dst.exists():
        shutil.rmtree(bucket_dst)
    bucket_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        src_ckpt,
        bucket_dst,
        ignore=shutil.ignore_patterns("optimizer.pt", "scheduler.pt", "rng_state*.pth", "*.bin.tmp"),
    )
    if parent_chain:
        (bucket_dst / "parent_adapter_chain.json").write_text(json.dumps(parent_chain, indent=2) + "\n", encoding="utf-8")
    print(f"[BUCKET SAVE] Saved adapter ({sum(f.stat().st_size for f in bucket_dst.rglob('*') if f.is_file())/1e6:.1f} MB) -> {bucket_dst}", flush=True)


def _resolve_init_model(init_model: str, init_adapter: str, run_tag: str) -> tuple[str, list[str]]:
    if not init_adapter:
        return init_model, []
    ad_p = Path(init_adapter)
    parent_chain: list[str] = []
    if (ad_p / "parent_adapter_chain.json").is_file():
        parent_chain = list(json.loads((ad_p / "parent_adapter_chain.json").read_text(encoding="utf-8")))
    parent_chain.append(init_adapter)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from peft_merge_fast import materialize_model_if_adapter

    merged_dir, did = materialize_model_if_adapter(init_adapter, f"init_{run_tag}", work_root=Path("/tmp/peft_init"))
    assert did, f"--init-adapter {init_adapter} did not resolve as a PEFT adapter!"
    return merged_dir, parent_chain


def _prepare_splits(args, data_path: Path, mode: str):
    with data_path.open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    if args.legacy_reproduction:
        if any("rollout_refs" in row or isinstance(row.get("prompt"), dict) for row in rows):
            raise ValueError("Legacy reproduction only accepts historical text groups")
        return _repo_disjoint_split(rows, eval_frac=args.eval_frac, seed=args.seed)

    if __package__:
        from .fixed_split import apply_manifest, load_manifest
    else:
        from fixed_split import apply_manifest, load_manifest

    manifest = load_manifest(args.split_manifest)
    if mode == "grpo":
        for row in rows:
            refs = row.get("rollout_refs") or []
            if not refs or not (len(refs) == len(row["completions"]) == len(row["rewards"])) or any(
                not digest for _, digest in refs
            ):
                raise ValueError("Expected verified sampled references aligned with rewards")
            for record, limit in [(row["prompt"], args.max_prompt_length)] + [
                (c, args.max_completion_length) for c in row["completions"]
            ]:
                if not isinstance(record, dict) or set(record) != {"sampled_token_ids"}:
                    raise ValueError("Run sampled_groups.py on captured GRPO rollouts before training")
                ids = record["sampled_token_ids"]
                if not ids or (limit and limit > 0 and len(ids) > limit) or any(type(i) is not int or i < 0 for i in ids):
                    raise ValueError("Empty, invalid or oversized sampled token sequence")
    else:
        if not args.admission_summary:
            raise ValueError("Provide --admission-summary from the verified self-distillation build")
        meta = json.loads(Path(args.admission_summary).read_text())
        if meta.get("admission") != "verified" or meta.get("dataset_sha256") != hashlib.sha256(data_path.read_bytes()).hexdigest():
            raise ValueError("Self-distillation summary does not verify this dataset")
    return apply_manifest(rows, manifest, seed=args.seed)


_HALO_GRPO_OVERLAYS: tuple[tuple[str, str], ...] = (
    ("prompt_completion.py", "halo/data/pipeline/prompt_completion.py"),
    ("grpo_offline.py", "halo/configs/grpo_offline.py"),
    ("group_sampler.py", "halo/trainers/grpo/offline/group_sampler.py"),
    ("group_rows.py", "halo/trainers/grpo/offline/group_rows.py"),
    ("offline_grpo.py", "halo/data/collators/offline_grpo.py"),
    ("trainer.py", "halo/trainers/grpo/offline/trainer.py"),
)


def _sampled_bootstrap(job_dir: Path, workspace: Path) -> str:
    """Use the uploaded Halo GRPO overlays in an isolated copy of the image package."""
    root = Path(tempfile.mkdtemp(prefix="halo-sampled-"))
    shutil.copytree(workspace / "halo", root / "halo", ignore=shutil.ignore_patterns("__pycache__"))
    for bundle_name, rel_dst in _HALO_GRPO_OVERLAYS:
        src = job_dir / bundle_name
        if src.is_file():
            shutil.copyfile(src, root / rel_dst)
    return (
        f"sys.path.insert(0, {str(root)!r}); "
        "from halo.data.pipeline.prompt_completion import _sampled_ids; "
    )


def _training_inputs(args: argparse.Namespace, parent_chain: list[str]) -> dict[str, Any]:
    """Record the ordered adapter inputs and split recipe before training starts."""

    def sha256(path: Path) -> str:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    job_dir = Path(args.job_dir)
    return {
        "init_adapter": args.init_adapter,
        "parent_adapter_chain": [
            {
                "path": parent,
                "config_sha256": sha256(Path(parent) / "adapter_config.json"),
                "weights_sha256": sha256(Path(parent) / "adapter_model.safetensors"),
            }
            for parent in parent_chain
        ],
        "seed": args.seed,
        "eval_frac": None if getattr(args, "split_manifest", None) else args.eval_frac,
        "split_manifest_sha256": sha256(Path(args.split_manifest)) if getattr(args, "split_manifest", None) else None,
        "dataset_sha256": sha256(job_dir / "dataset.jsonl"),
        "template_sha256": sha256(job_dir / "gpt-oss-harmony-verifier.jinja"),
    }


def _row_final_weight(row: dict[str, Any], weight: float, scope: str) -> float:
    if weight <= 1.0:
        return 1.0
    if scope == "all":
        return float(weight)
    if scope == "broken":
        return float(weight) if not bool(row.get("candidate_is_clean")) else 1.0
    return float(weight) if row.get("group_tag") == "pure_catch_vs_valid_miss" else 1.0


def _z_norm_ddof1(rewards: list[float]) -> list[float]:
    n = len(rewards)
    if n < 2:
        return [0.0] * n
    mean = sum(rewards) / n
    var = sum((x - mean) ** 2 for x in rewards) / (n - 1)
    std = var ** 0.5
    return [(x - mean) / (std + 1e-4) for x in rewards]


def _compute_detection_adv_adjustments(
    rows: list[dict[str, Any]],
    bonus: float,
    advantage_method: str,
) -> tuple[list[list[float]], float, int]:
    """Compute zero-sum post-z_norm detection offsets on broken catch-vs-valid-miss groups
    and a global scale factor preserving exact mean(|adv|/group_size) across the split."""
    if bonus <= 0.0:
        return [[0.0] * len(r["rewards"]) for r in rows], 1.0, 0
    if advantage_method != "z_norm":
        raise ValueError(f"--detection-adv-bonus requires advantage_method='z_norm', got {advantage_method!r}")
    offsets_list: list[list[float]] = []
    orig_mass = 0.0
    new_mass = 0.0
    matched = 0
    for r in rows:
        rewards = [float(x) for x in r["rewards"]]
        outcomes = r.get("outcomes") or [""] * len(rewards)
        if len(outcomes) != len(rewards):
            raise ValueError(f"Row {r.get('instance_id')} has {len(outcomes)} outcomes for {len(rewards)} rewards")
        base_adv = _z_norm_ddof1(rewards)
        offs = [0.0] * len(rewards)
        if not bool(r.get("candidate_is_clean")):
            c_idx = [i for i, (o, rw) in enumerate(zip(outcomes, rewards, strict=True)) if o == "VALID_CATCH" and rw > 0]
            vm_idx = [i for i, (o, rw) in enumerate(zip(outcomes, rewards, strict=True)) if o == "VALID_MISS" and rw < 0]
            if c_idx and vm_idx:
                pos_mass = sum(a for a in base_adv if a > 0)
                for i in c_idx:
                    offs[i] = bonus * (pos_mass / len(c_idx))
                for i in vm_idx:
                    offs[i] = -bonus * (pos_mass / len(vm_idx))
                matched += 1
        k = max(1, len(rewards))
        orig_mass += sum(abs(a) for a in base_adv) / k
        new_mass += sum(abs(a + o) for a, o in zip(base_adv, offs, strict=True)) / k
        offsets_list.append(offs)
    scale = (orig_mass / new_mass) if new_mass > 0 else 1.0
    return offsets_list, float(scale), matched


def _run_incontainer_grpo(args: argparse.Namespace) -> None:
    from datasets import Dataset, DatasetDict

    t0 = time.monotonic()
    job_dir = Path(args.job_dir)
    data_path = job_dir / "dataset.jsonl"
    tpl_path = job_dir / "gpt-oss-harmony-verifier.jinja"
    train_rows, eval_rows = _prepare_splits(args, data_path, "grpo")
    eff_init_model, parent_chain = _resolve_init_model(args.init_model, args.init_adapter, args.run_tag)
    training_inputs = _training_inputs(args, parent_chain)

    # Keep only columns Halo offline GRPO expects to avoid mixed-type arrow schema surprises
    keep_cols = ("prompt", "completions", "rewards")
    use_final_weight = float(args.final_channel_weight) > 1.0
    det_bonus = float(getattr(args, "detection_adv_bonus", 0.0))
    if det_bonus < 0.0:
        raise ValueError(f"--detection-adv-bonus must be >= 0.0, got {det_bonus}")
    tr_offsets, det_adv_scale, det_bonus_groups = _compute_detection_adv_adjustments(
        train_rows, det_bonus, str(args.advantage_method)
    )
    if det_bonus > 0.0 and det_bonus_groups == 0:
        raise ValueError(
            f"--detection-adv-bonus={det_bonus} matched 0 train groups; check outcomes / candidate_is_clean metadata."
        )
    tr_clean = []
    weighted_train_groups = 0
    for r, offs in zip(train_rows, tr_offsets, strict=True):
        item = {k: r[k] for k in keep_cols}
        if use_final_weight:
            fw = _row_final_weight(r, float(args.final_channel_weight), str(args.final_weight_scope))
            item["final_weight"] = fw
            if fw > 1.0:
                weighted_train_groups += 1
        if det_bonus > 0.0:
            item["advantage_offsets"] = offs
            item["advantage_scale"] = det_adv_scale
        tr_clean.append(item)
    if use_final_weight and weighted_train_groups == 0:
        raise ValueError(
            f"--final-channel-weight={args.final_channel_weight} (scope={args.final_weight_scope}) matched 0 train groups; "
            "check group_tag / candidate_is_clean metadata before training."
        )
    ev_clean = []
    for r in eval_rows:
        item = {k: r[k] for k in keep_cols}
        if use_final_weight:
            item["final_weight"] = _row_final_weight(r, float(args.final_channel_weight), str(args.final_weight_scope))
        if det_bonus > 0.0:
            item["advantage_offsets"] = [0.0] * len(r["rewards"])
            item["advantage_scale"] = 1.0
        ev_clean.append(item)
    ds_dir = Path("/tmp/ds_grpo_repo_split")
    if ds_dir.exists():
        shutil.rmtree(ds_dir)
    DatasetDict({"train": Dataset.from_list(tr_clean), "test": Dataset.from_list(ev_clean)}).save_to_disk(str(ds_dir))

    local_ckpt = Path(f"/tmp/ckpt_{args.run_tag}")
    if local_ckpt.exists():
        shutil.rmtree(local_ckpt)

    n_train_comps = sum(len(r["completions"]) for r in train_rows)
    steps_per_ep = max(1, n_train_comps // max(1, int(args.grad_accum)))
    total_est_steps = max(1, int(round(steps_per_ep * float(args.epochs))))
    if args.save_quarters:
        save_steps = max(1, total_est_steps // 4)
        save_cfg = f"save_strategy: steps\nsave_steps: {save_steps}\nsave_total_limit: 4"
    else:
        save_steps = None
        save_cfg = "save_strategy: epoch\nsave_total_limit: 1"

    lora_yaml, has_exp = _lora_modules_yaml(args.lora_scope)
    merge_exp_line = "merge_expert_lora_on_save: true\n" if has_exp else ""
    cfg_yaml = f"""
model_name_or_path: {eff_init_model}
reset_sinks: false
attn_implementation: flex_attention
moe_balancing: none

use_peft: true
lora_r: {args.lora_r}
lora_alpha: {args.lora_alpha}
lora_dropout: 0.0
{lora_yaml}
{merge_exp_line}

dataset:
  - {ds_dir}
chat_template: {tpl_path}
force_chat_template: true

{"" if args.legacy_reproduction else "generate_eval_examples: false"}
advantage_method: {args.advantage_method}
loss_type: {args.loss_type}
policy_gradient_formulation: {args.pg_formulation}
kl_beta: {args.kl_beta}
min_log_prob: {args.min_log_prob}
drop_degenerate_groups: true
use_chunked_grpo_logprobs: true
group_paired: {"true" if args.group_paired else "false"}
final_channel_weight: {args.final_channel_weight}

max_prompt_length: {args.max_prompt_length}
max_completion_length: {args.max_completion_length}
per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: {args.grad_accum}
gradient_checkpointing: true
num_train_epochs: {args.epochs}
learning_rate: {args.lr}
weight_decay: 0.01
lr_scheduler_type: cosine
warmup_steps: {args.warmup_steps}
logging_steps: 1
logging_first_step: true
{save_cfg}
save_only_model: true
eval_strategy: epoch
report_to: none
remove_unused_columns: false
dataloader_drop_last: true
output_dir: {local_ckpt}
seed: {args.seed}
""".strip() + "\n"

    yaml_path = Path("/tmp/run_grpo.yaml")
    yaml_path.write_text(cfg_yaml, encoding="utf-8")
    (job_dir / "halo_recipe.yaml").write_text(cfg_yaml, encoding="utf-8")

    t_tr0 = time.monotonic()
    log_path = job_dir / "train.log"
    entry = "/workspace/scripts/training/grpo/offline.py"
    overlay = ""
    if not args.legacy_reproduction:
        entry = str(job_dir / "offline.py")
        overlay = _sampled_bootstrap(job_dir, Path("/workspace"))
        for name in ("offline.py", *(b for b, _ in _HALO_GRPO_OVERLAYS)):
            fp = job_dir / name
            if fp.is_file():
                training_inputs[name + "_sha256"] = hashlib.sha256(fp.read_bytes()).hexdigest()
    bootstrap_code = (
        "import sys, runpy, torch._dynamo as _d; "
        "_d.config.cache_size_limit = 256; "
        "_d.config.recompile_limit = 256; "
        "_d.config.accumulated_recompile_limit = 1024; "
        f"{overlay}sys.argv = [{entry!r}, '/tmp/run_grpo.yaml']; "
        "runpy.run_path(sys.argv[0], run_name='__main__')"
    )
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            [sys.executable, "-c", bootstrap_code],
            cwd="/workspace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()
        rc = proc.wait()
    train_sec = round(time.monotonic() - t_tr0, 2)
    if rc != 0:
        raise RuntimeError(f"Halo Offline GRPO failed rc={rc}")

    subs = sorted(local_ckpt.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    src_ckpt = local_ckpt
    if not (src_ckpt / "config.json").is_file() and not (src_ckpt / "adapter_config.json").is_file():
        if not subs:
            raise FileNotFoundError(f"No GRPO checkpoint found under {local_ckpt}")
        src_ckpt = subs[-1]

    uploaded_adapters: list[dict[str, str]] = []
    if args.save_quarters and subs:
        for ck in subs:
            if ck == src_ckpt:
                continue
            (ck / "halo_recipe.yaml").write_text(cfg_yaml, encoding="utf-8")
            dst = Path(f"/vol/adapters/{args.run_tag}/{ck.name}")
            _save_adapter_to_bucket(ck, dst, parent_chain=parent_chain)
            uploaded_adapters.append({"label": ck.name, "adapter_vol_path": str(dst)})

    (src_ckpt / "halo_recipe.yaml").write_text(cfg_yaml, encoding="utf-8")
    adapter_dst = Path(f"/vol/adapters/{args.run_tag}/final")
    _save_adapter_to_bucket(src_ckpt, adapter_dst, parent_chain=parent_chain)
    uploaded_adapters.append({"label": "final", "adapter_vol_path": str(adapter_dst)})
    patched: list[str] = []
    if args.push_merged_hub and args.hub_repo_id:
        merged_ckpt = _maybe_merge_peft_to_bf16(src_ckpt, eff_init_model, Path(f"/tmp/merged_{args.run_tag}"))
        patched = _ensure_use_cache_true(merged_ckpt)
        _upload_ckpt_to_hub(merged_ckpt, args.hub_repo_id)
        shutil.rmtree(merged_ckpt, ignore_errors=True)
    for meta_f in ("config.json", "generation_config.json", "trainer_state.json", "adapter_config.json"):
        if (src_ckpt / meta_f).is_file():
            shutil.copy2(src_ckpt / meta_f, job_dir / meta_f)
        elif (local_ckpt / meta_f).is_file():
            shutil.copy2(local_ckpt / meta_f, job_dir / meta_f)

    summary = {
        "mode": "grpo",
        **training_inputs,
        "run_tag": args.run_tag,
        "init_model": args.init_model,
        "hub_repo_id": args.hub_repo_id,
        "train_groups": len(train_rows),
        "eval_groups": len(eval_rows),
        "train_completions": n_train_comps,
        "steps_per_ep_est": steps_per_ep,
        "save_quarters": bool(args.save_quarters),
        "save_steps": save_steps,
        "group_paired": bool(args.group_paired),
        "final_channel_weight": float(args.final_channel_weight),
        "final_weight_scope": str(args.final_weight_scope),
        "weighted_train_groups": weighted_train_groups,
        "detection_adv_bonus": det_bonus,
        "detection_bonus_groups": det_bonus_groups,
        "detection_adv_scale": round(det_adv_scale, 6),
        "uploaded_adapters": uploaded_adapters,
        "train_sec": train_sec,
        "total_sec": round(time.monotonic() - t0, 2),
        "use_cache_patched": patched,
        "lora_scope": args.lora_scope,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lr": args.lr,
        "kl_beta": args.kl_beta,
        "pg_formulation": args.pg_formulation,
        "loss_type": args.loss_type,
        "advantage_method": args.advantage_method,
    }
    (job_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def _run_incontainer_self_distill(args: argparse.Namespace) -> None:
    from datasets import Dataset, DatasetDict
    from transformers import AutoConfig, AutoTokenizer

    sys.path.insert(0, "/workspace")
    from halo.data.collators.self_distill import SelfDistillTextCollator
    from halo.model_loading.model_preparation import find_generation_config
    from halo.model_loading.tokenizer_setup import load_chat_template

    t0 = time.monotonic()
    job_dir = Path(args.job_dir)
    data_path = job_dir / "dataset.jsonl"
    tpl_path = job_dir / "gpt-oss-harmony-verifier.jinja"
    train_rows, eval_rows = _prepare_splits(args, data_path, "self-distill")
    eff_init_model, parent_chain = _resolve_init_model(args.init_model, args.init_adapter, args.run_tag)
    training_inputs = _training_inputs(args, parent_chain)

    # Pre-flight verify SelfDistillTextCollator supervises BOTH analysis + final + <|return|> identically on student & teacher
    tok = AutoTokenizer.from_pretrained(eff_init_model)
    tok.chat_template = load_chat_template(str(tpl_path))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    hf_cfg = AutoConfig.from_pretrained(eff_init_model)
    gen_cfg = find_generation_config(eff_init_model)

    hint_tpl = args.sdpg_hint_template
    asst_marker = "<|start|>assistant"
    coll = SelfDistillTextCollator(
        tokenizer=tok,
        max_length=args.max_length,
        conversation_field="messages",
        hint_template=hint_tpl if args.sdpg_beta_base > 0.0 else None,
        train_on_completions_only=True,
        answer_field="hint",
        solution_field=None,
        confidence_power=1.0,
        response_prompt_template=asst_marker,
        model_config=hf_cfg,
        generation_config=gen_cfg,
    )
    # Audit & drop any row exceeding max_length on either branch before writing DatasetDict
    keep_tr, keep_ev = [], []
    dropped_len = 0
    for split_in, split_out in ((train_rows, keep_tr), (eval_rows, keep_ev)):
        for r in split_in:
            row_min = {"messages": r["messages"], "hint": str(r.get("hint") or "")}
            try:
                enc = coll.encode_row(row_min)
                n_sup = sum(1 for x in enc["labels"] if x != -100)
                if n_sup < 10:
                    dropped_len += 1
                    continue
                split_out.append(row_min)
            except ValueError:
                dropped_len += 1
    assert keep_tr, "0 train rows survived self_distill pre-flight check!"
    sample_enc = coll.encode_row(keep_tr[0])
    sup_ids = [x for x in sample_enc["labels"] if x != -100]
    print(
        f"[SELF-DISTILL PREFLIGHT] kept train={len(keep_tr)} eval={len(keep_ev)} dropped_len={dropped_len} | "
        f"row0 total={len(sample_enc['input_ids'])} supervised={len(sup_ids)} | "
        f"head={tok.decode(sup_ids[:16], skip_special_tokens=False)!r} | "
        f"tail={tok.decode(sup_ids[-12:], skip_special_tokens=False)!r}",
        flush=True,
    )

    ds_dir = Path("/tmp/ds_sd_repo_split")
    if ds_dir.exists():
        shutil.rmtree(ds_dir)
    DatasetDict({"train": Dataset.from_list(keep_tr), "test": Dataset.from_list(keep_ev)}).save_to_disk(str(ds_dir))

    steps_per_ep = max(1, len(keep_tr) // args.grad_accum)
    total_steps = max(1, int(round(steps_per_ep * args.epochs)))
    save_steps = max(1, steps_per_ep // 4) if args.save_quarters else steps_per_ep

    local_ckpt = Path(f"/tmp/ckpt_{args.run_tag}")
    if local_ckpt.exists():
        shutil.rmtree(local_ckpt)

    lora_yaml, has_exp = _lora_modules_yaml(args.lora_scope)
    merge_exp_line = "merge_expert_lora_on_save: true\n" if has_exp else ""
    if args.sdpg_beta_base > 0.0:
        sdpg_block = (
            f"sdpg_answer_field: hint\n"
            f"sdpg_hint_template: {json.dumps(hint_tpl)}\n"
            f"sdpg_loss: {args.sdpg_loss}\n"
            f"sdpg_temperature: 1.0\n"
            f"sdpg_beta_base: {args.sdpg_beta_base}\n"
        )
    else:
        sdpg_block = (
            f"sdpg_temperature: 1.0\n"
            f"sdpg_beta_base: 0.0\n"
        )
    cfg_yaml = f"""
model_name_or_path: {eff_init_model}
reset_sinks: false
attn_implementation: flex_attention
moe_balancing: none

use_peft: true
lora_r: {args.lora_r}
lora_alpha: {args.lora_alpha}
lora_dropout: 0.0
{lora_yaml}
{merge_exp_line}

dataset:
  - {ds_dir}
conversation_field: messages
chat_template: {tpl_path}
force_chat_template: true
train_on_completions_only: true
assistant_message_template: "{asst_marker}"

{sdpg_block}reference_kl_coef: {args.reference_kl_coef}
use_chunked_distillation_loss: true

max_length: {args.max_length}
per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: {args.grad_accum}
gradient_checkpointing: true
num_train_epochs: {args.epochs}
learning_rate: {args.lr}
weight_decay: 0.01
lr_scheduler_type: cosine
warmup_steps: {args.warmup_steps}
logging_steps: 1
logging_first_step: true
save_strategy: steps
save_steps: {save_steps}
save_total_limit: 5
save_only_model: true
eval_strategy: steps
eval_steps: {save_steps}
report_to: none
output_dir: {local_ckpt}
seed: {args.seed}
""".strip() + "\n"

    yaml_path = Path("/tmp/run_sd.yaml")
    yaml_path.write_text(cfg_yaml, encoding="utf-8")
    (job_dir / "halo_recipe.yaml").write_text(cfg_yaml, encoding="utf-8")

    t_tr0 = time.monotonic()
    log_path = job_dir / "train.log"
    bootstrap_code = (
        "import sys, runpy, torch._dynamo as _d; "
        "_d.config.cache_size_limit = 256; "
        "_d.config.recompile_limit = 256; "
        "_d.config.accumulated_recompile_limit = 1024; "
        "sys.argv = ['/workspace/scripts/training/distillation/self_distill.py', '/tmp/run_sd.yaml']; "
        "runpy.run_path('/workspace/scripts/training/distillation/self_distill.py', run_name='__main__')"
    )
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            [sys.executable, "-c", bootstrap_code],
            cwd="/workspace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()
        rc = proc.wait()
    train_sec = round(time.monotonic() - t_tr0, 2)
    if rc != 0:
        raise RuntimeError(f"Halo Self-Distill failed rc={rc}")

    uploaded_repos: list[dict[str, Any]] = []
    subs = sorted(local_ckpt.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    targets: list[tuple[str, Path]] = []
    if args.save_quarters and len(subs) >= 2:
        # Pick ~0.25ep, ~0.5ep, and final checkpoint
        want_steps = sorted({max(1, round(total_steps * f)) for f in (0.25, 0.5, 1.0)})
        picked: set[Path] = set()
        for ws in want_steps:
            best = min(subs, key=lambda p: abs(int(p.name.split("-")[-1]) - ws))
            if best not in picked:
                picked.add(best)
                targets.append((best.name, best))
    if (local_ckpt / "config.json").is_file() or (local_ckpt / "adapter_config.json").is_file():
        targets.append(("final", local_ckpt))
    elif subs and not any(t[1] == subs[-1] for t in targets):
        targets.append(("final", subs[-1]))

    for label, ckpt_p in targets:
        (ckpt_p / "halo_recipe.yaml").write_text(cfg_yaml, encoding="utf-8")
        adapter_dst = Path(f"/vol/adapters/{args.run_tag}/{label}")
        _save_adapter_to_bucket(ckpt_p, adapter_dst, parent_chain=parent_chain)
        uploaded_repos.append({"label": label, "adapter_vol_path": str(adapter_dst)})
        if args.push_merged_hub and args.hub_repo_id:
            merged_p = _maybe_merge_peft_to_bf16(ckpt_p, eff_init_model, Path(f"/tmp/merged_{args.run_tag}_{label}"))
            _ensure_use_cache_true(merged_p)
            repo_id = args.hub_repo_id if label == "final" else f"{args.hub_repo_id}-{label}"
            _upload_ckpt_to_hub(merged_p, repo_id)
            uploaded_repos[-1]["repo_id"] = repo_id
            if merged_p != ckpt_p:
                shutil.rmtree(merged_p, ignore_errors=True)

    summary = {
        "mode": "self_distill",
        **training_inputs,
        "run_tag": args.run_tag,
        "init_model": args.init_model,
        "sdpg_beta_base": args.sdpg_beta_base,
        "reference_kl_coef": args.reference_kl_coef,
        "train_rows": len(keep_tr),
        "eval_rows": len(keep_ev),
        "dropped_len": dropped_len,
        "steps_per_ep": steps_per_ep,
        "save_steps": save_steps,
        "uploaded_repos": uploaded_repos,
        "train_sec": train_sec,
        "total_sec": round(time.monotonic() - t0, 2),
    }
    (job_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def _launch_hf_job(mode: str, args: argparse.Namespace) -> None:
    from huggingface_hub import HfApi, Volume

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN not set in environment; source ~/.config/halo-competition/keys.env first")
    api = HfApi(token=token)

    script_path = Path(__file__).resolve()
    tpl_path = script_path.parent / "harness" / "gpt-oss-harmony-verifier.jinja"
    dataset_path = Path(args.dataset_jsonl).expanduser().resolve()
    if not dataset_path.is_file():
        raise FileNotFoundError(dataset_path)

    remote_prefix = f"jobs/{args.run_tag}"
    tr_check, _ = _prepare_splits(args, dataset_path, mode)
    if mode == "grpo" and float(args.final_channel_weight) > 1.0:
        n_w = sum(1 for r in tr_check if _row_final_weight(r, float(args.final_channel_weight), str(args.final_weight_scope)) > 1.0)
        if n_w == 0:
            raise ValueError(
                f"Preflight rejected: --final-channel-weight={args.final_channel_weight} (scope={args.final_weight_scope}) matched 0 train groups"
            )
    if mode == "grpo" and float(getattr(args, "detection_adv_bonus", 0.0)) > 0.0:
        _, det_scale, n_det = _compute_detection_adv_adjustments(
            tr_check, float(args.detection_adv_bonus), str(args.advantage_method)
        )
        if n_det == 0:
            raise ValueError(
                f"Preflight rejected: --detection-adv-bonus={args.detection_adv_bonus} matched 0 train groups"
            )
        print(
            f"[PREFLIGHT] detection_adv_bonus={args.detection_adv_bonus}: matched {n_det}/{len(tr_check)} train groups (scale={det_scale:.4f})",
            flush=True,
        )
    extra_files = {}
    split_flags = ["--legacy-reproduction"]
    if not args.legacy_reproduction:
        extra_files["split.json"] = args.split_manifest
        extra_files["fixed_split.py"] = script_path.with_name("fixed_split.py")
        split_flags = ["--split-manifest", f"/vol/{remote_prefix}/split.json"]
        if mode == "grpo":
            root = script_path.parents[2]
            extra_files["offline.py"] = root / "scripts/training/grpo/offline.py"
            for bundle_name, rel_path in _HALO_GRPO_OVERLAYS:
                extra_files[bundle_name] = root / rel_path
        else:
            extra_files["admission.json"] = args.admission_summary
            split_flags.extend(["--admission-summary", f"/vol/{remote_prefix}/admission.json"])
    extras = [(str(path), f"{remote_prefix}/{name}") for name, path in extra_files.items()]
    print(f"[BUCKET SYNC] Uploading dataset + runner + template -> hf://buckets/{BUCKET_ID}/{remote_prefix}/", flush=True)
    api.batch_bucket_files(
        bucket_id=BUCKET_ID,
        add=[
            *extras,
            (str(dataset_path), f"{remote_prefix}/dataset.jsonl"),
            (str(tpl_path), f"{remote_prefix}/gpt-oss-harmony-verifier.jinja"),
            (str(script_path), f"{remote_prefix}/hf_train_halo.py"),
            (str(script_path.parent / "peft_merge_fast.py"), f"{remote_prefix}/peft_merge_fast.py"),
        ],
    )

    incontainer_cmd = [
        "python3",
        f"/vol/{remote_prefix}/hf_train_halo.py",
        f"_incontainer-{mode}",
        *split_flags,
        "--job-dir", f"/vol/{remote_prefix}",
        "--run-tag", args.run_tag,
        "--init-model", args.init_model,
        "--lora-scope", args.lora_scope,
        "--lora-r", str(args.lora_r),
        "--lora-alpha", str(args.lora_alpha),
        "--lr", str(args.lr),
        "--epochs", str(args.epochs),
        "--grad-accum", str(args.grad_accum),
        "--warmup-steps", str(args.warmup_steps),
        "--eval-frac", str(args.eval_frac),
        "--seed", str(args.seed),
    ]
    if args.init_adapter:
        incontainer_cmd.extend(["--init-adapter", args.init_adapter])
    if args.hub_repo_id:
        incontainer_cmd.extend(["--hub-repo-id", args.hub_repo_id])
    if args.push_merged_hub:
        incontainer_cmd.append("--push-merged-hub")
    if mode == "grpo":
        incontainer_cmd.extend([
            "--kl-beta", str(args.kl_beta),
            "--advantage-method", args.advantage_method,
            "--loss-type", args.loss_type,
            "--pg-formulation", args.pg_formulation,
            "--min-log-prob", str(args.min_log_prob),
            "--max-prompt-length", str(args.max_prompt_length),
            "--max-completion-length", str(args.max_completion_length),
            "--final-channel-weight", str(args.final_channel_weight),
            "--final-weight-scope", str(args.final_weight_scope),
            "--detection-adv-bonus", str(args.detection_adv_bonus),
        ])
        if args.group_paired:
            incontainer_cmd.append("--group-paired")
        if args.save_quarters:
            incontainer_cmd.append("--save-quarters")
    else:
        incontainer_cmd.extend([
            "--sdpg-beta-base", str(args.sdpg_beta_base),
            "--reference-kl-coef", str(args.reference_kl_coef),
            "--sdpg-loss", args.sdpg_loss,
            "--sdpg-hint-template", args.sdpg_hint_template,
            "--max-length", str(args.max_length),
        ])
        if args.save_quarters:
            incontainer_cmd.append("--save-quarters")

    job = api.run_job(
        image=HALO_HOPPER_IMAGE,
        command=incontainer_cmd,
        flavor="h200",
        timeout=args.timeout,
        scheduling_timeout="30m",
        name=f"halo-{args.run_tag}",
        namespace="sidsri06",
        secrets={"HF_TOKEN": token},
        env={
            "HF_HOME": "/tmp/hf_cache",
            "HF_DATASETS_CACHE": "/tmp/hf_cache/datasets",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        },
        volumes=[Volume(type="bucket", source=BUCKET_ID, mount_path="/vol")],
    )
    out = {
        "job_id": job.id,
        "url": getattr(job, "url", f"https://huggingface.co/jobs/sidsri06/{job.id}"),
        "run_tag": args.run_tag,
        "hub_repo_id": args.hub_repo_id,
        "mode": mode,
        "bucket_prefix": f"hf://buckets/{BUCKET_ID}/{remote_prefix}",
    }
    print(json.dumps(out, indent=2), flush=True)

    if args.wait:
        import socket
        socket.setdefaulttimeout(30)
        os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
        print(f"[WAIT] Polling HF Job {job.id} until terminal stage...", flush=True)
        while True:
            poll_api = HfApi(token=token)
            try:
                info = poll_api.inspect_job(job_id=job.id, namespace="sidsri06")
            except Exception as exc:
                if "429" in str(exc) or isinstance(exc, (TimeoutError, OSError)):
                    time.sleep(30)
                    continue
                raise
            stage = getattr(info.status, "stage", str(info.status))
            if stage in ("COMPLETED", "ERROR", "CANCELED", "TIMEOUT"):
                print(f"[DONE] Job {job.id} stage={stage}", flush=True)
                if stage != "COMPLETED":
                    try:
                        logs = list(poll_api.fetch_job_logs(job_id=job.id, namespace="sidsri06"))
                        print("\n".join(logs[-60:]), flush=True)
                    except Exception:
                        pass
                    raise RuntimeError(f"HF Job {job.id} ended in stage={stage}")
                break
            time.sleep(20)


def _add_common_args(p: argparse.ArgumentParser) -> None:
    split = p.add_mutually_exclusive_group(required=True)
    split.add_argument("--split-manifest", type=Path, help="Frozen repository assignments for the full lineage")
    split.add_argument("--legacy-reproduction", action="store_true", help="Recreate historical splits and text training")
    p.add_argument("--run-tag", required=True)
    p.add_argument("--init-model", default="unsloth/gpt-oss-20b-BF16")
    p.add_argument("--init-adapter", default="", help="Optional /vol/adapters/... parent PEFT adapter to merge before training")
    p.add_argument("--hub-repo-id", default="", help="Optional private HF model repo (only uploaded if --push-merged-hub)")
    p.add_argument("--push-merged-hub", action="store_true")
    p.add_argument("--lora-scope", default="attn_only", choices=["attn_only", "all_linear"])
    p.add_argument("--lora-r", type=int, default=64)
    p.add_argument("--lora-alpha", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--warmup-steps", type=int, default=5)
    p.add_argument("--eval-frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)


def _add_grpo_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--kl-beta", type=float, default=0.04)
    p.add_argument("--advantage-method", default="z_norm")
    p.add_argument("--loss-type", default="grpo")
    p.add_argument("--pg-formulation", default="prob_weighted")
    p.add_argument("--min-log-prob", type=float, default=-3.0)
    p.add_argument("--max-prompt-length", type=int, default=24576)
    p.add_argument("--max-completion-length", type=int, default=4096)
    p.add_argument("--group-paired", action="store_true", help="Keep sibling completions contiguous & packed inside each optimizer step")
    p.add_argument("--final-channel-weight", type=float, default=1.0, help="Relative weight (>=1.0) on <|channel|>final tokens")
    p.add_argument("--final-weight-scope", default="pure_contrast", choices=["pure_contrast", "broken", "all"])
    p.add_argument("--detection-adv-bonus", type=float, default=0.0, help="Zero-sum post-z_norm bonus on broken VALID_CATCH vs VALID_MISS pairs (0.0=off)")
    p.add_argument("--save-quarters", action="store_true", help="Save & export quarterly checkpoints in addition to final")


def _add_sd_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--admission-summary", type=Path)
    p.add_argument("--sdpg-beta-base", type=float, default=0.5)
    p.add_argument("--reference-kl-coef", type=float, default=0.05)
    p.add_argument("--sdpg-loss", default="reverse_kl")
    p.add_argument(
        "--sdpg-hint-template",
        default="\n[Behavioral Hint] Focus your test on this issue behavior: {answer}. Derive your test strictly from the issue and code without mentioning this hint.\n",
    )
    p.add_argument("--max-length", type=int, default=28672)
    p.add_argument("--save-quarters", action="store_true")


def main() -> None:
    ap = argparse.ArgumentParser(description="HF Jobs 1x H200 Halo trainer.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_lg = sub.add_parser("launch-grpo")
    p_lg.add_argument("--dataset-jsonl", required=True)
    p_lg.add_argument("--timeout", default="2h")
    p_lg.add_argument("--wait", action="store_true")
    _add_common_args(p_lg)
    _add_grpo_args(p_lg)

    p_ls = sub.add_parser("launch-self-distill")
    p_ls.add_argument("--dataset-jsonl", required=True)
    p_ls.add_argument("--timeout", default="2h")
    p_ls.add_argument("--wait", action="store_true")
    _add_common_args(p_ls)
    _add_sd_args(p_ls)

    p_ig = sub.add_parser("_incontainer-grpo")
    p_ig.add_argument("--job-dir", required=True)
    _add_common_args(p_ig)
    _add_grpo_args(p_ig)

    p_is = sub.add_parser("_incontainer-self-distill")
    p_is.add_argument("--job-dir", required=True)
    _add_common_args(p_is)
    _add_sd_args(p_is)

    args = ap.parse_args()
    if args.cmd == "launch-grpo":
        _launch_hf_job("grpo", args)
    elif args.cmd == "launch-self-distill":
        _launch_hf_job("self-distill", args)
    elif args.cmd == "_incontainer-grpo":
        _run_incontainer_grpo(args)
    elif args.cmd == "_incontainer-self-distill":
        _run_incontainer_self_distill(args)


if __name__ == "__main__":
    main()

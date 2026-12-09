"""Decoupled Modal Runner for `eval_submission.py` (GPU Generation ONLY + 16-Shard CPU-Only Grading).

Eliminates idle B200 billing during CPU pytest grading (~50-65% cheaper, ~15x faster grading) and persists
per-seed generations incrementally to `/vol/evals/<run_tag>_gens.jsonl` so interrupted runs resume cleanly.
Uses the exact competition Docker image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` and shares
100% single-source-of-truth generation, grading, and metric aggregation logic with `eval_submission.py`.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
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
def generate_eval_b200(
    model_id: str,
    run_tag: str,
    split_prefix: str = "val",
    arm: str = "diff_issue_first",
    seeds: list[int] | None = None,
    batch_size: int = 60,
    prefill_chunk: int = 4,
    max_new_tokens: int = 3072,
    temperature: float = 0.6,
    top_p: float = 0.95,
    reasoning_effort: str = "medium",
    limit_tasks: int | None = None,
    verify_greedy_parity: bool = False,
    splits_name: str = "splits_v2",
) -> dict[str, Any]:
    """Run ONLY GPU generation on 1x B200, commit per seed to `/vol/evals/<run_tag>_gens.jsonl`, and exit."""
    import os
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/workspace/competition/verifier")
    import eval_submission as es
    from harness.harmony_prompt import render_verifier_prompt

    vol.reload()
    t_start = time.monotonic()
    os.environ["HF_HOME"] = "/vol/hf_cache"
    os.environ["HF_DATASETS_CACHE"] = "/vol/hf_cache/datasets"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.makedirs("/vol/evals", exist_ok=True)

    use_seeds = [int(s) for s in (seeds or [42, 43, 44])]
    tasks, prompts, _ = es.load_eval_bundle(
        local_dir=f"/vol/{splits_name}",
        snapshot_dir="/vol/splits_v2",
        hf_dataset=None,
        split_prefix=split_prefix,
        arm=arm,
        limit_tasks=limit_tasks,
    )
    n_prompts = len(prompts)
    gens_path = Path(f"/vol/evals/{run_tag}_gens.jsonl")

    # Resume support: detect already-completed seeds on /vol
    done_by_seed: dict[int, int] = defaultdict(int)
    if gens_path.is_file():
        for ln in gens_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            done_by_seed[int(row["seed"])] += 1
    missing_seeds = [s for s in use_seeds if done_by_seed.get(s, 0) < n_prompts]

    if not missing_seeds and not verify_greedy_parity:
        print(f"[GEN RESUME] All seeds {use_seeds} already complete ({n_prompts} prompts/seed) in {gens_path}", flush=True)
        return {
            "gens_vol_path": str(gens_path),
            "task_ids": [t["instance_id"] for t in tasks],
            "n_tasks": len(tasks),
            "n_prompts": n_prompts,
            "seeds": use_seeds,
            "resumed_all": True,
            "load_sec": 0.0,
            "gen_sec": 0.0,
            "fast_loop_greedy_parity": None,
        }

    # Rewrite file keeping only fully completed seeds (avoid duplicate partial seed rows)
    completed_seeds = {s for s in use_seeds if done_by_seed.get(s, 0) == n_prompts}
    if gens_path.is_file():
        kept_lines = []
        for ln in gens_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            if int(row["seed"]) in completed_seeds:
                kept_lines.append(ln)
        gens_path.write_text(("\n".join(kept_lines) + "\n") if kept_lines else "", encoding="utf-8")

    harmony_tpl = es.HARMONY_TEMPLATE_PATH.read_text(encoding="utf-8")
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.chat_template = harmony_tpl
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

    t_load0 = time.monotonic()
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_4",
        device_map="cuda:0",
    )
    model.eval()
    load_sec = round(time.monotonic() - t_load0, 2)
    print(f"[MODEL] Loaded {model_id} in {load_sec}s on {torch.cuda.get_device_name(0)}", flush=True)

    parity_info: dict[str, Any] | None = None
    if verify_greedy_parity:
        r4 = rendered[:4]
        fast_bs1 = es.generate_batch_fast(
            model, tok, r4, batch_size=1, prefill_chunk=1, max_new_tokens=128, temperature=0.0, top_p=1.0, seed=42, stop_ids=stop_ids
        )
        fast_bs4 = es.generate_batch_fast(
            model, tok, r4, batch_size=4, prefill_chunk=2, max_new_tokens=128, temperature=0.0, top_p=1.0, seed=42, stop_ids=stop_ids
        )
        hf_texts = []
        for rtxt in r4:
            enc = tok(rtxt, return_tensors="pt", add_special_tokens=False).to("cuda:0")
            with torch.inference_mode():
                g = model.generate(**enc, max_new_tokens=128, do_sample=False, eos_token_id=stop_ids, pad_token_id=tok.pad_token_id)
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

    t_gen0 = time.monotonic()
    with gens_path.open("a", encoding="utf-8") as fh:
        for s in missing_seeds:
            seed_gens = es.generate_batch_fast(
                model,
                tok,
                rendered,
                batch_size=batch_size,
                prefill_chunk=prefill_chunk,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=s,
                stop_ids=stop_ids,
            )
            for g in seed_gens:
                orig_p = prompts[int(g["prompt_idx"])]
                row = {
                    **g,
                    "prompt_idx": int(orig_p["prompt_idx"]),
                    "instance_id": orig_p["instance_id"],
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            vol.commit()
            print(f"[GEN COMMIT] Seed {s} persisted to {gens_path}", flush=True)
    gen_sec = round(time.monotonic() - t_gen0, 2)

    return {
        "gens_vol_path": str(gens_path),
        "task_ids": [t["instance_id"] for t in tasks],
        "n_tasks": len(tasks),
        "n_prompts": n_prompts,
        "seeds": use_seeds,
        "resumed_all": False,
        "load_sec": load_sec,
        "gen_sec": gen_sec,
        "total_gpu_sec": round(time.monotonic() - t_start, 2),
        "fast_loop_greedy_parity": parity_info,
    }


@app.function(
    image=image,
    cpu=8.0,
    memory=16384,
    timeout=1800,
    volumes={"/vol": vol},
)
def grade_eval_cpu_shard(
    shard_idx: int,
    shard_task_ids: list[str],
    gens_vol_path: str,
    split_prefix: str = "val",
    arm: str = "diff_issue_first",
    seeds: list[int] | None = None,
    grade_workers: int = 8,
    splits_name: str = "splits_v2",
) -> dict[str, Any]:
    """Grade one shard of tasks on cheap CPU-only Modal containers using exact `eval_submission.py` grader."""
    sys.path.insert(0, "/workspace/competition/verifier")
    import eval_submission as es

    vol.reload()
    t0 = time.monotonic()
    shard_set = set(shard_task_ids)
    seed_set = {int(s) for s in (seeds or [42, 43, 44])}

    all_tasks, all_prompts, _ = es.load_eval_bundle(
        local_dir=f"/vol/{splits_name}",
        snapshot_dir="/vol/splits_v2",
        hf_dataset=None,
        split_prefix=split_prefix,
        arm=arm,
        limit_tasks=None,
    )
    tasks = [t for t in all_tasks if t["instance_id"] in shard_set]
    prompts = [p for p in all_prompts if p["instance_id"] in shard_set]

    # Load only this shard's snapshots
    snapshots: dict[str, bytes] = {}
    snap_root = Path("/vol/splits_v2/test_snapshots")
    snap_all = Path("/vol/splits_v2/snapshots_all")
    for t in tasks:
        iid = t["instance_id"]
        sf = (snap_root / f"{iid}.tar.gz") if (snap_root / f"{iid}.tar.gz").is_file() else (snap_all / f"{iid}.tar.gz")
        if sf.is_file():
            snapshots[iid] = sf.read_bytes()

    gens: list[dict[str, Any]] = []
    for ln in Path(gens_vol_path).read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("instance_id") in shard_set and int(r["seed"]) in seed_set:
            gens.append(r)

    graded, net_backend = es.grade_generations_subset(
        tasks=tasks,
        prompts=prompts,
        snapshots=snapshots,
        gens=gens,
        grade_workers=grade_workers,
    )
    print(f"[CPU SHARD {shard_idx}] graded {len(graded)} records ({len(tasks)} tasks) in {time.monotonic() - t0:.1f}s", flush=True)
    return {"shard_idx": shard_idx, "records": graded, "net_backend": net_backend, "sec": round(time.monotonic() - t0, 2)}


@app.local_entrypoint()
def main(
    model_id: str = "openai/gpt-oss-20b",
    run_tag: str = "bench_base_val20",
    split_prefix: str = "val",
    arm: str = "diff_issue_first",
    seeds: str = "42",
    batch_size: int = 60,
    prefill_chunk: int = 4,
    max_new_tokens: int = 3072,
    temperature: float = 0.6,
    top_p: float = 0.95,
    reasoning_effort: str = "medium",
    limit_tasks: int = 0,
    n_grade_shards: int = 16,
    verify_greedy_parity: bool = False,
    grade_only: bool = False,
    splits_name: str = "splits_v2",
) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import eval_submission as es

    t_wall0 = time.monotonic()
    seed_list = [int(x.strip()) for x in seeds.split(",") if x.strip()]

    # Phase 1: B200 GPU generation ONLY (commits per seed and exits GPU immediately)
    if grade_only:
        local_tasks_p = Path.home() / ".halo_verifier_runs" / splits_name / f"{split_prefix}_tasks.jsonl"
        all_t = [json.loads(ln) for ln in local_tasks_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if limit_tasks > 0:
            all_t = all_t[:limit_tasks]
        gen_meta = {
            "gens_vol_path": f"/vol/evals/{run_tag}_gens.jsonl",
            "task_ids": [t["instance_id"] for t in all_t],
            "load_sec": 0.0,
            "gen_sec": 0.0,
            "fast_loop_greedy_parity": None,
        }
    else:
        gen_meta = generate_eval_b200.remote(
            model_id=model_id,
            run_tag=run_tag,
            split_prefix=split_prefix,
            arm=arm,
            seeds=seed_list,
            batch_size=batch_size,
            prefill_chunk=prefill_chunk,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            reasoning_effort=reasoning_effort,
            limit_tasks=limit_tasks if limit_tasks > 0 else None,
            verify_greedy_parity=verify_greedy_parity,
            splits_name=splits_name,
        )
    task_ids = list(gen_meta["task_ids"])
    gens_vol_path = str(gen_meta["gens_vol_path"])

    # Phase 2: Cheap parallel CPU-only grading across up to `n_grade_shards` shards
    t_grade0 = time.monotonic()
    k_shards = max(1, min(n_grade_shards, len(task_ids)))
    shards: list[list[str]] = [[] for _ in range(k_shards)]
    for i, iid in enumerate(task_ids):
        shards[i % k_shards].append(iid)

    all_records: list[dict[str, Any]] = []
    net_backend = ""
    for res in grade_eval_cpu_shard.map(
        list(range(k_shards)),
        shards,
        [gens_vol_path] * k_shards,
        [split_prefix] * k_shards,
        [arm] * k_shards,
        [seed_list] * k_shards,
        [8] * k_shards,
        [splits_name] * k_shards,
    ):
        all_records.extend(res["records"])
        if res.get("net_backend"):
            net_backend = res["net_backend"]
    all_records.sort(key=lambda r: (int(r["seed"]), int(r["prompt_idx"])))
    grade_sec = round(time.monotonic() - t_grade0, 2)

    # Phase 3: Compute exact `eval_submission.py` metrics locally (instant!) & save full + compact JSONs
    overall, slices = es.summarize_graded_records(all_records, seeds=seed_list)
    wall_sec = round(time.monotonic() - t_wall0, 2)

    compact_out = {
        "run_tag": run_tag,
        "vol_path": f"/vol/evals/{run_tag}_gens.jsonl",
        "wall_sec": wall_sec,
        "fast_loop_greedy_parity": gen_meta.get("fast_loop_greedy_parity"),
        "model_id": model_id,
        "arm": arm,
        "split_prefix": split_prefix,
        "seeds": seed_list,
        "run_date_utc": time.strftime("%Y-%m-%d", time.gmtime()),
        "prompt_set": splits_name,
        # In a grade-only run these are this call's arguments, not proof of what produced the stored answers.
        "generation_settings": {
            "reasoning_effort": reasoning_effort,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "batch_size": batch_size,
            "prefill_chunk": prefill_chunk,
            "limit_tasks": limit_tasks,
            "regraded_stored_answers": grade_only,
        },
        "timing_sec": {
            "load": gen_meta.get("load_sec", 0.0),
            "generate": gen_meta.get("gen_sec", 0.0),
            "grade_cpu_sharded": grade_sec,
            "total": wall_sec,
        },
        "sandbox_net_backend": net_backend,
        "overall": overall,
        "slices": slices,
    }
    full_out = {**compact_out, "records": all_records}

    eval_dir = Path.home() / ".halo_verifier_runs" / "evals"
    eval_dir.mkdir(parents=True, exist_ok=True)
    local_compact = eval_dir / f"{run_tag}.json"
    local_full = eval_dir / f"{run_tag}_full.json"
    local_compact.write_text(json.dumps(compact_out, indent=2), encoding="utf-8")
    local_full.write_text(json.dumps(full_out, indent=2), encoding="utf-8")
    print(json.dumps(compact_out, indent=2))

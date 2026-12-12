"""Multi-GPU Sharded Modal H200 (vLLM) On-Policy Rollout Generator for Layer 4 RL & Hint Pilots.

Supports variable K per prompt (`k_broken`, `k_clean`, or explicit `k` field per prompt),
runs N parallel 1x H200 containers with Halo's `halo:vllm-0.32.0` (.entrypoint([])),
bans `<|call|>` via `logit_bias`, uses deterministic per-(prompt_idx, sample_idx) seeds,
checkpoints every completed shard to `/vol/l4_rollouts/{run_tag}/shard_{i}.jsonl` with
periodic `vol.commit()`, and merges all shards locally upon completion.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import modal

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"
VOL_NAME = "halo-verifier-vol"

app = modal.App("halo-verifier-vllm-rollouts-l4")
image = modal.Image.from_registry(VLLM_IMAGE).entrypoint([])
if modal.is_local():
    for filename in ("artifact_cache.py", "rollout_capture.py", "modal_vllm_rollouts_l4.py"):
        image = image.add_local_file(str(Path(__file__).with_name(filename)), remote_path=f"/workspace/{filename}")
    image = image.add_local_file(
        str(Path(__file__).resolve().parent / "harness" / "gpt-oss-harmony-verifier.jinja"),
        remote_path="/workspace/gpt-oss-harmony-verifier.jinja",
    )

vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

_HARMONY_ANALYSIS_RE = re.compile(r"<\|channel\|>analysis<\|message\|>(.*?)(?:<\|end\|>|<\|return\|>|$)", re.S)
_HARMONY_FINAL_RE = re.compile(r"<\|channel\|>final<\|message\|>(.*?)(?:<\|end\|>|<\|return\|>|<\|call\|>|$)", re.S)
PROMPT_DATE = "2026-12-08"
_DATE_LINE_RE = re.compile(r"Current date: \d{4}-\d{2}-\d{2}\n")
_SYSTEM_MESSAGE_END = "<|end|>"
_TOOL_CHANNEL_LINE = "\nCalls to these tools must go to the commentary channel: 'functions'."


@app.function(
    image=image,
    gpu="H200:1",
    cpu=8.0,
    memory=65536,
    timeout=3600,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("hf-token")],
)
def run_rollout_shard(
    shard_idx: int,
    run_tag: str,
    model_id: str,
    prompts_subset: list[dict[str, Any]],
    k_broken: int = 8,
    k_clean: int = 4,
    max_new_tokens: int = 3072,
    thinking_token_budget: int = 0,
    temperature: float = 0.6,
    top_p: float = 0.95,
    seed_base: int = 42,
    concurrency: int = 96,
) -> dict[str, Any]:
    from transformers import AutoTokenizer

    sys.path.insert(0, "/workspace")
    from artifact_cache import cache_hit, generation_digest, publish_cache, rollout_jobs, validate_rollouts
    from rollout_capture import capture_completion

    vol.reload()
    out_dir = Path(f"/vol/l4_rollouts/{run_tag}")
    out_dir.mkdir(parents=True, exist_ok=True)
    os.makedirs("/vol/hf_cache", exist_ok=True)
    os.environ["HF_HOME"] = "/vol/hf_cache"

    jobs = rollout_jobs(prompts_subset, k_broken, k_clean)
    shard_out = out_dir / f"shard_{shard_idx}.jsonl"
    template = Path("/workspace/gpt-oss-harmony-verifier.jinja").read_text(encoding="utf-8")
    digest = generation_digest(
        model_id, prompts_subset, template,
        {"model": model_id, "k": [k_broken, k_clean], "tokens": max_new_tokens, "thinking": thinking_token_budget,
         "temperature": temperature, "top_p": top_p, "seed": seed_base, "concurrency": concurrency, "image": VLLM_IMAGE},
        [Path("/workspace/modal_vllm_rollouts_l4.py")],
    )
    if cache_hit(shard_out, digest):
        with shard_out.open(encoding="utf-8") as fh:
            validate_rollouts((json.loads(line) for line in fh), jobs, model_id)
        return {"shard_idx": shard_idx, "n_rows": len(jobs), "skipped": True, "shard_path": str(shard_out)}

    tok = AutoTokenizer.from_pretrained(model_id)
    tok.chat_template = template
    stop_ids = sorted({
        tid
        for st in ("<|return|>", "<|endoftext|>")
        if isinstance((tid := tok.convert_tokens_to_ids(st)), int) and tid >= 0
    })
    call_tid = int(tok.convert_tokens_to_ids("<|call|>"))

    def render_prompt(sys_c: str, usr_c: str) -> list[int]:
        text = tok.apply_chat_template(
            [{"role": "system", "content": sys_c}, {"role": "user", "content": usr_c}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort="medium",
        )
        sm, end, rest = text.partition(_SYSTEM_MESSAGE_END)
        sm = _DATE_LINE_RE.sub(f"Current date: {PROMPT_DATE}\n", sm).replace(_TOOL_CHANNEL_LINE, "")
        return tok.encode(sm + end + rest, add_special_tokens=False)

    def parse_harmony(raw_text: str, hit_max: bool) -> dict[str, Any]:
        cut = raw_text
        for marker in ("<|return|>", "<|endoftext|>", "<|call|>"):
            if marker in cut:
                cut = cut.split(marker, 1)[0]
        an = _HARMONY_ANALYSIS_RE.findall(cut)
        fn = _HARMONY_FINAL_RE.findall(cut)
        a_txt = an[-1].strip() if an else ""
        f_txt = fn[-1].strip() if fn else ""
        if not f_txt and "<|channel|>" not in cut:
            f_txt = cut.strip()
        if hit_max:
            return {"analysis_text": a_txt, "final_text": f_txt, "is_abstain": False, "is_truncated": True}
        if f_txt.strip() == "PASS":
            return {"analysis_text": a_txt, "final_text": "PASS", "is_abstain": True, "is_truncated": False}
        return {"analysis_text": a_txt, "final_text": f_txt, "is_abstain": False, "is_truncated": False}

    # Pre-tokenize unique prompts on this shard once (huge speed + prefix-cache benefit when grouping by prompt!)
    pids_by_pidx: dict[int, list[int]] = {}
    for pr in prompts_subset:
        pids_by_pidx[int(pr["prompt_idx"])] = render_prompt(pr["system_content"], pr["user_content"])

    # Keep same-prompt K samples adjacent so vLLM prefix caching hits at ~75-85%!!
    port = 8000
    base_url = f"http://127.0.0.1:{port}"
    vllm_cmd = [
        "vllm", "serve", model_id,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--tensor-parallel-size", "1",
        "--dtype", "bfloat16",
        "--moe-backend", "triton",
        "--max-model-len", "24576",
        "--gpu-memory-utilization", "0.90",
        "--enable-prefix-caching",
        "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py",
        "--reasoning-parser", "openai_gptoss",
    ]
    t0 = time.monotonic()
    proc = subprocess.Popen(vllm_cmd, stdout=sys.stdout, stderr=sys.stderr, env=os.environ)

    def post_comp(body: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{base_url}/v1/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=600) as resp:
            return json.loads(resp.read().decode("utf-8"))

    stop_evt = threading.Event()

    def _periodic_commit() -> None:
        while not stop_evt.wait(60.0):
            try:
                vol.commit()
            except Exception:
                pass

    t_comm = threading.Thread(target=_periodic_commit, daemon=True)
    t_comm.start()

    try:
        # Health wait
        t_h = time.monotonic()
        while time.monotonic() - t_h < 420:
            if proc.poll() is not None:
                raise RuntimeError(f"vLLM exited early rc={proc.returncode}")
            try:
                with urllib.request.urlopen(f"{base_url}/health", timeout=5) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            time.sleep(2.0)
        boot_sec = round(time.monotonic() - t_h, 2)

        # Probe call-ban mode
        ban_mode, ban_extra = "none", {}
        probe_base = {
            "model": model_id, "prompt": [200006, 173781, 200005, 35644, 200008],
            "max_tokens": 4, "temperature": 0.6, "top_p": 0.95, "top_k": -1,
            "min_p": 0.0, "repetition_penalty": 1.0, "stop_token_ids": stop_ids,
            "skip_special_tokens": False, "seed": 42,
        }
        for bm, be in (("logit_bias", {"logit_bias": {str(call_tid): -100.0}}), ("bad_words", {"bad_words": ["<|call|>"]}), ("none", {})):
            try:
                post_comp({**probe_base, **be})
                ban_mode, ban_extra = bm, be
                break
            except urllib.error.HTTPError:
                continue
        print(f"[SHARD {shard_idx}] vLLM healthy in {boot_sec}s | ban_mode={ban_mode} | jobs={len(jobs)} (prompts={len(prompts_subset)})", flush=True)

        def _gen_one(job: tuple[dict[str, Any], int]) -> dict[str, Any]:
            pr, s_idx = job
            p_idx = int(pr["prompt_idx"])
            pids = pids_by_pidx[p_idx]
            body: dict[str, Any] = {
                "model": model_id,
                "prompt": pids,
                "max_tokens": max_new_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": -1,
                "min_p": 0.0,
                "repetition_penalty": 1.0,
                "stop_token_ids": stop_ids,
                "skip_special_tokens": False,
                "return_token_ids": True,
                "seed": seed_base * 100003 + p_idx * 101 + s_idx,
                **ban_extra,
            }
            if thinking_token_budget > 0:
                body["thinking_token_budget"] = thinking_token_budget
            resp = post_comp(body)
            ch = resp["choices"][0]
            usage = resp.get("usage") or {}
            raw_text = ch.get("text") or ""
            out_tok = int(usage.get("completion_tokens") or 0)
            in_tok = int(usage.get("prompt_tokens") or len(pids))
            fr = str(ch.get("finish_reason") or "")
            hit_max = (fr == "length") or (out_tok >= max_new_tokens)
            parsed = parse_harmony(raw_text, hit_max)
            return {
                **capture_completion(body, resp),
                "prompt_idx": p_idx,
                "sample_idx": s_idx,
                "instance_id": str(pr["instance_id"]),
                "repo": str(pr["repo"]),
                "arm": str(pr.get("arm", "pre_plus_diff")),
                "candidate_is_clean": bool(pr["candidate_is_clean"]),
                "candidate_patch_sha256": str(pr.get("candidate_patch_sha256", "")),
                "candidate_source": str(pr.get("candidate_source", "")),
                "pack_sha256": str(pr.get("pack_sha256", "")),
                "model": model_id,
                "ok": True,
                "content": parsed["final_text"],
                "reasoning_content": parsed["analysis_text"],
                "output_tokens": out_tok,
                "input_tokens": in_tok,
                "finish_reason": fr,
                "hit_max_tokens": hit_max,
                "is_truncated": bool(parsed["is_truncated"]),
                "truncated_length": hit_max,
                "is_abstain": bool(parsed["is_abstain"]),
                "has_call_token": "<|call|>" in raw_text,
            }

        t_gen = time.monotonic()
        recs: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = [ex.submit(_gen_one, j) for j in jobs]
            for done, fut in enumerate(as_completed(futs), 1):
                recs.append(fut.result())
                if done % 200 == 0 or done == len(jobs):
                    dt = time.monotonic() - t_gen
                    ot = sum(r["output_tokens"] for r in recs)
                    print(f"  [SHARD {shard_idx}] {done}/{len(jobs)} | {ot} out tok in {dt:.1f}s ({ot/max(dt,0.1):.1f} tok/s)", flush=True)

        recs.sort(key=lambda r: (r["prompt_idx"], r["sample_idx"]))
        tmp_p = Path(f"/tmp/shard_{shard_idx}.jsonl")
        with tmp_p.open("w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r) + "\n")
        validate_rollouts(recs, jobs, model_id)
        shard_out.write_bytes(tmp_p.read_bytes())
        publish_cache(shard_out, digest)
        vol.commit()

        dt = time.monotonic() - t_gen
        tot_out = sum(r["output_tokens"] for r in recs)
        return {
            "shard_idx": shard_idx,
            "n_rows": len(recs),
            "boot_sec": boot_sec,
            "gen_sec": round(dt, 2),
            "total_sec": round(time.monotonic() - t0, 2),
            "total_out_tok": tot_out,
            "out_tok_per_sec": round(tot_out / max(dt, 0.1), 1),
            "hit_max": sum(1 for r in recs if r["hit_max_tokens"]),
            "has_call_token": sum(1 for r in recs if r["has_call_token"]),
            "shard_path": str(shard_out),
        }
    finally:
        stop_evt.set()
        t_comm.join(timeout=5.0)
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        vol.commit()


@app.local_entrypoint()
def main(
    prompts_jsonl: str,
    run_tag: str,
    out_jsonl: str,
    model_id: str = "unsloth/gpt-oss-20b-BF16",
    n_gpus: int = 4,
    k_broken: int = 8,
    k_clean: int = 4,
    max_new_tokens: int = 3072,
    thinking_token_budget: int = 0,
    seed_base: int = 42,
    concurrency: int = 96,
) -> None:
    prompts = [json.loads(ln) for ln in Path(prompts_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from artifact_cache import validate_prompts

    validate_prompts(prompts)
    # Balance broken & clean evenly across GPU shards
    n_shards = max(1, min(n_gpus, len(prompts)))
    shards: list[list[dict[str, Any]]] = [[] for _ in range(n_shards)]
    for i, pr in enumerate(prompts):
        shards[i % n_shards].append(pr)

    total_jobs = sum(int(pr["k_override"]) if "k_override" in pr else (k_clean if pr.get("candidate_is_clean") else k_broken) for pr in prompts)
    print(f"[ROLLOUTS {run_tag}] {len(prompts)} prompts -> {total_jobs} generations across {n_shards}x H200 vLLM (model={model_id})", flush=True)

    stats = list(
        run_rollout_shard.map(
            list(range(n_shards)),
            [run_tag] * n_shards,
            [model_id] * n_shards,
            shards,
            [k_broken] * n_shards,
            [k_clean] * n_shards,
            [max_new_tokens] * n_shards,
            [thinking_token_budget] * n_shards,
            [0.6] * n_shards,
            [0.95] * n_shards,
            [seed_base] * n_shards,
            [concurrency] * n_shards,
        )
    )
    print(json.dumps(stats, indent=2), flush=True)

    out_p = Path(out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_p.parent / f".shards_{run_tag}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tot_written = 0
    with out_p.open("w", encoding="utf-8") as out_fh:
        for i in range(n_shards):
            dest = tmp_dir / f"shard_{i}.jsonl"
            if dest.exists():
                dest.unlink()
            subprocess.run(
                [str(Path(sys.executable).parent / "modal"), "volume", "get", VOL_NAME, f"l4_rollouts/{run_tag}/shard_{i}.jsonl", str(dest)],
                check=True,
            )
            for ln in dest.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    out_fh.write(ln + "\n")
                    tot_written += 1
    (out_p.parent / f"{run_tag}_telemetry.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[DONE] Merged {tot_written} rollouts -> {out_p}", flush=True)

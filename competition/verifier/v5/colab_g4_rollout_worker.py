"""Phase 3A: Colab G4 (96 GB RTX PRO 6000 Blackwell) Exact-Token vLLM Rollout Worker ($0 HF Cost!).

Runs inside a Colab G4 VM:
  1. Installs vllm + huggingface_hub + transformers via uv (~19s).
  2. Downloads its prompt shard & pinned `gpt-oss-harmony-verifier.jinja` from HF bucket `sidsri06/halo-runs`.
     (Supports both `unsloth/gpt-oss-20b-BF16` and any merged LoRA checkpoint stored in `sidsri06/halo-runs`!)
  3. Boots `vllm serve` with `--dtype bfloat16 --max-model-len 24576 --gpu-memory-utilization 0.90 --enable-prefix-caching`.
  4. Runs exact-token rollouts (`return_token_ids=True`, `logit_bias: {"200012": -100.0}`, `stop_token_ids=[199999, 200002]`,
     `max_tokens=3072`, `temperature=0.6`, `top_p=0.95`) with resume-safe HF bucket checkpointing every 200 rows.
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
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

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
    analysis = _ANALYSIS.findall(cut)
    finals = _FINAL.findall(cut)
    final = finals[-1].strip() if finals else ""
    if not final and "<|channel|>" not in cut:
        final = cut.strip()
    return analysis[-1].strip() if analysis else "", final


def capture_completion(body: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
    (choice,) = response["choices"]
    prompt = choice.get("prompt_token_ids")
    echoed = response.get("prompt_token_ids")
    if prompt is None:
        prompt = echoed
    completion = choice.get("token_ids")
    usage = response["usage"]
    if not isinstance(prompt, list) or len(prompt) != usage["prompt_tokens"] or prompt != body["prompt"]:
        raise ValueError(f"prompt_token_ids mismatch: got {len(prompt) if isinstance(prompt, list) else None} vs {len(body['prompt'])}")
    if not isinstance(completion, list) or len(completion) != usage["completion_tokens"]:
        raise ValueError(f"completion_token_ids mismatch: got {len(completion) if isinstance(completion, list) else None} vs {usage['completion_tokens']}")
    raw = choice.get("text") or ""
    reason = choice.get("finish_reason")
    if reason not in ("stop", "length"):
        raise ValueError(f"Unexpected finish_reason: {reason!r}")
    truncated = reason == "length"
    reasoning, content = _last_channels(raw)
    prompt_bytes = json.dumps(prompt, separators=(",", ":")).encode()
    return {
        "raw_completion_text": raw,
        "raw_text_len": len(raw),
        "content": content,
        "reasoning_content": reasoning,
        "finish_reason": reason,
        "hit_max_tokens": truncated,
        "truncated_length": truncated,
        "is_truncated": truncated,
        "is_abstain": not truncated and content == "PASS",
        "has_call_token": "<|call|>" in raw,
        "input_tokens": len(prompt),
        "output_tokens": len(completion),
        "prompt_token_ids": body["prompt"],
        "prompt_token_ids_sha256": hashlib.sha256(prompt_bytes).hexdigest(),
        "completion_token_ids": completion,
        "stop_reason": choice.get("stop_reason"),
        "sampling_seed": body["seed"],
    }


def render_verifier_prompt(tokenizer: Any, system_content: str, user_content: str, reasoning_effort: str = "medium") -> str:
    text = tokenizer.apply_chat_template(
        [{"role": "system", "content": system_content}, {"role": "user", "content": user_content}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=reasoning_effort,
    )
    system_message, end, rest = text.partition(_SYSTEM_MESSAGE_END)
    if not end or len(_DATE_LINE_RE.findall(system_message)) != 1:
        raise ValueError("Rendered system message missing single 'Current date:' line.")
    system_message = _DATE_LINE_RE.sub(f"Current date: {PROMPT_DATE}\n", system_message)
    system_message = system_message.replace(_TOOL_CHANNEL_LINE, "")
    return system_message + end + rest


def post_completion(base_url: str, body: dict[str, Any], timeout_s: int = 600) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8")
    for att in range(4):
        try:
            req = urllib.request.Request(
                f"{base_url}/v1/completions",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            if att == 3:
                raise
            time.sleep(2.0 * (att + 1))
    raise RuntimeError("unreachable")


def main() -> None:
    t0 = time.time()
    bucket_id = os.environ.get("V5_BUCKET_ID", "sidsri06/halo-runs")
    remote_prefix = os.environ["V5_REMOTE_PREFIX"]
    shard_idx = int(os.environ["V5_SHARD_IDX"])
    model_id = os.environ.get("V5_MODEL_ID", "unsloth/gpt-oss-20b-BF16")
    k_broken = int(os.environ.get("V5_K_BROKEN", "6"))
    k_clean = int(os.environ.get("V5_K_CLEAN", "4"))
    base_seed = int(os.environ.get("V5_BASE_SEED", "42"))
    temperature = float(os.environ.get("V5_TEMPERATURE", "0.6"))
    top_p = float(os.environ.get("V5_TOP_P", "0.95"))
    max_tokens = int(os.environ.get("V5_MAX_TOKENS", "3072"))
    concurrency = int(os.environ.get("V5_CONCURRENCY", "48"))
    hf_token = os.environ["HF_TOKEN"]

    print(f"[G4 WORKER shard={shard_idx}] GPU:", subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]
    ).decode().strip(), flush=True)

    # Install deps fast via uv
    try:
        import vllm, huggingface_hub, transformers  # noqa
    except ImportError:
        if shutil.which("uv"):
            subprocess.check_call(["uv", "pip", "install", "--system", "-q", "vllm", "huggingface_hub>=0.30", "transformers"])
        else:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "vllm", "huggingface_hub>=0.30", "transformers"])

    from huggingface_hub import HfApi
    from transformers import AutoTokenizer

    api = HfApi(token=hf_token)
    work = Path(f"/content/v5_shard_{shard_idx}")
    work.mkdir(parents=True, exist_ok=True)
    in_local = work / f"prompts_shard_{shard_idx}.jsonl"
    tpl_local = work / "gpt-oss-harmony-verifier.jinja"
    out_local = work / f"rollouts_shard_{shard_idx}.jsonl"
    remote_out = f"{remote_prefix}/rollouts_shard_{shard_idx}.jsonl"

    api.download_bucket_files(
        bucket_id=bucket_id,
        files=[
            (f"{remote_prefix}/prompts_shard_{shard_idx}.jsonl", str(in_local)),
            (f"{remote_prefix}/gpt-oss-harmony-verifier.jinja", str(tpl_local)),
        ],
    )

    # Check for existing partial output in bucket for seamless resume!
    done_keys: set[tuple[int, int]] = set()
    existing_rows: list[dict[str, Any]] = []
    try:
        api.download_bucket_files(bucket_id=bucket_id, files=[(remote_out, str(out_local))])
        for ln in out_local.read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                existing_rows.append(r)
                done_keys.add((int(r["prompt_idx"]), int(r["sample_idx"])))
        print(f"[G4 shard={shard_idx}] RESUMED {len(existing_rows)} completed rollouts from bucket!", flush=True)
    except Exception:
        pass

    items = [json.loads(ln) for ln in in_local.read_text().splitlines() if ln.strip()]

    # Support bucket-hosted checkpoints (model_id starting with "bucket:")
    served_model = model_id
    if model_id.startswith("bucket:"):
        bpath = model_id[len("bucket:"):]
        local_m = Path("/content/v5_model")
        if not local_m.exists():
            local_m.mkdir(parents=True, exist_ok=True)
            files = [f.path for f in api.list_bucket_tree(bucket_id=bucket_id, prefix=bpath, recursive=True) if f.type == "file"]
            dl = [(fp, str(local_m / Path(fp).relative_to(bpath))) for fp in files]
            for _, lp in dl:
                Path(lp).parent.mkdir(parents=True, exist_ok=True)
            api.download_bucket_files(bucket_id=bucket_id, files=dl)
        served_model = str(local_m)

    # Render exact prompt_token_ids using pinned Harmony template
    tok = AutoTokenizer.from_pretrained(served_model if Path(served_model).is_dir() else "unsloth/gpt-oss-20b-BF16")
    tok.chat_template = tpl_local.read_text(encoding="utf-8")
    stop_ids = sorted({
        tid for st in ("<|return|>", "<|endoftext|>")
        if isinstance((tid := tok.convert_tokens_to_ids(st)), int) and tid >= 0
    })
    call_tid = int(tok.convert_tokens_to_ids("<|call|>"))
    assert stop_ids == [199999, 200002] and call_tid == 200012, f"Bad vocab: {stop_ids=} {call_tid=}"

    jobs: list[tuple[dict[str, Any], list[int], int]] = []
    for it in items:
        txt = render_verifier_prompt(tok, it["system_content"], it["user_content"], reasoning_effort="medium")
        pids = tok.encode(txt, add_special_tokens=False)
        k_for_item = int(it.get("k_samples") or (k_clean if it.get("candidate_is_clean") else k_broken))
        for s_idx in range(k_for_item):
            if (int(it["prompt_idx"]), s_idx) not in done_keys:
                jobs.append((it, pids, s_idx))

    print(f"[G4 shard={shard_idx}] prompts={len(items)} | todo_draws={len(jobs)} | already_done={len(done_keys)}", flush=True)
    if not jobs:
        print(f"[G4 shard={shard_idx}] ALL DONE ALREADY!", flush=True)
        return

    # Boot vLLM BF16 server
    vllm_cmd = [
        "vllm", "serve", served_model,
        "--host", "127.0.0.1", "--port", "8000",
        "--tensor-parallel-size", "1",
        "--dtype", "bfloat16",
        "--max-model-len", "24576",
        "--gpu-memory-utilization", "0.90",
        "--enable-prefix-caching",
    ]
    logf = open(work / "vllm.log", "w")
    proc = subprocess.Popen(vllm_cmd, stdout=logf, stderr=subprocess.STDOUT)
    base_url = "http://127.0.0.1:8000"
    try:
        tb = time.time()
        while time.time() - tb < 540:
            if proc.poll() is not None:
                print(open(work / "vllm.log").read()[-2500:], flush=True)
                raise RuntimeError(f"vLLM exited early rc={proc.returncode}")
            try:
                with urllib.request.urlopen(f"{base_url}/health", timeout=3) as r:
                    if r.status == 200:
                        print(f"[G4 shard={shard_idx}] vLLM HEALTHY in {time.time()-tb:.1f}s", flush=True)
                        break
            except Exception:
                pass
            time.sleep(3)
        else:
            raise TimeoutError("vLLM health timeout")

        # Group jobs by prompt_idx so prefix cache hits across all K samples of the same prompt!
        jobs.sort(key=lambda j: (int(j[0]["prompt_idx"]), j[2]))

        def _gen_one(job: tuple[dict[str, Any], list[int], int]) -> dict[str, Any]:
            it, pids, s_idx = job
            p_idx = int(it["prompt_idx"])
            seed_val = base_seed + s_idx
            body = {
                "model": served_model,
                "prompt": pids,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": -1,
                "min_p": 0.0,
                "repetition_penalty": 1.0,
                "stop_token_ids": stop_ids,
                "skip_special_tokens": False,
                "return_token_ids": True,
                "logit_bias": {str(call_tid): -100.0},
                "seed": seed_val * 100003 + p_idx,
            }
            resp = post_completion(base_url, body, timeout_s=600)
            cap = capture_completion(body, resp)
            return {
                **cap,
                "prompt_idx": p_idx,
                "sample_idx": s_idx,
                "seed": seed_val,
                "model": model_id,
                "instance_id": str(it["instance_id"]),
                "repo": str(it["repo"]),
                "arm": str(it.get("arm", "pre_plus_diff")),
                "candidate_is_clean": bool(it.get("candidate_is_clean", False)),
                "candidate_patch_sha256": str(it.get("candidate_patch_sha256", "")),
                "candidate_source": str(it.get("candidate_source", "")),
                "origin": str(it.get("origin", "")),
                "pack_sha256": str(it.get("pack_sha256", "")),
                "extra_meta": it.get("extra_meta"),
                "ok": True,
            }

        t_gen = time.time()
        all_rows = list(existing_rows)
        new_count = 0
        out_tok_new = 0

        def _flush_checkpoint():
            tmp = out_local.with_suffix(".tmp.jsonl")
            with tmp.open("w") as f:
                for r in all_rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            tmp.replace(out_local)
            api.batch_bucket_files(bucket_id=bucket_id, add=[(str(out_local), remote_out)])

        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = [ex.submit(_gen_one, j) for j in jobs]
            for fut in as_completed(futs):
                rec = fut.result()
                all_rows.append(rec)
                new_count += 1
                out_tok_new += rec["output_tokens"]
                if new_count % 200 == 0 or new_count == len(jobs):
                    dt = time.time() - t_gen
                    print(
                        f"[G4 shard={shard_idx}] {new_count}/{len(jobs)} | {out_tok_new} tok in {dt:.1f}s ({out_tok_new/max(dt,0.1):.0f} tok/s) | total={len(all_rows)}",
                        flush=True,
                    )
                    _flush_checkpoint()

        print(f"[G4 shard={shard_idx}] COMPLETED {len(all_rows)} rows in {time.time()-t0:.1f}s total!", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()

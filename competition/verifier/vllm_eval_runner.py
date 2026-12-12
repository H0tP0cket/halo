"""Reusable Locked-Contract vLLM Batch Evaluator for One or More Models on Any Prompt JSONL.

Runs inside `public.ecr.aws/whitecircle/halo:vllm-0.32.0` (1x H200).
Enforces ONE locked deployment contract across every evaluated model:
  - Pinned `gpt-oss-harmony-verifier.jinja` + `render_verifier_prompt(reasoning_effort='medium')`
  - `max_tokens = 3072` (optional `thinking_token_budget` if > 0)
  - `temperature = 0.6`, `top_p = 0.95`, `top_k = -1`, `min_p = 0.0`, `repetition_penalty = 1.0`
  - `stop_token_ids = [199999, 200002]` (`<|endoftext|>`, `<|return|>`)
  - `<|call|>` (`200012`) banned via `logit_bias: {"200012": -100.0}` (with `bad_words` fallback)
  - Per-prompt deterministic seed `seed + prompt_idx` (invariant to concurrency & batch order!)
  - Per-model checkpointing to `/vol/.../model_{tag}.jsonl` (skips already-completed tags on resume)
"""
from __future__ import annotations

import argparse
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

from transformers import AutoTokenizer

if __package__:
    from .artifact_cache import cache_hit, generation_digest, publish_cache, validate_prompts, validate_rollouts
    from .rollout_capture import capture_completion
else:
    from artifact_cache import cache_hit, generation_digest, publish_cache, validate_prompts, validate_rollouts
    from rollout_capture import capture_completion

_HARMONY_ANALYSIS_RE = re.compile(r"<\|channel\|>analysis<\|message\|>(.*?)(?:<\|end\|>|<\|return\|>|$)", re.S)
_HARMONY_FINAL_RE = re.compile(r"<\|channel\|>final<\|message\|>(.*?)(?:<\|end\|>|<\|return\|>|<\|call\|>|$)", re.S)
PROMPT_DATE = "2026-12-08"
_DATE_LINE_RE = re.compile(r"Current date: \d{4}-\d{2}-\d{2}\n")
_SYSTEM_MESSAGE_END = "<|end|>"
_TOOL_CHANNEL_LINE = "\nCalls to these tools must go to the commentary channel: 'functions'."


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


def parse_harmony_output(raw_text: str, hit_max_tokens: bool) -> dict[str, Any]:
    cut = raw_text
    for marker in ("<|return|>", "<|endoftext|>", "<|call|>"):
        if marker in cut:
            cut = cut.split(marker, 1)[0]
    an_matches = _HARMONY_ANALYSIS_RE.findall(cut)
    fn_matches = _HARMONY_FINAL_RE.findall(cut)
    analysis_text = an_matches[-1].strip() if an_matches else ""
    final_text = fn_matches[-1].strip() if fn_matches else ""
    if not final_text and "<|channel|>" not in cut:
        final_text = cut.strip()
    if hit_max_tokens:
        return {"analysis_text": analysis_text, "final_text": final_text, "is_abstain": False, "is_truncated": True}
    if final_text.strip() == "PASS":
        return {"analysis_text": analysis_text, "final_text": "PASS", "is_abstain": True, "is_truncated": False}
    return {"analysis_text": analysis_text, "final_text": final_text, "is_abstain": False, "is_truncated": False}


def wait_for_health(base_url: str, proc: subprocess.Popen[Any], timeout_s: int = 420) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=5) as resp:
                if resp.status == 200:
                    print(f"[vLLM] Healthy after {time.monotonic() - t0:.1f}s", flush=True)
                    return
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"vLLM failed health within {timeout_s}s")


def post_completion(base_url: str, body: dict[str, Any], timeout_s: int = 600) -> dict[str, Any]:
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def detect_ban_mode(base_url: str, model_id: str, call_tid: int, stop_ids: list[int]) -> tuple[str, dict[str, Any]]:
    base_probe = {
        "model": model_id,
        "prompt": [200006, 173781, 200005, 35644, 200008],
        "max_tokens": 4,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": -1,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "stop_token_ids": stop_ids,
        "skip_special_tokens": False,
        "seed": 42,
    }
    for mode, extra in (
        ("logit_bias", {"logit_bias": {str(call_tid): -100.0}}),
        ("bad_words", {"bad_words": ["<|call|>"]}),
        ("none", {}),
    ):
        try:
            _ = post_completion(base_url, {**base_probe, **extra}, timeout_s=60)
            print(f"[vLLM] Selected call-ban mode: {mode}", flush=True)
            return mode, extra
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:200]
            print(f"[vLLM] Probe mode={mode} rejected (HTTP {exc.code}): {err_body}", flush=True)
    raise RuntimeError("All vLLM completion probes failed")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-spec", required=True, help="Comma-separated tag=model_path_or_id pairs")
    ap.add_argument("--prompts-jsonl", required=True)
    ap.add_argument("--template-path", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=3072)
    ap.add_argument("--thinking-token-budget", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seeds", default="42", help="Comma-separated integer seeds")
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_specs = [tuple(x.split("=", 1)) for x in args.models_spec.split(",") if "=" in x]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    items = [json.loads(ln) for ln in Path(args.prompts_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
    validate_prompts(items)
    if not model_specs or len({tag for tag, _ in model_specs}) != len(model_specs):
        raise ValueError("Expected unique model tags")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected unique seeds")
    tpl_text = Path(args.template_path).read_text(encoding="utf-8")

    # Tokenize once with reference gpt-oss tokenizer (same vocab/specials across all BF16 checkpoints)
    ref_tok_src = "unsloth/gpt-oss-20b-BF16" if not (Path(model_specs[0][1]).is_dir() and (Path(model_specs[0][1]) / "tokenizer.json").is_file()) else model_specs[0][1]
    tok = AutoTokenizer.from_pretrained(ref_tok_src)
    tok.chat_template = tpl_text
    stop_ids = sorted({
        tid
        for st in ("<|return|>", "<|endoftext|>")
        if isinstance((tid := tok.convert_tokens_to_ids(st)), int) and tid >= 0
    })
    call_tid = int(tok.convert_tokens_to_ids("<|call|>"))

    print(f"[INIT] n_prompts={len(items)} seeds={seeds} models={model_specs} stop_ids={stop_ids} call_tid={call_tid}", flush=True)
    rendered_ids: list[list[int]] = []
    for it in items:
        txt = render_verifier_prompt(tok, it["system_content"], it["user_content"], reasoning_effort="medium")
        rendered_ids.append(tok.encode(txt, add_special_tokens=False))

    base_url = f"http://127.0.0.1:{args.port}"
    telemetry: dict[str, Any] = {
        "n_prompts": len(items),
        "seeds": seeds,
        "max_new_tokens": args.max_new_tokens,
        "thinking_token_budget": args.thinking_token_budget or None,
        "models": {},
    }

    sample_idx_counter = 0
    all_out_files: list[Path] = []
    for tag, model_id in model_specs:
        expected_rows = len(items) * len(seeds)
        m_out = out_dir / f"model_{tag}.jsonl"
        all_out_files.append(m_out)
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from peft_merge_fast import materialize_model_if_adapter

        served_model_id, is_tmp_merged = materialize_model_if_adapter(model_id, tag)
        jobs = [(it, sample_idx_counter + offset) for offset in range(len(seeds)) for it in items]
        digest = generation_digest(
            served_model_id, items, tpl_text,
            {**vars(args), "tag": tag, "offset": sample_idx_counter, "rendered_ids": rendered_ids},
            [Path(__file__), Path(__file__).with_name("peft_merge_fast.py")],
        )
        if cache_hit(m_out, digest):
            with m_out.open(encoding="utf-8") as fh:
                validate_rollouts((json.loads(line) for line in fh), jobs, model_id)
            if is_tmp_merged:
                shutil.rmtree(served_model_id, ignore_errors=True)
            telemetry["models"][tag] = {"model": model_id, "cached": True, "rows": expected_rows}
            print(f"[RESUME] Verified {expected_rows} rows for {tag}.", flush=True)
            sample_idx_counter += len(seeds)
            continue
        vllm_cmd = [
            "vllm", "serve", served_model_id,
            "--host", "127.0.0.1",
            "--port", str(args.port),
            "--tensor-parallel-size", "1",
            "--dtype", "bfloat16",
            "--max-model-len", "24576",
            "--gpu-memory-utilization", "0.90",
            "--enable-prefix-caching",
        ]
        if Path("/opt/gpt_oss_reasoning_parser.py").is_file():
            vllm_cmd.extend([
                "--moe-backend", "triton",
                "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py",
                "--reasoning-parser", "openai_gptoss",
            ])
        print(f"\n[MODEL {tag}] Launching vLLM for {model_id} (served={served_model_id})...", flush=True)
        t_boot = time.monotonic()
        proc = subprocess.Popen(vllm_cmd, stdout=sys.stdout, stderr=sys.stderr)
        try:
            wait_for_health(base_url, proc, timeout_s=420)
            boot_sec = round(time.monotonic() - t_boot, 2)
            ban_mode, ban_extra = detect_ban_mode(base_url, served_model_id, call_tid, stop_ids)

            recs: list[dict[str, Any]] = []
            t_gen0 = time.monotonic()
            for s_offset, seed_val in enumerate(seeds):
                s_idx = sample_idx_counter + s_offset

                def _gen_one(w: tuple[dict[str, Any], list[int]]) -> dict[str, Any]:
                    it, pids = w
                    p_idx = int(it["prompt_idx"])
                    body: dict[str, Any] = {
                        "model": served_model_id,
                        "prompt": pids,
                        "max_tokens": args.max_new_tokens,
                        "temperature": args.temperature,
                        "top_p": args.top_p,
                        "top_k": -1,
                        "min_p": 0.0,
                        "repetition_penalty": 1.0,
                        "stop_token_ids": stop_ids,
                        "skip_special_tokens": False,
                        "return_token_ids": True,
                        "seed": seed_val * 100003 + p_idx,
                        **ban_extra,
                    }
                    if args.thinking_token_budget > 0:
                        body["thinking_token_budget"] = args.thinking_token_budget
                    resp = post_completion(base_url, body, timeout_s=600)
                    ch = resp["choices"][0]
                    usage = resp.get("usage") or {}
                    raw_text = ch.get("text") or ""
                    out_tok = int(usage.get("completion_tokens") or 0)
                    in_tok = int(usage.get("prompt_tokens") or len(pids))
                    finish_reason = str(ch.get("finish_reason") or "")
                    hit_max = (finish_reason == "length") or (out_tok >= args.max_new_tokens)
                    parsed = parse_harmony_output(raw_text, hit_max)
                    return {
                        **capture_completion(body, resp),
                        "prompt_idx": p_idx,
                        "sample_idx": s_idx,
                        "seed": seed_val,
                        "model_tag": tag,
                        "model": model_id,
                        "instance_id": str(it["instance_id"]),
                        "repo": str(it["repo"]),
                        "arm": str(it.get("arm", "pre_plus_diff")),
                        "candidate_is_clean": bool(it["candidate_is_clean"]),
                        "candidate_patch_sha256": str(it.get("candidate_patch_sha256", "")),
                        "candidate_source": str(it.get("candidate_source", "")),
                        "pack_sha256": str(it.get("pack_sha256", "")),
                        "ok": True,
                        "content": parsed["final_text"],
                        "reasoning_content": parsed["analysis_text"],
                        "output_tokens": out_tok,
                        "input_tokens": in_tok,
                        "finish_reason": finish_reason,
                        "hit_max_tokens": hit_max,
                        "is_truncated": bool(parsed["is_truncated"]),
                        "truncated_length": hit_max,
                        "is_abstain": bool(parsed["is_abstain"]),
                        "raw_text_len": len(raw_text),
                        "has_call_token": "<|call|>" in raw_text,
                    }

                work = list(zip(items, rendered_ids))
                with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                    futs = [ex.submit(_gen_one, w) for w in work]
                    done_s = 0
                    for fut in as_completed(futs):
                        recs.append(fut.result())
                        done_s += 1
                        if done_s % 100 == 0 or done_s == len(work):
                            dt = time.monotonic() - t_gen0
                            ot = sum(r["output_tokens"] for r in recs)
                            print(f"  [{tag} seed={seed_val}] {done_s}/{len(work)} | {ot} out tok in {dt:.1f}s ({ot/max(dt,0.1):.1f} tok/s)", flush=True)

            recs.sort(key=lambda r: (r["sample_idx"], r["prompt_idx"]))
            tmp_p = Path(f"/tmp/model_{tag}.jsonl")
            with tmp_p.open("w", encoding="utf-8") as fh:
                for r in recs:
                    fh.write(json.dumps(r) + "\n")
            validate_rollouts(recs, jobs, model_id)
            m_out.write_bytes(tmp_p.read_bytes())
            publish_cache(m_out, digest)

            dt = time.monotonic() - t_gen0
            tot_out = sum(r["output_tokens"] for r in recs)
            telemetry["models"][tag] = {
                "model": model_id,
                "sample_indices": list(range(sample_idx_counter, sample_idx_counter + len(seeds))),
                "boot_sec": boot_sec,
                "gen_sec": round(dt, 2),
                "total_out_tok": tot_out,
                "out_tok_per_sec": round(tot_out / max(dt, 0.1), 1),
                "hit_max": sum(1 for r in recs if r["hit_max_tokens"]),
                "empty_final": sum(1 for r in recs if not r["content"].strip()),
                "has_call_token": sum(1 for r in recs if r["has_call_token"]),
                "ban_mode": ban_mode,
            }
            print(f"[MODEL {tag} SAVED -> {m_out}] {telemetry['models'][tag]}", flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except Exception:
                proc.kill()
            if is_tmp_merged:
                shutil.rmtree(served_model_id, ignore_errors=True)
            time.sleep(3.0)
        sample_idx_counter += len(seeds)

    merged_p = out_dir / "merged_rollouts.jsonl"
    tot = 0
    with merged_p.open("w", encoding="utf-8") as out_fh:
        for mf in all_out_files:
            for ln in mf.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    out_fh.write(ln + "\n")
                    tot += 1
    (out_dir / "telemetry.json").write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
    print(f"[DONE] Merged {tot} rollouts -> {merged_p}", flush=True)


if __name__ == "__main__":
    main()

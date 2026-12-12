"""100% HF-Jobs-Native vLLM Evaluator & Sharded Rollout Generator (H200 / RTX-PRO-6000, $0 Modal).

Runs `vllm_eval_runner.py` (for Val / Train-Dev parity evals) OR sharded K-rollout generation directly on
HF Jobs GPUs (`public.ecr.aws/whitecircle/halo:vllm-0.32.0` or `vllm/vllm-openai:latest`) mounted with
`hf://buckets/sidsri06/halo-runs:/vol:rw`, reading private HF Hub checkpoints via `HF_TOKEN` and writing
all shards & merged outputs straight back to the HF bucket and local disk.

Subcommands:
  - `eval`     : Evaluate one or more models (`tag=repo_id,...`) on Val or Train-Dev on 1x HF H200
  - `rollouts` : Generate variable-K rollouts across N parallel 1x HF H200 jobs
  - `_worker-rollout` : Internal in-container rollout shard worker
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

if __package__:
    from .artifact_cache import cache_hit, generation_digest, publish_cache, rollout_jobs, validate_prompts, validate_rollouts
    from .rollout_capture import capture_completion
else:
    from artifact_cache import cache_hit, generation_digest, publish_cache, rollout_jobs, validate_prompts, validate_rollouts
    from rollout_capture import capture_completion

DEFAULT_VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"
BUCKET_ID = "sidsri06/halo-runs"

_HARMONY_ANALYSIS_RE = re.compile(r"<\|channel\|>analysis<\|message\|>(.*?)(?:<\|end\|>|<\|return\|>|$)", re.S)
_HARMONY_FINAL_RE = re.compile(r"<\|channel\|>final<\|message\|>(.*?)(?:<\|end\|>|<\|return\|>|<\|call\|>|$)", re.S)
PROMPT_DATE = "2026-12-08"
_DATE_LINE_RE = re.compile(r"Current date: \d{4}-\d{2}-\d{2}\n")
_SYSTEM_MESSAGE_END = "<|end|>"
_TOOL_CHANNEL_LINE = "\nCalls to these tools must go to the commentary channel: 'functions'."


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _render_verifier_prompt(tok: Any, sys_txt: str, usr_txt: str, reasoning_effort: str = "medium") -> str:
    text = tok.apply_chat_template(
        [{"role": "system", "content": sys_txt}, {"role": "user", "content": usr_txt}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=reasoning_effort,
    )
    sys_msg, end, rest = text.partition(_SYSTEM_MESSAGE_END)
    if not end or len(_DATE_LINE_RE.findall(sys_msg)) != 1:
        raise ValueError("Rendered system message missing single 'Current date:' line.")
    sys_msg = _DATE_LINE_RE.sub(f"Current date: {PROMPT_DATE}\n", sys_msg)
    sys_msg = sys_msg.replace(_TOOL_CHANNEL_LINE, "")
    return sys_msg + end + rest


def _parse_harmony(raw_text: str, hit_max: bool) -> dict[str, Any]:
    cut = raw_text
    for m in ("<|return|>", "<|endoftext|>", "<|call|>"):
        if m in cut:
            cut = cut.split(m, 1)[0]
    an = _HARMONY_ANALYSIS_RE.findall(cut)
    fn = _HARMONY_FINAL_RE.findall(cut)
    analysis_text = an[-1].strip() if an else ""
    final_text = fn[-1].strip() if fn else ""
    if not final_text and "<|channel|>" not in cut:
        final_text = cut.strip()
    if hit_max:
        return {"analysis_text": analysis_text, "final_text": final_text, "is_abstain": False, "is_truncated": True}
    if final_text.strip() == "PASS":
        return {"analysis_text": analysis_text, "final_text": "PASS", "is_abstain": True, "is_truncated": False}
    return {"analysis_text": analysis_text, "final_text": final_text, "is_abstain": False, "is_truncated": False}


def _worker_rollout(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    job_dir = Path(args.job_dir)
    out_shard = job_dir / f"shard_{args.shard_idx}.jsonl"
    prompts_subset = _load_jsonl(job_dir / f"in_shard_{args.shard_idx}.jsonl")
    tpl_text = (job_dir / "gpt-oss-harmony-verifier.jinja").read_text(encoding="utf-8")

    jobs = rollout_jobs(prompts_subset, args.k_broken, args.k_clean)

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from peft_merge_fast import materialize_model_if_adapter

    served_model_id, is_tmp_merged = materialize_model_if_adapter(args.model_id, f"roll_{args.shard_idx}")
    digest = generation_digest(
        served_model_id, prompts_subset, tpl_text, vars(args),
        [Path(__file__), Path(__file__).with_name("peft_merge_fast.py")],
    )
    if cache_hit(out_shard, digest):
        validate_rollouts(_load_jsonl(out_shard), jobs, args.model_id)
        if is_tmp_merged:
            shutil.rmtree(served_model_id, ignore_errors=True)
        print(f"[HF ROLLOUT SHARD {args.shard_idx}] Verified {len(jobs)} cached rows.", flush=True)
        return
    tok = AutoTokenizer.from_pretrained(served_model_id)
    tok.chat_template = tpl_text
    stop_ids = sorted({
        tid for st in ("<|return|>", "<|endoftext|>")
        if isinstance((tid := tok.convert_tokens_to_ids(st)), int) and tid >= 0
    })
    call_tid = int(tok.convert_tokens_to_ids("<|call|>"))

    pids_by_pidx: dict[int, list[int]] = {}
    for pr in prompts_subset:
        pidx = int(pr["prompt_idx"])
        txt = _render_verifier_prompt(tok, pr["system_content"], pr["user_content"], reasoning_effort="medium")
        pids_by_pidx[pidx] = tok.encode(txt, add_special_tokens=False)

    port = 8000
    base_url = f"http://127.0.0.1:{port}"
    vllm_cmd = [
        "vllm", "serve", served_model_id,
        "--host", "127.0.0.1",
        "--port", str(port),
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

    t0 = time.monotonic()
    proc = subprocess.Popen(vllm_cmd, stdout=sys.stdout, stderr=sys.stderr)
    try:
        t_boot = time.monotonic()
        while time.monotonic() - t_boot < 480:
            if proc.poll() is not None:
                raise RuntimeError(f"vLLM exited early rc={proc.returncode}")
            try:
                with urllib.request.urlopen(f"{base_url}/health", timeout=5) as resp:
                    if resp.status == 200:
                        print(f"[HF ROLLOUT SHARD {args.shard_idx}] vLLM healthy in {time.monotonic()-t_boot:.1f}s", flush=True)
                        break
            except Exception:
                pass
            time.sleep(2.0)
        else:
            raise TimeoutError("vLLM failed health within 480s")

        # Detect logit_bias vs bad_words support for <|call|> ban
        ban_extra: dict[str, Any] = {"logit_bias": {str(call_tid): -100.0}}
        probe_body = {
            "model": served_model_id,
            "prompt": [200006, 173781, 200005, 35644, 200008],
            "max_tokens": 4,
            "temperature": 0.6,
            "stop_token_ids": stop_ids,
            "skip_special_tokens": False,
            **ban_extra,
        }
        try:
            req = urllib.request.Request(
                f"{base_url}/v1/completions",
                data=json.dumps(probe_body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60):
                pass
        except Exception:
            ban_extra = {"bad_words": ["<|call|>"]}

        def _one(job: tuple[dict[str, Any], int]) -> dict[str, Any]:
            pr, s_idx = job
            pidx = int(pr["prompt_idx"])
            pids = pids_by_pidx[pidx]
            seed_val = args.seed_base + pidx * 100 + s_idx
            body = {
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
                "include_stop_str_in_output": True,
                "return_token_ids": True,
                "seed": seed_val,
                **ban_extra,
            }
            req = urllib.request.Request(
                f"{base_url}/v1/completions",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=600) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            ch = data["choices"][0]
            raw_txt = str(ch.get("text") or "")
            fin = str(ch.get("finish_reason") or "")
            usage = data.get("usage") or {}
            out_tok = int(usage.get("completion_tokens") or 0)
            in_tok = int(usage.get("prompt_tokens") or len(pids))
            hit_max = fin == "length" or out_tok >= args.max_new_tokens
            parsed = _parse_harmony(raw_txt, hit_max)
            return {
                **capture_completion(body, data),
                "ok": True,
                "prompt_idx": pidx,
                "sample_idx": s_idx,
                "seed": seed_val,
                "instance_id": pr["instance_id"],
                "repo": pr["repo"],
                "candidate_is_clean": bool(pr["candidate_is_clean"]),
                "candidate_patch_sha256": pr.get("candidate_patch_sha256", ""),
                "candidate_source": pr.get("candidate_source", ""),
                "arm": pr.get("arm", "pre_plus_diff"),
                "pack_sha256": pr.get("pack_sha256", ""),
                "model": args.model_id,
                "content": parsed["final_text"],
                "reasoning_content": parsed["analysis_text"],
                "raw_text_len": len(raw_txt),
                "has_call_token": "<|call|>" in raw_txt,
                "finish_reason": fin,
                "hit_max_tokens": hit_max,
                "truncated_length": hit_max,
                "is_truncated": parsed["is_truncated"],
                "is_abstain": parsed["is_abstain"],
                "input_tokens": in_tok,
                "output_tokens": out_tok,
            }

        recs: list[dict[str, Any]] = []
        t_gen0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = [ex.submit(_one, j) for j in jobs]
            for done, fut in enumerate(as_completed(futs), 1):
                recs.append(fut.result())
                if done % 100 == 0 or done == len(jobs):
                    dt = max(0.1, time.monotonic() - t_gen0)
                    tot_ot = sum(r["output_tokens"] for r in recs)
                    print(f"[HF ROLLOUT SHARD {args.shard_idx}] {done}/{len(jobs)} | {tot_ot/dt:.0f} out tok/s", flush=True)
        recs.sort(key=lambda r: (r["prompt_idx"], r["sample_idx"]))
        validate_rollouts(recs, jobs, args.model_id)
        _write_jsonl(out_shard, recs)
        publish_cache(out_shard, digest)
        print(f"[HF ROLLOUT SHARD {args.shard_idx}] Saved {len(recs)} rows -> {out_shard} ({time.monotonic()-t0:.1f}s)", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        if is_tmp_merged:
            shutil.rmtree(served_model_id, ignore_errors=True)


def cmd_eval(args: argparse.Namespace) -> None:
    from huggingface_hub import HfApi, Volume

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN missing; source ~/.config/halo-competition/keys.env")
    api = HfApi(token=token)

    script_dir = Path(__file__).resolve().parent
    prefix = f"vllm_evals/{args.run_tag}"
    api.batch_bucket_files(
        bucket_id=BUCKET_ID,
        add=[
            (str(script_dir / "vllm_eval_runner.py"), f"{prefix}/vllm_eval_runner.py"),
            (str(script_dir / "artifact_cache.py"), f"{prefix}/artifact_cache.py"),
            (str(script_dir / "rollout_capture.py"), f"{prefix}/rollout_capture.py"),
            (str(script_dir / "peft_merge_fast.py"), f"{prefix}/peft_merge_fast.py"),
            (str(script_dir / "harness" / "gpt-oss-harmony-verifier.jinja"), f"{prefix}/gpt-oss-harmony-verifier.jinja"),
            (str(args.prompts_jsonl.expanduser().resolve()), f"{prefix}/prompts.jsonl"),
        ],
    )
    cmd = [
        "python3",
        f"/vol/{prefix}/vllm_eval_runner.py",
        "--models-spec", args.models_spec,
        "--prompts-jsonl", f"/vol/{prefix}/prompts.jsonl",
        "--template-path", f"/vol/{prefix}/gpt-oss-harmony-verifier.jinja",
        "--out-dir", f"/vol/{prefix}/out",
        "--max-new-tokens", str(args.max_new_tokens),
        "--seeds", args.seeds,
        "--concurrency", str(args.concurrency),
    ]
    max_pull_retries = 5
    for attempt in range(max_pull_retries):
        job = api.run_job(
            image=args.image,
            command=cmd,
            flavor=args.flavor,
            timeout=args.timeout,
            scheduling_timeout="30m",
            name=f"hf-eval-{args.run_tag}",
            namespace="sidsri06",
            secrets={"HF_TOKEN": token},
            env={"HF_HOME": "/tmp/hf_cache"},
            volumes=[Volume(type="bucket", source=BUCKET_ID, mount_path="/vol")],
        )
        print(json.dumps({"job_id": job.id, "attempt": attempt + 1, "run_tag": args.run_tag, "flavor": args.flavor, "image": args.image}, indent=2), flush=True)

        import socket
        socket.setdefaulttimeout(30)
        os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
        failed_pull = False
        while True:
            time.sleep(20)
            poll_api = HfApi(token=token)
            try:
                info = poll_api.inspect_job(job_id=job.id, namespace="sidsri06")
            except Exception as exc:
                if "429" in str(exc) or isinstance(exc, (TimeoutError, OSError)):
                    time.sleep(30)
                    continue
                raise
            st = info.status.stage
            msg = str(getattr(info.status, "message", "") or "")
            if st in ("COMPLETED", "ERROR", "CANCELED", "TIMEOUT"):
                print(f"[HF EVAL {args.run_tag}] Job {job.id} -> {st} {msg[:160]}", flush=True)
                if st == "COMPLETED":
                    break
                if ("ErrImagePull" in msg or "429" in msg or "toomanyrequests" in msg) and attempt + 1 < max_pull_retries:
                    print(f"[HF EVAL {args.run_tag}] Transient ECR pull 429 -> retrying in 25s...", flush=True)
                    time.sleep(25)
                    failed_pull = True
                    break
                try:
                    print("\n".join(list(api.fetch_job_logs(job_id=job.id))[-40:]), flush=True)
                except Exception:
                    pass
                raise RuntimeError(f"HF eval job {job.id} failed stage={st} msg={msg[:200]}")
        if not failed_pull:
            break

    out_d = args.local_out_dir / args.run_tag
    out_d.mkdir(parents=True, exist_ok=True)
    api.download_bucket_files(
        bucket_id=BUCKET_ID,
        files=[
            (f"{prefix}/out/merged_rollouts.jsonl", str(out_d / "merged_rollouts.jsonl")),
            (f"{prefix}/out/telemetry.json", str(out_d / "telemetry.json")),
        ],
    )
    print(f"[HF EVAL {args.run_tag}] Downloaded -> {out_d}", flush=True)


def cmd_rollouts(args: argparse.Namespace) -> None:
    from huggingface_hub import HfApi, Volume

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN missing; source ~/.config/halo-competition/keys.env")
    api = HfApi(token=token)

    prompts = _load_jsonl(args.prompts_jsonl)
    validate_prompts(prompts)
    n_gpus = max(1, min(args.n_gpus, len(prompts)))
    shards: list[list[dict[str, Any]]] = [[] for _ in range(n_gpus)]
    for i, pr in enumerate(prompts):
        shards[i % n_gpus].append(pr)

    prefix = f"vllm_rollouts/{args.run_tag}"
    script_p = Path(__file__).resolve()
    tpl_p = script_p.parent / "harness" / "gpt-oss-harmony-verifier.jinja"
    tmp_d = Path(tempfile.mkdtemp(prefix=f"hf_roll_{args.run_tag}_"))
    try:
        adds = [
            (str(script_p), f"{prefix}/hf_vllm_runner.py"),
            (str(script_p.parent / "artifact_cache.py"), f"{prefix}/artifact_cache.py"),
            (str(script_p.parent / "rollout_capture.py"), f"{prefix}/rollout_capture.py"),
            (str(script_p.parent / "peft_merge_fast.py"), f"{prefix}/peft_merge_fast.py"),
            (str(tpl_p), f"{prefix}/gpt-oss-harmony-verifier.jinja"),
        ]
        for i, sh in enumerate(shards):
            sp = tmp_d / f"in_shard_{i}.jsonl"
            _write_jsonl(sp, sh)
            adds.append((str(sp), f"{prefix}/in_shard_{i}.jsonl"))
        api.batch_bucket_files(bucket_id=BUCKET_ID, add=adds)

        active_jobs: dict[int, tuple[str, list[str], int]] = {}
        for i in range(n_gpus):
            cmd = [
                "python3",
                f"/vol/{prefix}/hf_vllm_runner.py",
                "_worker-rollout",
                "--job-dir", f"/vol/{prefix}",
                "--shard-idx", str(i),
                "--model-id", args.model_id,
                "--k-broken", str(args.k_broken),
                "--k-clean", str(args.k_clean),
                "--max-new-tokens", str(args.max_new_tokens),
                "--temperature", str(args.temperature),
                "--top-p", str(args.top_p),
                "--seed-base", str(args.seed_base),
                "--concurrency", str(args.concurrency),
            ]
            j = api.run_job(
                image=args.image,
                command=cmd,
                flavor=args.flavor,
                timeout=args.timeout,
                scheduling_timeout="30m",
                name=f"hf-roll-{args.run_tag}-g{i}",
                namespace="sidsri06",
                secrets={"HF_TOKEN": token},
                env={"HF_HOME": "/tmp/hf_cache"},
                volumes=[Volume(type="bucket", source=BUCKET_ID, mount_path="/vol")],
            )
            active_jobs[i] = (j.id, cmd, 1)
            time.sleep(10)
        print(f"[HF ROLLOUTS {args.run_tag}] Launched {len(active_jobs)} parallel `{args.flavor}` jobs: {[v[0] for v in active_jobs.values()]}", flush=True)

        import socket
        socket.setdefaulttimeout(30)
        os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
        done_ids: dict[int, str] = {}
        while len(done_ids) < len(active_jobs):
            time.sleep(20)
            poll_api = HfApi(token=token)
            for i in list(active_jobs):
                if i in done_ids:
                    continue
                jid, cmd, att = active_jobs[i]
                try:
                    info = poll_api.inspect_job(job_id=jid, namespace="sidsri06")
                except Exception as exc:
                    if "429" in str(exc) or isinstance(exc, (TimeoutError, OSError)):
                        time.sleep(30)
                        continue
                    raise
                st = info.status.stage
                msg = str(getattr(info.status, "message", "") or "")
                if st in ("COMPLETED", "ERROR", "CANCELED", "TIMEOUT"):
                    print(f"[HF ROLLOUTS {args.run_tag}] gpu {i} ({jid}) -> {st} {msg[:140]}", flush=True)
                    if st == "COMPLETED":
                        done_ids[i] = st
                    elif ("ErrImagePull" in msg or "429" in msg or "toomanyrequests" in msg) and att < 5:
                        print(f"[HF ROLLOUTS {args.run_tag}] gpu {i} transient ECR pull 429 -> retry {att+1}/5...", flush=True)
                        time.sleep(20)
                        nj = api.run_job(
                            image=args.image,
                            command=cmd,
                            flavor=args.flavor,
                            timeout=args.timeout,
                            scheduling_timeout="30m",
                            name=f"hf-roll-{args.run_tag}-g{i}-r{att+1}",
                            secrets={"HF_TOKEN": token},
                            env={"HF_HOME": "/tmp/hf_cache"},
                            volumes=[Volume(type="bucket", source=BUCKET_ID, mount_path="/vol")],
                        )
                        active_jobs[i] = (nj.id, cmd, att + 1)
                    else:
                        try:
                            print("\n".join(list(api.fetch_job_logs(job_id=jid))[-40:]), flush=True)
                        except Exception:
                            pass
                        raise RuntimeError(f"HF rollout gpu {i} ({jid}) failed stage={st} msg={msg[:200]}")

        dl = tmp_d / "dl"
        dl.mkdir(parents=True, exist_ok=True)
        api.download_bucket_files(
            bucket_id=BUCKET_ID,
            files=[(f"{prefix}/shard_{i}.jsonl", str(dl / f"shard_{i}.jsonl")) for i in range(n_gpus)],
        )
        merged: list[dict[str, Any]] = []
        for i in range(n_gpus):
            merged.extend(_load_jsonl(dl / f"shard_{i}.jsonl"))
        merged.sort(key=lambda r: (int(r["prompt_idx"]), int(r["sample_idx"])))
        validate_rollouts(merged, rollout_jobs(prompts, args.k_broken, args.k_clean), args.model_id)
        _write_jsonl(args.out_jsonl, merged)
        print(f"[HF ROLLOUTS {args.run_tag}] Merged {len(merged)} rows -> {args.out_jsonl}", flush=True)
    finally:
        import shutil
        shutil.rmtree(tmp_d, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="100% HF-Jobs-native vLLM evaluator and rollout generator.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("eval")
    p1.add_argument("--run-tag", required=True)
    p1.add_argument("--models-spec", required=True)
    p1.add_argument("--prompts-jsonl", type=Path, required=True)
    p1.add_argument("--local-out-dir", type=Path, default=Path.home() / ".halo_verifier_runs/splits_v4/val_parity_vllm")
    p1.add_argument("--max-new-tokens", type=int, default=3072)
    p1.add_argument("--seeds", default="42")
    p1.add_argument("--concurrency", type=int, default=96)
    p1.add_argument("--flavor", default="h200")
    p1.add_argument("--image", default=DEFAULT_VLLM_IMAGE)
    p1.add_argument("--timeout", default="1h")

    p2 = sub.add_parser("rollouts")
    p2.add_argument("--run-tag", required=True)
    p2.add_argument("--model-id", required=True)
    p2.add_argument("--prompts-jsonl", type=Path, required=True)
    p2.add_argument("--out-jsonl", type=Path, required=True)
    p2.add_argument("--n-gpus", type=int, default=2)
    p2.add_argument("--k-broken", type=int, default=8)
    p2.add_argument("--k-clean", type=int, default=4)
    p2.add_argument("--max-new-tokens", type=int, default=3072)
    p2.add_argument("--temperature", type=float, default=0.6)
    p2.add_argument("--top-p", type=float, default=0.95)
    p2.add_argument("--seed-base", type=int, default=42)
    p2.add_argument("--concurrency", type=int, default=96)
    p2.add_argument("--flavor", default="h200")
    p2.add_argument("--image", default=DEFAULT_VLLM_IMAGE)
    p2.add_argument("--timeout", default="2h")

    p3 = sub.add_parser("_worker-rollout")
    p3.add_argument("--job-dir", required=True)
    p3.add_argument("--shard-idx", type=int, required=True)
    p3.add_argument("--model-id", required=True)
    p3.add_argument("--k-broken", type=int, default=8)
    p3.add_argument("--k-clean", type=int, default=4)
    p3.add_argument("--max-new-tokens", type=int, default=3072)
    p3.add_argument("--temperature", type=float, default=0.6)
    p3.add_argument("--top-p", type=float, default=0.95)
    p3.add_argument("--seed-base", type=int, default=42)
    p3.add_argument("--concurrency", type=int, default=96)

    args = ap.parse_args()
    if args.cmd == "eval":
        cmd_eval(args)
    elif args.cmd == "rollouts":
        cmd_rollouts(args)
    elif args.cmd == "_worker-rollout":
        _worker_rollout(args)


if __name__ == "__main__":
    main()

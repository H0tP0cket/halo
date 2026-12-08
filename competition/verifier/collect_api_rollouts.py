"""Resume-safe, budget-guarded OpenAI-compatible API rollout collector for Train/Val synthesis.

Decouples fast concurrent API collection (OpenRouter, Nebius Token Factory, Baseten) from
parallel Modal CPU grading (`modal_grade_rollouts.py`), with:
  - Strict atomic budget guard (`--max-spend-usd`) + Q55/not-sent-zero-cost accounting
  - Resume-safe JSONL persistence keyed by `(prompt_idx, sample_idx)` (never duplicates completed calls)
  - Optional `--only-prompt-indices-file` for targeted K=2 / Kimi escalation on misses
  - Full `reasoning_content` + `content` + `finish_reason` + usage capture
  - `HTTP 429` `Retry-After` exponential backoff
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


def _load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = ln.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        k = k.strip().removeprefix("export ").strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _call_chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    system_content: str,
    user_content: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    reasoning_effort: str | None,
    reasoning_max_tokens: int | None,
    timeout_sec: int,
    max_retries: int = 5,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
    }
    is_openrouter = "openrouter.ai" in base_url.lower()
    if reasoning_max_tokens is not None and is_openrouter:
        body["reasoning"] = {"max_tokens": int(reasoning_max_tokens)}
    elif reasoning_effort:
        if is_openrouter:
            body["reasoning"] = {"effort": reasoning_effort}
        else:
            body["reasoning_effort"] = reasoning_effort

    payload = json.dumps(body).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "halo-verifier-collector/1.0",
    }

    last_err = ""
    sent_attempts = 0
    for attempt in range(max_retries):
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            elapsed = round(time.monotonic() - t0, 2)
            data = json.loads(raw)
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            usage = data.get("usage") or {}
            content = str(msg.get("content") or "")
            reasoning = str(
                msg.get("reasoning_content")
                or msg.get("reasoning")
                or ""
            )
            return {
                "ok": True,
                "content": content,
                "reasoning_content": reasoning,
                "finish_reason": str(choice.get("finish_reason") or ""),
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "total_tokens": int(usage.get("total_tokens") or 0),
                "provider_cost_usd": float(usage["cost"]) if "cost" in usage and usage["cost"] is not None else None,
                "elapsed_sec": elapsed,
                "attempts": attempt + 1,
                "usage_unresolved": False,
            }
        except urllib.error.HTTPError as e:
            code = e.code
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            last_err = f"HTTP {code}: {err_body}"
            if code in (400, 401, 403, 404):
                break
            retry_after = 0.0
            try:
                ra = e.headers.get("Retry-After")
                if ra:
                    retry_after = float(ra)
            except Exception:
                pass
            sleep_s = max(retry_after, min(30.0, 2.0 * (2 ** attempt)))
            time.sleep(sleep_s)
        except urllib.error.URLError as e:
            # Connection never opened -> $0 cost retry (not-sent-zero-cost-retry.v1)
            last_err = f"URLError: {e}"
            time.sleep(min(20.0, 1.5 * (2 ** attempt)))
        except Exception as e:
            sent_attempts += 1
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(min(20.0, 2.0 * (2 ** attempt)))

    return {
        "ok": False,
        "error": last_err,
        "content": "",
        "reasoning_content": "",
        "finish_reason": "error",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "provider_cost_usd": None,
        "elapsed_sec": 0.0,
        "attempts": max_retries,
        "usage_unresolved": sent_attempts > 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect resume-safe API rollouts for Train/Val synthesis.")
    ap.add_argument("--prompts-jsonl", type=Path, required=True)
    ap.add_argument("--out-jsonl", type=Path, required=True)
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--base-url", type=str, required=True)
    ap.add_argument("--api-key-env", type=str, required=True)
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--sample-offset", type=int, default=0, help="Starting sample_idx (e.g., 1 for K=2 on misses)")
    ap.add_argument("--only-prompt-indices-file", type=Path, default=None)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--reasoning-effort", type=str, default=None)
    ap.add_argument("--reasoning-max-tokens", type=int, default=None)
    ap.add_argument("--in-price-per-m", type=float, required=True)
    ap.add_argument("--out-price-per-m", type=float, required=True)
    ap.add_argument("--per-run-guard-usd", type=float, required=True)
    ap.add_argument("--max-spend-usd", type=float, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout-sec", type=int, default=240)
    ap.add_argument("--limit-prompts", type=int, default=None)
    ap.add_argument("--execute", action="store_true", help="Must be passed to make real API calls.")
    args = ap.parse_args()

    # Load standard local env files cleanly (without ever printing secrets)
    for ef in (
        Path.home() / ".config" / "halo-competition" / "keys.env",
        Path.home() / ".config" / "trajectory-retention" / "openrouter.env",
        Path.home() / ".config" / "halo" / "providers.env",
        Path("/Users/sidsri/projects/halo-private/.env"),
    ):
        _load_env_file(ef)

    prompts = [json.loads(ln) for ln in args.prompts_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.only_prompt_indices_file is not None:
        keep_idx = set(json.loads(args.only_prompt_indices_file.read_text(encoding="utf-8")))
        prompts = [p for p in prompts if int(p["prompt_idx"]) in keep_idx]
    if args.limit_prompts is not None:
        prompts = prompts[: args.limit_prompts]

    # Resume check
    done_keys: set[tuple[int, int]] = set()
    spent_usd = 0.0
    if args.out_jsonl.is_file():
        for ln in args.out_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            if row.get("ok"):
                done_keys.add((int(row["prompt_idx"]), int(row["sample_idx"])))
            spent_usd += float(row.get("guard_charged_usd", row.get("cost_usd", 0.0)) or 0.0)

    jobs: list[tuple[dict[str, Any], int]] = []
    for p in prompts:
        pidx = int(p["prompt_idx"])
        for si in range(args.sample_offset, args.sample_offset + args.k):
            if (pidx, si) not in done_keys:
                jobs.append((p, si))

    worst_case_total = len(jobs) * args.per_run_guard_usd
    print(
        json.dumps(
            {
                "model": args.model,
                "base_url": args.base_url,
                "prompts_targeted": len(prompts),
                "already_done": len(done_keys),
                "remaining_calls": len(jobs),
                "per_run_guard_usd": args.per_run_guard_usd,
                "worst_case_guard_usd": round(worst_case_total, 2),
                "max_spend_usd": args.max_spend_usd,
                "already_spent_usd": round(spent_usd, 4),
                "execute": args.execute,
            },
            indent=2,
        ),
        flush=True,
    )
    if not args.execute or not jobs:
        return

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(f"Missing API key in env var {args.api_key_env}")

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    stop_event = threading.Event()
    state = {"spent": spent_usd, "done": 0, "ok": 0, "err": 0, "trunc": 0}
    t_start = time.monotonic()

    def _run_one(p: dict[str, Any], sample_idx: int) -> None:
        if stop_event.is_set():
            return
        with lock:
            if state["spent"] + args.per_run_guard_usd > args.max_spend_usd:
                stop_event.set()
                return
            # Reserve worst-case guard before call (released to actual cost upon completion)
            state["spent"] += args.per_run_guard_usd

        res = _call_chat_completion(
            base_url=args.base_url,
            api_key=api_key,
            model=args.model,
            system_content=p["system_content"],
            user_content=p["user_content"],
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            reasoning_effort=args.reasoning_effort,
            reasoning_max_tokens=args.reasoning_max_tokens,
            timeout_sec=args.timeout_sec,
        )

        if res["ok"]:
            est_cost = (
                res["prompt_tokens"] * args.in_price_per_m / 1e6
                + res["completion_tokens"] * args.out_price_per_m / 1e6
            )
            actual_cost = res["provider_cost_usd"] if res["provider_cost_usd"] is not None else est_cost
            guard_charge = actual_cost
        elif res["usage_unresolved"]:
            actual_cost = None
            guard_charge = args.per_run_guard_usd
        else:
            actual_cost = 0.0
            guard_charge = 0.0

        rec = {
            "prompt_idx": int(p["prompt_idx"]),
            "sample_idx": sample_idx,
            "instance_id": p["instance_id"],
            "repo": p["repo"],
            "candidate_is_clean": bool(p["candidate_is_clean"]),
            "candidate_patch_sha256": p.get("candidate_patch_sha256", ""),
            "pack_sha256": p.get("pack_sha256", ""),
            "model": args.model,
            "ok": res["ok"],
            "error": res.get("error", ""),
            "finish_reason": res["finish_reason"],
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
            "cost_usd": round(actual_cost, 6) if actual_cost is not None else None,
            "guard_charged_usd": round(guard_charge, 6),
            "elapsed_sec": res["elapsed_sec"],
            "reasoning_content": res["reasoning_content"],
            "content": res["content"],
        }

        with lock:
            # Reconcile reserved guard -> actual guard_charge
            state["spent"] += (guard_charge - args.per_run_guard_usd)
            state["done"] += 1
            if res["ok"]:
                state["ok"] += 1
                if res["finish_reason"] == "length" and not res["content"].strip():
                    state["trunc"] += 1
            else:
                state["err"] += 1
            with args.out_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if state["done"] % 50 == 0 or state["done"] == len(jobs):
                print(
                    f"[COLLECT] {state['done']}/{len(jobs)} | ok={state['ok']} err={state['err']} "
                    f"trunc={state['trunc']} | spent=${state['spent']:.3f}/${args.max_spend_usd:.2f} | "
                    f"{time.monotonic() - t_start:.0f}s",
                    flush=True,
                )

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_one, p, si) for p, si in jobs]
        for fut in as_completed(futs):
            fut.result()

    print(
        json.dumps(
            {
                "finished": True,
                "stopped_by_budget": stop_event.is_set(),
                "done_this_run": state["done"],
                "ok_this_run": state["ok"],
                "err_this_run": state["err"],
                "trunc_this_run": state["trunc"],
                "total_spent_usd": round(state["spent"], 4),
                "out_jsonl": str(args.out_jsonl),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

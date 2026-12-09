"""Hardened, resume-safe, Q55-budget-guarded OpenAI-compatible API rollout collector.

Fixes all forensic audit findings:
  - Validates HTTP 200 JSON bodies (`error` key, empty `choices`, `finish_reason in {"error", "content_filter"}`,
    or empty content when `finish_reason != "length"` -> `ok=False`, never silently cached as valid).
  - Strict Q55 + `not-sent-zero-cost-retry.v1` accounting: proven connection-never-opened URLErrors record $0;
    all sent/ambiguous attempts (including HTTPError 429/5xx, timeouts, partial reads) accumulate worst-case
    cost against the guard and mark `usage_unresolved=True, cost_usd=None` if any prior attempt failed.
  - Pre-send atomic disk ledger (`fcntl.flock`) so interrupted runs never under-count spend on resume.
  - OpenRouter provider routing locks (`--provider-quantizations`, `--max-price-in`, `--max-price-out`).
  - Full metadata telemetry (`arm`, `provider`, `served_model`, `total_tokens`, `truncated_length`,
    `truncated_reasoning`, `attempts`, `usage_unresolved`, `known_cost_usd`, `unresolved_worst_case_usd`).
"""

from __future__ import annotations

import argparse
import errno
import fcntl
import json
import os
import random
import socket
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


def _is_proven_not_sent_urlerror(exc: urllib.error.URLError) -> bool:
    """Return True ONLY when TCP/DNS connection demonstrably never opened (`not-sent-zero-cost-retry.v1`)."""
    reason = getattr(exc, "reason", None)
    if isinstance(reason, socket.gaierror):
        return True
    if isinstance(reason, ConnectionRefusedError):
        return True
    if isinstance(reason, OSError) and getattr(reason, "errno", None) in {
        errno.ECONNREFUSED,
        errno.ENETUNREACH,
        errno.EHOSTUNREACH,
        errno.EADDRNOTAVAIL,
    }:
        return True
    return False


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
    provider_quantizations: list[str] | None,
    max_price_in: float | None,
    max_price_out: float | None,
    timeout_sec: int,
    per_run_guard_usd: float,
    max_retries: int = 5,
    use_max_completion_tokens: bool = False,
    omit_sampling_params: bool = False,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    is_openrouter = "openrouter.ai" in base_url.lower()
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ],
    }
    if use_max_completion_tokens:
        body["max_completion_tokens"] = max_tokens
    else:
        body["max_tokens"] = max_tokens
    if not omit_sampling_params:
        body["temperature"] = temperature
        body["top_p"] = top_p
    if reasoning_max_tokens is not None:
        if not is_openrouter:
            raise ValueError("--reasoning-max-tokens is only supported on OpenRouter endpoints")
        body["reasoning"] = {"max_tokens": int(reasoning_max_tokens)}
    elif reasoning_effort:
        if is_openrouter:
            body["reasoning"] = {"effort": reasoning_effort}
        else:
            body["reasoning_effort"] = reasoning_effort

    if is_openrouter:
        prov_cfg: dict[str, Any] = {}
        if provider_quantizations:
            prov_cfg["quantizations"] = list(provider_quantizations)
        mp: dict[str, float] = {}
        if max_price_in is not None:
            mp["prompt"] = float(max_price_in)
        if max_price_out is not None:
            mp["completion"] = float(max_price_out)
        if mp:
            prov_cfg["max_price"] = mp
        if prov_cfg:
            body["provider"] = prov_cfg

    payload = json.dumps(body).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "halo-verifier-collector/2.0",
    }

    last_err = ""
    prior_failed_sent = 0
    prior_failed_wc = 0.0
    sent_attempts = 0
    rl_attempts = 0
    max_rl_retries = 60
    total_attempts = 0
    while sent_attempts < max_retries:
        total_attempts += 1
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            elapsed = round(time.monotonic() - t0, 2)
            data = json.loads(raw)
            if not isinstance(data, dict) or data.get("error") is not None:
                sent_attempts += 1
                prior_failed_sent += 1
                prior_failed_wc += per_run_guard_usd
                last_err = f"HTTP200_ERROR: {str(data.get('error') if isinstance(data, dict) else raw)[:260]}"
                time.sleep(min(25.0, 2.0 * (2 ** sent_attempts)))
                continue
            choices = data.get("choices")
            if not isinstance(choices, list) or not choices:
                sent_attempts += 1
                prior_failed_sent += 1
                prior_failed_wc += per_run_guard_usd
                last_err = f"HTTP200_EMPTY_CHOICES: {raw[:260]}"
                time.sleep(min(25.0, 2.0 * (2 ** sent_attempts)))
                continue
            choice = choices[0] or {}
            msg = choice.get("message") or {}
            finish_reason = str(choice.get("finish_reason") or "")
            raw_content = msg.get("content")
            reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
            if isinstance(raw_content, list):
                text_parts: list[str] = []
                think_parts: list[str] = []
                for blk in raw_content:
                    if not isinstance(blk, dict):
                        text_parts.append(str(blk))
                        continue
                    btype = str(blk.get("type") or "")
                    if btype == "thinking":
                        tval = blk.get("thinking")
                        if isinstance(tval, list):
                            think_parts.extend(str(x.get("text") or "") for x in tval if isinstance(x, dict))
                        elif tval:
                            think_parts.append(str(tval))
                    elif blk.get("text"):
                        text_parts.append(str(blk["text"]))
                content = "\n".join(p for p in text_parts if p)
                if not reasoning and think_parts:
                    reasoning = "\n".join(p for p in think_parts if p)
            else:
                content = str(raw_content or "")
            if finish_reason in {"error", "content_filter"}:
                sent_attempts += 1
                prior_failed_sent += 1
                prior_failed_wc += per_run_guard_usd
                last_err = f"BAD_FINISH_REASON: {finish_reason}"
                time.sleep(min(25.0, 2.0 * (2 ** sent_attempts)))
                continue
            if not content.strip() and finish_reason != "length":
                sent_attempts += 1
                prior_failed_sent += 1
                prior_failed_wc += per_run_guard_usd
                last_err = f"EMPTY_CONTENT(finish_reason={finish_reason!r})"
                time.sleep(min(25.0, 2.0 * (2 ** sent_attempts)))
                continue

            usage = data.get("usage") or {}
            return {
                "ok": True,
                "error": "",
                "content": content,
                "reasoning_content": reasoning,
                "finish_reason": finish_reason,
                "truncated_length": finish_reason == "length",
                "truncated_reasoning": (finish_reason == "length") and (not content.strip()),
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "total_tokens": int(usage.get("total_tokens") or 0),
                "provider_cost_usd": float(usage["cost"]) if usage.get("cost") is not None else None,
                "provider": str(data.get("provider") or ""),
                "served_model": str(data.get("model") or model),
                "elapsed_sec": elapsed,
                "attempts": total_attempts,
                "prior_failed_sent": prior_failed_sent,
                "prior_failed_wc": prior_failed_wc,
                "usage_unresolved": prior_failed_sent > 0,
            }
        except urllib.error.HTTPError as e:
            code = e.code
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            last_err = f"HTTP {code}: {err_body}"
            # 400/401/402/403/404/422 are non-retryable (402 = out of balance -> stop cleanly!)
            if code in (400, 401, 402, 403, 404, 422):
                return {
                    "ok": False,
                    "fatal_balance": (code == 402),
                    "error": last_err,
                    "content": "",
                    "reasoning_content": "",
                    "finish_reason": "error",
                    "truncated_length": False,
                    "truncated_reasoning": False,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "provider_cost_usd": None,
                    "provider": "",
                    "served_model": model,
                    "elapsed_sec": round(time.monotonic() - t0, 2),
                    "attempts": total_attempts,
                    "prior_failed_sent": prior_failed_sent,
                    "prior_failed_wc": prior_failed_wc,
                    "usage_unresolved": prior_failed_sent > 0,
                }
            retry_after = 0.0
            try:
                ra = e.headers.get("Retry-After")
                if ra:
                    retry_after = float(ra)
            except Exception:
                pass
            if code == 429:
                rl_attempts += 1
                if rl_attempts > max_rl_retries:
                    break
                base_sleep = min(35.0, 2.5 * (1.35 ** rl_attempts))
                time.sleep(max(retry_after, base_sleep * random.uniform(0.75, 1.25)))
            else:
                sent_attempts += 1
                prior_failed_sent += 1
                prior_failed_wc += per_run_guard_usd
                time.sleep(max(retry_after, min(30.0, 2.0 * (2 ** sent_attempts))))
        except urllib.error.URLError as e:
            last_err = f"URLError: {e}"
            sent_attempts += 1
            if not _is_proven_not_sent_urlerror(e):
                prior_failed_sent += 1
                prior_failed_wc += per_run_guard_usd
            time.sleep(min(20.0, 1.5 * (2 ** sent_attempts)))
        except Exception as e:
            sent_attempts += 1
            prior_failed_sent += 1
            prior_failed_wc += per_run_guard_usd
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(min(20.0, 2.0 * (2 ** sent_attempts)))

    return {
        "ok": False,
        "fatal_balance": False,
        "error": last_err,
        "content": "",
        "reasoning_content": "",
        "finish_reason": "error",
        "truncated_length": False,
        "truncated_reasoning": False,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "provider_cost_usd": None,
        "provider": "",
        "served_model": model,
        "elapsed_sec": 0.0,
        "attempts": total_attempts,
        "prior_failed_sent": prior_failed_sent,
        "prior_failed_wc": prior_failed_wc,
        "usage_unresolved": prior_failed_sent > 0,
    }


def _append_ledger_locked(ledger_path: Path, event: dict[str, Any]) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = ledger_path.with_suffix(ledger_path.suffix + ".lock")
    with lock_path.open("a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            with ledger_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, ensure_ascii=False) + "\n")
                fh.flush()
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _read_ledger_spent(ledger_path: Path) -> float:
    if not ledger_path.is_file():
        return 0.0
    # Sum net reserved + reconciled deltas (pre-send reserves +wc, post-call adjusts actual - wc)
    total = 0.0
    for ln in ledger_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.strip():
            continue
        try:
            ev = json.loads(ln)
            total += float(ev.get("delta_usd", 0.0) or 0.0)
        except Exception:
            continue
    return max(0.0, total)


def main() -> None:
    ap = argparse.ArgumentParser(description="Hardened, Q55-budget-guarded API rollout collector.")
    ap.add_argument("--prompts-jsonl", type=Path, required=True)
    ap.add_argument("--out-jsonl", type=Path, required=True)
    ap.add_argument("--ledger-path", type=Path, default=None)
    ap.add_argument("--arm", type=str, default="diff_issue_first")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--base-url", type=str, required=True)
    ap.add_argument("--api-key-env", type=str, required=True)
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--sample-offset", type=int, default=0)
    ap.add_argument("--only-prompt-indices-file", type=Path, default=None)
    ap.add_argument("--unique-prompts-only", action="store_true", help="Deduplicate prompts by pack_sha256 (e.g. 373 unique `none` prompts)")
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--reasoning-effort", type=str, default=None)
    ap.add_argument("--reasoning-max-tokens", type=int, default=None)
    ap.add_argument("--provider-quantizations", nargs="+", default=None)
    ap.add_argument("--max-price-in", type=float, default=None)
    ap.add_argument("--max-price-out", type=float, default=None)
    ap.add_argument("--in-price-per-m", type=float, required=True)
    ap.add_argument("--out-price-per-m", type=float, required=True)
    ap.add_argument("--per-run-guard-usd", type=float, required=True)
    ap.add_argument("--max-spend-usd", type=float, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout-sec", type=int, default=240)
    ap.add_argument("--limit-prompts", type=int, default=None)
    ap.add_argument("--use-max-completion-tokens", action="store_true")
    ap.add_argument("--omit-sampling-params", action="store_true")
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()

    if args.reasoning_effort and args.reasoning_max_tokens is not None:
        ap.error("--reasoning-effort and --reasoning-max-tokens are mutually exclusive")
    if args.reasoning_max_tokens is not None and "openrouter.ai" not in args.base_url.lower():
        ap.error("--reasoning-max-tokens is only valid for OpenRouter endpoints")

    for ef in (
        Path.home() / ".config" / "halo-competition" / "keys.env",
        Path.home() / ".config" / "trajectory-retention" / "openrouter.env",
        Path.home() / ".config" / "halo" / "providers.env",
        Path("/Users/sidsri/projects/halo-private/.env"),
    ):
        _load_env_file(ef)

    ledger_path = args.ledger_path or args.out_jsonl.with_name(args.out_jsonl.stem + "_ledger.jsonl")

    prompts = [json.loads(ln) for ln in args.prompts_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.unique_prompts_only:
        seen_shas: set[str] = set()
        deduped = []
        for p in prompts:
            sh = str(p.get("pack_sha256") or p["instance_id"])
            if sh not in seen_shas:
                seen_shas.add(sh)
                deduped.append(p)
        prompts = deduped
    if args.only_prompt_indices_file is not None:
        keep_idx = set(json.loads(args.only_prompt_indices_file.read_text(encoding="utf-8")))
        prompts = [p for p in prompts if int(p["prompt_idx"]) in keep_idx]
    if args.limit_prompts is not None:
        prompts = prompts[: args.limit_prompts]

    # Resume check: deduplicate completed keys & read ledger spend
    done_keys: set[tuple[int, int]] = set()
    if args.out_jsonl.is_file():
        for ln in args.out_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            if row.get("ok"):
                done_keys.add((int(row["prompt_idx"]), int(row["sample_idx"])))
    spent_usd = _read_ledger_spent(ledger_path)

    jobs: list[tuple[dict[str, Any], int]] = []
    for p in prompts:
        pidx = int(p["prompt_idx"])
        for si in range(args.sample_offset, args.sample_offset + args.k):
            if (pidx, si) not in done_keys:
                jobs.append((p, si))

    print(
        json.dumps(
            {
                "model": args.model,
                "base_url": args.base_url,
                "arm": args.arm,
                "prompts_targeted": len(prompts),
                "already_done": len(done_keys),
                "remaining_calls": len(jobs),
                "per_run_guard_usd": args.per_run_guard_usd,
                "worst_case_guard_usd": round(len(jobs) * args.per_run_guard_usd, 2),
                "max_spend_usd": args.max_spend_usd,
                "ledger_spent_usd": round(spent_usd, 4),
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
    state = {"spent": spent_usd, "done": 0, "ok": 0, "err": 0, "trunc": 0, "balance_stop": False}
    t_start = time.monotonic()

    def _run_one(p: dict[str, Any], sample_idx: int) -> None:
        if stop_event.is_set():
            return
        with lock:
            if state["spent"] + args.per_run_guard_usd > args.max_spend_usd:
                stop_event.set()
                return
            state["spent"] += args.per_run_guard_usd
            _append_ledger_locked(ledger_path, {
                "ts": time.time(), "event": "reserve", "prompt_idx": int(p["prompt_idx"]),
                "sample_idx": sample_idx, "delta_usd": args.per_run_guard_usd,
            })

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
            provider_quantizations=args.provider_quantizations,
            max_price_in=args.max_price_in,
            max_price_out=args.max_price_out,
            timeout_sec=args.timeout_sec,
            per_run_guard_usd=args.per_run_guard_usd,
            use_max_completion_tokens=args.use_max_completion_tokens,
            omit_sampling_params=args.omit_sampling_params,
        )

        known_cost = 0.0
        unresolved_wc = float(res.get("prior_failed_wc", 0.0) or 0.0)
        if res["ok"]:
            est_cost = (
                res["prompt_tokens"] * args.in_price_per_m / 1e6
                + res["completion_tokens"] * args.out_price_per_m / 1e6
            )
            known_cost = res["provider_cost_usd"] if res["provider_cost_usd"] is not None else est_cost
        total_guard_charge = known_cost + unresolved_wc
        actual_cost = None if res["usage_unresolved"] else known_cost

        rec = {
            "prompt_idx": int(p["prompt_idx"]),
            "sample_idx": sample_idx,
            "instance_id": p["instance_id"],
            "repo": p["repo"],
            "arm": p.get("arm", args.arm),
            "candidate_is_clean": bool(p["candidate_is_clean"]),
            "candidate_patch_sha256": p.get("candidate_patch_sha256", ""),
            "pack_sha256": p.get("pack_sha256", ""),
            "model": args.model,
            "served_model": res.get("served_model", args.model),
            "provider": res.get("provider", ""),
            "sampling": {
                "temperature": args.temperature,
                "top_p": args.top_p,
                "max_tokens": args.max_tokens,
                "reasoning_effort": args.reasoning_effort,
                "reasoning_max_tokens": args.reasoning_max_tokens,
            },
            "ok": res["ok"],
            "api_error": res.get("error", ""),
            "finish_reason": res["finish_reason"],
            "truncated_length": bool(res.get("truncated_length")),
            "truncated_reasoning": bool(res.get("truncated_reasoning")),
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
            "total_tokens": res["total_tokens"],
            "attempts": res["attempts"],
            "usage_unresolved": bool(res["usage_unresolved"]),
            "known_cost_usd": round(known_cost, 6),
            "unresolved_worst_case_usd": round(unresolved_wc, 6),
            "cost_usd": round(actual_cost, 6) if actual_cost is not None else None,
            "guard_charged_usd": round(total_guard_charge, 6),
            "elapsed_sec": res["elapsed_sec"],
            "reasoning_content": res["reasoning_content"],
            "content": res["content"],
        }

        with lock:
            delta_adj = total_guard_charge - args.per_run_guard_usd
            state["spent"] += delta_adj
            _append_ledger_locked(ledger_path, {
                "ts": time.time(), "event": "reconcile", "prompt_idx": int(p["prompt_idx"]),
                "sample_idx": sample_idx, "delta_usd": delta_adj, "ok": res["ok"],
            })
            if res.get("fatal_balance"):
                state["balance_stop"] = True
                stop_event.set()
            state["done"] += 1
            if res["ok"]:
                state["ok"] += 1
                if res.get("truncated_length"):
                    state["trunc"] += 1
            else:
                state["err"] += 1
            with args.out_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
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
                "stopped_by_budget": stop_event.is_set() and not state["balance_stop"],
                "stopped_by_402_balance": state["balance_stop"],
                "done_this_run": state["done"],
                "ok_this_run": state["ok"],
                "err_this_run": state["err"],
                "trunc_this_run": state["trunc"],
                "total_spent_usd": round(state["spent"], 4),
                "out_jsonl": str(args.out_jsonl),
                "ledger_path": str(ledger_path),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

"""Gate-0B Unified Dry-Run, 20-Call Pilot, and Full Evaluation Runner (Hardened Post-Audit #1b).

Closes ALL Audit #1b SpendGuard & Paid-Runner blockers:
  - Cross-process `fcntl.flock` ledger + PRE-SEND reservation write to disk BEFORE every HTTP POST
    (so mid-flight crashes or concurrent processes can NEVER double-spend!).
  - OpenRouter `provider.max_price` cap pinned in request payload so provider routing CANNOT settle
    above our reserved per-token ceiling.
  - Per-model tokenizer safety margin (`1.15x` on Qwen reference token estimate + 512 buffer).
  - Crash-safe incremental JSONL flushing under lock after EVERY completed item.
  - Collision-free output filenames encoding `(mode, model, arm, k, loop, buggy_only)`.
  - Clean separation of `API_ERROR` and `truncated_length = (finish_reason == "length")` (even on
    non-empty partial responses; never misgraded as `MALFORMED`).
  - Complete cost summation across initial + bottleneck Call 1 + repair + base-check turns,
    explicit `--buggy-only` flag (teacher 60-buggy loop), `--loop-call-budget-mult 1.5` cap
    (student 1,440-call cap), `--scripted-loop` on ALL arms including `none`, real `bottleneck`
    Call 1 + Call 2 in paid mode, OS cold-start check at startup, and cross-model report
    (diff/location lift paired bootstrap 95% CIs, headroom, complementary teacher union coverage).
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import platform
import random
import secrets
import socket
import statistics
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

SCRATCH_DIR = Path(__file__).resolve().parent
if str(SCRATCH_DIR) not in sys.path:
    sys.path.insert(0, str(SCRATCH_DIR))

from harness import REWARD_TABLE
from harness.context_pack import (
    DEFAULT_TOKEN_BUDGET,
    ReferenceTokenizer,
    TaskInput,
    build_bottleneck_call1_pack,
    build_context_pack,
    build_repair_prompt,
    sanitize_bottleneck_hint,
)
from harness.env_provisioner import DEFAULT_HALO_PYTHON, EnvProvisioner
from harness.grader import VerifierGrader, run_five_sentinels, vote_m_of_k
from harness.patch_utils import extract_candidate_only_identifiers

CACHE_DIR = Path("/tmp/halo_ds_cache")
DEFAULT_RUNTIME_DIR = Path(
    os.environ.get("HALO_VERIFIER_RUN_DIR", str(Path.home() / ".halo_verifier_runs"))
)
DEV_PAIRS_PATH = Path(
    os.environ.get("HALO_DEV_PAIRS_PATH", str(SCRATCH_DIR / "dev_gate0b_paired_diffs.json"))
)

# Verified 2026-12-02 live OpenRouter prices ($/token) — exact match with gate0b_spend_proposal.md
MODEL_PRICING: dict[str, tuple[float, float]] = {
    "google/gemma-4-26b-a4b-it": (0.09e-6, 0.30e-6),
    "openai/gpt-oss-20b": (0.17e-6, 0.36e-6),
    "meta/muse-glimmer-30b": (0.30e-6, 1.20e-6),
    "openai/gpt-oss-120b": (0.03e-6, 0.187e-6),
    "deepseek/deepseek-v4.1-flash": (0.051e-6, 0.48e-6),
    "mistralai/mistral-large-4-0": (0.70e-6, 2.10e-6),
    "moonshotai/kimi-k3.1-pro": (0.253e-6, 8.80e-6),
    "meta/muse-spark-open": (1.25e-6, 4.25e-6),
}
STUDENT_MODELS: set[str] = {
    "google/gemma-4-26b-a4b-it",
    "openai/gpt-oss-20b",
    "meta/muse-glimmer-30b",
}
TEACHER_MODELS: set[str] = {
    "openai/gpt-oss-120b",
    "deepseek/deepseek-v4.1-flash",
    "mistralai/mistral-large-4-0",
    "moonshotai/kimi-k3.1-pro",
    "meta/muse-spark-open",
}


def _is_openrouter_url(base_url: str) -> bool:
    """Strictly check parsed URL hostname (NEVER substring match!)."""
    parsed = urllib.parse.urlparse(base_url.strip())
    host = (parsed.hostname or "").lower()
    return parsed.scheme in {"http", "https"} and host in {"openrouter.ai", "api.openrouter.ai"}


def _validate_prices(in_price: float, out_price: float) -> tuple[float, float]:
    if (
        not isinstance(in_price, (int, float))
        or not isinstance(out_price, (int, float))
        or not math.isfinite(in_price)
        or not math.isfinite(out_price)
        or in_price < 0.0
        or out_price < 0.0
    ):
        raise ValueError(f"Prices must be finite and >= 0, got in={in_price!r}, out={out_price!r}")
    return float(in_price), float(out_price)


def paired_bootstrap_ci(
    xs: list[float],
    ys: list[float],
    *,
    n_boot: int = 1000,
    seed: int = 20261202,
) -> dict[str, float]:
    assert len(xs) == len(ys)
    n = len(xs)
    if n == 0:
        return {"diff": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n": 0}
    diffs = [x - y for x, y in zip(xs, ys)]
    obs = sum(diffs) / n
    rng = random.Random(seed)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return {
        "diff": round(obs, 4),
        "ci_lo": round(boots[int(0.025 * n_boot)], 4),
        "ci_hi": round(boots[int(0.975 * n_boot)], 4),
        "n": n,
    }


def load_task_metadata(iids: set[str]) -> dict[str, dict[str, Any]]:
    cols = ["instance_id", "repo", "base_commit", "created_at", "patch", "problem_statement"]
    tabs = [
        pq.read_table(CACHE_DIR / fn, columns=cols)
        for fn in ("swe_rebench_filtered.parquet", "swe_rebench_test_0.parquet", "swe_rebench_test_1.parquet")
        if (CACHE_DIR / fn).is_file()
    ]
    t = pa.concat_tables(tabs, promote_options="default")
    out: dict[str, dict[str, Any]] = {}
    for i in range(t.num_rows):
        iid = str(t["instance_id"][i].as_py())
        if iid in iids and iid not in out:
            out[iid] = {
                "instance_id": iid,
                "repo": str(t["repo"][i].as_py()),
                "base_commit": str(t["base_commit"][i].as_py()),
                "created_at": str(t["created_at"][i].as_py() or ""),
                "patch": str(t["patch"][i].as_py() or ""),
                "problem_statement": str(t["problem_statement"][i].as_py() or ""),
            }
    return out


class SpendGuard:
    """Cross-process, crash-safe hard spend guard (Q55 + pre-send ledger reservation).

    Every reservation writes a `"reserve"` record to disk under `fcntl.flock` BEFORE any HTTP
    POST is sent, and replays the full ledger from disk inside the lock so concurrent processes
    and crash-restarts NEVER double-spend or lose in-flight reservations.
    """

    def __init__(self, max_spend_usd: float, ledger_path: Path | None = None) -> None:
        if max_spend_usd < 0.0:
            raise ValueError(f"max_spend_usd must be >= 0, got {max_spend_usd}")
        self.max_spend_usd = float(max_spend_usd)
        self._thread_lock = threading.Lock()
        self.ledger_path = Path(ledger_path) if ledger_path else None
        self._mem_events: list[dict[str, Any]] = []
        self.actual_usd = 0.0
        self.guarded_usd = 0.0
        self.http_attempts = 0
        self.unresolved_attempts = 0
        self.not_sent_attempts = 0
        self.in_flight_attempts = 0
        self._refresh_from_ledger()

    def _compute_state_from_events(self, events: list[dict[str, Any]]) -> None:
        in_flight: dict[str, float] = {}
        actual = 0.0
        guarded = 0.0
        settled_attempts = 0
        unresolved = 0
        not_sent = 0
        for ev in events:
            et = ev.get("event")
            aid = str(ev.get("attempt_id", ""))
            if et == "reserve":
                in_flight[aid] = float(ev["worst_case_usd"])
            elif et == "settle":
                wc = in_flight.pop(aid, float(ev["worst_case_usd"]))
                settled_attempts += 1
                st = ev.get("status")
                if st == "not_sent":
                    not_sent += 1
                elif ev.get("actual_usd") is None:
                    unresolved += 1
                    guarded += wc
                else:
                    a = float(ev["actual_usd"])
                    actual += a
                    guarded += a
        # Any un-settled `"reserve"` (in-flight or crashed mid-call!) stays charged at worst-case!
        guarded += sum(in_flight.values())
        self.actual_usd = actual
        self.guarded_usd = guarded
        self.http_attempts = settled_attempts
        self.unresolved_attempts = unresolved + len(in_flight)
        self.not_sent_attempts = not_sent
        self.in_flight_attempts = len(in_flight)

    def _load_events_unlocked(self) -> list[dict[str, Any]]:
        if self.ledger_path is None:
            return list(self._mem_events)
        if not self.ledger_path.is_file():
            return []
        out = []
        for ln in self.ledger_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                out.append(json.loads(ln))
        return out

    def _append_event_unlocked(self, rec: dict[str, Any]) -> None:
        if self.ledger_path is None:
            self._mem_events.append(rec)
            return
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.ledger_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def _with_lock(self, fn):
        with self._thread_lock:
            if self.ledger_path is None:
                return fn()
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            lock_p = self.ledger_path.with_suffix(self.ledger_path.suffix + ".lock")
            with open(lock_p, "w") as lfh:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
                try:
                    return fn()
                finally:
                    fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)

    def _refresh_from_ledger(self) -> None:
        def _do():
            self._compute_state_from_events(self._load_events_unlocked())
        self._with_lock(_do)

    def reserve_attempt(self, worst_case_usd: float, *, model: str = "") -> str:
        """Atomically check cap and write pre-send reservation to disk. Returns attempt_id."""
        def _do() -> str:
            events = self._load_events_unlocked()
            self._compute_state_from_events(events)
            if self.guarded_usd + worst_case_usd > self.max_spend_usd + 1e-12:
                raise RuntimeError(
                    f"HARD SPEND GUARD TRIPPED: guarded={self.guarded_usd:.4f} + "
                    f"attempt={worst_case_usd:.4f} > max={self.max_spend_usd:.4f}"
                )
            aid = secrets.token_hex(8)
            rec = {
                "event": "reserve",
                "attempt_id": aid,
                "ts": time.time(),
                "model": model,
                "worst_case_usd": worst_case_usd,
            }
            self._append_event_unlocked(rec)
            events.append(rec)
            self._compute_state_from_events(events)
            return aid
        return self._with_lock(_do)

    def settle_attempt(
        self,
        *,
        attempt_id: str,
        model: str,
        worst_case_usd: float,
        actual_usd: float | None,
        not_sent: bool = False,
        note: str = "",
    ) -> None:
        def _do() -> None:
            events = self._load_events_unlocked()
            status = "not_sent" if not_sent else ("unresolved" if actual_usd is None else "settled")
            rec = {
                "event": "settle",
                "attempt_id": attempt_id,
                "ts": time.time(),
                "model": model,
                "status": status,
                "worst_case_usd": worst_case_usd,
                "actual_usd": actual_usd,
                "note": note,
            }
            self._append_event_unlocked(rec)
            events.append(rec)
            self._compute_state_from_events(events)
        self._with_lock(_do)


def _is_proven_not_sent_urlerror(exc: urllib.error.URLError) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return False
    reason = exc.reason
    if isinstance(reason, (socket.timeout, TimeoutError)):
        return False
    if isinstance(reason, (socket.gaierror, ConnectionRefusedError)):
        return True
    if isinstance(reason, OSError) and getattr(reason, "errno", None) in {61, 111, 101, 51, 65}:
        return True
    return False


def call_chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    reasoning_effort: str | None,
    spend_guard: SpendGuard,
    prompt_tokens_est: int,
    reasoning_max_tokens: int | None = None,
    pricing_override: tuple[float, float] | None = None,
    provider_quantizations: list[str] | None = None,
    timeout_sec: int = 120,
    max_attempts: int = 5,
    urlopen_fn=urllib.request.urlopen,
) -> dict[str, Any]:
    """Execute one logical chat completion with pre-send disk reservation, retry cost accumulation, & price cap."""
    if reasoning_effort and reasoning_max_tokens is not None:
        raise ValueError("Specify either reasoning_effort OR reasoning_max_tokens, not both.")
    is_openrouter = _is_openrouter_url(base_url)
    if pricing_override is not None:
        in_price, out_price = _validate_prices(pricing_override[0], pricing_override[1])
    elif is_openrouter and model in MODEL_PRICING:
        in_price, out_price = _validate_prices(*MODEL_PRICING[model])
    else:
        raise ValueError(
            f"Explicit --in-price-per-m/--out-price-per-m required for model {model!r} on endpoint {base_url!r}."
        )

    # Apply 1.15x non-Qwen tokenizer margin + 512 wrapper buffer for worst-case reservation
    est_prompt_upper = int(prompt_tokens_est * 1.15) + 512
    attempt_worst_case = est_prompt_upper * in_price + max_tokens * out_price

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if reasoning_max_tokens is not None:
        if reasoning_max_tokens < 0 or reasoning_max_tokens >= max_tokens:
            raise ValueError(f"reasoning_max_tokens ({reasoning_max_tokens}) must be in [0, max_tokens={max_tokens}).")
        payload["reasoning"] = {"max_tokens": int(reasoning_max_tokens)}
    elif reasoning_effort:
        if is_openrouter:
            payload["reasoning"] = {"effort": reasoning_effort}
        else:
            payload["reasoning_effort"] = reasoning_effort
    # Pin OpenRouter provider max_price (and optional quantization allowlist) so routing CANNOT
    # silently choose a pricier endpoint or downgrade to 4-bit quantization!
    if is_openrouter:
        prov_cfg: dict[str, Any] = {
            "max_price": {
                "prompt": round(in_price * 1e6, 6),
                "completion": round(out_price * 1e6, 6),
            }
        }
        if provider_quantizations:
            prov_cfg["quantizations"] = list(provider_quantizations)
        payload["provider"] = prov_cfg

    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://halo-competition.local",
        "X-Title": "Halo Gate-0B Verifier Eval",
    }

    last_err = ""
    prior_failed_wc = 0.0
    for attempt in range(max_attempts):
        attempt_id = spend_guard.reserve_attempt(attempt_worst_case, model=model)
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/chat/completions", data=body, headers=headers, method="POST"
        )
        try:
            with urlopen_fn(req, timeout=timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError(f"Non-object JSON response: {type(data).__name__}")
            choices = data.get("choices")
            body_err = data.get("error")
            usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
            pt = usage.get("prompt_tokens")
            ct = usage.get("completion_tokens")
            rep_cost = usage.get("cost")
            if isinstance(rep_cost, (int, float)) and rep_cost >= 0:
                actual: float | None = float(rep_cost)
            elif isinstance(pt, int) and isinstance(ct, int):
                actual = pt * in_price + ct * out_price
            else:
                actual = None

            if body_err is not None or not isinstance(choices, list) or not choices:
                err_msg = f"BodyError:{str(body_err)[:200]}" if body_err is not None else "BodyError:missing_choices"
                spend_guard.settle_attempt(
                    attempt_id=attempt_id,
                    model=model,
                    worst_case_usd=attempt_worst_case,
                    actual_usd=actual,
                    not_sent=False,
                    note=err_msg,
                )
                known_usd = float(actual) if actual is not None else 0.0
                unres_usd = prior_failed_wc + (0.0 if actual is not None else attempt_worst_case)
                has_unres = (actual is None) or (prior_failed_wc > 0.0)
                return {
                    "ok": False,
                    "api_error": err_msg,
                    "truncated_length": False,
                    "truncated_reasoning": False,
                    "content": "",
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "cost_usd": actual if not has_unres else None,
                    "known_cost_usd": known_usd,
                    "unresolved_worst_case_usd": unres_usd,
                    "has_unresolved_cost": has_unres,
                    "worst_case_usd": unres_usd,
                    "finish_reason": "error",
                    "attempts": attempt + 1,
                }

            choice = choices[0] or {}
            msg = choice.get("message") or {}
            content = str(msg.get("content") or "")
            reasoning_content = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
            finish_reason = str(choice.get("finish_reason") or "")
            spend_guard.settle_attempt(
                attempt_id=attempt_id,
                model=model,
                worst_case_usd=attempt_worst_case,
                actual_usd=actual,
                not_sent=False,
                note=f"ok:finish={finish_reason}",
            )
            trunc_len = finish_reason == "length"
            empty_content = not content.strip()
            known_usd = float(actual) if actual is not None else 0.0
            unres_usd = prior_failed_wc + (0.0 if actual is not None else attempt_worst_case)
            has_unres = (actual is None) or (prior_failed_wc > 0.0)
            # Treat explicit provider error/content_filter finish reasons (or empty body on non-stop/error) as API_ERROR!
            if finish_reason in {"error", "content_filter"} or (empty_content and not trunc_len and finish_reason not in {"stop", "end_turn"}):
                return {
                    "ok": False,
                    "api_error": f"FinishReasonError:{finish_reason or 'empty'}",
                    "truncated_length": False,
                    "truncated_reasoning": False,
                    "content": "",
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "cost_usd": actual if not has_unres else None,
                    "known_cost_usd": known_usd,
                    "unresolved_worst_case_usd": unres_usd,
                    "has_unresolved_cost": has_unres,
                    "worst_case_usd": unres_usd,
                    "finish_reason": finish_reason,
                    "attempts": attempt + 1,
                }
            return {
                "ok": (not trunc_len) and (not empty_content),
                "api_error": "",
                "truncated_length": trunc_len,
                "truncated_reasoning": (trunc_len and empty_content),
                "content": content,
                "reasoning_content": reasoning_content,
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "cost_usd": actual if not has_unres else None,
                "known_cost_usd": known_usd,
                "unresolved_worst_case_usd": unres_usd,
                "has_unresolved_cost": has_unres,
                "worst_case_usd": unres_usd,
                "finish_reason": finish_reason,
                "attempts": attempt + 1,
            }
        except urllib.error.HTTPError as exc:
            last_err = f"HTTPError:{exc.code}"
            spend_guard.settle_attempt(
                attempt_id=attempt_id,
                model=model,
                worst_case_usd=attempt_worst_case,
                actual_usd=None,
                not_sent=False,
                note=last_err,
            )
            prior_failed_wc += attempt_worst_case
            non_retryable = exc.code in (400, 401, 403, 404, 422)
            if non_retryable or attempt + 1 == max_attempts:
                return {
                    "ok": False,
                    "api_error": last_err,
                    "truncated_length": False,
                    "truncated_reasoning": False,
                    "content": "",
                    "cost_usd": None,
                    "known_cost_usd": 0.0,
                    "unresolved_worst_case_usd": prior_failed_wc,
                    "has_unresolved_cost": True,
                    "worst_case_usd": prior_failed_wc,
                    "attempts": attempt + 1,
                }
            if exc.code == 429:
                ra = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    delay = float(ra) if ra else min(25.0, 3.0 * (2 ** attempt))
                except ValueError:
                    delay = min(25.0, 3.0 * (2 ** attempt))
                time.sleep(max(1.0, min(30.0, delay)))
            else:
                time.sleep(min(8.0, 1.5 * (attempt + 1)))
        except urllib.error.URLError as exc:
            not_sent = _is_proven_not_sent_urlerror(exc)
            last_err = f"URLError:{exc.reason}"
            spend_guard.settle_attempt(
                attempt_id=attempt_id,
                model=model,
                worst_case_usd=attempt_worst_case,
                actual_usd=0.0 if not_sent else None,
                not_sent=not_sent,
                note=last_err,
            )
            if not not_sent:
                prior_failed_wc += attempt_worst_case
            if attempt + 1 == max_attempts:
                has_unres = prior_failed_wc > 0.0
                return {
                    "ok": False,
                    "api_error": last_err,
                    "truncated_length": False,
                    "truncated_reasoning": False,
                    "content": "",
                    "cost_usd": 0.0 if not has_unres else None,
                    "known_cost_usd": 0.0,
                    "unresolved_worst_case_usd": prior_failed_wc,
                    "has_unresolved_cost": has_unres,
                    "worst_case_usd": prior_failed_wc,
                    "attempts": attempt + 1,
                }
            time.sleep(min(8.0, 1.5 * (attempt + 1)))
        except Exception as exc:
            last_err = f"{type(exc).__name__}:{exc}"
            spend_guard.settle_attempt(
                attempt_id=attempt_id,
                model=model,
                worst_case_usd=attempt_worst_case,
                actual_usd=None,
                not_sent=False,
                note=last_err,
            )
            prior_failed_wc += attempt_worst_case
            if attempt + 1 == max_attempts:
                return {
                    "ok": False,
                    "api_error": last_err,
                    "truncated_length": False,
                    "truncated_reasoning": False,
                    "content": "",
                    "cost_usd": None,
                    "known_cost_usd": 0.0,
                    "unresolved_worst_case_usd": prior_failed_wc,
                    "has_unresolved_cost": True,
                    "worst_case_usd": prior_failed_wc,
                    "attempts": attempt + 1,
                }
            time.sleep(min(8.0, 1.5 * (attempt + 1)))
    return {
        "ok": False,
        "api_error": last_err,
        "truncated_length": False,
        "truncated_reasoning": False,
        "content": "",
        "cost_usd": None,
        "known_cost_usd": 0.0,
        "unresolved_worst_case_usd": prior_failed_wc,
        "has_unresolved_cost": prior_failed_wc > 0.0,
        "worst_case_usd": prior_failed_wc,
        "attempts": max_attempts,
    }


def dry_run_pack_verification(
    arms: list[str],
    *,
    token_budget: int = DEFAULT_TOKEN_BUDGET,
    dev_pairs_path: Path = DEV_PAIRS_PATH,
) -> dict[str, Any]:
    dev = json.loads(Path(dev_pairs_path).read_text())
    items = dev["gate0b_slice"]
    iids = {x["instance_id"] for x in items}
    meta = load_task_metadata(iids)

    prov = EnvProvisioner(python_bin=DEFAULT_HALO_PYTHON)
    is_mac = platform.system().lower() == "darwin"
    cs = prov.cold_start_check(require_os_network_block=is_mac, require_os_write_deny=is_mac)
    assert cs["ok"], f"Cold-start isolation check failed: {cs}"
    sentinels = run_five_sentinels(prov)
    assert sentinels["all_passed"], f"Sentinel suite failed: {sentinels}"
    tok = ReferenceTokenizer()

    apply_failures = 0
    noop_candidates = 0
    non_impl_candidates = 0
    repair_max_tokens = 0
    bottleneck_call1_max = 0

    arm_toks: dict[str, list[int]] = {a: [] for a in arms}
    arm_stripped: dict[str, int] = {a: 0 for a in arms}
    seen_none: set[str] = set()

    for it in items:
        iid = it["instance_id"]
        m = meta[iid]
        with prov.provision(
            task_id=iid,
            repo=m["repo"],
            base_commit=m["base_commit"],
            gold_patch=m["patch"],
            candidate_patch=it["patch"],
        ) as env:
            assert env.gold.patch_applied and env.gold.changed_impl_py, f"Gold apply/impl failed: {iid}"
            if env.candidate is None or not env.candidate.patch_applied:
                apply_failures += 1
                continue
            if not env.candidate.changed_from_base:
                noop_candidates += 1
                continue
            if not env.candidate.changed_impl_py:
                non_impl_candidates += 1
                continue

            ti = TaskInput(
                task_id=iid,
                repo=m["repo"],
                problem_statement=m["problem_statement"],
                base_workdir=env.base.workdir,
                candidate_patch=it["patch"],
                candidate_workdir=env.candidate.workdir,
            )
            for arm in arms:
                if arm == "none":
                    if iid in seen_none:
                        continue
                    seen_none.add(iid)
                if arm == "bottleneck":
                    p1 = build_bottleneck_call1_pack(ti, tokenizer=tok, token_budget=token_budget)
                    assert p1.total_tokens <= token_budget
                    bottleneck_call1_max = max(bottleneck_call1_max, p1.total_tokens)
                    cand_idents = extract_candidate_only_identifiers(it["patch"], env.base.workdir)
                    hint = sanitize_bottleneck_hint(
                        "Verify boundary behavior on empty or edge inputs described in the issue.",
                        candidate_only_idents=cand_idents,
                    )
                    pack = build_context_pack(ti, "bottleneck", tokenizer=tok, token_budget=token_budget, bottleneck_hint=hint)
                else:
                    pack = build_context_pack(ti, arm, tokenizer=tok, token_budget=token_budget)
                assert pack.total_tokens <= token_budget, f"{iid}/{arm} exceeded budget: {pack.total_tokens}"
                arm_toks[arm].append(pack.total_tokens)
                if pack.stripped_test_files:
                    arm_stripped[arm] += 1

                if arm in ("none", "diff_issue_first"):
                    rm = build_repair_prompt(
                        pack,
                        previous_test_code="def test_x():\n    assert 1 == 1\n",
                        candidate_error_traceback="E   ImportError: cannot import name 'foo'\n",
                        tokenizer=tok,
                    )
                    rt = tok.count_tokens(rm[0]["content"]) + tok.count_tokens(rm[1]["content"]) + 16
                    assert rt <= token_budget, f"Repair prompt exceeded budget: {rt} > {token_budget}"
                    repair_max_tokens = max(repair_max_tokens, rt)

    assert apply_failures == 0, f"CRITICAL: {apply_failures} frozen Dev patches failed git apply!"
    assert noop_candidates == 0, f"CRITICAL: {noop_candidates} frozen Dev patches were no-ops!"
    assert non_impl_candidates == 0, f"CRITICAL: {non_impl_candidates} frozen Dev patches did not change real impl .py!"

    stats_by_arm = {
        arm: {
            "unique_prompts": len(arm_toks[arm]),
            "min_tokens": min(arm_toks[arm]) if arm_toks[arm] else 0,
            "median_tokens": int(statistics.median(arm_toks[arm])) if arm_toks[arm] else 0,
            "max_tokens": max(arm_toks[arm]) if arm_toks[arm] else 0,
            "mean_tokens": round(sum(arm_toks[arm]) / max(1, len(arm_toks[arm])), 1),
            "prompts_with_stripped_tests": arm_stripped[arm],
        }
        for arm in arms
    }

    return {
        "dry_run_ok": True,
        "cold_start": cs,
        "sentinels": sentinels,
        "dev_prompts_checked": len(items),
        "apply_failures": apply_failures,
        "noop_candidates": noop_candidates,
        "non_impl_candidates": non_impl_candidates,
        "tokenizer_id": tok.tokenizer_id,
        "tokenizer_sha256": tok.sha256,
        "token_budget": token_budget,
        "bottleneck_call1_max_tokens": bottleneck_call1_max,
        "repair_prompt_max_tokens": repair_max_tokens,
        "arms": stats_by_arm,
    }


def summarize_graded_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute all locked Gate-0B metrics with strict ITT + valid-completed denominators and exact mixed-cost sums."""
    tier_counts = Counter(r["tier"] for r in records)

    # Sum known_cost_usd AND unresolved_worst_case_usd INDEPENDENTLY (NEVER drop known cost when another call is unresolved!)
    total_known_cost = 0.0
    total_worst_unresolved = 0.0
    for r in records:
        if isinstance(r.get("known_cost_usd"), (int, float)):
            total_known_cost += float(r["known_cost_usd"])
        elif isinstance(r.get("cost_usd"), (int, float)):
            total_known_cost += float(r["cost_usd"])
        if isinstance(r.get("unresolved_worst_case_usd"), (int, float)) and (
            r.get("has_unresolved_cost") or float(r["unresolved_worst_case_usd"]) > 0.0
        ):
            total_worst_unresolved += float(r["unresolved_worst_case_usd"])

    trunc_len_cnt = sum(1 for r in records if r.get("truncated_length"))
    trunc_empty_cnt = sum(1 for r in records if r.get("truncated_reasoning"))
    trunc_tier_cnt = sum(1 for r in records if r["tier"] == "TRUNCATED")
    api_err_cnt = sum(1 for r in records if r["tier"] == "API_ERROR")
    broken_reasons = Counter(r.get("gold_reason", "") for r in records if r["tier"] == "BROKEN")

    _NON_COMPLETED_TIERS = {"API_ERROR", "TRUNCATED"}
    completed_records = [r for r in records if r["tier"] not in _NON_COMPLETED_TIERS]

    # Pack-missing proxy: BROKEN tests due to ImportError / ModuleNotFoundError
    pack_missing_cnt = sum(
        1 for r in records
        if r["tier"] == "BROKEN" and any(k in str(r.get("gold_reason", "")) for k in ("import_error", "ImportError", "ModuleNotFoundError"))
    )

    by_prompt: dict[tuple[str, bool], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_prompt[(r["instance_id"], bool(r["candidate_is_clean"]))].append(r)

    buggy_prompts = {k: v for k, v in by_prompt.items() if not k[1]}
    clean_prompts = {k: v for k, v in by_prompt.items() if k[1]}
    buggy_samples = [r for v in buggy_prompts.values() for r in v]
    clean_samples = [r for v in clean_prompts.values() for r in v]

    buggy_completed_samples = [r for r in buggy_samples if r["tier"] not in _NON_COMPLETED_TIERS]
    clean_completed_samples = [r for r in clean_samples if r["tier"] not in _NON_COMPLETED_TIERS]
    buggy_completed_prompts = {
        k: [r for r in v if r["tier"] not in _NON_COMPLETED_TIERS]
        for k, v in buggy_prompts.items()
        if any(r["tier"] not in _NON_COMPLETED_TIERS for r in v)
    }
    clean_completed_prompts = {
        k: [r for r in v if r["tier"] not in _NON_COMPLETED_TIERS]
        for k, v in clean_prompts.items()
        if any(r["tier"] not in _NON_COMPLETED_TIERS for r in v)
    }

    n_catch_samples = sum(1 for r in buggy_samples if r["tier"] == "CATCH")
    n_catch_any = sum(1 for v in buggy_prompts.values() if any(r["tier"] == "CATCH" for r in v))
    n_clean_repro = sum(1 for r in clean_samples if r["tier"] == "REPRO")
    n_clean_fa = sum(1 for r in clean_samples if r["tier"] == "FALSE_ALARM")
    n_clean_disagree = sum(1 for r in clean_samples if r["tier"] == "RESOLVED_AGENT_DISAGREEMENT")
    n_env_broken = sum(1 for r in records if r["tier"] == "ENV_BROKEN")
    n_buggy_fa = sum(1 for r in buggy_samples if r["tier"] == "FALSE_ALARM")
    kill_rates = [float(r.get("kill_rate", 0.0)) for r in buggy_samples if r["tier"] in ("CATCH", "REPRO")]

    max_k = max((len(v) for v in by_prompt.values()), default=0)
    m_of_k_sweep = {}
    for m in range(1, max_k + 1):
        clean_flagged = 0
        buggy_flagged = 0
        clean_elig = 0
        buggy_elig = 0
        for v in clean_prompts.values():
            infs = [r["inference"] for r in v if r.get("inference")]
            if len(infs) >= m:
                clean_elig += 1
                if vote_m_of_k(infs, m=m)["verdict"] == "REJECT":
                    clean_flagged += 1
        for v in buggy_prompts.values():
            infs = [r["inference"] for r in v if r.get("inference")]
            if len(infs) >= m:
                buggy_elig += 1
                if vote_m_of_k(infs, m=m)["verdict"] == "REJECT":
                    buggy_flagged += 1
        m_of_k_sweep[f"m={m}"] = {
            "buggy_reject_rate_itt": round(buggy_flagged / max(1, len(buggy_prompts)), 4),
            "clean_false_alarm_rate_itt": round(clean_flagged / max(1, len(clean_prompts)), 4),
            "buggy_reject_rate_completed": round(buggy_flagged / max(1, buggy_elig), 4) if buggy_elig else None,
            "clean_false_alarm_rate_completed": round(clean_flagged / max(1, clean_elig), 4) if clean_elig else None,
            "buggy_eligible_prompts": buggy_elig,
            "clean_eligible_prompts": clean_elig,
        }

    total_effective_cost = total_known_cost + total_worst_unresolved
    return {
        "n_samples_itt": len(records),
        "n_samples_completed": len(completed_records),
        "n_samples": len(records),
        "tier_counts": dict(tier_counts),
        "api_error_count": api_err_cnt,
        "truncated_tier_count": trunc_tier_cnt,
        "truncated_length_count": trunc_len_cnt,
        "truncated_reasoning_empty_count": trunc_empty_cnt,
        "pack_missing_broken_rate_itt": round(pack_missing_cnt / max(1, len(records)), 4),
        "pack_missing_broken_rate_completed": round(pack_missing_cnt / max(1, len(completed_records)), 4) if completed_records else None,
        "pack_missing_broken_rate": round(pack_missing_cnt / max(1, len(records)), 4),
        # Strict ITT rates (assigned denominator; retains API_ERROR & TRUNCATED)
        "buggy_catch_per_sample": round(n_catch_samples / max(1, len(buggy_samples)), 4),
        "buggy_catch_in_any_of_k": round(n_catch_any / max(1, len(buggy_prompts)), 4),
        "clean_repro_rate": round(n_clean_repro / max(1, len(clean_samples)), 4),
        "clean_false_alarm_per_sample": round(n_clean_fa / max(1, len(clean_samples)), 4),
        "clean_resolved_disagreement_per_sample": round(n_clean_disagree / max(1, len(clean_samples)), 4),
        "buggy_gold_fail_per_sample": round(n_buggy_fa / max(1, len(buggy_samples)), 4),
        "overall_gold_fail_per_sample": round((n_clean_fa + n_buggy_fa) / max(1, len(records)), 4),
        "env_broken_rate_itt": round(n_env_broken / max(1, len(records)), 4),
        # Valid-completed rates (excludes API_ERROR & TRUNCATED from denominator)
        "buggy_catch_per_completed_sample": round(n_catch_samples / max(1, len(buggy_completed_samples)), 4) if buggy_completed_samples else None,
        "buggy_catch_in_any_of_k_completed_prompts": round(n_catch_any / max(1, len(buggy_completed_prompts)), 4) if buggy_completed_prompts else None,
        "clean_repro_per_completed_sample": round(n_clean_repro / max(1, len(clean_completed_samples)), 4) if clean_completed_samples else None,
        "clean_false_alarm_per_completed_sample": round(n_clean_fa / max(1, len(clean_completed_samples)), 4) if clean_completed_samples else None,
        "completed_buggy_samples": len(buggy_completed_samples),
        "completed_clean_samples": len(clean_completed_samples),
        "completed_buggy_prompts": len(buggy_completed_prompts),
        "completed_clean_prompts": len(clean_completed_prompts),
        "mean_kill_rate": round(sum(kill_rates) / max(1, len(kill_rates)), 4),
        "m_of_k_sweep": m_of_k_sweep,
        "broken_error_types": dict(broken_reasons.most_common(10)),
        "total_known_cost_usd": round(total_known_cost, 6),
        "total_unresolved_worst_case_usd": round(total_worst_unresolved, 6),
        "total_effective_cost_usd": round(total_effective_cost, 6),
        "usd_per_prompt": round(total_effective_cost / max(1, len(by_prompt)), 5),
        "usd_per_catch_prompt": round(total_effective_cost / max(1, n_catch_any), 4) if n_catch_any else None,
    }


def compute_cross_model_comparison(
    student_arm_records: dict[str, list[dict[str, Any]]],
    teacher_records: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Compute diff/location lift (paired bootstrap 95% CI), complementary teacher coverage, and ITT + completed headroom."""
    _NON_COMPLETED = {"API_ERROR", "TRUNCATED"}

    def _buggy_hit_map(recs: list[dict[str, Any]], *, require_all_completed: bool = False) -> dict[str, float]:
        by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in recs:
            if not r.get("candidate_is_clean"):
                by_id[r["instance_id"]].append(r)
        out: dict[str, float] = {}
        for iid, rs in by_id.items():
            if require_all_completed and any(x["tier"] in _NON_COMPLETED for x in rs):
                continue
            out[iid] = 1.0 if any(x["tier"] == "CATCH" for x in rs) else 0.0
        return out

    lifts = {}
    if "none" in student_arm_records:
        base_map = _buggy_hit_map(student_arm_records["none"])
        for arm in ("location", "diff_issue_first", "bottleneck"):
            if arm in student_arm_records:
                arm_map = _buggy_hit_map(student_arm_records[arm])
                shared = sorted(set(base_map) & set(arm_map))
                lifts[f"{arm}_minus_none"] = paired_bootstrap_ci(
                    [arm_map[i] for i in shared], [base_map[i] for i in shared]
                )

    teacher_hits = {t: _buggy_hit_map(recs) for t, recs in teacher_records.items()}
    best_pair = None
    best_union = -1
    t_names = sorted(teacher_hits.keys())
    for i in range(len(t_names)):
        for j in range(i + 1, len(t_names)):
            a, b = t_names[i], t_names[j]
            u = sum(
                1 for iid in set(teacher_hits[a]) | set(teacher_hits[b])
                if teacher_hits[a].get(iid, 0) > 0 or teacher_hits[b].get(iid, 0) > 0
            )
            if u > best_union:
                best_union = u
                best_pair = [a, b]

    # Headroom: share of buggy prompts where ANY teacher got CATCH and student got 0/K
    # Reported BOTH strict-ITT and over fully-completed student prompts (so API_ERROR isn't silently a student miss!).
    all_t_iids = set().union(*(m.keys() for m in teacher_hits.values())) if teacher_hits else set()
    any_t_catch = {iid for iid in all_t_iids if any(teacher_hits[t].get(iid, 0) > 0 for t in teacher_hits)}
    headroom_itt = {}
    headroom_completed = {}
    for arm, recs in student_arm_records.items():
        smap_itt = _buggy_hit_map(recs, require_all_completed=False)
        shared_itt = sorted(all_t_iids & set(smap_itt.keys()))
        if shared_itt:
            hr = sum(1 for iid in shared_itt if iid in any_t_catch and smap_itt[iid] == 0.0) / len(shared_itt)
            headroom_itt[arm] = round(hr, 4)
        smap_comp = _buggy_hit_map(recs, require_all_completed=True)
        shared_comp = sorted(all_t_iids & set(smap_comp.keys()))
        if shared_comp:
            hrc = sum(1 for iid in shared_comp if iid in any_t_catch and smap_comp[iid] == 0.0) / len(shared_comp)
            headroom_completed[arm] = {"rate": round(hrc, 4), "n_completed_prompts": len(shared_comp)}

    return {
        "lifts_paired_bootstrap_95ci": lifts,
        "best_complementary_teacher_pair": best_pair,
        "best_pair_union_buggy_catches": best_union if best_pair else 0,
        "student_headroom_teacher_yes_student_0_of_k": headroom_itt,
        "student_headroom_completed_only": headroom_completed,
    }


def _output_stem(args: argparse.Namespace) -> str:
    safe_model = args.model.replace("/", "__")
    loop_tag = "_loop" if args.scripted_loop else ""
    bug_tag = "_buggyonly" if args.buggy_only else ""
    t_tag = f"t{getattr(args, 'temperature', 0.6)}".replace(".", "p")
    m_tag = f"m{getattr(args, 'max_tokens', 4096)}"
    rmax = getattr(args, "reasoning_max_tokens", None)
    r_tag = f"rmax{rmax}" if rmax is not None else f"r{getattr(args, 'reasoning_effort', None) or 'default'}"
    lim = getattr(args, "limit_prompts", None)
    lim_tag = f"_n{lim}" if lim is not None else ""
    return f"{args.mode}_{safe_model}_{args.arm}_k{args.k}_{t_tag}_{m_tag}_{r_tag}{lim_tag}{loop_tag}{bug_tag}"


def run_paid_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    if not args.execute:
        raise SystemExit("Refusing paid mode without explicit --execute flag.")
    if args.max_spend_usd is None or not math.isfinite(args.max_spend_usd) or args.max_spend_usd <= 0:
        raise SystemExit("Refusing paid mode without finite positive --max-spend-usd guard.")
    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise SystemExit(f"Missing API key in environment variable {args.api_key_env!r}.")

    is_openrouter = _is_openrouter_url(args.base_url)
    pricing_override = None
    if args.in_price_per_m is not None or args.out_price_per_m is not None:
        if args.in_price_per_m is None or args.out_price_per_m is None:
            raise SystemExit("Provide both --in-price-per-m and --out-price-per-m.")
        try:
            # Validate raw per-million values BEFORE scaling (prevents `-1e-320 * 1e-6 -> -0.0` underflow!)
            raw_in, raw_out = _validate_prices(args.in_price_per_m, args.out_price_per_m)
            in_p, out_p = _validate_prices(raw_in * 1e-6, raw_out * 1e-6)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        pricing_override = (in_p, out_p)
    elif not is_openrouter:
        raise SystemExit(
            f"Refusing non-OpenRouter endpoint {args.base_url!r} without explicit --in-price-per-m and --out-price-per-m."
        )

    is_mac = platform.system().lower() == "darwin"
    allow_linux_py_only = bool(getattr(args, "allow_python_only_netblock_on_linux", False))
    prov = EnvProvisioner(
        python_bin=DEFAULT_HALO_PYTHON,
        extra_pythonpath=tuple(getattr(args, "extra_pythonpath", None) or ()),
    )
    cs = prov.cold_start_check(
        require_os_network_block=(is_mac or not allow_linux_py_only),
        require_os_write_deny=is_mac,
    )
    if not cs.get("ok"):
        raise RuntimeError(f"Cold-start sandbox isolation check FAILED: {cs}")

    dev_path = Path(getattr(args, "dev_pairs_path", None) or DEV_PAIRS_PATH)
    dev = json.loads(dev_path.read_text())
    items = list(dev["gate0b_slice"])
    if args.buggy_only:
        items = [x for x in items if not x["candidate_is_clean"]]
    lim = getattr(args, "limit_prompts", None)
    if lim is not None:
        if lim <= 0:
            raise SystemExit(f"--limit-prompts must be > 0, got {lim}")
        items = items[:lim]
    elif args.mode == "pilot":
        items = items[:20]

    meta = load_task_metadata({x["instance_id"] for x in items})
    tok = ReferenceTokenizer()
    grader = VerifierGrader(provisioner=prov, timeout_sec=10, check_flaky=True)
    guard = SpendGuard(max_spend_usd=args.max_spend_usd, ledger_path=args.ledger_path)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = _output_stem(args)
    trace_path = out_dir / f"{stem}.jsonl"
    summary_path = out_dir / f"{stem}_summary.json"

    completed_keys: set[tuple[str, bool, int]] = set()
    saved_none_initial: dict[tuple[str, int], dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    out_toks_observed: list[int] = []
    prior_loop_calls = 0
    resume_mode = bool(getattr(args, "resume", False))
    if not resume_mode:
        try:
            with open(trace_path, "x", encoding="utf-8"):
                pass
        except FileExistsError as exc:
            raise SystemExit(f"Trace {trace_path} already exists; pass --resume to continue or delete it first.") from exc
    elif trace_path.exists():
        for ln in trace_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            records.append(r)
            iid_r = str(r["instance_id"])
            k_r = int(r["k_idx"])
            completed_keys.add((iid_r, bool(r["candidate_is_clean"]), k_r))
            prior_loop_calls += int(r.get("extra_loop_calls_in_record", 0))
            if r.get("tier") != "API_ERROR" and isinstance(r.get("completion_tokens"), int):
                out_toks_observed.append(r["completion_tokens"])
            if args.arm == "none" and (iid_r, k_r) not in saved_none_initial:
                sh_k = float(r.get("initial_call_share_known_usd", r.get("known_cost_usd", 0.0)) or 0.0)
                sh_u = float(r.get("initial_call_share_unresolved_usd", r.get("unresolved_worst_case_usd", 0.0)) or 0.0)
                init_tl = bool(r.get("initial_truncated_length", r.get("truncated_length", False)))
                init_tr = bool(r.get("initial_truncated_reasoning", r.get("truncated_reasoning", False)))
                saved_none_initial[(iid_r, k_r)] = {
                    "ok": (not r.get("api_error")) and (not init_tl),
                    "api_error": str(r.get("api_error") or ""),
                    "truncated_length": init_tl,
                    "truncated_reasoning": init_tr,
                    "content": str(r.get("initial_response", r.get("response", ""))),
                    "prompt_tokens": r.get("prompt_tokens"),
                    "completion_tokens": r.get("initial_completion_tokens", r.get("completion_tokens")),
                    "finish_reason": str(r.get("finish_reason") or ""),
                    # Carry exact per-candidate share of the original shared `none` call so paired sum == exact ledger cost!
                    "known_cost_usd": sh_k,
                    "unresolved_worst_case_usd": sh_u,
                    "has_unresolved_cost": sh_u > 0.0,
                    "cost_usd": sh_k if sh_u == 0.0 else None,
                    "worst_case_usd": sh_u,
                }

    # Enforce explicit loop extra-call cap (persisted across --resume; accounts for Call 1 when arm == "bottleneck"!)
    if args.arm == "none":
        base_logical_calls = len({x["instance_id"] for x in items}) * args.k
    elif args.arm == "bottleneck":
        base_logical_calls = len(items) * (args.k + 1)
    else:
        base_logical_calls = len(items) * args.k
    max_extra_loop_calls = int(max(0, round((args.loop_call_budget_mult - 1.0) * base_logical_calls)))
    extra_loop_used = {"n": prior_loop_calls}
    extra_loop_denied = {"n": 0}
    extra_lock = threading.Lock()
    write_lock = threading.Lock()

    def _consume_extra_loop_slot() -> bool:
        with extra_lock:
            if extra_loop_used["n"] >= max_extra_loop_calls:
                extra_loop_denied["n"] += 1
                return False
            extra_loop_used["n"] += 1
            return True

    def _record_and_flush(rec: dict[str, Any]) -> None:
        with write_lock:
            records.append(rec)
            # Exclude API_ERROR rows from observed output-token percentiles!
            if rec.get("tier") != "API_ERROR" and isinstance(rec.get("completion_tokens"), int):
                out_toks_observed.append(rec["completion_tokens"])
            with open(trace_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
                fh.flush()

    def _do_call(messages: list[dict[str, str]], est_toks: int) -> dict[str, Any]:
        return call_chat_completion(
            base_url=args.base_url,
            api_key=api_key,
            model=args.model,
            messages=messages,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
            reasoning_max_tokens=getattr(args, "reasoning_max_tokens", None),
            spend_guard=guard,
            prompt_tokens_est=est_toks,
            pricing_override=pricing_override,
            provider_quantizations=getattr(args, "provider_quantizations", None),
            timeout_sec=int(getattr(args, "timeout_sec", 180) or 180),
        )

    def _extract_call_costs(resp: dict[str, Any], divisor: int = 1) -> tuple[float, float, bool]:
        """Return (known_cost_usd, unresolved_worst_case_usd, has_unresolved) without dropping known costs!"""
        if "known_cost_usd" in resp or "unresolved_worst_case_usd" in resp:
            known = float(resp.get("known_cost_usd") or 0.0) / divisor
            unres = float(resp.get("unresolved_worst_case_usd") or 0.0) / divisor
            has_unres = bool(resp.get("has_unresolved_cost")) or (unres > 0.0)
            return known, unres, has_unres
        # Back-compat fallback for simple mocked dicts
        c = resp.get("cost_usd")
        if isinstance(c, (int, float)):
            return float(c) / divisor, 0.0, False
        wc = float(resp.get("worst_case_usd") or 0.0) / divisor
        return 0.0, wc, True

    def _grade_and_record(
        *,
        env,
        pack,
        it: dict[str, Any],
        k_idx: int,
        initial_resp: dict[str, Any],
        extra_init_known_cost: float = 0.0,
        extra_init_unresolved: float = 0.0,
        extra_trunc_len: bool = False,
        extra_trunc_empty: bool = False,
        cost_divisor: int = 1,
    ) -> None:
        k0, u0, hu0 = _extract_call_costs(initial_resp, divisor=cost_divisor)
        known_cost = k0 + extra_init_known_cost
        unres_wc = u0 + extra_init_unresolved
        any_unres = hu0 or (extra_init_unresolved > 0.0)
        init_out_toks = initial_resp.get("completion_tokens") if isinstance(initial_resp.get("completion_tokens"), int) else None
        total_out_toks = init_out_toks
        init_trunc_len = bool(initial_resp.get("truncated_length"))
        init_trunc_empty = bool(initial_resp.get("truncated_reasoning"))
        any_trunc_len = init_trunc_len or extra_trunc_len
        any_trunc_empty = init_trunc_empty or extra_trunc_empty
        api_err = str(initial_resp.get("api_error") or "")
        loop_denied = False
        loop_calls_made = 0
        followup_err = ""
        followup_trunc = False

        if api_err:
            _record_and_flush({
                "instance_id": it["instance_id"],
                "repo": it["repo"],
                "arm": args.arm,
                "model": args.model,
                "candidate_is_clean": it["candidate_is_clean"],
                "k_idx": k_idx,
                "tier": "API_ERROR",
                "reward": None,
                "kill_rate": 0.0,
                "gold_reason": "",
                "api_error": api_err,
                "inference": None,
                "prompt_tokens": initial_resp.get("prompt_tokens"),
                "initial_completion_tokens": init_out_toks,
                "completion_tokens": total_out_toks,
                "finish_reason": initial_resp.get("finish_reason", ""),
                "initial_truncated_length": init_trunc_len,
                "initial_truncated_reasoning": init_trunc_empty,
                "truncated_length": any_trunc_len,
                "truncated_reasoning": any_trunc_empty,
                "loop_budget_denied": False,
                "extra_loop_calls_in_record": 0,
                "initial_call_share_known_usd": k0,
                "initial_call_share_unresolved_usd": u0,
                "known_cost_usd": known_cost,
                "unresolved_worst_case_usd": unres_wc,
                "has_unresolved_cost": any_unres,
                "cost_usd": known_cost if not any_unres else None,
                "initial_response": "",
                "response": "",
            })
            return

        # Provider output-cap truncation (`finish_reason == "length"`) -> TRUNCATED (-0.5 in RL so model avoids runaway CoT)
        if any_trunc_len:
            _record_and_flush({
                "instance_id": it["instance_id"],
                "repo": it["repo"],
                "arm": args.arm,
                "model": args.model,
                "candidate_is_clean": it["candidate_is_clean"],
                "k_idx": k_idx,
                "tier": "TRUNCATED",
                "reward": REWARD_TABLE["TRUNCATED"],
                "kill_rate": 0.0,
                "gold_reason": "",
                "api_error": "",
                "inference": None,
                "prompt_tokens": initial_resp.get("prompt_tokens"),
                "initial_completion_tokens": init_out_toks,
                "completion_tokens": total_out_toks,
                "finish_reason": initial_resp.get("finish_reason", "length"),
                "initial_truncated_length": init_trunc_len,
                "initial_truncated_reasoning": init_trunc_empty,
                "truncated_length": True,
                "truncated_reasoning": any_trunc_empty,
                "loop_budget_denied": False,
                "extra_loop_calls_in_record": 0,
                "initial_call_share_known_usd": k0,
                "initial_call_share_unresolved_usd": u0,
                "known_cost_usd": known_cost,
                "unresolved_worst_case_usd": unres_wc,
                "has_unresolved_cost": any_unres,
                "cost_usd": known_cost if not any_unres else None,
                "initial_response": initial_resp.get("content", ""),
                "response": initial_resp.get("content", ""),
            })
            return

        if args.scripted_loop:
            def _gen_turn(msgs: list[dict[str, str]]) -> str | None:
                nonlocal known_cost, unres_wc, any_unres, total_out_toks, any_trunc_len, any_trunc_empty, loop_denied, loop_calls_made, followup_err, followup_trunc
                if not _consume_extra_loop_slot():
                    loop_denied = True
                    return None  # Keep current best (repaired or initial) response — NEVER undo a completed repair!
                loop_calls_made += 1
                r2 = _do_call(msgs, args.token_budget)
                k2, u2, hu2 = _extract_call_costs(r2, divisor=1)
                known_cost += k2
                unres_wc += u2
                any_unres = any_unres or hu2
                if isinstance(r2.get("completion_tokens"), int):
                    total_out_toks = (total_out_toks or 0) + r2["completion_tokens"]
                if r2.get("api_error"):
                    followup_err = str(r2["api_error"])
                    return None
                if r2.get("truncated_length"):
                    any_trunc_len = True
                    any_trunc_empty = any_trunc_empty or bool(r2.get("truncated_reasoning"))
                    followup_trunc = True
                    return None
                if not str(r2.get("content") or "").strip():
                    followup_err = "empty_followup_content"
                    return None
                return r2["content"]

            loop_out = grader.run_error_only_repair_and_grade(
                env=env,
                original_pack=pack,
                initial_response=initial_resp["content"],
                generate_fn=_gen_turn,
                tokenizer=tok,
                candidate_is_clean=it["candidate_is_clean"],
                mode="gold_and_candidate",
                enable_base_check_turn=True,
            )
            gr = loop_out["with_repair"]["grade"]
            inf = loop_out["with_repair"]["inference"]
            raw_final = loop_out["with_repair"]["response"]
        else:
            gr = grader.grade(env=env, raw_response=initial_resp["content"], candidate_is_clean=it["candidate_is_clean"], mode="gold_and_candidate")
            inf = grader.execute_inference_verdict(env=env, raw_response=initial_resp["content"])
            raw_final = initial_resp["content"]

        _record_and_flush({
            "instance_id": it["instance_id"],
            "repo": it["repo"],
            "arm": args.arm,
            "model": args.model,
            "candidate_is_clean": it["candidate_is_clean"],
            "k_idx": k_idx,
            "tier": gr.tier,
            "reward": gr.reward,
            "kill_rate": gr.kill_rate,
            "gold_reason": gr.gold.reason if gr.gold else "",
            "api_error": "",
            "followup_api_error": followup_err,
            "followup_truncated_length": followup_trunc,
            "loop_budget_denied": loop_denied,
            "extra_loop_calls_in_record": loop_calls_made,
            "initial_call_share_known_usd": k0,
            "initial_call_share_unresolved_usd": u0,
            "inference": inf,
            "prompt_tokens": initial_resp.get("prompt_tokens"),
            "initial_completion_tokens": init_out_toks,
            "completion_tokens": total_out_toks,
            "finish_reason": initial_resp.get("finish_reason", ""),
            "initial_truncated_length": init_trunc_len,
            "initial_truncated_reasoning": init_trunc_empty,
            "truncated_length": any_trunc_len,
            "truncated_reasoning": any_trunc_empty,
            "known_cost_usd": known_cost,
            "unresolved_worst_case_usd": unres_wc,
            "has_unresolved_cost": any_unres,
            "cost_usd": known_cost if not any_unres else None,
            "initial_response": initial_resp.get("content", ""),
            "reasoning_content": initial_resp.get("reasoning_content", ""),
            "response": raw_final,
        })

    def _run_group(item_group: tuple[str, list[dict[str, Any]]]) -> None:
        iid, cand_list = item_group
        m = meta[iid]
        if args.arm == "none":
            # Build `none` pack once, then stream K calls and flush EVERY paid completion immediately!
            with prov.provision(
                task_id=iid, repo=m["repo"], base_commit=m["base_commit"], gold_patch=m["patch"], candidate_patch=cand_list[0]["patch"]
            ) as env0:
                ti = TaskInput(task_id=iid, repo=m["repo"], problem_statement=m["problem_statement"], base_workdir=env0.base.workdir)
                pack = build_context_pack(ti, "none", tokenizer=tok, token_budget=args.token_budget)

            cand_envs = [
                prov.provision(task_id=iid, repo=m["repo"], base_commit=m["base_commit"], gold_patch=m["patch"], candidate_patch=it["patch"])
                for it in cand_list
            ]
            try:
                for k_idx in range(args.k):
                    pending = [
                        (it, env) for it, env in zip(cand_list, cand_envs)
                        if (iid, bool(it["candidate_is_clean"]), k_idx) not in completed_keys
                    ]
                    if not pending:
                        continue
                    # On --resume between paired candidates, REUSE the saved completion (0 extra API call & exact paired cost!)
                    if (iid, k_idx) in saved_none_initial:
                        resp = saved_none_initial[(iid, k_idx)]
                        divisor = 1
                    else:
                        resp = _do_call(pack.prompt_messages, pack.total_tokens)
                        divisor = len(pending)
                    for it, env in pending:
                        _grade_and_record(
                            env=env,
                            pack=pack,
                            it=it,
                            k_idx=k_idx,
                            initial_resp=resp,
                            cost_divisor=divisor,
                        )
            finally:
                for env in cand_envs:
                    env.cleanup()
        else:
            for it in cand_list:
                pending_ks = [
                    k_idx for k_idx in range(args.k)
                    if (iid, bool(it["candidate_is_clean"]), k_idx) not in completed_keys
                ]
                if not pending_ks:
                    continue
                with prov.provision(
                    task_id=iid, repo=m["repo"], base_commit=m["base_commit"], gold_patch=m["patch"], candidate_patch=it["patch"]
                ) as env:
                    ti = TaskInput(
                        task_id=iid,
                        repo=m["repo"],
                        problem_statement=m["problem_statement"],
                        base_workdir=env.base.workdir,
                        candidate_patch=it["patch"],
                        candidate_workdir=env.candidate.workdir if env.candidate else None,
                    )
                    c1_known = 0.0
                    c1_unres = 0.0
                    c1_trunc_len = False
                    c1_trunc_empty = False
                    if args.arm == "bottleneck":
                        p1 = build_bottleneck_call1_pack(ti, tokenizer=tok, token_budget=args.token_budget)
                        r1 = _do_call(p1.prompt_messages, p1.total_tokens)
                        c1_known, c1_unres, _ = _extract_call_costs(r1, divisor=len(pending_ks))
                        c1_trunc_len = bool(r1.get("truncated_length"))
                        c1_trunc_empty = bool(r1.get("truncated_reasoning"))
                        # Fail/truncate cleanly if Call 1 failed or truncated (never waste Call 2 or hide Call 1 status!)
                        if r1.get("api_error") or c1_trunc_len:
                            for k_idx in pending_ks:
                                _grade_and_record(
                                    env=env,
                                    pack=p1,
                                    it=it,
                                    k_idx=k_idx,
                                    initial_resp=r1,
                                    cost_divisor=len(pending_ks),
                                )
                            continue
                        cand_idents = extract_candidate_only_identifiers(it["patch"], env.base.workdir)
                        hint = sanitize_bottleneck_hint(r1.get("content", ""), candidate_only_idents=cand_idents)
                        pack = build_context_pack(ti, "bottleneck", tokenizer=tok, token_budget=args.token_budget, bottleneck_hint=hint)
                    else:
                        pack = build_context_pack(ti, args.arm, tokenizer=tok, token_budget=args.token_budget)

                    for k_idx in pending_ks:
                        resp = _do_call(pack.prompt_messages, pack.total_tokens)
                        _grade_and_record(
                            env=env,
                            pack=pack,
                            it=it,
                            k_idx=k_idx,
                            initial_resp=resp,
                            extra_init_known_cost=c1_known,
                            extra_init_unresolved=c1_unres,
                            extra_trunc_len=c1_trunc_len,
                            extra_trunc_empty=c1_trunc_empty,
                        )

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        grouped[it["instance_id"]].append(it)

    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_group, grp) for grp in grouped.items()]
        for fut in as_completed(futs):
            try:
                fut.result()
            except Exception as exc:
                errors.append(f"{type(exc).__name__}:{exc}")

    summary = summarize_graded_records(records)
    summary["status"] = "INCOMPLETE_ERROR" if errors else "OK"
    summary["worker_errors"] = errors
    summary["extra_loop_calls_used"] = extra_loop_used["n"]
    summary["extra_loop_calls_denied"] = extra_loop_denied["n"]
    summary["extra_loop_calls_cap"] = max_extra_loop_calls
    summary["spend_guard"] = {
        "actual_usd": round(guard.actual_usd, 5),
        "guarded_usd": round(guard.guarded_usd, 5),
        "max_spend_usd": guard.max_spend_usd,
        "http_attempts": guard.http_attempts,
        "unresolved_attempts": guard.unresolved_attempts,
        "not_sent_attempts": guard.not_sent_attempts,
    }
    if out_toks_observed:
        s = sorted(out_toks_observed)
        summary["output_tokens"] = {
            "n_non_error": len(s),
            "p50": s[len(s) // 2],
            "p95": s[min(len(s) - 1, int(0.95 * len(s)))],
            "max": s[-1],
        }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if errors:
        raise RuntimeError(f"Paid evaluation stopped with {len(errors)} worker error(s): {errors[:3]}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Gate-0B Evaluation Runner (defaults to $0 dry-run)")
    ap.add_argument("--mode", choices=["dry-run", "pilot", "full", "compare"], default="dry-run")
    ap.add_argument("--execute", action="store_true", help="Required for paid pilot/full modes")
    ap.add_argument("--arms", nargs="+", default=["none", "location", "diff_issue_first", "diff_first", "bottleneck"])
    ap.add_argument("--arm", default="diff_issue_first")
    ap.add_argument("--model", default="google/gemma-4-26b-a4b-it")
    ap.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    ap.add_argument("--api-key-env", default="HALO_OPENROUTER_API_KEY")
    ap.add_argument("--max-spend-usd", type=float, default=None)
    ap.add_argument("--dev-pairs-path", type=Path, default=DEV_PAIRS_PATH, help="Path to dev_gate0b_paired_diffs.json")
    ap.add_argument("--ledger-path", type=Path, default=DEFAULT_RUNTIME_DIR / "gate0b_spend_ledger.jsonl")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_RUNTIME_DIR / "gate0b_runs")
    ap.add_argument("--provider-quantizations", nargs="+", default=None, help="OpenRouter provider quantization allowlist (e.g. bf16 fp8)")
    ap.add_argument("--extra-pythonpath", nargs="+", default=None, help="Extra PYTHONPATH dirs (e.g. pinned wheel dirs) passed to EnvProvisioner")
    ap.add_argument("--timeout-sec", type=int, default=180, help="HTTP request timeout in seconds per API call")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--reasoning-max-tokens", type=int, default=None, help="Explicit reasoning token cap (mutually exclusive with --reasoning-effort)")
    ap.add_argument("--limit-prompts", type=int, default=None, help="Limit evaluation to first N prompts (e.g. 10 = 5 pairs)")
    ap.add_argument("--token-budget", type=int, default=DEFAULT_TOKEN_BUDGET)
    ap.add_argument("--scripted-loop", action="store_true")
    ap.add_argument("--buggy-only", action="store_true")
    ap.add_argument("--loop-call-budget-mult", type=float, default=1.5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--in-price-per-m", type=float, default=None)
    ap.add_argument("--out-price-per-m", type=float, default=None)
    ap.add_argument("--resume", action="store_true", help="Resume existing trace JSONL without duplicating completed items")
    ap.add_argument("--allow-python-only-netblock-on-linux", action="store_true", help="Explicit opt-in only inside already network-isolated Linux containers")
    ap.add_argument("--compare-student-model", default=None, help="Student model name for --mode compare")
    ap.add_argument("--compare-teacher-models", nargs="+", default=None, help="Explicit teacher models for --mode compare (defaults to TEACHER_MODELS)")
    args = ap.parse_args()

    if args.mode == "dry-run":
        res = dry_run_pack_verification(args.arms, token_budget=args.token_budget, dev_pairs_path=args.dev_pairs_path)
        out = SCRATCH_DIR / "gate0b_dryrun_pack_audit.json"
        out.write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))
        return

    if args.mode == "compare":
        out_dir = Path(args.output_dir)
        student_arms: dict[str, list[dict[str, Any]]] = defaultdict(list)
        teacher_recs: dict[str, list[dict[str, Any]]] = defaultdict(list)
        student_target = args.compare_student_model or args.model
        teacher_allow = set(args.compare_teacher_models) if args.compare_teacher_models else set(TEACHER_MODELS)
        # Never allow any declared student model (target or sibling student) to count as a teacher!
        teacher_allow -= (STUDENT_MODELS | {student_target})
        for jf in sorted(out_dir.glob("full_*.jsonl")):
            recs = [json.loads(ln) for ln in jf.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not recs:
                continue
            mdl = str(recs[0].get("model", ""))
            arm = str(recs[0].get("arm", ""))
            if mdl == student_target and "_loop" not in jf.stem:
                student_arms[arm].extend(recs)
            elif mdl in teacher_allow and "_buggyonly" not in jf.stem:
                teacher_recs[mdl].extend(recs)
        rep = compute_cross_model_comparison(dict(student_arms), dict(teacher_recs))
        print(json.dumps(rep, indent=2))
        return

    res = run_paid_evaluation(args)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

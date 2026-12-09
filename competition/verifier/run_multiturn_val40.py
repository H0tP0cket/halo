"""Clean, Zero-Leakage Val-40 Multi-Turn Verifier Driver (Flavor 1 Pytest-Retry & Flavor 2 Multi-Tool).

Runs synchronously batched rounds locally against OpenRouter or Baseten while delegating
sandbox pytest / base-only file reads to `modal_sandbox_rpc.run_sandbox_batch`.

STRICT ZERO-LEAKAGE & SAFETY INVARIANTS:
  - API keys loaded locally ONLY from `~/.config/halo-competition/keys.env` and
    `~/.config/trajectory-retention/openrouter.env` into a local dict — NEVER uploaded to Modal,
    NEVER printed.
  - `tasks_by_id` sent to Modal is strictly sanitized to base metadata + unlabelled
    `patches_by_sha` ONLY — NEVER contains `gold_patch`, `test_patch`, `f2p`,
    `clean_patch`/`buggy_patch` labels, or `candidate_is_clean`.
  - Flavor 1 (Pytest-Retry, up to 2 repair rounds): repairs ONLY on non-VALID (malformed /
    antihack / truncated), base/candidate ERROR, or base PASS (vacuous). Stops once valid,
    error-free, and fails `base` (or explicitly abstains with `PASS`).
  - Flavor 2 (Prompt-Locked Multi-Tool, up to 4 tool rounds + forced final turn 5): supports
    native OpenAI `tool_calls` AND text JSON fallback for `run_pytest` (base + unverified
    candidate) and `read_file` (base ONLY, strictly locked to `### File:` headers already
    present in `user_content`, <=200 lines).
  - Hard Q55 + `not-sent-zero-cost-retry.v1` file-locked budget guard shared across flavors.
"""

from __future__ import annotations

import argparse
import errno
import fcntl
import json
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from harness.ast_antihack import check_generated_test, strip_reasoning_tags  # noqa: E402
from harness.task_records import held_patches  # noqa: E402
import modal_sandbox_rpc  # noqa: E402

DEFAULT_PROMPTS_JSONL = Path.home() / ".halo_verifier_runs/splits_v3/val_prompts_pre_plus_diff.jsonl"
DEFAULT_TASKS_JSONL = Path.home() / ".halo_verifier_runs/splits_v3/val_tasks.jsonl"
DEFAULT_GPTOSS_TURN1_JSON = Path.home() / ".halo_verifier_runs/evals/val_v3_base_pre_plus_diff_n150_s42_full.json"

MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "gptoss20b": {
        "model": "openai/gpt-oss-20b",
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "max_tokens": 3072,
        "temperature": 0.6,
        "top_p": 0.95,
        "reasoning_effort": "medium",
        "max_price_in": 0.10,
        "max_price_out": 0.30,
        "in_price_per_m": 0.10,
        "out_price_per_m": 0.30,
        "cached_in_price_per_m": 0.10,
        "per_call_guard_usd": 0.0025,
        "max_spend_usd": 1.50,
        "workers": 8,
        "turn1_eval_json": str(DEFAULT_GPTOSS_TURN1_JSON),
    },
    "dsv41_flash": {
        "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "base_url": "https://inference.baseten.co/v1",
        "api_key_env": "BASETEN_API_KEY",
        "max_tokens": 8192,
        "temperature": 0.6,
        "top_p": 0.95,
        "reasoning_effort": None,
        "max_price_in": None,
        "max_price_out": None,
        "in_price_per_m": 0.30,
        "out_price_per_m": 1.20,
        "cached_in_price_per_m": 0.007,
        "per_call_guard_usd": 0.025,
        "max_spend_usd": 5.00,
        "workers": 6,
        "turn1_eval_json": None,
    },
}

_FILE_HEADER_RE = re.compile(r"^###\s+File:\s*`?([^\s`]+)`?\s*$", re.M)
_JSON_FENCE_RE = re.compile(r"```(?:json)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_PY_FENCE_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)

FLAVOR2_OPENAI_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_pytest",
            "description": (
                "Validate with AST antihack and run a standalone behavioral pytest test on BOTH "
                "pre-patch `base` and the unverified `candidate` patch. Returns validation status, "
                "base/candidate outcomes (PASS/FAIL/ERROR), and short tracebacks. "
                "CRITICAL: `candidate` is UNVERIFIED (may be correct OR still buggy) — NEVER weaken "
                "or adapt assertions just to match `candidate`; judge strictly from the GitHub issue."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Complete standalone pytest file with 1-5 `def test_...` functions and >=1 assertion.",
                    }
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read up to 200 lines from a file in the pre-patch `base` codebase. "
                "Strictly restricted to exact repo-relative paths already listed under `### File:` in the prompt."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Exact repo-relative path listed under `### File:` in the user prompt.",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "1-based start line number (default 1).",
                        "default": 1,
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "1-based inclusive end line number (at most start_line + 199).",
                        "default": 120,
                    },
                },
                "required": ["path"],
            },
        },
    },
]

FLAVOR2_TOOL_PROTOCOL = """\
## Interactive Verification Tools (up to 4 tool rounds before final answer)
You have an interactive execution sandbox with two tools:
1. `run_pytest(code=...)`: Validates AST/antihack rules and runs your standalone pytest test on BOTH pre-patch `base` AND the unverified `candidate` patch, returning outcomes (`PASS`/`FAIL`/`ERROR`) and short tracebacks.
   - Use this to confirm your test has no import/setup/antihack errors and cleanly FAILS on `base` (reproducing the reported bug).
   - CRITICAL: `candidate` is UNVERIFIED — it may be correct OR still buggy! NEVER weaken or adapt assertions just to match `candidate`; judge expected behavior strictly from the GitHub issue specification.
2. `read_file(path=..., start_line=1, end_line=120)`: Reads up to 200 lines from the pre-patch `base` codebase for any exact file path already listed under `### File:` in the prompt.

You may call these tools via native function calls (or a single ```json block `{"tool": "run_pytest", "code": "..."}` / `{"tool": "read_file", "path": "...", "start_line": 1, "end_line": 120}`) for up to 4 tool rounds.

## Final Answer (any turn; required on turn 5)
Before finishing, you SHOULD verify your draft test with `run_pytest` at least once. When ready to submit your final answer (or on turn 5 when no more tool calls are allowed), do NOT call any tool — output ONLY your final standalone behavioral pytest test inside a single ```python code block containing `def test_...` with assertions (or exact `PASS` only to abstain). Keep reasoning concise so you stay within the output token budget."""

FLAVOR2_USER_REMINDER = (
    "\n\n---\n## Interactive Tool Mode\n"
    "You have up to 4 tool rounds (`run_pytest` on `base` + unverified `candidate`, and `read_file` "
    "on any `### File:` listed above) before submitting your final ```python test block (or `PASS`)."
)


def _load_local_keys() -> dict[str, str]:
    """Load API keys locally into a private dict (NEVER printed, NEVER passed to Modal)."""
    keys: dict[str, str] = {}
    for ef in (
        Path.home() / ".config" / "halo-competition" / "keys.env",
        Path.home() / ".config" / "trajectory-retention" / "openrouter.env",
    ):
        if not ef.is_file():
            continue
        for ln in ef.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = ln.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            k = k.strip().removeprefix("export ").strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in keys:
                keys[k] = v
    return keys


def _is_proven_not_sent_urlerror(exc: urllib.error.URLError) -> bool:
    reason = getattr(exc, "reason", None)
    if isinstance(reason, (socket.gaierror, ConnectionRefusedError)):
        return True
    if isinstance(reason, OSError) and getattr(reason, "errno", None) in {
        errno.ECONNREFUSED,
        errno.ENETUNREACH,
        errno.EHOSTUNREACH,
        errno.EADDRNOTAVAIL,
    }:
        return True
    return False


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


def extract_allowed_files(user_content: str) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for m in _FILE_HEADER_RE.finditer(user_content or ""):
        p = m.group(1).strip().strip("`")
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return out


def build_sanitized_tasks_by_id(
    raw_tasks: dict[str, dict[str, Any]],
    prompts: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Build strictly zero-leakage task payload for Modal RPC (NO gold/test_patch/clean labels!)."""
    needed_shas_by_iid: dict[str, set[str]] = {}
    for p in prompts:
        iid = str(p["instance_id"])
        needed_shas_by_iid.setdefault(iid, set()).add(str(p.get("candidate_patch_sha256") or ""))

    sanitized: dict[str, dict[str, Any]] = {}
    for iid, shas in needed_shas_by_iid.items():
        if iid not in raw_tasks:
            raise ValueError(f"Task {iid} missing from tasks_jsonl")
        t = raw_tasks[iid]
        all_held = {entry["patch_sha256"]: str(entry["patch"]) for _, entry, _ in held_patches(t)}
        patches_by_sha: dict[str, str] = {}
        for sha in shas:
            if not sha or sha not in all_held:
                raise ValueError(f"candidate_patch_sha256 {sha!r} missing in task {iid}")
            patches_by_sha[sha] = all_held[sha]
        entry = {
            "instance_id": iid,
            "repo": str(t.get("repo") or ""),
            "base_commit": str(t.get("base_commit") or ""),
            "install_mode": str(t.get("install_mode") or "zero_install"),
            "pinned_wheels": list(t.get("pinned_wheels") or []),
            "patches_by_sha": patches_by_sha,
        }
        for forbidden in ("gold_patch", "test_patch", "f2p", "clean_patch", "buggy_patch", "candidate_is_clean"):
            assert forbidden not in entry, f"Leakage guard tripped: {forbidden}"
        sanitized[iid] = entry
    return sanitized


def call_chat_messages(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    temperature: float,
    top_p: float,
    reasoning_effort: str | None,
    max_price_in: float | None,
    max_price_out: float | None,
    timeout_sec: int,
    per_call_guard_usd: float,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | None = None,
    max_retries: int = 5,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    is_openrouter = "openrouter.ai" in base_url.lower()
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
    }
    if tools is not None:
        body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
    if reasoning_effort:
        if is_openrouter:
            body["reasoning"] = {"effort": reasoning_effort}
        else:
            body["reasoning_effort"] = reasoning_effort
    if is_openrouter and (max_price_in is not None or max_price_out is not None):
        mp: dict[str, float] = {}
        if max_price_in is not None:
            mp["prompt"] = float(max_price_in)
        if max_price_out is not None:
            mp["completion"] = float(max_price_out)
        body["provider"] = {"max_price": mp}

    payload = json.dumps(body).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "halo-verifier-multiturn/1.1",
    }

    last_err = ""
    prior_failed_sent = 0
    prior_failed_wc = 0.0
    sent_attempts = 0
    rl_attempts = 0
    max_rl_retries = 12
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
                prior_failed_wc += per_call_guard_usd
                last_err = f"HTTP200_ERROR: {str(data.get('error') if isinstance(data, dict) else raw)[:260]}"
                time.sleep(min(25.0, 2.0 * (2**sent_attempts)))
                continue
            choices = data.get("choices")
            if not isinstance(choices, list) or not choices:
                sent_attempts += 1
                prior_failed_sent += 1
                prior_failed_wc += per_call_guard_usd
                last_err = f"HTTP200_EMPTY_CHOICES: {raw[:260]}"
                time.sleep(min(25.0, 2.0 * (2**sent_attempts)))
                continue
            choice = choices[0] or {}
            msg = choice.get("message") or {}
            finish_reason = str(choice.get("finish_reason") or "")
            raw_content = msg.get("content")
            reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
            raw_tool_calls = msg.get("tool_calls")
            tool_calls = raw_tool_calls if isinstance(raw_tool_calls, list) and len(raw_tool_calls) > 0 else []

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
                prior_failed_wc += per_call_guard_usd
                last_err = f"BAD_FINISH_REASON: {finish_reason}"
                time.sleep(min(25.0, 2.0 * (2**sent_attempts)))
                continue
            if (not content.strip()) and (not tool_calls) and finish_reason != "length":
                sent_attempts += 1
                prior_failed_sent += 1
                prior_failed_wc += per_call_guard_usd
                prov_name = str(data.get("provider") or "")
                last_err = f"EMPTY_CONTENT(finish_reason={finish_reason!r},provider={prov_name!r},reasoning_chars={len(reasoning)})"
                time.sleep(min(15.0, 2.0 * (2**sent_attempts)))
                continue

            usage = data.get("usage") or {}
            p_details = usage.get("prompt_tokens_details") or {}
            cached_toks = int(p_details.get("cached_tokens") or usage.get("cache_read_input_tokens") or 0)
            return {
                "ok": True,
                "fatal_balance": False,
                "error": "",
                "content": content,
                "reasoning_content": reasoning,
                "tool_calls": tool_calls,
                "finish_reason": finish_reason,
                "truncated_length": finish_reason == "length",
                "truncated_reasoning": (finish_reason == "length") and (not content.strip()) and (not tool_calls),
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "cached_prompt_tokens": cached_toks,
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
            if code in (400, 401, 402, 403, 404, 422):
                return {
                    "ok": False,
                    "fatal_balance": (code == 402),
                    "error": last_err,
                    "content": "",
                    "reasoning_content": "",
                    "tool_calls": [],
                    "finish_reason": "error",
                    "truncated_length": False,
                    "truncated_reasoning": False,
                    "prompt_tokens": 0,
                    "cached_prompt_tokens": 0,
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
                time.sleep(max(retry_after, min(45.0, 3.0 * (1.5**rl_attempts))))
            else:
                sent_attempts += 1
                prior_failed_sent += 1
                prior_failed_wc += per_call_guard_usd
                time.sleep(max(retry_after, min(30.0, 2.0 * (2**sent_attempts))))
        except urllib.error.URLError as e:
            last_err = f"URLError: {e}"
            sent_attempts += 1
            if not _is_proven_not_sent_urlerror(e):
                prior_failed_sent += 1
                prior_failed_wc += per_call_guard_usd
            time.sleep(min(20.0, 1.5 * (2**sent_attempts)))
        except Exception as e:
            sent_attempts += 1
            prior_failed_sent += 1
            prior_failed_wc += per_call_guard_usd
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(min(20.0, 2.0 * (2**sent_attempts)))

    return {
        "ok": False,
        "fatal_balance": False,
        "error": last_err,
        "content": "",
        "reasoning_content": "",
        "tool_calls": [],
        "finish_reason": "error",
        "truncated_length": False,
        "truncated_reasoning": False,
        "prompt_tokens": 0,
        "cached_prompt_tokens": 0,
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


class BudgetGuard:
    """Thread-safe atomic file-locked Q55 budget tracker across flavors."""

    def __init__(
        self,
        *,
        ledger_path: Path,
        max_spend_usd: float,
        per_call_guard_usd: float,
        in_price_per_m: float,
        out_price_per_m: float,
        cached_in_price_per_m: float,
    ) -> None:
        self.ledger_path = ledger_path
        self.max_spend_usd = float(max_spend_usd)
        self.per_call_guard_usd = float(per_call_guard_usd)
        self.in_price_per_m = float(in_price_per_m)
        self.out_price_per_m = float(out_price_per_m)
        self.cached_in_price_per_m = float(cached_in_price_per_m)
        self._lock = threading.Lock()
        self.spent = _read_ledger_spent(ledger_path)
        self.session_known_cost = 0.0
        self.session_guard_charged = 0.0
        self.stop_event = threading.Event()
        self.balance_stop = False

    def reserve(self, *, prompt_idx: int, turn: int, flavor: str) -> bool:
        with self._lock:
            if self.stop_event.is_set():
                return False
            if self.spent + self.per_call_guard_usd > self.max_spend_usd:
                self.stop_event.set()
                return False
            self.spent += self.per_call_guard_usd
            _append_ledger_locked(
                self.ledger_path,
                {
                    "ts": time.time(),
                    "event": "reserve",
                    "flavor": flavor,
                    "prompt_idx": prompt_idx,
                    "turn": turn,
                    "delta_usd": self.per_call_guard_usd,
                },
            )
            return True

    def reconcile(self, *, prompt_idx: int, turn: int, flavor: str, res: dict[str, Any]) -> tuple[float, float, float]:
        known_cost = 0.0
        unresolved_wc = float(res.get("prior_failed_wc", 0.0) or 0.0)
        if res.get("ok"):
            ptoks = int(res.get("prompt_tokens") or 0)
            ctoks_cached = min(ptoks, max(0, int(res.get("cached_prompt_tokens") or 0)))
            ptoks_uncached = ptoks - ctoks_cached
            otoks = int(res.get("completion_tokens") or 0)
            est_cost = (
                ptoks_uncached * self.in_price_per_m / 1e6
                + ctoks_cached * self.cached_in_price_per_m / 1e6
                + otoks * self.out_price_per_m / 1e6
            )
            known_cost = float(res["provider_cost_usd"]) if res.get("provider_cost_usd") is not None else est_cost
        total_guard_charge = known_cost + unresolved_wc
        with self._lock:
            delta_adj = total_guard_charge - self.per_call_guard_usd
            self.spent += delta_adj
            self.session_known_cost += known_cost
            self.session_guard_charged += total_guard_charge
            _append_ledger_locked(
                self.ledger_path,
                {
                    "ts": time.time(),
                    "event": "reconcile",
                    "flavor": flavor,
                    "prompt_idx": prompt_idx,
                    "turn": turn,
                    "delta_usd": delta_adj,
                    "ok": bool(res.get("ok")),
                },
            )
            if res.get("fatal_balance"):
                self.balance_stop = True
                self.stop_event.set()
        return known_cost, unresolved_wc, total_guard_charge


def _validate_tool_args(tname: str, args: Any) -> tuple[dict[str, Any] | None, str]:
    if not isinstance(args, dict):
        return None, f"Tool `{tname}` arguments must be a JSON object."
    if tname == "run_pytest":
        code = args.get("code")
        if not isinstance(code, str) or not code.strip():
            return None, 'Tool `run_pytest` requires a non-empty string `"code"` argument.'
        return {"tool": "run_pytest", "code": code}, ""
    if tname == "read_file":
        path = args.get("path")
        if not isinstance(path, str) or not path.strip():
            return None, 'Tool `read_file` requires a non-empty string `"path"` argument.'
        start_line = args.get("start_line", 1)
        end_line = args.get("end_line", None)
        try:
            sl = max(1, int(start_line))
        except Exception:
            sl = 1
        try:
            el = int(end_line) if end_line is not None else (sl + 119)
        except Exception:
            el = sl + 119
        return {"tool": "read_file", "path": path.strip(), "start_line": sl, "end_line": el}, ""
    return None, f"Unknown tool {tname!r}. Allowed tools: `run_pytest`, `read_file`."


def _parse_native_tool_calls(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize native OpenAI `tool_calls` into a list of parsed entries."""
    parsed: list[dict[str, Any]] = []
    for idx, tc in enumerate(tool_calls):
        tc_id = str(tc.get("id") or f"call_{idx}")
        fn = tc.get("function") or {}
        tname = str(fn.get("name") or "").strip()
        raw_args = fn.get("arguments")
        if isinstance(raw_args, dict):
            args_obj = raw_args
            parse_err = ""
        else:
            try:
                args_obj = json.loads(str(raw_args or "{}"), strict=False)
                parse_err = ""
            except Exception as exc:
                args_obj = None
                parse_err = f"Invalid JSON arguments for tool `{tname}`: {exc}"
        if parse_err:
            parsed.append({"id": tc_id, "raw_tc": tc, "tool_obj": None, "error": parse_err})
        else:
            clean_obj, err = _validate_tool_args(tname, args_obj)
            parsed.append({"id": tc_id, "raw_tc": tc, "tool_obj": clean_obj, "error": err})
    return parsed


def _parse_flavor2_text_response(content: str) -> tuple[str, dict[str, Any] | None, str]:
    """Parse a Flavor-2 text response (when no native `tool_calls` are present) on turns 1..4."""
    text = strip_reasoning_tags(content or "").strip()
    if not text:
        return "bad_tool", None, "Empty response."

    def _check_dict(obj: Any) -> tuple[bool, dict[str, Any] | None, str]:
        if not isinstance(obj, dict) or "tool" not in obj:
            return False, None, ""
        tname = str(obj.get("tool") or "").strip()
        clean_obj, err = _validate_tool_args(tname, obj)
        return True, clean_obj, err

    # 1. Check fenced ```json blocks first
    json_blocks = [m.group(1).strip() for m in _JSON_FENCE_RE.finditer(text)]
    parse_errors: list[str] = []
    for jb in json_blocks:
        try:
            obj = json.loads(jb, strict=False)
            is_tool, clean_obj, err = _check_dict(obj)
            if is_tool:
                if clean_obj is not None:
                    return "tool", clean_obj, ""
                parse_errors.append(err)
        except Exception as exc:
            if '"tool"' in jb or "run_pytest" in jb or "read_file" in jb:
                parse_errors.append(f"Invalid JSON in ```json block: {exc}")

    # 2. Check raw JSON object outside python code blocks
    text_no_py = _PY_FENCE_RE.sub("", text)
    dec = json.JSONDecoder(strict=False)
    for m in re.finditer(r"\{", text_no_py):
        try:
            obj, _end = dec.raw_decode(text_no_py, m.start())
        except Exception:
            continue
        is_tool, clean_obj, err = _check_dict(obj)
        if is_tool:
            if clean_obj is not None:
                return "tool", clean_obj, ""
            parse_errors.append(err)

    if parse_errors:
        return "bad_tool", None, parse_errors[0]

    # 3. Fallback: explicit PASS or ```python block with def test_ -> final answer!
    if text == "PASS":
        return "final", None, ""
    py_blocks = [m.group(1).strip() for m in _PY_FENCE_RE.finditer(text)]
    if any(re.search(r"^\s*(?:async\s+)?def\s+test", b, re.M) for b in py_blocks):
        return "final", None, ""
    ah = check_generated_test(text)
    if ah.status in ("VALID", "ABSTAIN"):
        return "final", None, ""

    if '"tool"' in text or "run_pytest" in text or "read_file" in text:
        return "bad_tool", None, "Could not parse tool JSON object. Call a tool natively or emit valid JSON inside ```json."
    if py_blocks or re.search(r"^\s*def\s+test", text, re.M):
        return "final", None, ""
    return (
        "bad_tool",
        None,
        "Response contained neither a tool call nor a standalone ```python pytest test (or `PASS`).",
    )


def _format_f1_repair_feedback(
    *,
    truncated: bool,
    sb: dict[str, Any] | None,
) -> tuple[str, str]:
    """Return (trigger_tag, follow_up_user_message) for Flavor 1 repair (ZERO leakage!)."""
    if truncated:
        msg = (
            "Your previous response hit the output token limit before producing a complete standalone pytest test.\n"
            "Keep your reasoning concise and immediately output ONE complete, standalone behavioral pytest test "
            "inside a single ```python code block containing `def test_...` with assertions "
            "(or output exact `PASS` only to abstain)."
        )
        return "truncated", msg

    assert sb is not None
    status = str(sb.get("status") or "")
    if status in ("MALFORMED", "HACK"):
        reasons = ", ".join(sb.get("antihack_reasons") or []) or status
        msg = (
            f"Your previous response failed static test validation (`{status}`): {reasons}.\n"
            "Fix these issues (no multiple test blocks, no forbidden imports/file I/O/subprocess/git/inspect, "
            "valid Python syntax, 1-5 `def test_...` functions, >=1 assertion, <=120 lines) and output ONE "
            "corrected standalone behavioral pytest test inside a single ```python code block "
            "(or output exact `PASS` only to abstain)."
        )
        return f"antihack:{status}", msg

    base_out = str(sb.get("base_outcome") or "")
    cand_out = str(sb.get("cand_outcome") or "")
    if cand_out == "ERROR" or base_out == "ERROR":
        parts = ["Running your previous test raised an execution/collection/import ERROR (not a clean assertion failure):"]
        if cand_out == "ERROR":
            parts.append(f"\n[Unverified Candidate — ERROR: {sb.get('cand_reason', '')}]\n```\n{sb.get('cand_tb', '')}\n```")
        if base_out == "ERROR":
            parts.append(f"\n[Pre-Patch Base — ERROR: {sb.get('base_reason', '')}]\n```\n{sb.get('base_tb', '')}\n```")
        parts.append(
            "\nFix the broken import, fixture, syntax, or setup error and output ONE corrected standalone "
            "behavioral pytest test inside a single ```python code block (or output exact `PASS` only to abstain)."
        )
        return f"exec_error:base={base_out},cand={cand_out}", "\n".join(parts)

    if base_out == "PASS":
        msg = (
            "Your previous test PASSED on the untouched pre-patch (`base`) codebase, so it does NOT reproduce "
            "the reported GitHub issue.\n"
            "Write ONE sharper standalone behavioral pytest test grounded in the GitHub issue that FAILS on "
            "the pre-patch codebase and PASSES on any valid fix (or output exact `PASS` only to abstain)."
        )
        return "base_pass_vacuous", msg

    return "other", (
        "Output ONE corrected standalone behavioral pytest test inside a single ```python code block "
        "(or output exact `PASS` only to abstain)."
    )


def _format_f2_single_tool_output(
    *,
    tool_name: str,
    sb: dict[str, Any],
    allowed_files: list[str],
    turn: int,
    max_tool_rounds: int,
    include_turn_footer: bool = True,
) -> str:
    lines: list[str] = []
    if tool_name == "run_pytest":
        status = str(sb.get("status") or "")
        lines.append(f"Tool Result: run_pytest (status={status})")
        if status != "VALID":
            reasons = ", ".join(sb.get("antihack_reasons") or []) or str(sb.get("error") or status)
            lines.append(f"Validation failed: {reasons}")
        else:
            lines.append(f"- Pre-patch `base`: {sb.get('base_outcome')} ({sb.get('base_reason', '')})")
            if sb.get("base_tb"):
                lines.append(f"```\n{sb['base_tb']}\n```")
            lines.append(f"- Unverified `candidate`: {sb.get('cand_outcome')} ({sb.get('cand_reason', '')})")
            if sb.get("cand_tb"):
                lines.append(f"```\n{sb['cand_tb']}\n```")
    elif tool_name == "read_file":
        if sb.get("ok"):
            lines.append(
                f"Tool Result: read_file `{sb.get('path')}` "
                f"(pre-patch base, lines {sb.get('start_line')}-{sb.get('end_line')} of {sb.get('total_lines')})"
            )
            lines.append(f"```\n{sb.get('content', '')}\n```")
        else:
            lines.append("Tool Result: read_file FAILED")
            lines.append(f"Error: {sb.get('error', 'unknown error')}")
            lines.append(f"Allowed files: {', '.join(allowed_files[:20])}")
    else:
        lines.append(f"Tool Result: ERROR\n{sb.get('error', 'unknown tool')}")

    if include_turn_footer:
        remaining = max_tool_rounds - turn
        if remaining <= 0:
            lines.append(
                "\nThis is your FINAL turn (no more tool calls allowed). Output ONLY your final standalone "
                "behavioral pytest test inside a single ```python code block containing `def test_...` "
                "with assertions (or exact `PASS` only to abstain)."
            )
        else:
            lines.append(
                f"\nYou have {remaining} tool round(s) remaining. Call another tool OR output your final "
                "standalone behavioral pytest test inside a single ```python code block (or exact `PASS`)."
            )
    return "\n".join(lines)


def _run_llm_batch(
    *,
    jobs: list[tuple[int, int, list[dict[str, Any]], list[dict[str, Any]] | None, str | None]],
    flavor: str,
    cfg: dict[str, Any],
    api_key: str,
    budget: BudgetGuard,
) -> dict[int, dict[str, Any]]:
    results: dict[int, dict[str, Any]] = {}
    if not jobs:
        return results

    def _one(
        pidx: int,
        turn_no: int,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        tool_choice: str | None,
    ) -> tuple[int, dict[str, Any]]:
        if not budget.reserve(prompt_idx=pidx, turn=turn_no, flavor=flavor):
            return pidx, {
                "ok": False,
                "fatal_balance": budget.balance_stop,
                "budget_stopped": True,
                "error": f"BUDGET_CAP_REACHED (${budget.spent:.4f}/${budget.max_spend_usd:.2f})",
                "content": "",
                "reasoning_content": "",
                "tool_calls": [],
                "finish_reason": "error",
                "truncated_length": False,
                "truncated_reasoning": False,
                "prompt_tokens": 0,
                "cached_prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "provider_cost_usd": None,
                "provider": "",
                "served_model": cfg["model"],
                "elapsed_sec": 0.0,
                "attempts": 0,
                "prior_failed_sent": 0,
                "prior_failed_wc": 0.0,
                "usage_unresolved": False,
                "known_cost_usd": 0.0,
                "unresolved_worst_case_usd": 0.0,
                "guard_charged_usd": 0.0,
            }

        res = call_chat_messages(
            base_url=cfg["base_url"],
            api_key=api_key,
            model=cfg["model"],
            messages=messages,
            max_tokens=cfg["max_tokens"],
            temperature=cfg["temperature"],
            top_p=cfg["top_p"],
            reasoning_effort=cfg["reasoning_effort"],
            max_price_in=cfg["max_price_in"],
            max_price_out=cfg["max_price_out"],
            timeout_sec=cfg["timeout_sec"],
            per_call_guard_usd=cfg["per_call_guard_usd"],
            tools=tools,
            tool_choice=tool_choice,
        )
        known_cost, unresolved_wc, total_gc = budget.reconcile(
            prompt_idx=pidx, turn=turn_no, flavor=flavor, res=res
        )
        res["known_cost_usd"] = round(known_cost, 6)
        res["unresolved_worst_case_usd"] = round(unresolved_wc, 6)
        res["guard_charged_usd"] = round(total_gc, 6)
        return pidx, res

    with ThreadPoolExecutor(max_workers=int(cfg["workers"])) as ex:
        futs = [ex.submit(_one, pidx, tno, msgs, tls, tc) for pidx, tno, msgs, tls, tc in jobs]
        for fut in as_completed(futs):
            pidx, res = fut.result()
            results[pidx] = res
    return results


def _make_rollout_row(
    *,
    p: dict[str, Any],
    cfg: dict[str, Any],
    flavor: str,
    final_res: dict[str, Any],
    totals: dict[str, Any],
) -> dict[str, Any]:
    usage_unres = bool(totals["usage_unresolved"])
    known_cost = round(float(totals["known_cost_usd"]), 6)
    unresolved_wc = round(float(totals["unresolved_worst_case_usd"]), 6)
    guard_charged = round(float(totals["guard_charged_usd"]), 6)
    actual_cost = None if usage_unres else known_cost
    return {
        "prompt_idx": int(p["prompt_idx"]),
        "sample_idx": 0,
        "instance_id": p["instance_id"],
        "repo": p["repo"],
        "arm": p.get("arm", "pre_plus_diff"),
        "candidate_is_clean": bool(p["candidate_is_clean"]),
        "candidate_patch_sha256": p.get("candidate_patch_sha256", ""),
        "pack_sha256": p.get("pack_sha256", ""),
        "model": cfg["model"],
        "served_model": final_res.get("served_model") or cfg["model"],
        "provider": final_res.get("provider", ""),
        "sampling": {
            "temperature": cfg["temperature"],
            "top_p": cfg["top_p"],
            "max_tokens": cfg["max_tokens"],
            "reasoning_effort": cfg["reasoning_effort"],
            "flavor": flavor,
        },
        "ok": bool(final_res.get("ok")),
        "api_error": str(final_res.get("error", "")),
        "finish_reason": str(final_res.get("finish_reason", "")),
        "truncated_length": bool(final_res.get("truncated_length")),
        "truncated_reasoning": bool(final_res.get("truncated_reasoning")),
        "prompt_tokens": int(totals["prompt_tokens"]),
        "completion_tokens": int(totals["completion_tokens"]),
        "total_tokens": int(totals["total_tokens"]),
        "attempts": int(totals["attempts"]),
        "usage_unresolved": usage_unres,
        "known_cost_usd": known_cost,
        "unresolved_worst_case_usd": unresolved_wc,
        "cost_usd": actual_cost,
        "guard_charged_usd": guard_charged,
        "elapsed_sec": round(float(totals["elapsed_sec"]), 2),
        "reasoning_content": str(final_res.get("reasoning_content", "")),
        "content": str(final_res.get("content", "")),
        "flavor": flavor,
        "turns_used": int(totals["turns_used"]),
        "api_calls_made": int(totals["api_calls_made"]),
        "tool_calls_count": int(totals["tool_calls_count"]),
        "tool_breakdown": dict(totals["tool_breakdown"]),
        "repaired_from_turn1": bool(totals.get("repaired_from_turn1", False)),
    }


def _init_totals() -> dict[str, Any]:
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "attempts": 0,
        "usage_unresolved": False,
        "known_cost_usd": 0.0,
        "unresolved_worst_case_usd": 0.0,
        "guard_charged_usd": 0.0,
        "elapsed_sec": 0.0,
        "turns_used": 0,
        "api_calls_made": 0,
        "tool_calls_count": 0,
        "tool_breakdown": {"run_pytest": 0, "read_file": 0},
        "repaired_from_turn1": False,
    }


def _add_turn_usage(totals: dict[str, Any], res: dict[str, Any], *, live_api_call: bool) -> None:
    totals["prompt_tokens"] += int(res.get("prompt_tokens") or 0)
    totals["completion_tokens"] += int(res.get("completion_tokens") or 0)
    totals["total_tokens"] += int(res.get("total_tokens") or 0)
    totals["attempts"] += int(res.get("attempts") or 0)
    totals["usage_unresolved"] = totals["usage_unresolved"] or bool(res.get("usage_unresolved"))
    totals["known_cost_usd"] += float(res.get("known_cost_usd") or 0.0)
    totals["unresolved_worst_case_usd"] += float(res.get("unresolved_worst_case_usd") or 0.0)
    totals["guard_charged_usd"] += float(res.get("guard_charged_usd") or 0.0)
    totals["elapsed_sec"] += float(res.get("elapsed_sec") or 0.0)
    totals["turns_used"] += 1
    if live_api_call:
        totals["api_calls_made"] += 1


def _load_gptoss_turn1_map(eval_json_path: Path | None) -> dict[int, dict[str, Any]]:
    """Load ONLY model output text & truncation flags from offline Turn-1 eval JSON (ZERO grade leakage)."""
    if eval_json_path is None or not eval_json_path.is_file():
        return {}
    data = json.loads(eval_json_path.read_text(encoding="utf-8"))
    out: dict[int, dict[str, Any]] = {}
    for rec in data.get("records", []):
        pidx = int(rec["prompt_idx"])
        trunc = bool(rec.get("is_truncated") or rec.get("hit_max_tokens"))
        content = str(rec.get("final_text") or "")
        reasoning = str(rec.get("analysis_text") or "")
        in_toks = int(rec.get("input_tokens") or 0)
        out_toks = int(rec.get("output_tokens") or 0)
        out[pidx] = {
            "ok": True,
            "error": "",
            "content": content,
            "reasoning_content": reasoning,
            "tool_calls": [],
            "finish_reason": "length" if trunc else "stop",
            "truncated_length": trunc,
            "truncated_reasoning": trunc and (not content.strip()),
            "prompt_tokens": in_toks,
            "cached_prompt_tokens": 0,
            "completion_tokens": out_toks,
            "total_tokens": in_toks + out_toks,
            "provider_cost_usd": 0.0,
            "provider": "offline_turn1_cache",
            "served_model": str(data.get("model_id") or "openai/gpt-oss-20b"),
            "elapsed_sec": 0.0,
            "attempts": 0,
            "prior_failed_sent": 0,
            "prior_failed_wc": 0.0,
            "usage_unresolved": False,
            "known_cost_usd": 0.0,
            "unresolved_worst_case_usd": 0.0,
            "guard_charged_usd": 0.0,
            "loaded_from_offline_turn1": True,
        }
    return out


def _slim_turn_res(res: dict[str, Any]) -> dict[str, Any]:
    return {
        "ok": bool(res.get("ok")),
        "error": str(res.get("error", "")),
        "finish_reason": str(res.get("finish_reason", "")),
        "truncated_length": bool(res.get("truncated_length")),
        "provider": str(res.get("provider", "")),
        "prompt_tokens": int(res.get("prompt_tokens") or 0),
        "cached_prompt_tokens": int(res.get("cached_prompt_tokens") or 0),
        "completion_tokens": int(res.get("completion_tokens") or 0),
        "known_cost_usd": float(res.get("known_cost_usd") or 0.0),
        "elapsed_sec": float(res.get("elapsed_sec") or 0.0),
        "n_native_tool_calls": len(res.get("tool_calls") or []),
        "content_chars": len(str(res.get("content") or "")),
        "content_preview": str(res.get("content") or "")[:400],
    }


def run_flavor1_retry(
    *,
    prompts: list[dict[str, Any]],
    sanitized_tasks: dict[str, dict[str, Any]],
    cfg: dict[str, Any],
    api_key: str,
    budget: BudgetGuard,
    turn1_eval_json: Path | None,
    save_turn1_jsonl: Path | None,
    max_repair_rounds: int = 2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    offline_t1 = _load_gptoss_turn1_map(turn1_eval_json)

    states: dict[int, dict[str, Any]] = {}
    for p in prompts:
        pidx = int(p["prompt_idx"])
        states[pidx] = {
            "prompt": p,
            "messages": [
                {"role": "system", "content": p["system_content"]},
                {"role": "user", "content": p["user_content"]},
            ],
            "totals": _init_totals(),
            "turns": [],
            "final_res": None,
            "done": False,
        }

    # --- Turn 1 ---
    t1_jobs: list[tuple[int, int, list[dict[str, Any]], list[dict[str, Any]] | None, str | None]] = []
    loaded_count = 0
    for p in prompts:
        pidx = int(p["prompt_idx"])
        if pidx in offline_t1:
            res = offline_t1[pidx]
            st = states[pidx]
            st["final_res"] = res
            _add_turn_usage(st["totals"], res, live_api_call=False)
            st["turns"].append({"turn": 1, "source": "offline_turn1", "response": _slim_turn_res(res)})
            loaded_count += 1
        else:
            t1_jobs.append((pidx, 1, list(states[pidx]["messages"]), None, None))

    if t1_jobs:
        print(f"[F1 Turn 1] Calling API for {len(t1_jobs)} prompts (loaded offline={loaded_count})...", flush=True)
        t1_live = _run_llm_batch(jobs=t1_jobs, flavor="f1_retry", cfg=cfg, api_key=api_key, budget=budget)
        for pidx, res in t1_live.items():
            st = states[pidx]
            st["final_res"] = res
            _add_turn_usage(st["totals"], res, live_api_call=(res.get("attempts", 0) > 0))
            st["turns"].append({"turn": 1, "source": "api", "response": _slim_turn_res(res)})
    else:
        print(f"[F1 Turn 1] Loaded all {loaded_count} prompts from offline Turn-1 baseline.", flush=True)

    if save_turn1_jsonl is not None:
        save_turn1_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with save_turn1_jsonl.open("w", encoding="utf-8") as fh:
            for p in prompts:
                pidx = int(p["prompt_idx"])
                st = states[pidx]
                row = _make_rollout_row(
                    p=p, cfg=cfg, flavor="single_pass", final_res=st["final_res"], totals=st["totals"]
                )
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[F1 Turn 1] Saved exact Single-Pass Turn-1 outputs to {save_turn1_jsonl}", flush=True)

    # --- Sandbox check + up to `max_repair_rounds` repair rounds ---
    active_pidxs = [int(p["prompt_idx"]) for p in prompts]
    for round_idx in range(max_repair_rounds + 1):
        sb_reqs: list[dict[str, Any]] = []
        for pidx in active_pidxs:
            st = states[pidx]
            res = st["final_res"]
            if res and res.get("ok") and not res.get("truncated_length"):
                p = st["prompt"]
                sb_reqs.append(
                    {
                        "req_id": pidx,
                        "instance_id": p["instance_id"],
                        "candidate_patch_sha256": p["candidate_patch_sha256"],
                        "action": "run_pytest",
                        "raw_response": res.get("content") or "",
                    }
                )

        sb_by_pidx: dict[int, dict[str, Any]] = {}
        if sb_reqs:
            print(
                f"[F1 Round {round_idx} Sandbox] Running {len(sb_reqs)} pytest checks on Modal CPU...",
                flush=True,
            )
            sb_out = modal_sandbox_rpc.run_sandbox_batch.remote(sanitized_tasks, sb_reqs)
            for item in sb_out:
                rid = int(item["req_id"])
                sb_by_pidx[rid] = item
                states[rid]["totals"]["tool_calls_count"] += 1
                states[rid]["totals"]["tool_breakdown"]["run_pytest"] += 1

        next_repair_pidxs: list[int] = []
        for pidx in active_pidxs:
            st = states[pidx]
            res = st["final_res"]
            sb = sb_by_pidx.get(pidx)
            st["turns"][-1]["sandbox"] = sb

            if not res or not res.get("ok"):
                st["done"] = True
                continue

            truncated = bool(res.get("truncated_length"))
            if not truncated and sb is not None:
                status = str(sb.get("status") or "")
                bo = str(sb.get("base_outcome") or "")
                co = str(sb.get("cand_outcome") or "")
                if status == "ABSTAIN":
                    st["done"] = True
                    continue
                if status == "VALID" and bo == "FAIL" and co in ("PASS", "FAIL"):
                    st["done"] = True
                    continue
                if status == "SANDBOX_ERROR":
                    st["done"] = True
                    continue

            if round_idx >= max_repair_rounds:
                st["done"] = True
                continue

            trigger, fb_msg = _format_f1_repair_feedback(truncated=truncated, sb=sb)
            st["turns"][-1]["repair_trigger"] = trigger
            prev_assistant = str(res.get("content") or "").strip()
            if not prev_assistant:
                prev_assistant = "[Previous response hit the token limit before outputting final code.]"
            st["messages"].append({"role": "assistant", "content": prev_assistant})
            st["messages"].append({"role": "user", "content": fb_msg})
            next_repair_pidxs.append(pidx)

        print(
            f"[F1 Round {round_idx}] checked={len(active_pidxs)} | done={len(active_pidxs) - len(next_repair_pidxs)} "
            f"| need_repair={len(next_repair_pidxs)} | spent=${budget.spent:.3f}/${budget.max_spend_usd:.2f}",
            flush=True,
        )

        if not next_repair_pidxs or round_idx >= max_repair_rounds:
            break

        next_turn_no = round_idx + 2
        rep_jobs = [(pidx, next_turn_no, list(states[pidx]["messages"]), None, None) for pidx in next_repair_pidxs]
        rep_res = _run_llm_batch(jobs=rep_jobs, flavor="f1_retry", cfg=cfg, api_key=api_key, budget=budget)
        for pidx, res in rep_res.items():
            st = states[pidx]
            st["final_res"] = res
            st["totals"]["repaired_from_turn1"] = True
            _add_turn_usage(st["totals"], res, live_api_call=(res.get("attempts", 0) > 0))
            st["turns"].append({"turn": next_turn_no, "source": "api_repair", "response": _slim_turn_res(res)})
        active_pidxs = next_repair_pidxs

    rollout_rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    for p in prompts:
        pidx = int(p["prompt_idx"])
        st = states[pidx]
        rollout_rows.append(
            _make_rollout_row(p=p, cfg=cfg, flavor="f1_retry", final_res=st["final_res"], totals=st["totals"])
        )
        trace_rows.append(
            {
                "prompt_idx": pidx,
                "instance_id": p["instance_id"],
                "candidate_is_clean": bool(p["candidate_is_clean"]),
                "flavor": "f1_retry",
                "model": cfg["model"],
                "turns_used": st["totals"]["turns_used"],
                "api_calls_made": st["totals"]["api_calls_made"],
                "tool_calls_count": st["totals"]["tool_calls_count"],
                "known_cost_usd": round(st["totals"]["known_cost_usd"], 6),
                "turns": st["turns"],
            }
        )
    return rollout_rows, trace_rows


def run_flavor2_tools(
    *,
    prompts: list[dict[str, Any]],
    sanitized_tasks: dict[str, dict[str, Any]],
    cfg: dict[str, Any],
    api_key: str,
    budget: BudgetGuard,
    max_tool_rounds: int = 4,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    max_turns = max_tool_rounds + 1  # turns 1..4 may use tools, turn 5 forces final answer (`tool_choice="none"`)
    states: dict[int, dict[str, Any]] = {}
    for p in prompts:
        pidx = int(p["prompt_idx"])
        sys_prompt = p["system_content"].rstrip() + "\n\n" + FLAVOR2_TOOL_PROTOCOL
        allowed = extract_allowed_files(p["user_content"])
        states[pidx] = {
            "prompt": p,
            "allowed_files": allowed,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": p["user_content"].rstrip() + FLAVOR2_USER_REMINDER},
            ],
            "totals": _init_totals(),
            "turns": [],
            "final_res": None,
            "done": False,
        }

    active_pidxs = [int(p["prompt_idx"]) for p in prompts]
    for turn in range(1, max_turns + 1):
        if not active_pidxs:
            break
        tc_mode = "auto" if turn < max_turns else "none"
        jobs = [
            (pidx, turn, list(states[pidx]["messages"]), FLAVOR2_OPENAI_TOOLS, tc_mode)
            for pidx in active_pidxs
        ]
        print(
            f"[F2 Turn {turn}/{max_turns}] Calling API for {len(jobs)} active prompts (tool_choice={tc_mode}) "
            f"| spent=${budget.spent:.3f}/${budget.max_spend_usd:.2f}...",
            flush=True,
        )
        turn_res = _run_llm_batch(jobs=jobs, flavor="f2_tools", cfg=cfg, api_key=api_key, budget=budget)

        # Queued sandbox requests for this round: each item has unique string `req_id` = f"{pidx}:{sub_idx}"
        sb_reqs: list[dict[str, Any]] = []
        # Per-prompt dispatch plan: mode ("native" | "text_json"), items list
        dispatch_by_pidx: dict[int, dict[str, Any]] = {}
        next_active: list[int] = []
        n_final = n_tool_prompts = n_trunc_retry = n_bad = n_api_err = 0

        for pidx in active_pidxs:
            st = states[pidx]
            res = turn_res[pidx]
            st["final_res"] = res
            _add_turn_usage(st["totals"], res, live_api_call=(res.get("attempts", 0) > 0))
            trec: dict[str, Any] = {"turn": turn, "response": _slim_turn_res(res)}
            st["turns"].append(trec)

            if not res.get("ok"):
                trec["decision"] = "api_error_stop"
                st["done"] = True
                n_api_err += 1
                continue

            if turn == max_turns:
                trec["decision"] = "final_turn_forced"
                st["done"] = True
                n_final += 1
                continue

            if res.get("truncated_length"):
                trec["decision"] = "truncated_retry"
                n_trunc_retry += 1
                prev_asst = str(res.get("content") or "").strip() or "[Response cut off at token limit.]"
                st["messages"].append({"role": "assistant", "content": prev_asst})
                if turn == max_tool_rounds:
                    fb = (
                        "Your previous response hit the output token limit before completing. "
                        "This is your FINAL turn (no more tool calls allowed). Keep reasoning brief and "
                        "output ONLY your final standalone behavioral pytest test inside a single ```python "
                        "code block containing `def test_...` with assertions (or exact `PASS` only to abstain)."
                    )
                else:
                    fb = (
                        "Your previous response hit the output token limit before completing. "
                        "Keep reasoning brief and either call ONE tool (`run_pytest` or `read_file`) "
                        "OR output your final standalone pytest test inside a single ```python code block (or `PASS`)."
                    )
                st["messages"].append({"role": "user", "content": fb})
                next_active.append(pidx)
                continue

            native_tcs = res.get("tool_calls") or []
            if native_tcs:
                parsed_tcs = _parse_native_tool_calls(native_tcs)
                trec["decision"] = "native_tool_calls"
                trec["tool_calls"] = [
                    (
                        {"id": x["id"], "tool": x["tool_obj"]["tool"], "path": x["tool_obj"]["path"], "start_line": x["tool_obj"]["start_line"], "end_line": x["tool_obj"]["end_line"]}
                        if x["tool_obj"] and x["tool_obj"]["tool"] == "read_file"
                        else (
                            {"id": x["id"], "tool": "run_pytest", "code_chars": len(x["tool_obj"]["code"])}
                            if x["tool_obj"]
                            else {"id": x["id"], "error": x["error"]}
                        )
                    )
                    for x in parsed_tcs
                ]
                n_tool_prompts += 1
                p = st["prompt"]
                plan_items: list[dict[str, Any]] = []
                for sub_i, entry in enumerate(parsed_tcs):
                    rid = f"{pidx}:{sub_i}"
                    tobj = entry["tool_obj"]
                    if tobj is None:
                        plan_items.append({"req_id": None, "tc_id": entry["id"], "tool_obj": None, "error": entry["error"]})
                        continue
                    plan_items.append({"req_id": rid, "tc_id": entry["id"], "tool_obj": tobj, "error": ""})
                    if tobj["tool"] == "run_pytest":
                        sb_reqs.append(
                            {
                                "req_id": rid,
                                "instance_id": p["instance_id"],
                                "candidate_patch_sha256": p["candidate_patch_sha256"],
                                "action": "run_pytest",
                                "code": tobj["code"],
                            }
                        )
                    else:
                        sb_reqs.append(
                            {
                                "req_id": rid,
                                "instance_id": p["instance_id"],
                                "action": "read_file",
                                "path": tobj["path"],
                                "start_line": tobj["start_line"],
                                "end_line": tobj["end_line"],
                                "allowed_files": st["allowed_files"],
                            }
                        )
                dispatch_by_pidx[pidx] = {
                    "mode": "native",
                    "assistant_content": str(res.get("content") or ""),
                    "raw_tool_calls": native_tcs,
                    "items": plan_items,
                }
                next_active.append(pidx)
                continue

            # No native tool_calls -> check text JSON tool call vs final answer!
            kind, tool_obj, err_msg = _parse_flavor2_text_response(str(res.get("content") or ""))
            if kind == "final":
                trec["decision"] = "final_answer"
                st["done"] = True
                n_final += 1
            elif kind == "bad_tool":
                trec["decision"] = "bad_tool_retry"
                trec["parse_error"] = err_msg
                n_bad += 1
                st["messages"].append({"role": "assistant", "content": str(res.get("content") or "").strip()})
                if turn == max_tool_rounds:
                    fb = (
                        f"Format error: {err_msg}\n"
                        "This is your FINAL turn (no more tool calls allowed). Output ONLY your final "
                        "standalone behavioral pytest test inside a single ```python code block (or exact `PASS`)."
                    )
                else:
                    fb = (
                        f"Tool format error: {err_msg}\n"
                        "Either call a tool (`run_pytest` or `read_file`) OR output your final standalone "
                        "behavioral pytest test inside a single ```python code block (or exact `PASS`)."
                    )
                st["messages"].append({"role": "user", "content": fb})
                next_active.append(pidx)
            else:
                assert tool_obj is not None
                trec["decision"] = f"text_tool:{tool_obj['tool']}"
                trec["tool_calls"] = [
                    {"tool": "read_file", "path": tool_obj["path"], "start_line": tool_obj["start_line"], "end_line": tool_obj["end_line"]}
                    if tool_obj["tool"] == "read_file"
                    else {"tool": "run_pytest", "code_chars": len(tool_obj["code"])}
                ]
                n_tool_prompts += 1
                rid = f"{pidx}:0"
                p = st["prompt"]
                if tool_obj["tool"] == "run_pytest":
                    sb_reqs.append(
                        {
                            "req_id": rid,
                            "instance_id": p["instance_id"],
                            "candidate_patch_sha256": p["candidate_patch_sha256"],
                            "action": "run_pytest",
                            "code": tool_obj["code"],
                        }
                    )
                else:
                    sb_reqs.append(
                        {
                            "req_id": rid,
                            "instance_id": p["instance_id"],
                            "action": "read_file",
                            "path": tool_obj["path"],
                            "start_line": tool_obj["start_line"],
                            "end_line": tool_obj["end_line"],
                            "allowed_files": st["allowed_files"],
                        }
                    )
                dispatch_by_pidx[pidx] = {
                    "mode": "text_json",
                    "assistant_content": str(res.get("content") or "").strip(),
                    "items": [{"req_id": rid, "tc_id": None, "tool_obj": tool_obj, "error": ""}],
                }
                next_active.append(pidx)

        sb_by_rid: dict[str, dict[str, Any]] = {}
        if sb_reqs:
            n_py = sum(1 for r in sb_reqs if r["action"] == "run_pytest")
            n_rf = sum(1 for r in sb_reqs if r["action"] == "read_file")
            print(
                f"[F2 Turn {turn} Sandbox] Dispatching {len(sb_reqs)} tool calls "
                f"({n_py} run_pytest, {n_rf} read_file) on Modal CPU...",
                flush=True,
            )
            sb_out = modal_sandbox_rpc.run_sandbox_batch.remote(sanitized_tasks, sb_reqs)
            for item in sb_out:
                sb_by_rid[str(item["req_id"])] = item

        # Append tool responses back into message history
        for pidx, dplan in dispatch_by_pidx.items():
            st = states[pidx]
            sb_records: list[dict[str, Any]] = []
            if dplan["mode"] == "native":
                st["messages"].append(
                    {
                        "role": "assistant",
                        "content": dplan["assistant_content"],
                        "tool_calls": dplan["raw_tool_calls"],
                    }
                )
                n_items = len(dplan["items"])
                for idx_i, item in enumerate(dplan["items"]):
                    is_last = idx_i == (n_items - 1)
                    if item["tool_obj"] is None:
                        tool_text = f"Tool argument error: {item['error']}"
                        sb_records.append({"tc_id": item["tc_id"], "error": item["error"]})
                    else:
                        sb = sb_by_rid.get(str(item["req_id"]), {"status": "SANDBOX_ERROR", "error": "missing_result"})
                        tname = item["tool_obj"]["tool"]
                        st["totals"]["tool_calls_count"] += 1
                        st["totals"]["tool_breakdown"][tname] = st["totals"]["tool_breakdown"].get(tname, 0) + 1
                        sb_records.append(sb)
                        tool_text = _format_f2_single_tool_output(
                            tool_name=tname,
                            sb=sb,
                            allowed_files=st["allowed_files"],
                            turn=turn,
                            max_tool_rounds=max_tool_rounds,
                            include_turn_footer=is_last,
                        )
                    st["messages"].append({"role": "tool", "tool_call_id": item["tc_id"], "content": tool_text})
                if turn == max_tool_rounds:
                    st["messages"].append(
                        {
                            "role": "user",
                            "content": (
                                "This is your FINAL turn (no more tool calls allowed). Output ONLY your final "
                                "standalone behavioral pytest test inside a single ```python code block "
                                "containing `def test_...` with assertions (or exact `PASS` only to abstain)."
                            ),
                        }
                    )
            else:
                item = dplan["items"][0]
                sb = sb_by_rid.get(str(item["req_id"]), {"status": "SANDBOX_ERROR", "error": "missing_result"})
                tname = item["tool_obj"]["tool"]
                st["totals"]["tool_calls_count"] += 1
                st["totals"]["tool_breakdown"][tname] = st["totals"]["tool_breakdown"].get(tname, 0) + 1
                sb_records.append(sb)
                st["messages"].append({"role": "assistant", "content": dplan["assistant_content"]})
                st["messages"].append(
                    {
                        "role": "user",
                        "content": _format_f2_single_tool_output(
                            tool_name=tname,
                            sb=sb,
                            allowed_files=st["allowed_files"],
                            turn=turn,
                            max_tool_rounds=max_tool_rounds,
                            include_turn_footer=True,
                        ),
                    }
                )
            st["turns"][-1]["sandbox_results"] = sb_records

        print(
            f"[F2 Turn {turn}] final={n_final} tool_prompts={n_tool_prompts} trunc_retry={n_trunc_retry} "
            f"bad_retry={n_bad} api_err={n_api_err} | remaining={len(next_active)} "
            f"| spent=${budget.spent:.3f}/${budget.max_spend_usd:.2f}",
            flush=True,
        )
        active_pidxs = next_active

    rollout_rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    for p in prompts:
        pidx = int(p["prompt_idx"])
        st = states[pidx]
        rollout_rows.append(
            _make_rollout_row(p=p, cfg=cfg, flavor="f2_tools", final_res=st["final_res"], totals=st["totals"])
        )
        trace_rows.append(
            {
                "prompt_idx": pidx,
                "instance_id": p["instance_id"],
                "candidate_is_clean": bool(p["candidate_is_clean"]),
                "flavor": "f2_tools",
                "model": cfg["model"],
                "allowed_files_count": len(st["allowed_files"]),
                "turns_used": st["totals"]["turns_used"],
                "api_calls_made": st["totals"]["api_calls_made"],
                "tool_calls_count": st["totals"]["tool_calls_count"],
                "tool_breakdown": st["totals"]["tool_breakdown"],
                "known_cost_usd": round(st["totals"]["known_cost_usd"], 6),
                "turns": st["turns"],
            }
        )
    return rollout_rows, trace_rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-leakage Val-40 Multi-Turn Verifier Driver (Flavor 1 & Flavor 2).")
    ap.add_argument("--model-preset", choices=sorted(MODEL_PRESETS.keys()), required=True)
    ap.add_argument("--flavor", choices=("f1_retry", "f2_tools"), required=True)
    ap.add_argument("--prompts-jsonl", type=Path, default=DEFAULT_PROMPTS_JSONL)
    ap.add_argument("--tasks-jsonl", type=Path, default=DEFAULT_TASKS_JSONL)
    ap.add_argument("--out-jsonl", type=Path, required=True)
    ap.add_argument("--traces-jsonl", type=Path, default=None)
    ap.add_argument("--save-turn1-jsonl", type=Path, default=None)
    ap.add_argument("--ledger-path", type=Path, required=True)
    ap.add_argument("--max-spend-usd", type=float, default=None)
    ap.add_argument("--start-prompt", type=int, default=0)
    ap.add_argument("--limit-prompts", type=int, default=40)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--timeout-sec", type=int, default=180)
    ap.add_argument("--no-offline-turn1", action="store_true")
    ap.add_argument("--resume-errors", action="store_true", help="Keep existing ok=True rows in out-jsonl and re-run only ok=False/missing prompts.")
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()

    preset = dict(MODEL_PRESETS[args.model_preset])
    if args.max_spend_usd is not None:
        preset["max_spend_usd"] = float(args.max_spend_usd)
    if args.workers is not None:
        preset["workers"] = int(args.workers)
    preset["timeout_sec"] = int(args.timeout_sec)

    traces_jsonl = args.traces_jsonl or args.out_jsonl.with_name(args.out_jsonl.stem + "_traces.jsonl")
    turn1_json = (
        None
        if args.no_offline_turn1
        else (Path(preset["turn1_eval_json"]) if preset.get("turn1_eval_json") else None)
    )

    prompts_all = [
        json.loads(ln)
        for ln in args.prompts_jsonl.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ][args.start_prompt : args.start_prompt + args.limit_prompts]

    existing_ok_rows: dict[int, dict[str, Any]] = {}
    existing_traces: dict[int, dict[str, Any]] = {}
    existing_turn1: dict[int, dict[str, Any]] = {}
    if args.resume_errors and args.out_jsonl.is_file():
        for ln in args.out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                if r.get("ok"):
                    existing_ok_rows[int(r["prompt_idx"])] = r
        if traces_jsonl.is_file():
            for ln in traces_jsonl.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    tr = json.loads(ln)
                    pidx_t = int(tr["prompt_idx"])
                    if pidx_t in existing_ok_rows:
                        existing_traces[pidx_t] = tr
        if args.save_turn1_jsonl is not None and args.save_turn1_jsonl.is_file():
            for ln in args.save_turn1_jsonl.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    t1r = json.loads(ln)
                    pidx_1 = int(t1r["prompt_idx"])
                    if pidx_1 in existing_ok_rows:
                        existing_turn1[pidx_1] = t1r

    prompts = [p for p in prompts_all if int(p["prompt_idx"]) not in existing_ok_rows]
    raw_tasks = {
        r["instance_id"]: r
        for r in (json.loads(ln) for ln in args.tasks_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    sanitized_tasks = build_sanitized_tasks_by_id(raw_tasks, prompts) if prompts else {}

    local_keys = _load_local_keys()
    api_key = local_keys.get(preset["api_key_env"], "").strip()
    if not api_key:
        raise RuntimeError(f"Missing API key {preset['api_key_env']} in local env files")

    budget = BudgetGuard(
        ledger_path=args.ledger_path,
        max_spend_usd=preset["max_spend_usd"],
        per_call_guard_usd=preset["per_call_guard_usd"],
        in_price_per_m=preset["in_price_per_m"],
        out_price_per_m=preset["out_price_per_m"],
        cached_in_price_per_m=preset["cached_in_price_per_m"],
    )

    plan = {
        "model_preset": args.model_preset,
        "model": preset["model"],
        "base_url": preset["base_url"],
        "flavor": args.flavor,
        "prompts_targeted": len(prompts),
        "unique_tasks": len(sanitized_tasks),
        "max_tokens": preset["max_tokens"],
        "temperature": preset["temperature"],
        "top_p": preset["top_p"],
        "reasoning_effort": preset["reasoning_effort"],
        "max_price_in": preset["max_price_in"],
        "max_price_out": preset["max_price_out"],
        "turn1_offline_cache": str(turn1_json) if (args.flavor == "f1_retry" and turn1_json) else None,
        "per_call_guard_usd": preset["per_call_guard_usd"],
        "max_spend_usd": preset["max_spend_usd"],
        "ledger_spent_before_usd": round(budget.spent, 4),
        "out_jsonl": str(args.out_jsonl),
        "traces_jsonl": str(traces_jsonl),
        "execute": args.execute,
    }
    print(json.dumps(plan, indent=2), flush=True)
    if not args.execute:
        return

    t0 = time.monotonic()
    new_turn1_tmp = (
        args.save_turn1_jsonl.with_name(args.save_turn1_jsonl.stem + ".resume_tmp.jsonl")
        if (args.save_turn1_jsonl is not None and existing_turn1)
        else args.save_turn1_jsonl
    )
    if prompts:
        with modal_sandbox_rpc.app.run():
            if args.flavor == "f1_retry":
                new_rollout_rows, new_trace_rows = run_flavor1_retry(
                    prompts=prompts,
                    sanitized_tasks=sanitized_tasks,
                    cfg=preset,
                    api_key=api_key,
                    budget=budget,
                    turn1_eval_json=turn1_json,
                    save_turn1_jsonl=new_turn1_tmp,
                    max_repair_rounds=2,
                )
            else:
                new_rollout_rows, new_trace_rows = run_flavor2_tools(
                    prompts=prompts,
                    sanitized_tasks=sanitized_tasks,
                    cfg=preset,
                    api_key=api_key,
                    budget=budget,
                    max_tool_rounds=4,
                )
    else:
        new_rollout_rows, new_trace_rows = [], []

    # Merge resumed rows if `--resume-errors` was used
    merged_rollouts_map = dict(existing_ok_rows)
    for row in new_rollout_rows:
        merged_rollouts_map[int(row["prompt_idx"])] = row
    rollout_rows = [merged_rollouts_map[int(p["prompt_idx"])] for p in prompts_all if int(p["prompt_idx"]) in merged_rollouts_map]

    merged_traces_map = dict(existing_traces)
    for row in new_trace_rows:
        merged_traces_map[int(row["prompt_idx"])] = row
    trace_rows = [merged_traces_map[int(p["prompt_idx"])] for p in prompts_all if int(p["prompt_idx"]) in merged_traces_map]

    if args.save_turn1_jsonl is not None and new_turn1_tmp is not None and new_turn1_tmp != args.save_turn1_jsonl:
        merged_t1 = dict(existing_turn1)
        if new_turn1_tmp.is_file():
            for ln in new_turn1_tmp.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    merged_t1[int(r["prompt_idx"])] = r
            new_turn1_tmp.unlink(missing_ok=True)
        with args.save_turn1_jsonl.open("w", encoding="utf-8") as fh:
            for p in prompts_all:
                pidx = int(p["prompt_idx"])
                if pidx in merged_t1:
                    fh.write(json.dumps(merged_t1[pidx], ensure_ascii=False) + "\n")

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as fh:
        for row in rollout_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    traces_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with traces_jsonl.open("w", encoding="utf-8") as fh:
        for row in trace_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    avg_turns = sum(r["turns_used"] for r in rollout_rows) / max(1, len(rollout_rows))
    avg_tools = sum(r["tool_calls_count"] for r in rollout_rows) / max(1, len(rollout_rows))
    tot_pytest = sum(r["tool_breakdown"].get("run_pytest", 0) for r in rollout_rows)
    tot_read = sum(r["tool_breakdown"].get("read_file", 0) for r in rollout_rows)
    summary = {
        "finished": True,
        "flavor": args.flavor,
        "model": preset["model"],
        "prompts": len(rollout_rows),
        "ok": sum(1 for r in rollout_rows if r["ok"]),
        "api_errors": sum(1 for r in rollout_rows if not r["ok"]),
        "truncated_final": sum(1 for r in rollout_rows if r["truncated_length"]),
        "avg_turns_used": round(avg_turns, 2),
        "avg_tool_calls": round(avg_tools, 2),
        "total_run_pytest": tot_pytest,
        "total_read_file": tot_read,
        "session_known_cost_usd": round(budget.session_known_cost, 4),
        "session_guard_charged_usd": round(budget.session_guard_charged, 4),
        "ledger_total_spent_usd": round(budget.spent, 4),
        "max_spend_usd": preset["max_spend_usd"],
        "stopped_by_budget": budget.stop_event.is_set() and not budget.balance_stop,
        "stopped_by_402": budget.balance_stop,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "out_jsonl": str(args.out_jsonl),
        "traces_jsonl": str(traces_jsonl),
    }
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

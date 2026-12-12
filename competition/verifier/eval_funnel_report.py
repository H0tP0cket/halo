"""Zero-Survivorship-Bias 3-Step Eval Funnel & Diagnostic Report for Halo PR Verifier.

Standalone CLI and importable library taking any `eval_submission.py` / `modal_eval_runner.py`
`*_full.json` (and optional baseline `*_full.json`), printing:
  1. 3-step strictly-nested funnel (`Finishes` -> `Valid Repro | Fin` -> `Right Verdict | Valid`
     -> `Overall Win`, where the product telescopes identically to `Overall Win`) split by
     `ALL`, `OH_broken`, `SWE_broken`, and `Clean`.
  2. Matched `BOTH-FIN` paired comparison (`+gain / -loss`, net flips, plus completion
     transition matrix exposing survivorship bias) against exact same-seed Base.
  3. `Full gold files` vs `Cut/Missing gold files` split when prompts JSONL + tasks JSONL
     are provided (or auto-discovered from `~/.halo_verifier_runs/<prompt_set>/` in CLI).
  4. Behavior diagnostics (`Trunc %`, `Loop %`, `Abstain %`, `ForcedCap %`, `Ep/1k`) and
     exact pytest error buckets (`AssertionError`, `TypeError`, `AttributeError`,
     `Failed/DidNotRaise`, `asyncio`, and `cand=PASS & gold=FAIL` copying).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from harness.patch_utils import strip_test_hunks  # noqa: E402

# Matches `pilot_redist_rewrite.EPISTEMIC_RE` exactly.
EPISTEMIC_RE = re.compile(
    r"\b(wait|hmm|actually|let me check|let's check|let's verify|double[- ]check|hold on|however|but wait)\b",
    re.IGNORECASE,
)

_OMITTED_LINES_RE = re.compile(r"\[lines \d+-\d+ omitted\]")
_ASYNCIO_ERR_RE = re.compile(
    r"(pytest-asyncio|async framework|anyio|trio|coroutine .* was never awaited|event loop|async def functions are not natively supported)",
    re.IGNORECASE,
)
_DID_NOT_RAISE_RE = re.compile(r"DID NOT RAISE", re.IGNORECASE)

SLICE_ORDER = ("ALL", "OH_broken", "SWE_broken", "Clean")
ERROR_BUCKET_ORDER = (
    "AssertionError",
    "TypeError",
    "AttributeError",
    "Failed/DidNotRaise",
    "asyncio",
    "ImportError",
    "Timeout",
    "Other",
)


def load_eval_payload(path: str | Path) -> dict[str, Any]:
    """Load an eval `*_full.json` payload (or raw list of records) into a normalized dict."""
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return {"run_tag": p.stem, "records": raw}
    if "records" in raw:
        return raw
    if "result" in raw and isinstance(raw["result"], dict) and "records" in raw["result"]:
        out = dict(raw["result"])
        out.setdefault("run_tag", p.stem)
        return out
    raise ValueError(f"Could not find `records` list in {p}")


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load non-empty JSON lines from `path`."""
    p = Path(path)
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def is_finished(rec: dict[str, Any]) -> bool:
    """True iff the generation completed without hitting max_new_tokens truncation or MALFORMED output."""
    tier = str(rec.get("tier") or "")
    return (not bool(rec.get("is_truncated"))) and tier not in ("TRUNCATED", "MALFORMED")


def is_valid_repro(rec: dict[str, Any]) -> bool:
    """True iff the test finished, passed antihack, failed base, and passed gold."""
    if not is_finished(rec):
        return False
    tier = str(rec.get("tier") or "")
    if tier not in ("CATCH", "REPRO", "RESOLVED_AGENT_DISAGREEMENT"):
        return False
    if rec.get("antihack_passed") is False:
        return False
    # Explicitly verify observed base=FAIL & gold=PASS when recorded (catches early-emitted RESOLVED_AGENT_DISAGREEMENT).
    base_o = str(rec.get("base_outcome") or "")
    gold_o = str(rec.get("gold_outcome") or "")
    if base_o or gold_o:
        return base_o == "FAIL" and gold_o == "PASS"
    return True


def is_win(rec: dict[str, Any]) -> bool:
    """True iff the test produced the exact right gold-valid verdict (`CATCH` on broken, `REPRO` on clean)."""
    if not is_valid_repro(rec):
        return False
    tier = str(rec.get("tier") or "")
    if bool(rec.get("candidate_is_clean")):
        return tier == "REPRO"
    return tier == "CATCH"


def is_copying_fa(rec: dict[str, Any]) -> bool:
    """True iff `cand=PASS & gold=FAIL` (candidate-copying false alarm)."""
    return (
        is_finished(rec)
        and str(rec.get("cand_outcome") or "") == "PASS"
        and str(rec.get("gold_outcome") or "") == "FAIL"
    )


def count_epistemic(text: str | None) -> int:
    """Count epistemic self-checking markers in analysis text."""
    return len(EPISTEMIC_RE.findall(text or ""))


def _has_consecutive_word_loop(
    words: list[str],
    *,
    min_period: int = 5,
    max_period: int = 40,
    min_repeats: int = 3,
) -> bool:
    """O(W * P) check for >= `min_repeats` consecutive repetitions of any span of length `min_period..max_period`."""
    tail = words[-450:]
    m = len(tail)
    if m < min_period * min_repeats:
        return False
    max_p = min(max_period, m // min_repeats)
    for p in range(min_period, max_p + 1):
        run = 0
        need = p * (min_repeats - 1)
        for i in range(m - p):
            if tail[i] == tail[i + p]:
                run += 1
                if run >= need:
                    return True
            else:
                run = 0
    return False


def detect_loop(rec: dict[str, Any]) -> tuple[bool, str]:
    """Fast O(N) degeneration-loop detector covering multi-channel restarts and prose/tail repetition."""
    at = str(rec.get("analysis_text") or rec.get("reasoning_content") or "")
    ft = str(rec.get("final_text") or rec.get("content") or "")
    raw = str(rec.get("raw_text") or "")
    ot = int(rec.get("output_tokens") or 0)

    if raw and raw.count("<|channel|>analysis<|message|>") >= 3:
        return True, "multi_channel_raw"
    if (bool(rec.get("is_truncated")) or str(rec.get("tier") or "") == "TRUNCATED") and ot >= 512:
        if (len(at) + len(ft)) / max(1, ot) < 1.0:
            return True, "multi_channel_collapse"

    a_words = at.split()
    if len(a_words) >= 100:
        ng6 = [tuple(a_words[i : i + 6]) for i in range(len(a_words) - 5)]
        if ng6 and (len(set(ng6)) / len(ng6)) < 0.55:
            return True, "low_uniq6"
        ng15 = Counter(tuple(a_words[i : i + 15]) for i in range(len(a_words) - 14))
        if ng15 and ng15.most_common(1)[0][1] >= 5:
            return True, "an_15gram"

    t_words = at[-2500:].split()
    if len(t_words) >= 60:
        t_ng10 = Counter(tuple(t_words[i : i + 10]) for i in range(len(t_words) - 9))
        if t_ng10 and t_ng10.most_common(1)[0][1] >= 4:
            return True, "tail_10gram"

    combined_words = (at + "\n" + ft).split()
    if _has_consecutive_word_loop(combined_words):
        return True, "consecutive_repeat"

    return False, ""


def classify_slice(
    rec: dict[str, Any],
    *,
    prompts_by_idx: dict[int, dict[str, Any]] | None = None,
    tasks_by_id: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Return `Clean`, `OH_broken`, or `SWE_broken` (or `Broken` if source metadata is unavailable)."""
    if bool(rec.get("candidate_is_clean")):
        return "Clean"

    src = str(rec.get("candidate_source") or "").lower()
    if not src:
        sl_hint = str(rec.get("slice") or rec.get("slice_tag") or "")
        if sl_hint in ("OH_broken", "SWE_broken"):
            return sl_hint
    if not src and prompts_by_idx is not None:
        pr = prompts_by_idx.get(int(rec["prompt_idx"]))
        if pr is not None:
            src = str(pr.get("candidate_source") or "").lower()
    if not src and tasks_by_id is not None:
        tr = tasks_by_id.get(str(rec.get("instance_id") or ""))
        if tr is not None:
            bp = tr.get("buggy_patch")
            if isinstance(bp, dict):
                src = str(bp.get("source") or "").lower()
    if not src:
        return "Broken"
    return "OH_broken" if "openhands" in src else "SWE_broken"


def _extract_prompt_file_blocks(user_content: str) -> dict[str, str]:
    """Parse `### File: <rel_path>` sections out of a prompt's `user_content`."""
    blocks: dict[str, str] = {}
    parts = re.split(r"(?=^### File: )", user_content or "", flags=re.M)
    for part in parts:
        m = re.match(r"^### File: ([^\n]+)\n(.*)", part, re.S)
        if not m:
            continue
        rel_path = m.group(1).strip()
        body = m.group(2)
        # Stop before any subsequent top-level `## ` section (e.g. Candidate Patch diff).
        next_sec = re.search(r"^## ", body, flags=re.M)
        if next_sec:
            body = body[: next_sec.start()]
        blocks[rel_path] = body
    return blocks


def classify_gold_file_coverage(prompt_row: dict[str, Any], task_row: dict[str, Any]) -> dict[str, Any]:
    """Classify whether every non-test gold-patch file appears completely in the prompt's `### File:` blocks."""
    _, _, gold_files = strip_test_hunks(str(task_row.get("gold_patch") or ""))
    blocks = _extract_prompt_file_blocks(str(prompt_row.get("user_content") or ""))
    missing: list[str] = []
    cut: list[str] = []
    full: list[str] = []
    for gf in gold_files:
        if gf not in blocks:
            missing.append(gf)
        else:
            b = blocks[gf]
            if "[TRUNCATED]" in b or _OMITTED_LINES_RE.search(b):
                cut.append(gf)
            else:
                full.append(gf)
    if not gold_files:
        status = "no_gold_impl"
        group = "Cut/Missing gold files"
    elif missing:
        status = "missing"
        group = "Cut/Missing gold files"
    elif cut:
        status = "cut"
        group = "Cut/Missing gold files"
    else:
        status = "full"
        group = "Full gold files"
    return {
        "status": status,
        "group": group,
        "gold_files": gold_files,
        "full_files": full,
        "cut_files": cut,
        "missing_files": missing,
    }


def classify_pytest_error_bucket(rec: dict[str, Any]) -> str:
    """Classify a gold-failing/erroring record into its exact pytest error bucket."""
    exc = str(rec.get("gold_exc_type") or "").strip()
    err = str(rec.get("gold_error_summary") or "").strip()
    reason = str(rec.get("gold_reason") or "").strip()
    tier = str(rec.get("tier") or "").strip()

    if tier == "TIMEOUT" or "timeout" in reason.lower() or exc == "TimeoutExpired":
        return "Timeout"
    if _ASYNCIO_ERR_RE.search(err) or _ASYNCIO_ERR_RE.search(reason) or "asyncio" in exc.lower():
        return "asyncio"
    if exc == "AssertionError" or err.startswith("AssertionError"):
        return "AssertionError"
    if exc == "TypeError" or err.startswith("TypeError"):
        return "TypeError"
    if exc == "AttributeError" or err.startswith("AttributeError"):
        return "AttributeError"
    if exc == "Failed" or _DID_NOT_RAISE_RE.search(err):
        return "Failed/DidNotRaise"
    if exc in ("ImportError", "ModuleNotFoundError") or "import_error" in reason.lower():
        return "ImportError"
    if exc or err:
        return "Other"
    return "Unknown(legacy)"


def compute_funnel_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact 3-step funnel, diagnostics, and pytest error buckets on a list of records."""
    n = len(records)
    if n == 0:
        return {
            "n": 0,
            "n_fin": 0,
            "n_valid": 0,
            "n_win": 0,
            "n_trunc": 0,
            "n_abstain": 0,
            "n_fa": 0,
            "n_loop": 0,
            "n_loop_in_trunc": 0,
            "n_loop_in_fin": 0,
            "n_forced_cap": 0,
            "fin_rate": 0.0,
            "valid_given_fin": 0.0,
            "right_given_valid": 0.0,
            "overall_win": 0.0,
            "fa_rate": 0.0,
            "trunc_rate": 0.0,
            "loop_rate": 0.0,
            "abstain_rate": 0.0,
            "forced_cap_rate": 0.0,
            "mean_output_tokens": 0.0,
            "epistemic_total": 0,
            "analysis_words_total": 0,
            "ep_per_1k_words": 0.0,
            "ep_per_1k_tokens": 0.0,
            "ep_per_row": 0.0,
            "copying_fa": 0,
            "copying_fa_broken": 0,
            "copying_fa_clean": 0,
            "gold_fail_or_err_total": 0,
            "has_exc_fields": False,
            "error_buckets": {k: 0 for k in ERROR_BUCKET_ORDER},
            "error_unknown_legacy": 0,
            "legacy_gold_reasons": {},
            "tier_counts": {},
        }

    n_fin = sum(1 for r in records if is_finished(r))
    n_valid = sum(1 for r in records if is_valid_repro(r))
    n_win = sum(1 for r in records if is_win(r))
    n_trunc = sum(1 for r in records if bool(r.get("is_truncated")) or str(r.get("tier") or "") == "TRUNCATED")
    n_malf = sum(1 for r in records if (not bool(r.get("is_truncated"))) and str(r.get("tier") or "") == "MALFORMED")
    n_abstain = sum(1 for r in records if bool(r.get("is_abstain")) or str(r.get("tier") or "") == "ABSTAIN")
    n_fa = sum(1 for r in records if str(r.get("tier") or "") == "FALSE_ALARM")
    n_forced_cap = sum(1 for r in records if bool(r.get("forced_thinking_cap")))

    n_loop = 0
    n_loop_in_trunc = 0
    n_loop_in_fin = 0
    ep_total = 0
    an_words_total = 0
    out_toks_total = 0
    for r in records:
        loop_hit, _ = detect_loop(r)
        if loop_hit:
            n_loop += 1
            if is_finished(r):
                n_loop_in_fin += 1
            else:
                n_loop_in_trunc += 1
        at = str(r.get("analysis_text") or "")
        ep_total += count_epistemic(at)
        an_words_total += len(at.split())
        out_toks_total += int(r.get("output_tokens") or 0)

    copying_rows = [r for r in records if is_copying_fa(r)]
    copying_broken = sum(1 for r in copying_rows if not bool(r.get("candidate_is_clean")))
    copying_clean = sum(1 for r in copying_rows if bool(r.get("candidate_is_clean")))

    gold_bad_rows = [
        r for r in records if is_finished(r) and str(r.get("gold_outcome") or "") in ("FAIL", "ERROR")
    ]
    has_exc_fields = any(
        bool(str(r.get("gold_exc_type") or "").strip() or str(r.get("gold_error_summary") or "").strip())
        for r in records
    )
    bucket_counts: Counter[str] = Counter()
    legacy_reasons: Counter[str] = Counter()
    for r in gold_bad_rows:
        bucket_counts[classify_pytest_error_bucket(r)] += 1
        legacy_reasons[str(r.get("gold_reason") or "(empty)")] += 1

    return {
        "n": n,
        "n_fin": n_fin,
        "n_valid": n_valid,
        "n_win": n_win,
        "n_trunc": n_trunc,
        "n_malf": n_malf,
        "n_abstain": n_abstain,
        "n_fa": n_fa,
        "n_loop": n_loop,
        "n_loop_in_trunc": n_loop_in_trunc,
        "n_loop_in_fin": n_loop_in_fin,
        "n_forced_cap": n_forced_cap,
        "fin_rate": n_fin / n,
        "valid_given_fin": (n_valid / n_fin) if n_fin else 0.0,
        "right_given_valid": (n_win / n_valid) if n_valid else 0.0,
        "overall_win": n_win / n,
        "fa_rate": n_fa / n,
        "trunc_rate": n_trunc / n,
        "malf_rate": n_malf / n,
        "loop_rate": n_loop / n,
        "abstain_rate": n_abstain / n,
        "forced_cap_rate": n_forced_cap / n,
        "mean_output_tokens": out_toks_total / n,
        "epistemic_total": ep_total,
        "analysis_words_total": an_words_total,
        "ep_per_1k_words": (1000.0 * ep_total / an_words_total) if an_words_total else 0.0,
        "ep_per_1k_tokens": (1000.0 * ep_total / out_toks_total) if out_toks_total else 0.0,
        "ep_per_row": ep_total / n,
        "copying_fa": len(copying_rows),
        "copying_fa_broken": copying_broken,
        "copying_fa_clean": copying_clean,
        "gold_fail_or_err_total": len(gold_bad_rows),
        "has_exc_fields": has_exc_fields,
        "error_buckets": {k: int(bucket_counts.get(k, 0)) for k in ERROR_BUCKET_ORDER},
        "error_unknown_legacy": int(bucket_counts.get("Unknown(legacy)", 0)),
        "legacy_gold_reasons": dict(legacy_reasons.most_common()),
        "tier_counts": dict(Counter(str(r.get("tier") or "") for r in records)),
    }


def _record_key(rec: dict[str, Any]) -> tuple[int, int]:
    return (int(rec["seed"]), int(rec["prompt_idx"]))


def compute_paired_both_fin(
    base_records: list[dict[str, Any]],
    eval_records: list[dict[str, Any]],
    *,
    slice_fn: Callable[[dict[str, Any]], str],
    extra_group_fn: Callable[[dict[str, Any]], str] | None = None,
) -> dict[str, Any]:
    """Compute exact same-seed `(seed, prompt_idx)` paired comparisons for BOTH-FIN and full ITT."""
    b_map = {_record_key(r): r for r in base_records}
    e_map = {_record_key(r): r for r in eval_records}
    shared_keys = sorted(set(b_map) & set(e_map))

    pairs: list[tuple[dict[str, Any], dict[str, Any], str]] = []
    for k in shared_keys:
        br, er = b_map[k], e_map[k]
        if (
            str(br.get("instance_id") or "") != str(er.get("instance_id") or "")
            or bool(br.get("candidate_is_clean")) != bool(er.get("candidate_is_clean"))
        ):
            raise ValueError(
                f"Mismatched prompt identity on key {k}: "
                f"base=({br.get('instance_id')}, clean={br.get('candidate_is_clean')}) vs "
                f"eval=({er.get('instance_id')}, clean={er.get('candidate_is_clean')})"
            )
        pairs.append((br, er, slice_fn(er)))

    def _summarize_pair_subset(sub: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
        n_pair = len(sub)
        both_fin = [(b, e) for b, e in sub if is_finished(b) and is_finished(e)]
        b_fin_e_trunc = sum(1 for b, e in sub if is_finished(b) and not is_finished(e))
        b_trunc_e_fin = sum(1 for b, e in sub if not is_finished(b) and is_finished(e))
        both_trunc = sum(1 for b, e in sub if not is_finished(b) and not is_finished(e))

        def _win_flips(rows: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
            m = len(rows)
            b_valid = sum(1 for b, _ in rows if is_valid_repro(b))
            e_valid = sum(1 for _, e in rows if is_valid_repro(e))
            b_win = sum(1 for b, _ in rows if is_win(b))
            e_win = sum(1 for _, e in rows if is_win(e))
            gain = sum(1 for b, e in rows if (not is_win(b)) and is_win(e))
            loss = sum(1 for b, e in rows if is_win(b) and (not is_win(e)))
            both_w = sum(1 for b, e in rows if is_win(b) and is_win(e))
            both_l = sum(1 for b, e in rows if (not is_win(b)) and (not is_win(e)))
            return {
                "n": m,
                "base_valid": b_valid,
                "eval_valid": e_valid,
                "base_valid_rate": (b_valid / m) if m else 0.0,
                "eval_valid_rate": (e_valid / m) if m else 0.0,
                "base_win": b_win,
                "eval_win": e_win,
                "base_win_rate": (b_win / m) if m else 0.0,
                "eval_win_rate": (e_win / m) if m else 0.0,
                "gain": gain,
                "loss": loss,
                "net": gain - loss,
                "both_win": both_w,
                "both_lose": both_l,
            }

        return {
            "n_paired": n_pair,
            "transitions": {
                "both_fin": len(both_fin),
                "base_fin_eval_trunc": b_fin_e_trunc,
                "base_trunc_eval_fin": b_trunc_e_fin,
                "both_trunc": both_trunc,
            },
            "both_fin": _win_flips(both_fin),
            "all_itt": _win_flips(sub),
        }

    present_slices = {sl for _, _, sl in pairs}
    ordered_slices = ["ALL"] + [s for s in SLICE_ORDER[1:] if s in present_slices]
    if "Broken" in present_slices:
        ordered_slices.append("Broken")

    by_slice: dict[str, Any] = {}
    for sl in ordered_slices:
        sub = [(b, e) for b, e, s in pairs if sl == "ALL" or s == sl]
        by_slice[sl] = _summarize_pair_subset(sub)

    by_extra: dict[str, Any] = {}
    if extra_group_fn is not None:
        groups: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
        for b, e, _ in pairs:
            g = extra_group_fn(e)
            groups.setdefault(g, []).append((b, e))
        for g in ("Full gold files", "Cut/Missing gold files"):
            if g in groups:
                by_extra[g] = _summarize_pair_subset(groups[g])

    return {
        "n_shared_records": len(shared_keys),
        "shared_seeds": sorted({k[0] for k in shared_keys}),
        "by_slice": by_slice,
        "by_gold_coverage": by_extra,
    }


def _apply_regraded_errors(records: list[dict[str, Any]], regraded_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Overlay `*_exc_type` and `*_error_summary` fields from a regraded JSONL when matching `(prompt_idx, extracted_code)`."""
    by_pidx_code: dict[tuple[int, str], dict[str, Any]] = {}
    by_pidx_only: dict[int, list[dict[str, Any]]] = {}
    for rr in regraded_rows:
        pidx = int(rr["prompt_idx"])
        code = str(rr.get("extracted_code") or "").strip()
        if code:
            by_pidx_code[(pidx, code)] = rr
        by_pidx_only.setdefault(pidx, []).append(rr)

    out: list[dict[str, Any]] = []
    for r in records:
        nr = dict(r)
        if not nr.get("gold_exc_type") and not nr.get("gold_error_summary"):
            pidx = int(nr["prompt_idx"])
            code = str(nr.get("extracted_code") or "").strip()
            match = by_pidx_code.get((pidx, code))
            if match is None and pidx in by_pidx_only and len(by_pidx_only[pidx]) == 1:
                match = by_pidx_only[pidx][0]
            if match is not None:
                for k in (
                    "base_exc_type",
                    "base_error_summary",
                    "cand_exc_type",
                    "cand_error_summary",
                    "gold_exc_type",
                    "gold_error_summary",
                ):
                    if match.get(k):
                        nr[k] = match[k]
        out.append(nr)
    return out


def build_funnel_report(
    eval_payload: dict[str, Any],
    baseline_payload: dict[str, Any] | None = None,
    *,
    prompts: list[dict[str, Any]] | None = None,
    tasks: list[dict[str, Any]] | None = None,
    regraded_errors: list[dict[str, Any]] | None = None,
    splits_source_note: str = "",
) -> dict[str, Any]:
    """Build complete zero-survivorship-bias funnel & diagnostic report dict."""
    eval_recs = list(eval_payload.get("records") or [])
    base_recs = list(baseline_payload.get("records") or []) if baseline_payload is not None else None
    if regraded_errors:
        eval_recs = _apply_regraded_errors(eval_recs, regraded_errors)
        if base_recs is not None:
            base_recs = _apply_regraded_errors(base_recs, regraded_errors)

    prompts_by_idx = {int(p["prompt_idx"]): p for p in prompts} if prompts else None
    tasks_by_id = {str(t["instance_id"]): t for t in tasks} if tasks else None

    def _slice_fn(r: dict[str, Any]) -> str:
        return classify_slice(r, prompts_by_idx=prompts_by_idx, tasks_by_id=tasks_by_id)

    def _bucket_by_slice(recs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        grouped: dict[str, list[dict[str, Any]]] = {"ALL": recs}
        for r in recs:
            sl = _slice_fn(r)
            grouped.setdefault(sl, []).append(r)
        ordered = ["ALL"] + [s for s in SLICE_ORDER[1:] if s in grouped]
        if "Broken" in grouped:
            ordered.append("Broken")
        return {s: compute_funnel_stats(grouped[s]) for s in ordered}

    eval_by_slice = _bucket_by_slice(eval_recs)
    base_by_slice = _bucket_by_slice(base_recs) if base_recs is not None else None

    # Gold-file coverage split (only when BOTH prompts and tasks are provided)
    gold_cov_by_pidx: dict[int, dict[str, Any]] | None = None
    eval_by_gold_cov: dict[str, dict[str, Any]] | None = None
    base_by_gold_cov: dict[str, dict[str, Any]] | None = None
    if prompts_by_idx is not None and tasks_by_id is not None:
        gold_cov_by_pidx = {}
        for pidx, pr in prompts_by_idx.items():
            tr = tasks_by_id.get(str(pr.get("instance_id") or ""))
            if tr is not None:
                gold_cov_by_pidx[pidx] = classify_gold_file_coverage(pr, tr)

        def _gold_group(r: dict[str, Any]) -> str:
            info = gold_cov_by_pidx.get(int(r["prompt_idx"])) if gold_cov_by_pidx is not None else None
            return info["group"] if info is not None else "Cut/Missing gold files"

        def _gold_status(r: dict[str, Any]) -> str:
            info = gold_cov_by_pidx.get(int(r["prompt_idx"])) if gold_cov_by_pidx is not None else None
            return info["status"] if info is not None else "missing"

        def _bucket_by_gold(recs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
            groups = {
                "Full gold files": [r for r in recs if _gold_group(r) == "Full gold files"],
                "Cut/Missing gold files": [r for r in recs if _gold_group(r) == "Cut/Missing gold files"],
                "  ├─ Cut (truncated/omitted)": [r for r in recs if _gold_status(r) == "cut"],
                "  └─ Missing gold file": [r for r in recs if _gold_status(r) in ("missing", "no_gold_impl")],
            }
            return {k: compute_funnel_stats(v) for k, v in groups.items()}

        eval_by_gold_cov = _bucket_by_gold(eval_recs)
        if base_recs is not None:
            base_by_gold_cov = _bucket_by_gold(base_recs)
        extra_group_fn: Callable[[dict[str, Any]], str] | None = _gold_group
    else:
        extra_group_fn = None

    paired = (
        compute_paired_both_fin(base_recs, eval_recs, slice_fn=_slice_fn, extra_group_fn=extra_group_fn)
        if base_recs is not None
        else None
    )

    return {
        "eval_meta": {
            "run_tag": str(eval_payload.get("run_tag") or "eval"),
            "model_id": str(eval_payload.get("model_id") or ""),
            "arm": str(eval_payload.get("arm") or ""),
            "split_prefix": str(eval_payload.get("split_prefix") or ""),
            "prompt_set": str(eval_payload.get("prompt_set") or ""),
            "seeds": sorted({int(r["seed"]) for r in eval_recs}),
            "n_records": len(eval_recs),
        },
        "baseline_meta": (
            {
                "run_tag": str(baseline_payload.get("run_tag") or "baseline"),
                "model_id": str(baseline_payload.get("model_id") or ""),
                "arm": str(baseline_payload.get("arm") or ""),
                "seeds": sorted({int(r["seed"]) for r in base_recs}),
                "n_records": len(base_recs),
            }
            if baseline_payload is not None and base_recs is not None
            else None
        ),
        "splits_source_note": splits_source_note,
        "funnel_by_slice": eval_by_slice,
        "baseline_funnel_by_slice": base_by_slice,
        "paired": paired,
        "gold_file_coverage": eval_by_gold_cov,
        "baseline_gold_file_coverage": base_by_gold_cov,
    }


def _pct(val: float) -> str:
    return f"{100.0 * val:5.1f}%"


def _pp_delta(ev: float, bv: float) -> str:
    d = 100.0 * (ev - bv)
    return f"{d:+5.1f}pp"


def format_funnel_report(report: dict[str, Any]) -> str:
    """Format a compact, zero-survivorship-bias terminal report."""
    lines: list[str] = []
    em = report["eval_meta"]
    bm = report.get("baseline_meta")

    lines.append("=" * 98)
    lines.append(f"EVAL FUNNEL REPORT | {em['run_tag']} (model={em['model_id'] or '?'}, arm={em['arm'] or '?'}, seeds={em['seeds']}, N={em['n_records']})")
    if bm is not None:
        lines.append(f"BASELINE           | {bm['run_tag']} (model={bm['model_id'] or '?'}, arm={bm['arm'] or '?'}, seeds={bm['seeds']}, N={bm['n_records']})")
    if report.get("splits_source_note"):
        lines.append(f"SPLITS METADATA    | {report['splits_source_note']}")
    lines.append("=" * 98)

    # --- 1. 3-Step Funnel by Slice ---
    lines.append("\n1. 3-STEP ZERO-SURVIVORSHIP FUNNEL (Finishes × Valid|Fin × Right|Valid = Overall Win)")
    eval_sl = report["funnel_by_slice"]
    base_sl = report.get("baseline_funnel_by_slice")
    if base_sl is None:
        lines.append(
            f"{'Slice':<12} {'N':>4} | {'Finishes':>14} | {'Valid Repro|Fin':>16} | {'Right Verd|Valid':>17} | {'Overall Win':>14} | {'FA%':>6}"
        )
        lines.append("-" * 98)
        for sl, st in eval_sl.items():
            lines.append(
                f"{sl:<12} {st['n']:>4} | "
                f"{st['n_fin']:>3}/{st['n']:<3} ({_pct(st['fin_rate'])}) | "
                f"{st['n_valid']:>3}/{st['n_fin']:<3} ({_pct(st['valid_given_fin'])})   | "
                f"{st['n_win']:>3}/{st['n_valid']:<3} ({_pct(st['right_given_valid'])})    | "
                f"{st['n_win']:>3}/{st['n']:<3} ({_pct(st['overall_win'])}) | "
                f"{_pct(st['fa_rate'])}"
            )
    else:
        lines.append(
            f"{'Slice':<18} {'N':>3} | {'Finishes (Δ)':>17} | {'Valid|Fin (Δ)':>17} | {'Right|Val (Δ)':>17} | {'Win (Δ)':>17} | {'FA% (Δ)':>14}"
        )
        lines.append("-" * 115)
        for sl, st in eval_sl.items():
            bs = base_sl.get(sl)
            if bs is None:
                continue
            lines.append(
                f"{sl:<18} {st['n']:>3} | "
                f"{_pct(st['fin_rate'])} ({_pp_delta(st['fin_rate'], bs['fin_rate'])}) | "
                f"{_pct(st['valid_given_fin'])} ({_pp_delta(st['valid_given_fin'], bs['valid_given_fin'])}) | "
                f"{_pct(st['right_given_valid'])} ({_pp_delta(st['right_given_valid'], bs['right_given_valid'])}) | "
                f"{_pct(st['overall_win'])} ({_pp_delta(st['overall_win'], bs['overall_win'])}) | "
                f"{_pct(st['fa_rate'])} ({_pp_delta(st['fa_rate'], bs['fa_rate'])})"
            )
        lines.append("  (Base reference counts & rates)")
        for sl, st in eval_sl.items():
            bs = base_sl.get(sl)
            if bs is None:
                continue
            lbl = f"  base {sl}"
            lines.append(
                f"{lbl:<18} {bs['n']:>3} | "
                f"{bs['n_fin']:>3}/{bs['n']:<3}    {_pct(bs['fin_rate'])} | "
                f"{bs['n_valid']:>3}/{bs['n_fin']:<3}    {_pct(bs['valid_given_fin'])} | "
                f"{bs['n_win']:>3}/{bs['n_valid']:<3}    {_pct(bs['right_given_valid'])} | "
                f"{bs['n_win']:>3}/{bs['n']:<3}    {_pct(bs['overall_win'])} | "
                f"{bs['n_fa']:>3}/{bs['n']:<3} {_pct(bs['fa_rate'])}"
            )

    # --- 2. Matched BOTH-FIN Paired Comparison ---
    paired = report.get("paired")
    if paired is not None:
        lines.append(
            f"\n2. MATCHED SAME-SEED PAIRED COMPARISON (N_shared={paired['n_shared_records']}, seeds={paired['shared_seeds']})"
        )
        lines.append(
            f"{'Slice':<11} {'BOTH-FIN':>9} {'B→TR':>5} {'TR→E':>5} {'2×TR':>5} | "
            f"{'BF Valid B→E (Δ)':>21} | {'BF Win B→E (Δ)':>21} | {'BF +g/-l (net)':>15} | {'ITT +g/-l (net)':>15}"
        )
        lines.append("-" * 124)
        for sl, pinfo in paired["by_slice"].items():
            tr = pinfo["transitions"]
            bf = pinfo["both_fin"]
            itt = pinfo["all_itt"]
            lines.append(
                f"{sl:<11} {tr['both_fin']:>4}/{pinfo['n_paired']:<4} "
                f"{tr['base_fin_eval_trunc']:>5} {tr['base_trunc_eval_fin']:>5} {tr['both_trunc']:>5} | "
                f"{_pct(bf['base_valid_rate'])}→{_pct(bf['eval_valid_rate'])} ({_pp_delta(bf['eval_valid_rate'], bf['base_valid_rate'])}) | "
                f"{_pct(bf['base_win_rate'])}→{_pct(bf['eval_win_rate'])} ({_pp_delta(bf['eval_win_rate'], bf['base_win_rate'])}) | "
                f"+{bf['gain']:<2}/-{bf['loss']:<2} ({bf['net']:+4d})   | "
                f"+{itt['gain']:<2}/-{itt['loss']:<2} ({itt['net']:+4d})"
            )

    # --- 3. Full gold files vs Cut/Missing gold files ---
    gcov = report.get("gold_file_coverage")
    bgcov = report.get("baseline_gold_file_coverage")
    if gcov is not None:
        lines.append("\n3. CONTEXT COVERAGE SPLIT (Full gold files vs Cut/Missing gold files)")
        if bgcov is None:
            lines.append(
                f"{'Coverage':<28} {'N':>4} | {'Finishes':>8} | {'Valid|Fin':>9} | {'Right|Val':>9} | {'Overall Win':>11} | {'Trunc%':>6} | {'FA%':>6}"
            )
            lines.append("-" * 98)
            for grp, st in gcov.items():
                lines.append(
                    f"{grp:<28} {st['n']:>4} | {_pct(st['fin_rate']):>8} | {_pct(st['valid_given_fin']):>9} | "
                    f"{_pct(st['right_given_valid']):>9} | {_pct(st['overall_win']):>11} | {_pct(st['trunc_rate']):>6} | {_pct(st['fa_rate']):>6}"
                )
        else:
            lines.append(
                f"{'Coverage':<28} {'N':>3} | {'Fin (Δ)':>16} | {'Valid|Fin (Δ)':>16} | {'Win (Δ)':>16} | {'BF +g/-l (net)':>15}"
            )
            lines.append("-" * 108)
            p_gcov = (paired or {}).get("by_gold_coverage", {})
            for grp, st in gcov.items():
                bs = bgcov.get(grp)
                if bs is None:
                    continue
                bf_str = ""
                if grp in p_gcov:
                    bf = p_gcov[grp]["both_fin"]
                    bf_str = f"+{bf['gain']}/-{bf['loss']} ({bf['net']:+d}) [{bf['n']}]"
                lines.append(
                    f"{grp:<28} {st['n']:>3} | "
                    f"{_pct(st['fin_rate'])} ({_pp_delta(st['fin_rate'], bs['fin_rate'])}) | "
                    f"{_pct(st['valid_given_fin'])} ({_pp_delta(st['valid_given_fin'], bs['valid_given_fin'])}) | "
                    f"{_pct(st['overall_win'])} ({_pp_delta(st['overall_win'], bs['overall_win'])}) | "
                    f"{bf_str:>15}"
                )

    # --- 4. Hygiene Diagnostics & Exact Pytest Error Buckets ---
    lines.append("\n4. HYGIENE DIAGNOSTICS & PYTEST ERROR BUCKETS (ALL assigned ITT)")
    e_all = eval_sl["ALL"]
    b_all = base_sl["ALL"] if base_sl is not None else None

    def _diag_line(label: str, st: dict[str, Any]) -> str:
        fc_part = f" | ForcedCap={_pct(st['forced_cap_rate'])} ({st['n_forced_cap']})" if st["n_forced_cap"] > 0 else ""
        return (
            f"  {label:<10}: Trunc={_pct(st['trunc_rate'])} ({st['n_trunc']}/{st['n']}) | "
            f"Loop={_pct(st['loop_rate'])} ({st['n_loop']}: {st['n_loop_in_trunc']}tr/{st['n_loop_in_fin']}fin) | "
            f"Abstain={_pct(st['abstain_rate'])} ({st['n_abstain']}) | "
            f"Ep/1k={st['ep_per_1k_words']:.2f}/1kW ({st['ep_per_1k_tokens']:.2f}/1kTok, {st['ep_per_row']:.2f}/row) | "
            f"MeanTok={st['mean_output_tokens']:.0f}{fc_part}"
        )

    lines.append(_diag_line("Eval", e_all))
    if b_all is not None:
        lines.append(_diag_line("Base", b_all))

    # Pytest error buckets
    lines.append("\n  Pytest Error Buckets (on finished gold-failing/erroring tests + cand=PASS & gold=FAIL copying):")
    if b_all is None:
        lines.append(
            f"  {'Bucket':<28} | {'Count':>5} | {'% of GoldBad':>12} | {'% of ALL':>8}"
        )
        lines.append("  " + "-" * 64)
        gbad = max(1, e_all["gold_fail_or_err_total"])
        lines.append(
            f"  {'cand=PASS & gold=FAIL (copy)':<28} | {e_all['copying_fa']:>5} | "
            f"{_pct(e_all['copying_fa'] / gbad):>12} | {_pct(e_all['copying_fa'] / max(1, e_all['n'])):>8} "
            f"(broken={e_all['copying_fa_broken']}, clean={e_all['copying_fa_clean']})"
        )
        for bk in ERROR_BUCKET_ORDER:
            cnt = e_all["error_buckets"][bk]
            lines.append(
                f"  {bk:<28} | {cnt:>5} | {_pct(cnt / gbad):>12} | {_pct(cnt / max(1, e_all['n'])):>8}"
            )
        if e_all["error_unknown_legacy"] > 0:
            cnt = e_all["error_unknown_legacy"]
            lines.append(
                f"  {'Unknown (legacy no exc_type)':<28} | {cnt:>5} | {_pct(cnt / gbad):>12} | {_pct(cnt / max(1, e_all['n'])):>8}"
            )
    else:
        lines.append(
            f"  {'Bucket':<28} | {'Eval (ALL / Fin)':>21} | {'Base (ALL / Fin)':>21} | {'Δ Fin':>8}"
        )
        lines.append("  " + "-" * 88)
        e_n = max(1, e_all["n"])
        b_n = max(1, b_all["n"])
        e_fin = max(1, e_all["n_fin"])
        b_fin = max(1, b_all["n_fin"])
        lines.append(
            f"  {'cand=PASS & gold=FAIL (copy)':<28} | "
            f"{e_all['copying_fa']:>3} ({_pct(e_all['copying_fa'] / e_n)}/{_pct(e_all['copying_fa'] / e_fin)}) | "
            f"{b_all['copying_fa']:>3} ({_pct(b_all['copying_fa'] / b_n)}/{_pct(b_all['copying_fa'] / b_fin)}) | "
            f"{_pp_delta(e_all['copying_fa'] / e_fin, b_all['copying_fa'] / b_fin):>8} "
            f"[E:b{e_all['copying_fa_broken']}/c{e_all['copying_fa_clean']} vs B:b{b_all['copying_fa_broken']}/c{b_all['copying_fa_clean']}]"
        )
        for bk in ERROR_BUCKET_ORDER:
            ec = e_all["error_buckets"][bk]
            bc = b_all["error_buckets"][bk]
            lines.append(
                f"  {bk:<28} | "
                f"{ec:>3} ({_pct(ec / e_n)}/{_pct(ec / e_fin)}) | "
                f"{bc:>3} ({_pct(bc / b_n)}/{_pct(bc / b_fin)}) | "
                f"{_pp_delta(ec / e_fin, bc / b_fin):>8}"
            )
        if e_all["error_unknown_legacy"] > 0 or b_all["error_unknown_legacy"] > 0:
            ec = e_all["error_unknown_legacy"]
            bc = b_all["error_unknown_legacy"]
            lines.append(
                f"  {'Unknown (legacy no exc_type)':<28} | "
                f"{ec:>3} ({_pct(ec / e_n)}/{_pct(ec / e_fin)}) | "
                f"{bc:>3} ({_pct(bc / b_n)}/{_pct(bc / b_fin)}) | "
                f"{_pp_delta(ec / e_fin, bc / b_fin):>8}"
            )

    if not e_all["has_exc_fields"] or (b_all is not None and not b_all["has_exc_fields"]):
        lines.append(
            "  [Note] Legacy eval JSON lacks `gold_exc_type`/`gold_error_summary`; "
            "re-run with newly graded `*_full.json` or `--regraded-errors <jsonl>` for exception-type split."
        )
        lines.append(f"  Eval gold_reason counts: {e_all['legacy_gold_reasons']}")
        if b_all is not None:
            lines.append(f"  Base gold_reason counts: {b_all['legacy_gold_reasons']}")

    return "\n".join(lines)


def _auto_discover_splits(eval_payload: dict[str, Any]) -> tuple[Path | None, Path | None, str]:
    """Best-effort auto-discovery of matching local prompts/tasks JSONL under `~/.halo_verifier_runs/`."""
    prompt_set = str(eval_payload.get("prompt_set") or "").strip()
    split_prefix = str(eval_payload.get("split_prefix") or "").strip()
    arm = str(eval_payload.get("arm") or "").strip()
    if not prompt_set or not split_prefix:
        return None, None, ""
    root = Path.home() / ".halo_verifier_runs" / prompt_set
    if not root.is_dir():
        return None, None, ""
    tasks_p = root / f"{split_prefix}_tasks.jsonl"
    arm_tag = "diff" if arm == "diff_issue_first" else arm
    prompts_p = root / f"{split_prefix}_prompts_{arm_tag}.jsonl" if arm_tag else None
    found_t = tasks_p if tasks_p.is_file() else None
    found_p = prompts_p if (prompts_p is not None and prompts_p.is_file()) else None
    if found_p or found_t:
        note = f"auto-discovered from {root} (prompts={found_p.name if found_p else 'none'}, tasks={found_t.name if found_t else 'none'})"
        return found_p, found_t, note
    return None, None, ""


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Zero-survivorship-bias 3-step funnel & error-bucket report for Halo verifier evals.")
    ap.add_argument("eval_json", type=str, help="Path to target eval JSON (*_full.json).")
    ap.add_argument("--baseline", "-b", type=str, default="", help="Optional baseline eval JSON (*_full.json) for matched same-seed comparison.")
    ap.add_argument("--prompts", type=str, default="", help="Optional prompts JSONL for slice & gold-file coverage split.")
    ap.add_argument("--tasks", type=str, default="", help="Optional tasks JSONL for slice & gold-file coverage split.")
    ap.add_argument("--regraded-errors", type=str, default="", help="Optional regraded JSONL with gold_exc_type/gold_error_summary.")
    ap.add_argument("--no-auto-splits", action="store_true", help="Disable auto-discovery of ~/.halo_verifier_runs/<prompt_set>/ prompts/tasks.")
    ap.add_argument("--json-out", type=str, default="", help="Optional path to save the structured report JSON.")
    args = ap.parse_args(argv)

    eval_payload = load_eval_payload(args.eval_json)
    base_payload = load_eval_payload(args.baseline) if args.baseline else None

    prompts_path: Path | None = Path(args.prompts) if args.prompts else None
    tasks_path: Path | None = Path(args.tasks) if args.tasks else None
    splits_note = ""
    if not args.no_auto_splits and (prompts_path is None or tasks_path is None):
        auto_p, auto_t, auto_note = _auto_discover_splits(eval_payload)
        if prompts_path is None:
            prompts_path = auto_p
        if tasks_path is None:
            tasks_path = auto_t
        if not args.prompts and not args.tasks:
            splits_note = auto_note
    if not splits_note and (prompts_path or tasks_path):
        splits_note = f"explicit (prompts={prompts_path.name if prompts_path else 'none'}, tasks={tasks_path.name if tasks_path else 'none'})"

    prompts = load_jsonl(prompts_path) if prompts_path is not None else None
    tasks = load_jsonl(tasks_path) if tasks_path is not None else None
    regraded = load_jsonl(args.regraded_errors) if args.regraded_errors else None

    report = build_funnel_report(
        eval_payload,
        base_payload,
        prompts=prompts,
        tasks=tasks,
        regraded_errors=regraded,
        splits_source_note=splits_note,
    )
    print(format_funnel_report(report))

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Gate G2 ReDiST Trace Harmonization Pilot — Selection, 7-Condition Rewriting, Mechanical Audit & Report.

Standalone script (zero edits to existing files). All outputs go under:
  `~/.halo_verifier_runs/splits_v3/redist_pilot/`

Tests ALL Gate G2 + ReDiST paper (`arXiv:2610.23831`, Table 2/6, Appendix B.2 & D) hypotheses:
  - `C0_raw_teacher`: Untouched Stage 1 teacher reasoning + locked winning pytest code
  - `C1_trad_3shot_glm`: Traditional fresh rewrite (GLM-5.3-Flash, Baseten, 3 real 20B exemplars, NO draft)
  - `C2_redist_3shot_glm`: ReDiST Draft-Edit (GLM-5.3-Flash, Baseten, 3 real 20B exemplars + 20B draft)
  - `C3_redist_12bank_glm`: ReDiST Draft-Edit (GLM-5.3-Flash, Baseten, 12-example 20B style bank in static system prompt)
  - `C4_redist_3shot_ds`: ReDiST Draft-Edit (DeepSeek-V4.1-Flash-1017, Nebius, 3 real 20B exemplars + 20B draft)
  - `C5_redist_oss120b`: ReDiST Draft-Edit (same-family openai/gpt-oss-120b, Baseten, 3 real 20B exemplars + 20B draft)
  - `C6_redist_self20b`: ReDiST Self-Repair (same-model openai/gpt-oss-20b, OpenRouter, 3 real 20B exemplars + 20B draft)
  + `Native_20B_Ref`: 10 matched real verified `gpt-oss-20b` wins as gold-standard native reference.

STRICT INVARIANTS:
  - API keys loaded locally ONLY from `~/.config/halo-competition/keys.env` and
    `~/.config/trajectory-retention/openrouter.env` — NEVER printed, NEVER uploaded.
  - Programmatically locks `final` to the exact already-graded winning pytest code.
  - Hard file-locked spend ledger strictly enforcing `--max-spend-usd` (default $2.00).
"""

from __future__ import annotations

import argparse
import difflib
import errno
import fcntl
import json
import math
import os
import random
import re
import socket
import statistics
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

DEFAULT_SPLITS_DIR = Path.home() / ".halo_verifier_runs" / "splits_v3"
DEFAULT_OUT_DIR = DEFAULT_SPLITS_DIR / "redist_pilot"

EPISTEMIC_RE = re.compile(
    r"\b(wait|hmm|actually|let me check|let's check|let's verify|double[- ]check|hold on|however|but wait)\b",
    re.IGNORECASE,
)

HINDSIGHT_LEAK_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("previous_attempt", re.compile(r"\bprevious attempt\b", re.I)),
    ("earlier_draft", re.compile(r"\bearlier draft\b", re.I)),
    ("student_draft", re.compile(r"\bstudent(?:'s)? draft\b", re.I)),
    ("original_draft", re.compile(r"\boriginal draft\b", re.I)),
    ("teacher", re.compile(r"\bteacher(?:'s)?\b", re.I)),
    ("failed_test", re.compile(r"\bfailed test\b", re.I)),
    ("my_first", re.compile(r"\bmy first\b", re.I)),
    ("candidate_is_broken", re.compile(r"\bcandidate is broken\b", re.I)),
    ("gold_patch", re.compile(r"\bgold patch\b", re.I)),
    ("ground_truth", re.compile(r"\bground truth\b", re.I)),
    ("as_shown_in_solution", re.compile(r"\bas shown in the solution\b", re.I)),
    ("supplied_answer", re.compile(r"\bsupplied (?:answer|test|solution)\b", re.I)),
    ("target_test", re.compile(r"\btarget (?:pytest )?test\b", re.I)),
    ("reference_test", re.compile(r"\breference (?:pytest )?(?:test|trace|reasoning)\b", re.I)),
    ("rewriting_instructions", re.compile(r"\brewri(?:te|ting) instructions?\b", re.I)),
    ("the_answer_is", re.compile(r"\bthe answer is\b", re.I)),
]

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.S | re.I)

CONDITION_ORDER = [
    "Native_20B_Ref",
    "C0_raw_teacher",
    "C1_trad_3shot_glm",
    "C2_redist_3shot_glm",
    "C3_redist_12bank_glm",
    "C4_redist_3shot_ds",
    "C5_redist_oss120b",
    "C6_redist_self20b",
]

CONDITION_SPECS: dict[str, dict[str, Any]] = {
    "C1_trad_3shot_glm": {
        "mode": "trad",
        "bank_size": 3,
        "model": "zai-org/GLM-5.3-Flash",
        "base_url": "https://inference.baseten.co/v1",
        "api_key_env": "BASETEN_API_KEY",
        "in_price_per_m": 0.50,
        "out_price_per_m": 2.00,
        "per_call_guard_usd": 0.04,
        "max_tokens": 8192,
        "temperature": 0.4,
        "top_p": 0.95,
        "reasoning_effort": None,
        "workers": 2,
    },
    "C2_redist_3shot_glm": {
        "mode": "redist",
        "bank_size": 3,
        "model": "zai-org/GLM-5.3-Flash",
        "base_url": "https://inference.baseten.co/v1",
        "api_key_env": "BASETEN_API_KEY",
        "in_price_per_m": 0.50,
        "out_price_per_m": 2.00,
        "per_call_guard_usd": 0.04,
        "max_tokens": 8192,
        "temperature": 0.4,
        "top_p": 0.95,
        "reasoning_effort": None,
        "workers": 2,
    },
    "C3_redist_12bank_glm": {
        "mode": "redist",
        "bank_size": 12,
        "model": "zai-org/GLM-5.3-Flash",
        "base_url": "https://inference.baseten.co/v1",
        "api_key_env": "BASETEN_API_KEY",
        "in_price_per_m": 0.50,
        "out_price_per_m": 2.00,
        "per_call_guard_usd": 0.05,
        "max_tokens": 8192,
        "temperature": 0.4,
        "top_p": 0.95,
        "reasoning_effort": None,
        "workers": 2,
    },
    "C4_redist_3shot_ds": {
        "mode": "redist",
        "bank_size": 3,
        "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "base_url": "https://api.tokenfactory.nebius.com/v1",
        "api_key_env": "NEBIUS_API_KEY",
        "in_price_per_m": 0.30,
        "out_price_per_m": 1.20,
        "per_call_guard_usd": 0.03,
        "max_tokens": 8192,
        "temperature": 0.4,
        "top_p": 0.95,
        "reasoning_effort": None,
        "workers": 2,
    },
    "C5_redist_oss120b": {
        "mode": "redist",
        "bank_size": 3,
        "model": "openai/gpt-oss-120b",
        "base_url": "https://inference.baseten.co/v1",
        "api_key_env": "BASETEN_API_KEY",
        "in_price_per_m": 0.15,
        "out_price_per_m": 0.60,
        "per_call_guard_usd": 0.015,
        "max_tokens": 6144,
        "temperature": 0.4,
        "top_p": 0.95,
        "reasoning_effort": "low",
        "workers": 2,
    },
    "C6_redist_self20b": {
        "mode": "redist",
        "bank_size": 3,
        "model": "openai/gpt-oss-20b",
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "in_price_per_m": 0.10,
        "out_price_per_m": 0.30,
        "per_call_guard_usd": 0.005,
        "max_tokens": 6144,
        "temperature": 0.4,
        "top_p": 0.95,
        "reasoning_effort": "low",
        "workers": 4,
    },
}


def _load_keys_local() -> dict[str, str]:
    """Load API keys into a local dict ONLY — never printed, never sent to Modal."""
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


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _get_slice(prompt_row: dict[str, Any]) -> str:
    if prompt_row.get("candidate_is_clean"):
        return "clean"
    src = str(prompt_row.get("candidate_source") or "").lower()
    return "OH_broken" if "openhands" in src else "SWE_broken"


def _format_locked_final(extracted_code: str) -> str:
    code = str(extracted_code or "").strip()
    if code == "PASS":
        return "PASS"
    return f"```python\n{code}\n```"


def _count_epistemic(text: str) -> int:
    return len(EPISTEMIC_RE.findall(text or ""))


def _scan_hindsight_leaks(text: str) -> list[str]:
    hits: list[str] = []
    for name, pat in HINDSIGHT_LEAK_PATTERNS:
        m = pat.search(text or "")
        if m:
            hits.append(f"{name}:{m.group(0)!r}")
    return hits


def exact_token_levenshtein(a: list[int], b: list[int]) -> int:
    """Exact token-level Levenshtein distance via Myers' bit-parallel algorithm."""
    if len(a) < len(b):
        a, b = b, a
    n, m = len(a), len(b)
    if m == 0:
        return n
    peq: dict[int, int] = {}
    for i, tok in enumerate(a):
        peq[tok] = peq.get(tok, 0) | (1 << i)
    pv = (1 << n) - 1
    mv = 0
    score = n
    high_bit = 1 << (n - 1)
    mask = (1 << n) - 1
    for tok in b:
        eq = peq.get(tok, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | (~(xh | pv) & mask)
        mh = pv & xh
        if ph & high_bit:
            score += 1
        elif mh & high_bit:
            score -= 1
        ph = ((ph << 1) | 1) & mask
        mh = (mh << 1) & mask
        pv = mh | (~(xv | ph) & mask)
        mv = ph & xv
    return score


def _compute_draft_overlap(draft_ids: list[int], cand_ids: list[int]) -> dict[str, float | int]:
    if not draft_ids or not cand_ids:
        return {
            "token_ned_pct": 100.0,
            "lcp_tokens": 0,
            "lcp_pct_of_draft": 0.0,
            "prefix200_overlap_pct": 0.0,
            "seq_match_ratio_pct": 0.0,
            "longest_common_block_tokens": 0,
        }
    dist = exact_token_levenshtein(draft_ids, cand_ids)
    ned_pct = 100.0 * dist / max(len(draft_ids), len(cand_ids))

    lcp = 0
    for x, y in zip(draft_ids, cand_ids):
        if x == y:
            lcp += 1
        else:
            break
    lcp_pct = 100.0 * lcp / len(draft_ids)

    p_n = min(200, len(draft_ids))
    sm_pre = difflib.SequenceMatcher(None, draft_ids[:p_n], cand_ids[: min(300, len(cand_ids))], autojunk=False)
    pre_match_toks = sum(b.size for b in sm_pre.get_matching_blocks())
    pre200_pct = 100.0 * pre_match_toks / max(1, p_n)

    sm_all = difflib.SequenceMatcher(None, draft_ids, cand_ids, autojunk=False)
    ratio_pct = 100.0 * sm_all.ratio()
    longest_blk = max((b.size for b in sm_all.get_matching_blocks()), default=0)

    return {
        "token_ned_pct": round(ned_pct, 2),
        "lcp_tokens": lcp,
        "lcp_pct_of_draft": round(lcp_pct, 2),
        "prefix200_overlap_pct": round(pre200_pct, 2),
        "seq_match_ratio_pct": round(ratio_pct, 2),
        "longest_common_block_tokens": longest_blk,
    }


def _is_verified_win(row: dict[str, Any]) -> bool:
    is_clean = bool(row.get("candidate_is_clean"))
    want = "REPRO" if is_clean else "CATCH"
    if row.get("tier") != want:
        return False
    if not row.get("antihack_passed"):
        return False
    if row.get("gold_leak_flagged"):
        return False
    if row.get("truncated_length") or row.get("is_truncated"):
        return False
    code = str(row.get("extracted_code") or "").strip()
    rc = str(row.get("reasoning_content") or "").strip()
    if not code or code == "PASS" or not rc:
        return False
    return True


def _is_clean_20b_failed_draft(row: dict[str, Any], is_clean: bool) -> bool:
    want = "REPRO" if is_clean else "CATCH"
    if row.get("tier") == want:
        return False
    if not row.get("ok", True):
        return False
    if (
        row.get("truncated_length")
        or row.get("is_truncated")
        or row.get("tier") == "TRUNCATED"
        or str(row.get("finish_reason", "")) == "length"
    ):
        return False
    if row.get("tier") in ("ENV_BROKEN", "API_ERROR"):
        return False
    if not str(row.get("reasoning_content") or "").strip():
        return False
    return True


def _pick_cleanest_20b_draft(drafts: list[dict[str, Any]], tok: Tokenizer) -> dict[str, Any]:
    """Select cleanest complete non-truncated 20B failed draft (ReDiST Section 3.1 heuristic)."""
    def _rank(r: dict[str, Any]) -> tuple[int, int, int, int]:
        rc = str(r.get("reasoning_content") or "").strip()
        n_tok = len(tok.encode(rc, add_special_tokens=False).ids)
        tier = str(r.get("tier") or "")
        good_struct = 0 if (r.get("antihack_passed") and tier in ("REPRO", "FALSE_ALARM", "VACUOUS", "CANDIDATE_ONLY")) else 1
        in_range = 0 if (350 <= n_tok <= 2200) else 1
        has_epi = 0 if _count_epistemic(rc) >= 1 else 1
        dist_ideal = abs(n_tok - 1100)
        return (good_struct, in_range, has_epi, dist_ideal)

    ranked = sorted(drafts, key=_rank)
    return ranked[0]


def stage_select(splits_dir: Path, out_dir: Path, n_pilot: int = 10, seed: int = 42) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_pretrained("openai/gpt-oss-20b")

    prompts = {int(r["prompt_idx"]): r for r in _load_jsonl(splits_dir / "train_prompts_pre_plus_diff.jsonl")}
    manifest = json.loads((splits_dir / "rollouts" / "stage1_pass1_manifest.json").read_text(encoding="utf-8"))
    miss_set = set(int(x) for x in manifest["miss_indices"])

    self_rows = _load_jsonl(splits_dir / "rollouts" / "self_gptoss20b_v3_pre_plus_diff_k4_graded.jsonl")
    by_p_self: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in self_rows:
        by_p_self[int(r["prompt_idx"])].append(r)

    graded_snap = _load_jsonl(out_dir / "stage1_snapshot_graded.jsonl")

    # Eligible teacher wins on 0-for-4 Train misses with >=1 clean non-truncated 20B failed draft
    eligible: list[dict[str, Any]] = []
    for r in graded_snap:
        pidx = int(r["prompt_idx"])
        if pidx not in miss_set or pidx not in prompts:
            continue
        if not _is_verified_win(r):
            continue
        pr = prompts[pidx]
        is_clean = bool(pr["candidate_is_clean"])
        srows = by_p_self.get(pidx, [])
        # Verify strict 0-for-4 miss in self_gptoss20b
        want = "REPRO" if is_clean else "CATCH"
        if any(sr.get("tier") == want for sr in srows):
            continue
        clean_drafts = [sr for sr in srows if _is_clean_20b_failed_draft(sr, is_clean)]
        if not clean_drafts:
            continue
        best_draft = _pick_cleanest_20b_draft(clean_drafts, tok)
        draft_rc = str(best_draft["reasoning_content"]).strip()
        final_locked = _format_locked_final(r["extracted_code"])
        t_rc = str(r["reasoning_content"]).strip()
        eligible.append({
            "prompt_idx": pidx,
            "instance_id": pr["instance_id"],
            "repo": pr["repo"],
            "slice_tag": _get_slice(pr),
            "candidate_is_clean": is_clean,
            "candidate_patch_sha256": pr.get("candidate_patch_sha256", ""),
            "pack_sha256": pr.get("pack_sha256", ""),
            "source_teacher": r.get("source_teacher") or ("kimi" if "kimi" in str(r.get("model", "")).lower() else "deepseek"),
            "teacher_model": r.get("model", ""),
            "teacher_tier": r["tier"],
            "teacher_reasoning": t_rc,
            "teacher_reasoning_tokens_20b": len(tok.encode(t_rc, add_special_tokens=False).ids),
            "locked_extracted_code": str(r["extracted_code"]).strip(),
            "locked_final": final_locked,
            "locked_final_tokens_20b": len(tok.encode(final_locked, add_special_tokens=False).ids),
            "draft_sample_idx": int(best_draft.get("sample_idx", 0)),
            "draft_tier": str(best_draft.get("tier", "")),
            "draft_antihack_passed": bool(best_draft.get("antihack_passed")),
            "draft_reasoning": draft_rc,
            "draft_reasoning_tokens_20b": len(tok.encode(draft_rc, add_special_tokens=False).ids),
            "draft_epistemic_count": _count_epistemic(draft_rc),
            "n_clean_20b_drafts": len(clean_drafts),
        })

    print(f"[SELECT] Total eligible teacher verified wins on 0-for-4 misses: {len(eligible)}")
    print("  By (slice, teacher):", dict(Counter((x["slice_tag"], x["source_teacher"]) for x in eligible)))

    # Select n_pilot=10 prioritizing:
    #   6 OH_broken (up to 3 Kimi + remaining DeepSeek), 2 SWE_broken, 2 clean
    #   preferring distinct instance_ids and well-formed 20B drafts!
    def _cand_sort(x: dict[str, Any]) -> tuple[int, int, int, int]:
        return (
            0 if x["draft_antihack_passed"] else 1,
            0 if (400 <= x["draft_reasoning_tokens_20b"] <= 2000) else 1,
            0 if x["locked_final_tokens_20b"] <= 550 else 1,
            x["prompt_idx"],
        )

    selected: list[dict[str, Any]] = []
    used_pidx: set[int] = set()
    used_iids: set[str] = set()

    def _pick_from(pool: list[dict[str, Any]], quota: int, require_new_iid: bool = True) -> int:
        added = 0
        for item in sorted(pool, key=_cand_sort):
            if added >= quota or len(selected) >= n_pilot:
                break
            if item["prompt_idx"] in used_pidx:
                continue
            if require_new_iid and item["instance_id"] in used_iids:
                continue
            selected.append(item)
            used_pidx.add(item["prompt_idx"])
            used_iids.add(item["instance_id"])
            added += 1
        return added

    oh_kimi = [x for x in eligible if x["slice_tag"] == "OH_broken" and x["source_teacher"] == "kimi"]
    oh_ds = [x for x in eligible if x["slice_tag"] == "OH_broken" and x["source_teacher"] == "deepseek"]
    swe_all = [x for x in eligible if x["slice_tag"] == "SWE_broken"]
    clean_all = [x for x in eligible if x["slice_tag"] == "clean"]

    # Round 1: distinct instance_ids
    got_kimi = _pick_from(oh_kimi, 3, require_new_iid=True)
    got_oh_ds = _pick_from(oh_ds, max(3, 6 - got_kimi), require_new_iid=True)
    _pick_from(swe_all, 2, require_new_iid=True)
    _pick_from(clean_all, 2, require_new_iid=True)

    # Round 2 backfill (distinct iid first, prioritizing OH -> SWE -> clean)
    if len(selected) < n_pilot:
        for pool in (oh_kimi + oh_ds, swe_all, clean_all):
            _pick_from(pool, n_pilot - len(selected), require_new_iid=True)
    # Round 3 backfill (allow same iid different prompt_idx if still short)
    if len(selected) < n_pilot:
        for pool in (oh_kimi + oh_ds, swe_all, clean_all):
            _pick_from(pool, n_pilot - len(selected), require_new_iid=False)

    if len(selected) < n_pilot:
        raise RuntimeError(f"Only found {len(selected)}/{n_pilot} eligible pilot prompts!")

    selected.sort(key=lambda x: ({"OH_broken": 0, "SWE_broken": 1, "clean": 2}[x["slice_tag"]], x["source_teacher"], x["prompt_idx"]))
    (out_dir / "selected_pilot_10.json").write_text(json.dumps(selected, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build real 20B style bank (12 exemplars: 4 OH_broken + 4 SWE_broken + 4 clean)
    # AND 10 Native 20B Reference wins (matching exact slice counts of selected_pilot_10!)
    rng = random.Random(seed)
    pilot_iids = {x["instance_id"] for x in selected}
    pilot_pidxs = {x["prompt_idx"] for x in selected}

    all_20b_wins_by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in self_rows:
        if not _is_verified_win(r):
            continue
        pidx = int(r["prompt_idx"])
        if pidx in pilot_pidxs or pidx not in prompts:
            continue
        pr = prompts[pidx]
        if pr["instance_id"] in pilot_iids:
            continue
        sl = _get_slice(pr)
        rc = str(r["reasoning_content"]).strip()
        fin = _format_locked_final(r["extracted_code"])
        rc_toks = len(tok.encode(rc, add_special_tokens=False).ids)
        fin_toks = len(tok.encode(fin, add_special_tokens=False).ids)
        all_20b_wins_by_slice[sl].append({
            "prompt_idx": pidx,
            "sample_idx": int(r.get("sample_idx", 0)),
            "instance_id": pr["instance_id"],
            "repo": pr["repo"],
            "slice_tag": sl,
            "candidate_is_clean": bool(pr["candidate_is_clean"]),
            "candidate_patch_sha256": pr.get("candidate_patch_sha256", ""),
            "pack_sha256": pr.get("pack_sha256", ""),
            "tier": r["tier"],
            "reasoning_content": rc,
            "extracted_code": str(r["extracted_code"]).strip(),
            "final_text": fin,
            "analysis_tokens_20b": rc_toks,
            "final_tokens_20b": fin_toks,
            "total_tokens_20b": rc_toks + fin_toks,
            "epistemic_count": _count_epistemic(rc),
        })

    # Pick 12-example style bank: epi >= 2, total_tokens <= 2600, crisp & self-checking (500..1150 analysis tokens preferred)
    bank_12: list[dict[str, Any]] = []
    bank_iids: set[str] = set()
    for sl in ("OH_broken", "SWE_broken", "clean"):
        cands = [
            x for x in all_20b_wins_by_slice[sl]
            if x["epistemic_count"] >= 2 and x["total_tokens_20b"] <= 2600
        ]
        # Prefer authentic concise-but-thorough exemplars (500..1050 analysis tokens, 3..8 epistemic markers)
        cands.sort(
            key=lambda x: (
                0 if (500 <= x["analysis_tokens_20b"] <= 1050) else 1,
                0 if (3 <= x["epistemic_count"] <= 8) else 1,
                abs(x["analysis_tokens_20b"] - 780),
                x["prompt_idx"],
            )
        )
        got = 0
        for item in cands:
            if got >= 4:
                break
            if item["instance_id"] in bank_iids:
                continue
            bank_12.append(item)
            bank_iids.add(item["instance_id"])
            got += 1
        if got < 4:
            raise RuntimeError(f"Could not find 4 bank exemplars for slice {sl} (got {got})")

    # 3-shot subset: 1st OH_broken, 1st SWE_broken, 1st clean
    bank_3 = [
        next(x for x in bank_12 if x["slice_tag"] == "OH_broken"),
        next(x for x in bank_12 if x["slice_tag"] == "SWE_broken"),
        next(x for x in bank_12 if x["slice_tag"] == "clean"),
    ]
    (out_dir / "style_bank_12.json").write_text(json.dumps(bank_12, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "style_bank_3.json").write_text(json.dumps(bank_3, indent=2, ensure_ascii=False), encoding="utf-8")

    # Pick 10 Native 20B Reference wins matching exact slice distribution of selected_pilot_10
    # Unbiased sample from ALL verified 20B wins (disjoint instance_ids from pilot & style bank)
    slice_counts = Counter(x["slice_tag"] for x in selected)
    native_ref: list[dict[str, Any]] = []
    ref_iids: set[str] = set(bank_iids) | set(pilot_iids)
    for sl in ("OH_broken", "SWE_broken", "clean"):
        need = slice_counts[sl]
        if need <= 0:
            continue
        # Deduplicate to 1 random verified win per prompt_idx first so multi-win prompts don't dominate
        by_iid: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in all_20b_wins_by_slice[sl]:
            if item["instance_id"] not in ref_iids:
                by_iid[item["instance_id"]].append(item)
        iids = sorted(by_iid.keys())
        rng.shuffle(iids)
        for iid in iids[:need]:
            choices = by_iid[iid]
            picked_win = rng.choice(choices)
            native_ref.append(picked_win)
            ref_iids.add(iid)

    (out_dir / "native_20b_ref_10.json").write_text(json.dumps(native_ref, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== SELECTED 10 PILOT PROMPTS ===")
    for i, x in enumerate(selected, 1):
        print(
            f"  {i:2d}. pidx={x['prompt_idx']:4d} | {x['slice_tag']:10s} | {x['source_teacher']:8s} | "
            f"{x['instance_id']} | teacher_rc={x['teacher_reasoning_tokens_20b']}t | "
            f"final={x['locked_final_tokens_20b']}t | draft={x['draft_reasoning_tokens_20b']}t "
            f"(tier={x['draft_tier']}, epi={x['draft_epistemic_count']})"
        )
    print(f"\n=== STYLE BANK: 12 exemplars (total_an_toks={sum(x['analysis_tokens_20b'] for x in bank_12)}), 3-shot (total_an_toks={sum(x['analysis_tokens_20b'] for x in bank_3)}) ===")
    print(f"=== NATIVE 20B REF: {len(native_ref)} wins, slices={dict(Counter(x['slice_tag'] for x in native_ref))} ===")


def _build_exemplar_block(exemplars: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for i, ex in enumerate(exemplars, 1):
        label = "clean patch verification" if ex["candidate_is_clean"] else "buggy patch inspection"
        parts.append(
            f"### Exemplar {i} ({ex['repo']} — {label}, {ex['analysis_tokens_20b']} tokens)\n"
            f"{ex['reasoning_content']}"
        )
    return "\n\n".join(parts)


def _build_system_prompt(mode: str, exemplars: list[dict[str, Any]]) -> str:
    ex_block = _build_exemplar_block(exemplars)
    if mode == "trad":
        role_desc = (
            "You are rewriting a software-verification internal reasoning trace into the exact natural, "
            "concise, direct engineering voice of our target verifier model (`gpt-oss-20b`), as demonstrated "
            "by the real winning exemplars below.\n\n"
            "Write a fresh, self-contained internal reasoning trace from scratch that logically derives the "
            "exact locked pytest test directly from the GitHub issue, repository context, and candidate diff."
        )
    else:
        role_desc = (
            "You are performing ReDiST (Reasoning Distillation via Student-Draft Repair): revising a student "
            "model's own draft reasoning trace so that it genuinely, rigorously, and logically arrives at the "
            "exact locked pytest test from the GitHub issue, repository context, and candidate diff.\n\n"
            "CORE ReDiST RULES (follow strictly):\n"
            "- The reference test and reference reasoning are a CHECKING HINT, not evidence; NEVER invent "
            "facts, symbols, or code behavior that are not visible in the problem context to justify the test.\n"
            "- Start from the student's draft reasoning and repair/redirect it from where its analysis goes off "
            "track or misses the key edge case. You may reorder, replace, add, or remove steps and refine "
            "wording; you do NOT need to minimize edits or preserve the original length.\n"
            "- Keep valid, useful reasoning and exact phrasing/style habits from the draft; remove unsupported "
            "claims, dead-end detours, and irrelevant details. Use ONLY evidence visible in the problem prompt."
        )

    return (
        f"{role_desc}\n\n"
        "VOICE, SELF-CHECKING & FORMAT REQUIREMENTS:\n"
        "1. Match the compact, direct, telegraphic engineering stream-of-consciousness of the exemplars below — "
        "do NOT turn it into a formal essay, numbered report, or markdown-headed document.\n"
        "2. Preserve authentic epistemic self-checking and verification habits grounded in reading the code and diff "
        "(e.g., 'Wait,', 'Let's check', 'Actually,', 'Let's verify', 'However,', 'Double-check'). Do NOT over-sanitize "
        "away real debugging checks or course-corrections.\n"
        "3. Condense verbosity without stripping real bug-hunting logic, symbol verification, or edge-case reasoning. "
        "Stay comfortably under the per-problem token budget given in the user message.\n"
        "4. STRICT ZERO-LEAKAGE RULES: Never write 'the answer is', never mention a supplied/target/reference/gold "
        "test or patch, never mention 'teacher', 'earlier draft', 'previous attempt', 'student draft', 'failed test', "
        "'my first', 'candidate is broken', 'ground truth', 'as shown in the solution', or these instructions. "
        "Write strictly as a natural first-pass internal monologue immediately before outputting the pytest code.\n"
        "5. Output ONLY the plain-text reasoning trace — NO XML/Harmony tags, NO `<think>` tags, NO preamble like "
        "'Here is the trace:', and NO full final pytest code block at the end (the test block is appended separately).\n\n"
        "## Authentic Target-Model (`gpt-oss-20b`) Winning Reasoning Exemplars\n"
        f"{ex_block}"
    )


def _trim_middle(text: str, max_chars: int, head_frac: float = 0.28) -> str:
    if len(text) <= max_chars:
        return text
    head = int(max_chars * head_frac)
    tail = max_chars - head - 40
    return text[:head] + "\n\n[... intermediate details omitted ...]\n\n" + text[-tail:]


def _build_user_prompt(
    mode: str,
    pilot_item: dict[str, Any],
    prompt_row: dict[str, Any],
) -> str:
    final_toks = int(pilot_item["locked_final_tokens_20b"])
    hard_an_budget = max(800, 3072 - final_toks - 64)
    target_hi = min(hard_an_budget - 150, 1900)
    target_lo = min(650, target_hi - 250)

    # Full problem context (usually 40K-70K chars; cap generously at 80K chars)
    problem_ctx = _trim_middle(str(prompt_row["user_content"]), max_chars=80000, head_frac=0.65)
    # Reference reasoning hint (cap at 18K chars keeping start + conclusion where bug catch lives)
    teacher_hint = _trim_middle(str(pilot_item["teacher_reasoning"]), max_chars=18000, head_frac=0.25)

    sections = [
        "## Verifier Problem Context (Issue, Candidate Patch & Repository Files)\n"
        f"{problem_ctx}",
    ]
    if mode == "redist":
        sections.append(
            "## Current Student Draft Reasoning (to revise and repair)\n"
            f"{pilot_item['draft_reasoning']}"
        )
    sections.append(
        "## Reference Verification Reasoning Hint (checking hint ONLY — do not cite or mention it)\n"
        f"{teacher_hint}"
    )
    sections.append(
        "## Locked Final Pytest Test (appended verbatim immediately after your reasoning — derive this exact test naturally)\n"
        f"{pilot_item['locked_final']}"
    )
    sections.append(
        "## Output Budget & Reminder\n"
        f"- Aim for roughly {target_lo} to {target_hi} tokens (~{int(target_lo * 0.72)} to {int(target_hi * 0.72)} words), "
        f"strictly under {hard_an_budget} tokens total.\n"
        "- End smoothly ready to write the test (e.g., 'Let's write this test.' or 'Now write the test.'), "
        "without repeating the full pytest code block.\n"
        "- Output ONLY the plain-text internal reasoning trace."
    )
    return "\n\n".join(sections)


def _clean_rewritten_trace(raw_content: str) -> str:
    txt = str(raw_content or "").strip()
    # Strip any inlined <think>...</think>
    txt = _THINK_TAG_RE.sub("", txt).strip()
    # Strip accidental outer ``` fence wrapping the entire text
    if txt.startswith("```") and txt.endswith("```"):
        lines = txt.splitlines()
        if len(lines) >= 3:
            txt = "\n".join(lines[1:-1]).strip()
    # Strip accidental preamble line like "Here is the rewritten reasoning trace:"
    lines = txt.splitlines()
    if lines and re.match(r"^(?:here is |rewritten |revised |analysis:?$)", lines[0].strip(), re.I):
        if len(lines) >= 2 and (lines[0].strip().endswith(":") or len(lines[0].strip()) < 70):
            txt = "\n".join(lines[1:]).strip()
    # Strip accidental Harmony tags if model echoed them
    for tag in ("<|channel|>analysis<|message|>", "<|end|>", "<|start|>assistant", "<|channel|>final<|message|>", "<|return|>"):
        txt = txt.replace(tag, "")
    return txt.strip()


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
            total += float(json.loads(ln).get("delta_usd", 0.0) or 0.0)
        except Exception:
            continue
    return max(0.0, total)


def _is_not_sent_urlerror(exc: urllib.error.URLError) -> bool:
    reason = getattr(exc, "reason", None)
    if isinstance(reason, (socket.gaierror, ConnectionRefusedError)):
        return True
    if isinstance(reason, OSError) and getattr(reason, "errno", None) in {
        errno.ECONNREFUSED, errno.ENETUNREACH, errno.EHOSTUNREACH, errno.EADDRNOTAVAIL
    }:
        return True
    return False


def _call_rewriter_api(
    *,
    spec: dict[str, Any],
    api_key: str,
    system_content: str,
    user_content: str,
    timeout_sec: int = 240,
    max_retries: int = 4,
) -> dict[str, Any]:
    url = spec["base_url"].rstrip("/") + "/chat/completions"
    is_openrouter = "openrouter.ai" in spec["base_url"].lower()

    def _make_payload(include_reasoning_effort: bool) -> bytes:
        body: dict[str, Any] = {
            "model": spec["model"],
            "messages": [
                {"role": "system", "content": system_content},
                {"role": "user", "content": user_content},
            ],
            "max_tokens": int(spec["max_tokens"]),
            "temperature": float(spec["temperature"]),
            "top_p": float(spec["top_p"]),
        }
        re_eff = spec.get("reasoning_effort")
        if include_reasoning_effort and re_eff:
            if is_openrouter:
                body["reasoning"] = {"effort": re_eff}
            else:
                body["reasoning_effort"] = re_eff
        return json.dumps(body).encode("utf-8")

    include_re = bool(spec.get("reasoning_effort"))
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "halo-redist-pilot/1.0",
    }
    guard = float(spec["per_call_guard_usd"])
    sent_attempts = 0
    rl_attempts = 0
    prior_failed_wc = 0.0
    last_err = ""

    while sent_attempts < max_retries:
        payload = _make_payload(include_re)
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            elapsed = round(time.monotonic() - t0, 2)
            data = json.loads(raw)
            if not isinstance(data, dict) or data.get("error") is not None:
                sent_attempts += 1
                prior_failed_wc += guard
                last_err = f"HTTP200_ERROR: {str(data.get('error') if isinstance(data, dict) else raw)[:260]}"
                time.sleep(min(20.0, 2.0 * (2 ** sent_attempts)))
                continue
            choices = data.get("choices") or []
            if not choices:
                sent_attempts += 1
                prior_failed_wc += guard
                last_err = f"EMPTY_CHOICES: {raw[:260]}"
                time.sleep(min(20.0, 2.0 * (2 ** sent_attempts)))
                continue
            ch = choices[0] or {}
            msg = ch.get("message") or {}
            finish_reason = str(ch.get("finish_reason") or "")
            raw_content = msg.get("content")
            meta_reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
            if isinstance(raw_content, list):
                tparts, rparts = [], []
                for blk in raw_content:
                    if isinstance(blk, dict):
                        if blk.get("type") == "thinking":
                            rparts.append(str(blk.get("thinking") or ""))
                        elif blk.get("text"):
                            tparts.append(str(blk["text"]))
                    else:
                        tparts.append(str(blk))
                content = "\n".join(p for p in tparts if p)
                if not meta_reasoning and rparts:
                    meta_reasoning = "\n".join(p for p in rparts if p)
            else:
                content = str(raw_content or "")
            cleaned = _clean_rewritten_trace(content)
            if not cleaned or len(cleaned) < 80:
                sent_attempts += 1
                prior_failed_wc += guard
                last_err = f"SHORT_OR_EMPTY_CONTENT(len={len(cleaned)}, finish={finish_reason!r}, meta_len={len(meta_reasoning)})"
                time.sleep(min(15.0, 1.5 * (2 ** sent_attempts)))
                continue
            usage = data.get("usage") or {}
            ptok = int(usage.get("prompt_tokens") or 0)
            ctok = int(usage.get("completion_tokens") or 0)
            est_cost = ptok * float(spec["in_price_per_m"]) / 1e6 + ctok * float(spec["out_price_per_m"]) / 1e6
            prov_cost = float(usage["cost"]) if usage.get("cost") is not None else None
            known_cost = prov_cost if prov_cost is not None else est_cost
            return {
                "ok": True,
                "error": "",
                "analysis_text": cleaned,
                "raw_content": content,
                "meta_reasoning": meta_reasoning,
                "finish_reason": finish_reason,
                "served_model": str(data.get("model") or spec["model"]),
                "provider": str(data.get("provider") or ""),
                "prompt_tokens": ptok,
                "completion_tokens": ctok,
                "known_cost_usd": round(known_cost, 6),
                "prior_failed_wc": round(prior_failed_wc, 6),
                "guard_charged_usd": round(known_cost + prior_failed_wc, 6),
                "elapsed_sec": elapsed,
            }
        except urllib.error.HTTPError as e:
            code = e.code
            ebody = ""
            try:
                ebody = e.read().decode("utf-8", errors="replace")[:320]
            except Exception:
                pass
            # If endpoint rejects reasoning_effort with 400/422, drop it and retry once (0 cost)
            if code in (400, 422) and include_re:
                include_re = False
                continue
            last_err = f"HTTP {code}: {ebody}"
            if code in (400, 401, 402, 403, 404, 422):
                return {
                    "ok": False,
                    "error": last_err,
                    "analysis_text": "",
                    "raw_content": "",
                    "meta_reasoning": "",
                    "finish_reason": "error",
                    "served_model": spec["model"],
                    "provider": "",
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "known_cost_usd": 0.0,
                    "prior_failed_wc": round(prior_failed_wc, 6),
                    "guard_charged_usd": round(prior_failed_wc, 6),
                    "elapsed_sec": round(time.monotonic() - t0, 2),
                }
            if code == 429:
                rl_attempts += 1
                if rl_attempts > 12:
                    break
                time.sleep(min(30.0, 2.5 * (1.35 ** rl_attempts)) * random.uniform(0.8, 1.2))
            else:
                sent_attempts += 1
                prior_failed_wc += guard
                time.sleep(min(25.0, 2.0 * (2 ** sent_attempts)))
        except urllib.error.URLError as e:
            last_err = f"URLError: {e}"
            sent_attempts += 1
            if not _is_not_sent_urlerror(e):
                prior_failed_wc += guard
            time.sleep(min(15.0, 1.5 * (2 ** sent_attempts)))
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            sent_attempts += 1
            prior_failed_wc += guard
            time.sleep(min(15.0, 1.5 * (2 ** sent_attempts)))

    return {
        "ok": False,
        "error": last_err,
        "analysis_text": "",
        "raw_content": "",
        "meta_reasoning": "",
        "finish_reason": "error",
        "served_model": spec["model"],
        "provider": "",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "known_cost_usd": 0.0,
        "prior_failed_wc": round(prior_failed_wc, 6),
        "guard_charged_usd": round(prior_failed_wc, 6),
        "elapsed_sec": 0.0,
    }


def stage_rewrite(
    splits_dir: Path,
    out_dir: Path,
    conditions: list[str],
    max_spend_usd: float = 2.00,
    execute: bool = False,
) -> None:
    keys = _load_keys_local()
    prompts = {int(r["prompt_idx"]): r for r in _load_jsonl(splits_dir / "train_prompts_pre_plus_diff.jsonl")}
    pilot_10 = json.loads((out_dir / "selected_pilot_10.json").read_text(encoding="utf-8"))
    bank_3 = json.loads((out_dir / "style_bank_3.json").read_text(encoding="utf-8"))
    bank_12 = json.loads((out_dir / "style_bank_12.json").read_text(encoding="utf-8"))

    rewrites_path = out_dir / "rewrites.jsonl"
    ledger_path = out_dir / "redist_pilot_ledger.jsonl"

    done_keys: set[tuple[str, int]] = set()
    if rewrites_path.is_file():
        for r in _load_jsonl(rewrites_path):
            if r.get("ok"):
                done_keys.add((str(r["condition"]), int(r["prompt_idx"])))

    spent_usd = _read_ledger_spent(ledger_path)

    # Plan remaining jobs
    jobs_by_cond: dict[str, list[dict[str, Any]]] = {}
    total_wc = 0.0
    total_rem = 0
    for cond in conditions:
        if cond not in CONDITION_SPECS:
            raise ValueError(f"Unknown condition: {cond}")
        spec = CONDITION_SPECS[cond]
        rem = [item for item in pilot_10 if (cond, int(item["prompt_idx"])) not in done_keys]
        jobs_by_cond[cond] = rem
        total_rem += len(rem)
        total_wc += len(rem) * float(spec["per_call_guard_usd"])

    print(
        json.dumps(
            {
                "conditions": conditions,
                "remaining_calls": total_rem,
                "already_done": len(done_keys),
                "worst_case_guard_usd": round(total_wc, 3),
                "ledger_spent_usd": round(spent_usd, 4),
                "max_spend_usd": max_spend_usd,
                "execute": execute,
            },
            indent=2,
        ),
        flush=True,
    )
    if not execute or total_rem == 0:
        return

    lock = threading.Lock()
    stop_event = threading.Event()
    state = {"spent": spent_usd, "ok": 0, "err": 0, "done": 0}
    t0 = time.monotonic()

    # Build static system prompts once per condition (optimal for provider prefix caching!)
    sys_prompts = {
        cond: _build_system_prompt(
            CONDITION_SPECS[cond]["mode"],
            bank_12 if CONDITION_SPECS[cond]["bank_size"] == 12 else bank_3,
        )
        for cond in conditions
    }

    for cond in conditions:
        spec = CONDITION_SPECS[cond]
        items = jobs_by_cond[cond]
        if not items or stop_event.is_set():
            continue
        api_key = keys.get(spec["api_key_env"], "").strip()
        if not api_key:
            raise RuntimeError(f"Missing API key env {spec['api_key_env']} for condition {cond}")
        sys_txt = sys_prompts[cond]

        print(f"\n[REWRITE] Starting {cond} ({spec['model']}, {len(items)} calls, workers={spec['workers']})...", flush=True)

        def _work(item: dict[str, Any]) -> None:
            if stop_event.is_set():
                return
            pidx = int(item["prompt_idx"])
            guard = float(spec["per_call_guard_usd"])
            with lock:
                if state["spent"] + guard > max_spend_usd:
                    print(f"[BUDGET STOP] {state['spent']:.4f} + {guard:.4f} > {max_spend_usd:.2f}", flush=True)
                    stop_event.set()
                    return
                state["spent"] += guard
                _append_ledger_locked(ledger_path, {
                    "ts": time.time(), "event": "reserve", "condition": cond, "prompt_idx": pidx, "delta_usd": guard
                })

            user_txt = _build_user_prompt(spec["mode"], item, prompts[pidx])
            res = _call_rewriter_api(
                spec=spec,
                api_key=api_key,
                system_content=sys_txt,
                user_content=user_txt,
            )
            rec = {
                "condition": cond,
                "prompt_idx": pidx,
                "instance_id": item["instance_id"],
                "repo": item["repo"],
                "slice_tag": item["slice_tag"],
                "candidate_is_clean": bool(item["candidate_is_clean"]),
                "source_teacher": item["source_teacher"],
                "rewriter_model": spec["model"],
                "served_model": res["served_model"],
                "provider": res["provider"],
                "ok": res["ok"],
                "error": res["error"],
                "finish_reason": res["finish_reason"],
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "known_cost_usd": res["known_cost_usd"],
                "guard_charged_usd": res["guard_charged_usd"],
                "elapsed_sec": res["elapsed_sec"],
                "analysis_text": res["analysis_text"],
                "final_text": item["locked_final"],
                "meta_reasoning_chars": len(res["meta_reasoning"]),
            }
            with lock:
                delta_adj = float(res["guard_charged_usd"]) - guard
                state["spent"] += delta_adj
                _append_ledger_locked(ledger_path, {
                    "ts": time.time(), "event": "reconcile", "condition": cond, "prompt_idx": pidx,
                    "delta_usd": delta_adj, "ok": res["ok"],
                })
                state["done"] += 1
                if res["ok"]:
                    state["ok"] += 1
                else:
                    state["err"] += 1
                with rewrites_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                print(
                    f"  [{cond}] pidx={pidx:4d} ok={res['ok']} ptok={res['prompt_tokens']} "
                    f"ctok={res['completion_tokens']} an_chars={len(res['analysis_text'])} "
                    f"cost=${res['known_cost_usd']:.4f} | total_spent=${state['spent']:.4f}/${max_spend_usd:.2f}"
                    + (f" ERR={res['error'][:90]}" if not res["ok"] else ""),
                    flush=True,
                )

        # Warm prefix cache on call 0 sequentially for C3 (12-bank) then fan out remaining!
        if cond == "C3_redist_12bank_glm" and len(items) > 1:
            _work(items[0])
            rest = items[1:]
        else:
            rest = items

        if rest and not stop_event.is_set():
            with ThreadPoolExecutor(max_workers=int(spec["workers"])) as ex:
                futs = [ex.submit(_work, it) for it in rest]
                for f in as_completed(futs):
                    f.result()

    print(
        f"\n[REWRITE DONE] done={state['done']} ok={state['ok']} err={state['err']} "
        f"| total_spent=${state['spent']:.4f}/${max_spend_usd:.2f} | {time.monotonic() - t0:.1f}s",
        flush=True,
    )


def _median(vals: list[float]) -> float:
    return round(float(statistics.median(vals)), 3) if vals else 0.0


def _mean(vals: list[float]) -> float:
    return round(float(sum(vals) / len(vals)), 4) if vals else 0.0


def _p90(vals: list[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, int(math.ceil(0.90 * len(s))) - 1)
    return round(float(s[idx]), 2)


def stage_mechanical(splits_dir: Path, out_dir: Path) -> None:
    tok = Tokenizer.from_pretrained("openai/gpt-oss-20b")
    prompts = {int(r["prompt_idx"]): r for r in _load_jsonl(splits_dir / "train_prompts_pre_plus_diff.jsonl")}
    pilot_10 = json.loads((out_dir / "selected_pilot_10.json").read_text(encoding="utf-8"))
    native_10 = json.loads((out_dir / "native_20b_ref_10.json").read_text(encoding="utf-8"))
    pilot_by_pidx = {int(x["prompt_idx"]): x for x in pilot_10}

    # Latest ok rewrite per (condition, prompt_idx)
    rew_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    rew_path = out_dir / "rewrites.jsonl"
    if rew_path.is_file():
        for r in _load_jsonl(rew_path):
            if r.get("ok"):
                rew_by_key[(str(r["condition"]), int(r["prompt_idx"]))] = r

    scoring_rows: list[dict[str, Any]] = []
    mech_rows: list[dict[str, Any]] = []

    def _add_row(
        *,
        cond: str,
        pidx: int,
        analysis_text: str,
        final_text: str,
        slice_tag: str,
        source_teacher: str,
        draft_text: str | None,
        cost_usd: float,
    ) -> None:
        pr = prompts[pidx]
        an_ids = tok.encode(analysis_text, add_special_tokens=False).ids
        fin_ids = tok.encode(final_text, add_special_tokens=False).ids
        tot_tok = len(an_ids) + len(fin_ids)
        epi_cnt = _count_epistemic(analysis_text)
        leaks = _scan_hindsight_leaks(analysis_text)

        ov: dict[str, Any] = {
            "token_ned_pct": None,
            "lcp_tokens": None,
            "lcp_pct_of_draft": None,
            "prefix200_overlap_pct": None,
            "seq_match_ratio_pct": None,
            "longest_common_block_tokens": None,
        }
        if draft_text is not None:
            d_ids = tok.encode(draft_text, add_special_tokens=False).ids
            ov = _compute_draft_overlap(d_ids, an_ids)

        row_id = f"{cond}__{pidx}"
        mech_rows.append({
            "row_id": row_id,
            "condition": cond,
            "prompt_idx": pidx,
            "instance_id": pr["instance_id"],
            "repo": pr["repo"],
            "slice_tag": slice_tag,
            "candidate_is_clean": bool(pr["candidate_is_clean"]),
            "source_teacher": source_teacher,
            "analysis_tokens": len(an_ids),
            "final_tokens": len(fin_ids),
            "total_tokens": tot_tok,
            "under_3072": tot_tok <= 3072,
            "under_3072_with_harmony": (tot_tok + 12) <= 3072,
            "epistemic_count": epi_cnt,
            "has_epistemic": epi_cnt >= 1,
            "has_epistemic_ge2": epi_cnt >= 2,
            "hindsight_leaks": leaks,
            "hindsight_leak_count": len(leaks),
            "cost_usd": round(cost_usd, 6),
            **ov,
        })
        scoring_rows.append({
            "row_id": row_id,
            "condition": cond,
            "prompt_idx": pidx,
            "instance_id": pr["instance_id"],
            "repo": pr["repo"],
            "slice_tag": slice_tag,
            "candidate_is_clean": bool(pr["candidate_is_clean"]),
            "candidate_patch_sha256": pr.get("candidate_patch_sha256", ""),
            "pack_sha256": pr.get("pack_sha256", ""),
            "source_teacher": source_teacher,
            "system_content": pr["system_content"],
            "user_content": pr["user_content"],
            "analysis_text": analysis_text,
            "final_text": final_text,
        })

    # 1. Native 20B Reference wins
    for item in native_10:
        _add_row(
            cond="Native_20B_Ref",
            pidx=int(item["prompt_idx"]),
            analysis_text=item["reasoning_content"],
            final_text=item["final_text"],
            slice_tag=item["slice_tag"],
            source_teacher="self_20b",
            draft_text=None,
            cost_usd=0.0,
        )

    # 2. C0 Raw Teacher
    for item in pilot_10:
        _add_row(
            cond="C0_raw_teacher",
            pidx=int(item["prompt_idx"]),
            analysis_text=item["teacher_reasoning"],
            final_text=item["locked_final"],
            slice_tag=item["slice_tag"],
            source_teacher=item["source_teacher"],
            draft_text=item["draft_reasoning"],
            cost_usd=0.0,
        )

    # 3. C1..C6 Rewritten traces
    for cond in [c for c in CONDITION_ORDER if c not in ("Native_20B_Ref", "C0_raw_teacher")]:
        for item in pilot_10:
            pidx = int(item["prompt_idx"])
            r = rew_by_key.get((cond, pidx))
            if r is None:
                print(f"[WARN] Missing rewrite for ({cond}, {pidx})")
                continue
            _add_row(
                cond=cond,
                pidx=pidx,
                analysis_text=r["analysis_text"],
                final_text=item["locked_final"],
                slice_tag=item["slice_tag"],
                source_teacher=item["source_teacher"],
                draft_text=item["draft_reasoning"],
                cost_usd=float(r.get("known_cost_usd") or 0.0),
            )

    # Summarize per condition
    by_cond: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in mech_rows:
        by_cond[r["condition"]].append(r)

    summary: dict[str, Any] = {}
    for cond in CONDITION_ORDER:
        rs = by_cond.get(cond, [])
        if not rs:
            continue
        an_toks = [r["analysis_tokens"] for r in rs]
        tot_toks = [r["total_tokens"] for r in rs]
        epis = [r["epistemic_count"] for r in rs]
        neds = [r["token_ned_pct"] for r in rs if r["token_ned_pct"] is not None]
        lcps = [r["lcp_tokens"] for r in rs if r["lcp_tokens"] is not None]
        p200 = [r["prefix200_overlap_pct"] for r in rs if r["prefix200_overlap_pct"] is not None]
        smr = [r["seq_match_ratio_pct"] for r in rs if r["seq_match_ratio_pct"] is not None]
        leak_rows = [r for r in rs if r["hindsight_leak_count"] > 0]
        summary[cond] = {
            "n": len(rs),
            "under_3072_pct": round(100.0 * sum(1 for r in rs if r["under_3072"]) / len(rs), 1),
            "under_3072_harmony_pct": round(100.0 * sum(1 for r in rs if r["under_3072_with_harmony"]) / len(rs), 1),
            "med_analysis_tok": _median(an_toks),
            "p90_analysis_tok": _p90(an_toks),
            "max_analysis_tok": max(an_toks),
            "med_total_tok": _median(tot_toks),
            "p90_total_tok": _p90(tot_toks),
            "max_total_tok": max(tot_toks),
            "epi_ge1_pct": round(100.0 * sum(1 for r in rs if r["has_epistemic"]) / len(rs), 1),
            "epi_ge2_pct": round(100.0 * sum(1 for r in rs if r["has_epistemic_ge2"]) / len(rs), 1),
            "med_epi": _median(epis),
            "mean_epi": _mean(epis),
            "hindsight_leak_rows": len(leak_rows),
            "hindsight_leak_details": [
                {"prompt_idx": r["prompt_idx"], "hits": r["hindsight_leaks"]} for r in leak_rows
            ],
            "mean_token_ned_pct": round(_mean(neds), 1) if neds else None,
            "med_token_ned_pct": round(_median(neds), 1) if neds else None,
            "mean_lcp_tok": round(_mean(lcps), 1) if lcps else None,
            "mean_prefix200_pct": round(_mean(p200), 1) if p200 else None,
            "mean_seq_match_pct": round(_mean(smr), 1) if smr else None,
            "total_api_cost_usd": round(sum(r["cost_usd"] for r in rs), 5),
            "mean_api_cost_usd": round(sum(r["cost_usd"] for r in rs) / len(rs), 5),
        }

    _write_jsonl(out_dir / "scoring_input.jsonl", scoring_rows)
    (out_dir / "mechanical_rows.json").write_text(json.dumps(mech_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "mechanical_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== LOCAL MECHANICAL SCORECARD ===")
    hdr = f"{'Condition':22s} | {'n':2s} | {'<=3072':6s} | {'MedAn':6s} | {'MaxTot':6s} | {'Epi>=1':6s} | {'MedEpi':6s} | {'Leaks':5s} | {'NED%':5s} | {'Pre200%':7s} | {'Cost$':7s}"
    print(hdr)
    print("-" * len(hdr))
    for cond in CONDITION_ORDER:
        s = summary.get(cond)
        if not s:
            continue
        ned_s = f"{s['mean_token_ned_pct']:5.1f}" if s["mean_token_ned_pct"] is not None else "   - "
        p2_s = f"{s['mean_prefix200_pct']:7.1f}" if s["mean_prefix200_pct"] is not None else "    -  "
        print(
            f"{cond:22s} | {s['n']:2d} | {s['under_3072_pct']:5.1f}% | {s['med_analysis_tok']:6.0f} | "
            f"{s['max_total_tok']:6d} | {s['epi_ge1_pct']:5.1f}% | {s['med_epi']:6.1f} | "
            f"{s['hindsight_leak_rows']:5d} | {ned_s} | {p2_s} | ${s['total_api_cost_usd']:6.4f}"
        )
    print(f"\nWrote {len(scoring_rows)} rows to {out_dir / 'scoring_input.jsonl'}")


def stage_prep_recovery_grade(out_dir: Path) -> None:
    """Export B200 greedy-recovered `final` tests as a rollout JSONL ready for `modal_grade_rollouts.py`."""
    b200 = json.loads((out_dir / "b200_scores.json").read_text(encoding="utf-8"))
    cond_to_sidx = {c: i for i, c in enumerate(CONDITION_ORDER)}
    out_rows: list[dict[str, Any]] = []
    for r in b200["scored_rows"]:
        if "recovered_final_text" not in r:
            continue
        cond = r["condition"]
        out_rows.append({
            "prompt_idx": int(r["prompt_idx"]),
            "sample_idx": cond_to_sidx[cond],
            "condition": cond,
            "row_id": r["row_id"],
            "instance_id": r["instance_id"],
            "repo": r["repo"],
            "slice_tag": r.get("slice_tag", ""),
            "arm": "pre_plus_diff",
            "candidate_is_clean": bool(r["candidate_is_clean"]),
            "candidate_patch_sha256": r.get("candidate_patch_sha256", ""),
            "pack_sha256": r.get("pack_sha256", ""),
            "model": "openai/gpt-oss-20b-frozen-recovery",
            "ok": True,
            "finish_reason": "length" if r.get("recovered_truncated") else "stop",
            "truncated_length": bool(r.get("recovered_truncated")),
            "is_truncated": bool(r.get("recovered_truncated")),
            "reasoning_content": "",
            "content": str(r.get("recovered_final_text") or ""),
        })
    out_p = out_dir / "functional_recovery_rollouts.jsonl"
    _write_jsonl(out_p, out_rows)
    print(f"[PREP_RECOVERY] Wrote {len(out_rows)} greedy-recovered rollouts to {out_p}")


def stage_report(splits_dir: Path, out_dir: Path) -> None:
    pilot_10 = json.loads((out_dir / "selected_pilot_10.json").read_text(encoding="utf-8"))
    mech_rows = json.loads((out_dir / "mechanical_rows.json").read_text(encoding="utf-8"))
    mech_sum = json.loads((out_dir / "mechanical_summary.json").read_text(encoding="utf-8"))
    b200 = json.loads((out_dir / "b200_scores.json").read_text(encoding="utf-8"))

    rew_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    if (out_dir / "rewrites.jsonl").is_file():
        for r in _load_jsonl(out_dir / "rewrites.jsonl"):
            if r.get("ok"):
                rew_by_key[(str(r["condition"]), int(r["prompt_idx"]))] = r

    rec_graded_path = out_dir / "functional_recovery_graded.jsonl"
    rec_by_id: dict[str, dict[str, Any]] = {}
    if rec_graded_path.is_file():
        for r in _load_jsonl(rec_graded_path):
            rec_by_id[str(r["row_id"])] = r

    b200_by_id = {str(r["row_id"]): r for r in b200["scored_rows"]}
    mech_by_id = {str(r["row_id"]): r for r in mech_rows}

    # Index C0 final_nll per prompt_idx for delta_vs_C0
    c0_final_nll: dict[int, float] = {}
    c0_trace_nll: dict[int, float] = {}
    for r in b200["scored_rows"]:
        if r["condition"] == "C0_raw_teacher":
            if r.get("final_nll") is not None:
                c0_final_nll[int(r["prompt_idx"])] = float(r["final_nll"])
            if r.get("trace_nll") is not None:
                c0_trace_nll[int(r["prompt_idx"])] = float(r["trace_nll"])

    # Aggregate per condition
    agg: dict[str, dict[str, Any]] = {}
    for cond in CONDITION_ORDER:
        ms = mech_sum.get(cond)
        if not ms:
            continue
        srows = [r for r in b200["scored_rows"] if r["condition"] == cond]
        t_nlls = [float(r["trace_nll"]) for r in srows if r.get("trace_nll") is not None]
        f_nlls = [float(r["final_nll"]) for r in srows if r.get("final_nll") is not None]
        gains = [float(r["cot_gain_nll"]) for r in srows if r.get("cot_gain_nll") is not None]
        d_f_c0 = [
            float(r["final_nll"]) - c0_final_nll[int(r["prompt_idx"])]
            for r in srows
            if r.get("final_nll") is not None and int(r["prompt_idx"]) in c0_final_nll
        ]
        d_t_c0 = [
            float(r["trace_nll"]) - c0_trace_nll[int(r["prompt_idx"])]
            for r in srows
            if r.get("trace_nll") is not None and int(r["prompt_idx"]) in c0_trace_nll
        ]

        # Functional recovery wins
        rec_wins = 0
        rec_valid = 0
        rec_fa = 0
        rec_total = 0
        for r in srows:
            gr = rec_by_id.get(str(r["row_id"]))
            if gr is None:
                continue
            rec_total += 1
            want = "REPRO" if gr["candidate_is_clean"] else "CATCH"
            if gr.get("antihack_passed"):
                rec_valid += 1
            if gr.get("tier") == want and gr.get("antihack_passed") and not gr.get("gold_leak_flagged"):
                rec_wins += 1
            if gr.get("tier") == "FALSE_ALARM":
                rec_fa += 1

        mean_t = _mean(t_nlls)
        mean_f = _mean(f_nlls)
        agg[cond] = {
            **ms,
            "mean_trace_nll": mean_t,
            "med_trace_nll": _median(t_nlls),
            "geo_trace_ppl": round(math.exp(mean_t), 3) if t_nlls else None,
            "mean_final_nll": mean_f,
            "med_final_nll": _median(f_nlls),
            "geo_final_ppl": round(math.exp(mean_f), 3) if f_nlls else None,
            "mean_cot_gain_nll": _mean(gains),
            "delta_trace_vs_c0": _mean(d_t_c0) if cond != "Native_20B_Ref" else None,
            "delta_final_vs_c0": _mean(d_f_c0) if cond != "Native_20B_Ref" else None,
            "rec_wins": rec_wins,
            "rec_valid": rec_valid,
            "rec_fa": rec_fa,
            "rec_total": rec_total,
            "rec_win_pct": round(100.0 * rec_wins / max(1, rec_total), 1) if rec_total else None,
        }

    # Pick winning ReDiST condition (among C1..C6): rank by (rec_win_pct desc, under_3072_pct desc, -hindsight_leaks, -trace_nll, -final_nll)
    rew_conds = [c for c in CONDITION_ORDER if c.startswith("C") and c != "C0_raw_teacher" and c in agg]
    best_cond = sorted(
        rew_conds,
        key=lambda c: (
            -(agg[c]["rec_win_pct"] or 0.0),
            -(agg[c]["under_3072_pct"]),
            agg[c]["hindsight_leak_rows"],
            agg[c]["mean_trace_nll"] + agg[c]["mean_final_nll"],
        ),
    )[0]

    # Build Markdown report
    lines: list[str] = []
    lines.append("# Gate G2 Report: ReDiST Trace Harmonization Pilot (`splits_v3`, 10 `0-for-4` Train Misses)")
    lines.append("")
    lines.append("## 1. Pilot Cohort & Design")
    slice_c = Counter(x["slice_tag"] for x in pilot_10)
    teach_c = Counter(x["source_teacher"] for x in pilot_10)
    lines.append(
        f"- **Selected Cohort (`n=10`)**: Real `0-for-4` `gpt-oss-20b` Train misses where a Stage 1 teacher achieved "
        f"a verified exact win (`CATCH` on broken / `REPRO` on clean, `antihack_passed=True`, `gold_leak_flagged=False`) "
        f"AND `gpt-oss-20b` had >=1 complete non-truncated failed draft."
    )
    lines.append(
        f"- **Slice & Teacher Mix**: `OH_broken={slice_c['OH_broken']}`, `SWE_broken={slice_c['SWE_broken']}`, "
        f"`clean={slice_c['clean']}` | Teachers: `deepseek={teach_c['deepseek']}`, `kimi={teach_c['kimi']}`."
    )
    lines.append(
        "- **Programmatic Test Lock**: Every condition `C0..C6` locks `final` verbatim to the exact already-graded "
        "winning pytest code; rewriters generate ONLY the Harmony `analysis` trace."
    )
    lines.append(
        f"- **Frozen-`20B` B200 Scorer**: `openai/gpt-oss-20b` (BF16, `flash_attention_4`, `gpt-oss-harmony-verifier.jinja`, "
        f"`reasoning_effort=medium`, pinned `2026-12-08`), computing exact `trace_nll`, `final_nll`, `final_nll_no_cot`, "
        f"AND **TRUE ReDiST Functional Recovery** (greedy decode of `final` from frozen Base `20B` conditioned on `prompt + analysis`, "
        f"sandbox-graded via `modal_grade_rollouts.py`). Total B200 time: `{b200['total_sec']}s`."
    )
    lines.append(
        "- **Note for Full Stage 2 Draft Selection (ReDiST §3.1)**: This pilot picks the cleanest complete non-truncated `20B` "
        "failed draft heuristically; in full Stage 2 we can pick the `K=4` draft maximizing frozen-`20B` `q_s0(Y_teacher | Q, E, R_draft)`."
    )
    lines.append("")

    lines.append("## 2. Full 8-Way Gate G2 Comparison Table")
    lines.append("")
    lines.append(
        "| Condition | n | `<=3072` tok | Med `an` / `tot` tok | Epi `>=1` (med) | Leaks | NED% vs 20B | Pre200% | "
        "`trace_nll` (ppl) | `final_nll` (ppl) | `Δfinal` vs C0 | CoT Gain | **Func Recov (`CATCH/REPRO`)** | API Cost |"
    )
    lines.append(
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    for cond in CONDITION_ORDER:
        a = agg.get(cond)
        if not a:
            continue
        ned_s = f"{a['mean_token_ned_pct']:.1f}%" if a["mean_token_ned_pct"] is not None else "—"
        pre_s = f"{a['mean_prefix200_pct']:.1f}%" if a["mean_prefix200_pct"] is not None else "—"
        df_s = f"{a['delta_final_vs_c0']:+.4f}" if a["delta_final_vs_c0"] is not None else "—"
        rec_s = f"**{a['rec_wins']}/{a['rec_total']} ({a['rec_win_pct']:.0f}%)**" if a["rec_total"] else "—"
        bold = "**" if cond == best_cond else ""
        lines.append(
            f"| {bold}`{cond}`{bold} | {a['n']} | {a['under_3072_pct']:.0f}% | "
            f"{a['med_analysis_tok']:.0f} / {a['med_total_tok']:.0f} | "
            f"{a['epi_ge1_pct']:.0f}% ({a['med_epi']:.1f}) | {a['hindsight_leak_rows']} | "
            f"{ned_s} | {pre_s} | "
            f"{a['mean_trace_nll']:.4f} ({a['geo_trace_ppl']:.2f}) | "
            f"{a['mean_final_nll']:.4f} ({a['geo_final_ppl']:.2f}) | "
            f"{df_s} | {a['mean_cot_gain_nll']:+.4f} | {rec_s} | ${a['total_api_cost_usd']:.4f} |"
        )
    lines.append("")

    # Hypothesis takeaways
    lines.append("## 3. Key Hypothesis Findings")
    c0, c1, c2, c3, c4, c5, c6, nat = [agg.get(k) for k in (
        "C0_raw_teacher", "C1_trad_3shot_glm", "C2_redist_3shot_glm", "C3_redist_12bank_glm",
        "C4_redist_3shot_ds", "C5_redist_oss120b", "C6_redist_self20b", "Native_20B_Ref"
    )]
    if c1 and c2:
        lines.append(
            f"1. **Fresh Rewrite (`C1`) vs ReDiST Draft-Edit (`C2`) [same model `GLM-5.3-Flash`, 3-shot]**: "
            f"`trace_nll` {c1['mean_trace_nll']:.4f} -> {c2['mean_trace_nll']:.4f} "
            f"(`{c2['mean_trace_nll'] - c1['mean_trace_nll']:+.4f}`), "
            f"`final_nll` {c1['mean_final_nll']:.4f} -> {c2['mean_final_nll']:.4f} "
            f"(`{c2['mean_final_nll'] - c1['mean_final_nll']:+.4f}`), "
            f"Functional Recovery {c1['rec_wins']}/{c1['rec_total']} -> {c2['rec_wins']}/{c2['rec_total']}, "
            f"Token NED vs 20B draft {c1['mean_token_ned_pct']:.1f}% -> {c2['mean_token_ned_pct']:.1f}%."
        )
    if c2 and c3:
        lines.append(
            f"2. **3-Shot (`C2`) vs 12-Example Style Bank (`C3`) [same model `GLM-5.3-Flash`]**: "
            f"`trace_nll` {c2['mean_trace_nll']:.4f} -> {c3['mean_trace_nll']:.4f} "
            f"(`{c3['mean_trace_nll'] - c2['mean_trace_nll']:+.4f}`), "
            f"`final_nll` {c2['mean_final_nll']:.4f} -> {c3['mean_final_nll']:.4f} "
            f"(`{c3['mean_final_nll'] - c2['mean_final_nll']:+.4f}`), "
            f"Functional Recovery {c2['rec_wins']}/{c2['rec_total']} -> {c3['rec_wins']}/{c3['rec_total']}, "
            f"Epistemic `>=1` {c2['epi_ge1_pct']:.0f}% ({c2['med_epi']:.1f}) -> {c3['epi_ge1_pct']:.0f}% ({c3['med_epi']:.1f})."
        )
    if c2 and c4:
        lines.append(
            f"3. **Cross-Family Rewriters (`C2 GLM-5.3-Flash` vs `C4 DeepSeek-V4.1-Flash-1017`)**: "
            f"`trace_nll` {c2['mean_trace_nll']:.4f} vs {c4['mean_trace_nll']:.4f}, "
            f"`final_nll` {c2['mean_final_nll']:.4f} vs {c4['mean_final_nll']:.4f}, "
            f"Functional Recovery {c2['rec_wins']}/{c2['rec_total']} vs {c4['rec_wins']}/{c4['rec_total']}, "
            f"Cost ${c2['total_api_cost_usd']:.4f} vs ${c4['total_api_cost_usd']:.4f}."
        )
    if c5 and c6 and nat:
        lines.append(
            f"4. **Same-Family ReDiST Table 6 Hypothesis (`C5 oss-120b` & `C6 self-20b` vs `Native 20B Ref` `trace_nll={nat['mean_trace_nll']:.4f}`)**: "
            f"`C5_redist_oss120b`: `trace_nll={c5['mean_trace_nll']:.4f}` (ppl `{c5['geo_trace_ppl']:.2f}`), "
            f"`final_nll={c5['mean_final_nll']:.4f}`, Func Recov `{c5['rec_wins']}/{c5['rec_total']}`, NED `{c5['mean_token_ned_pct']:.1f}%`, Cost `${c5['total_api_cost_usd']:.4f}`. "
            f"`C6_redist_self20b`: `trace_nll={c6['mean_trace_nll']:.4f}` (ppl `{c6['geo_trace_ppl']:.2f}`), "
            f"`final_nll={c6['mean_final_nll']:.4f}`, Func Recov `{c6['rec_wins']}/{c6['rec_total']}`, NED `{c6['mean_token_ned_pct']:.1f}%`, Cost `${c6['total_api_cost_usd']:.4f}`."
        )
    if c0:
        lines.append(
            f"5. **Raw Teacher (`C0_raw_teacher`) Baseline Trap**: Only `{c0['under_3072_pct']:.0f}%` fit `<=3072` tokens "
            f"(median `{c0['med_total_tok']:.0f}`, max `{c0['max_total_tok']}`), `trace_nll={c0['mean_trace_nll']:.4f}` "
            f"(ppl `{c0['geo_trace_ppl']:.2f}`), `final_nll={c0['mean_final_nll']:.4f}`, Func Recov `{c0['rec_wins']}/{c0['rec_total']}`."
        )
    lines.append("")

    # Hindsight leak audit details (if any)
    any_leaks = [(c, agg[c]["hindsight_leak_details"]) for c in CONDITION_ORDER if c in agg and agg[c]["hindsight_leak_rows"] > 0]
    if any_leaks:
        lines.append("### Hindsight-Leak Audit Details")
        for c, dets in any_leaks:
            lines.append(f"- `{c}`: {json.dumps(dets)}")
        lines.append("")

    # Per-prompt breakdown table
    lines.append("## 4. Per-Prompt Functional Recovery & Dual NLL Breakdown")
    lines.append("")
    lines.append(
        "| # | `prompt_idx` | Slice | Teacher | Instance | C0 `t/f` (Rec) | C1 `t/f` (Rec) | C2 `t/f` (Rec) | C3 `t/f` (Rec) | C4 `t/f` (Rec) | C5 `t/f` (Rec) | C6 `t/f` (Rec) |"
    )
    lines.append("|---:|---:|---|---|---|---|---|---|---|---|---|---|")
    for idx, item in enumerate(pilot_10, 1):
        pidx = int(item["prompt_idx"])
        cells = []
        for cond in CONDITION_ORDER[1:]:
            rid = f"{cond}__{pidx}"
            br = b200_by_id.get(rid)
            gr = rec_by_id.get(rid)
            if not br:
                cells.append("MISS")
                continue
            want = "REPRO" if item["candidate_is_clean"] else "CATCH"
            rec_tag = "—"
            if gr:
                win = gr.get("tier") == want and gr.get("antihack_passed") and not gr.get("gold_leak_flagged")
                rec_tag = "WIN" if win else str(gr.get("tier", "?"))[:4]
            cells.append(f"{br['trace_nll']:.2f}/{br['final_nll']:.2f} ({rec_tag})")
        lines.append(
            f"| {idx} | {pidx} | `{item['slice_tag']}` | `{item['source_teacher']}` | `{item['instance_id']}` | "
            + " | ".join(cells) + " |"
        )
    lines.append("")

    # 3 Full Readable Side-by-Side Trace Excerpts (prioritize OH_broken, include both DeepSeek and Kimi!)
    lines.append(f"## 5. Three Full Side-by-Side Trace Excerpts (20B Failed Draft vs Raw Teacher vs `{best_cond}`)")
    lines.append("")
    # Pick 3 diverse prompts: 1 OH_broken Kimi, 1 OH_broken DeepSeek, 1 SWE_broken or clean (preferring ones where best_cond recovered WIN)
    excerpt_picks: list[dict[str, Any]] = []
    used_ex_pidx: set[int] = set()
    for filt in (
        lambda x: x["slice_tag"] == "OH_broken" and x["source_teacher"] == "kimi",
        lambda x: x["slice_tag"] == "OH_broken" and x["source_teacher"] == "deepseek",
        lambda x: x["slice_tag"] in ("SWE_broken", "clean"),
    ):
        cands = [x for x in pilot_10 if filt(x) and int(x["prompt_idx"]) not in used_ex_pidx]
        # Prefer ones where best_cond achieved functional recovery WIN
        cands.sort(
            key=lambda x: (
                0
                if (
                    rec_by_id.get(f"{best_cond}__{x['prompt_idx']}", {}).get("tier")
                    == ("REPRO" if x["candidate_is_clean"] else "CATCH")
                )
                else 1,
                x["prompt_idx"],
            )
        )
        if cands:
            excerpt_picks.append(cands[0])
            used_ex_pidx.add(int(cands[0]["prompt_idx"]))
    while len(excerpt_picks) < 3:
        for x in pilot_10:
            if int(x["prompt_idx"]) not in used_ex_pidx:
                excerpt_picks.append(x)
                used_ex_pidx.add(int(x["prompt_idx"]))
                break

    for ei, item in enumerate(excerpt_picks[:3], 1):
        pidx = int(item["prompt_idx"])
        c0_b = b200_by_id.get(f"C0_raw_teacher__{pidx}", {})
        bc_b = b200_by_id.get(f"{best_cond}__{pidx}", {})
        bc_m = mech_by_id.get(f"{best_cond}__{pidx}", {})
        bc_r = rew_by_key.get((best_cond, pidx), {})
        c0_g = rec_by_id.get(f"C0_raw_teacher__{pidx}", {})
        bc_g = rec_by_id.get(f"{best_cond}__{pidx}", {})

        lines.append(f"### Excerpt {ei}: `{item['instance_id']}` (`prompt_idx={pidx}`, `{item['slice_tag']}`, teacher=`{item['source_teacher']}`)")
        lines.append(
            f"- **20B Failed Draft** (`tier={item['draft_tier']}`, `{item['draft_reasoning_tokens_20b']}` tok, epi=`{item['draft_epistemic_count']}`)"
        )
        lines.append(
            f"- **Raw Teacher (`C0`)**: `{item['teacher_reasoning_tokens_20b']}` an tok, "
            f"`trace_nll={c0_b.get('trace_nll')}`, `final_nll={c0_b.get('final_nll')}`, FuncRecov=`{c0_g.get('tier', 'N/A')}`"
        )
        lines.append(
            f"- **Winning ReDiST (`{best_cond}`)**: `{bc_m.get('analysis_tokens')}` an tok (`tot={bc_m.get('total_tokens')}`), "
            f"epi=`{bc_m.get('epistemic_count')}`, NED=`{bc_m.get('token_ned_pct')}%`, "
            f"`trace_nll={bc_b.get('trace_nll')}`, `final_nll={bc_b.get('final_nll')}`, FuncRecov=`{bc_g.get('tier', 'N/A')}`"
        )
        lines.append("")
        lines.append("#### A. `gpt-oss-20b` Original Failed Draft (`analysis`)")
        lines.append("```text")
        lines.append(item["draft_reasoning"])
        lines.append("```")
        lines.append("")
        lines.append(f"#### B. Raw Stage 1 Teacher (`{item['teacher_model']}`, truncated preview if >3,500 chars; full=`{len(item['teacher_reasoning'])}` chars)")
        lines.append("```text")
        t_txt = item["teacher_reasoning"]
        if len(t_txt) > 3500:
            lines.append(t_txt[:1500] + "\n\n[... middle truncated for readability (full raw teacher trace was " + str(len(t_txt)) + " chars) ...]\n\n" + t_txt[-1800:])
        else:
            lines.append(t_txt)
        lines.append("```")
        lines.append("")
        lines.append(f"#### C. Winning ReDiST Trace (`{best_cond}` — FULL verbatim `analysis`)")
        lines.append("```text")
        lines.append(str(bc_r.get("analysis_text") or ""))
        lines.append("```")
        lines.append("")
        lines.append("#### D. Locked Winning Pytest Code (`final`)")
        lines.append(item["locked_final"])
        lines.append("")

    report_path = out_dir / "gate_g2_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "gate_g2_agg.json").write_text(json.dumps({"best_condition": best_cond, "conditions": agg}, indent=2), encoding="utf-8")
    print(f"[REPORT] Saved full Gate G2 report to {report_path} (best_condition={best_cond})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Gate G2 ReDiST Trace Harmonization Pilot.")
    ap.add_argument(
        "--stage",
        choices=["select", "rewrite", "mechanical", "prep_recovery", "report"],
        required=True,
    )
    ap.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--n-pilot", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--conditions",
        nargs="+",
        default=[
            "C1_trad_3shot_glm",
            "C2_redist_3shot_glm",
            "C3_redist_12bank_glm",
            "C4_redist_3shot_ds",
            "C5_redist_oss120b",
            "C6_redist_self20b",
        ],
    )
    ap.add_argument("--max-spend-usd", type=float, default=2.00)
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()

    if args.stage == "select":
        stage_select(args.splits_dir, args.out_dir, n_pilot=args.n_pilot, seed=args.seed)
    elif args.stage == "rewrite":
        stage_rewrite(args.splits_dir, args.out_dir, conditions=args.conditions, max_spend_usd=args.max_spend_usd, execute=args.execute)
    elif args.stage == "mechanical":
        stage_mechanical(args.splits_dir, args.out_dir)
    elif args.stage == "prep_recovery":
        stage_prep_recovery_grade(args.out_dir)
    elif args.stage == "report":
        stage_report(args.splits_dir, args.out_dir)


if __name__ == "__main__":
    main()

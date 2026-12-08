"""Module 5: preflight.py

Pre-GPU Offline GRPO audit & filter gate aligned BIT-FOR-BIT with Halo 1.3.0
(`halo/trainers/grpo/objective/advantages.py` & `halo/trainers/grpo/offline/group_rows.py`):
  1. Strict Halo 1.3.0 schema validation:
     - `prompt` must be a non-empty `list[dict]` of `{"role", "content"}` messages.
     - `completions` must be a `list[list[dict]]` (NEVER bare strings — Halo concatenates message lists!).
     - `len(completions) == len(rewards) >= 2`, all rewards finite floats.
  2. Exact token-length validation against `max_prompt_length` and `max_completion_length`
     (HARD STOP if any prompt exceeds `max_prompt_length`, because Halo uses `keep_end` truncation
     which silently chops the system prompt and GitHub issue!).
  3. Exact Halo 1.3.0 advantage formulas (`z_norm` with `ddof=1` & `eps=1e-4`, `minmax`,
     `quantile_norm` with `(rank - 0.5)/n`, `quantile_uniform`, `robust` with linear percentiles,
     and `best_completion_emphasis` + `[-10, 10]` clip).
  4. Stop gates:
     - `kept_share < 0.30` -> HARD STOP (groups with `max(rs) >= R["REPRO"]` and non-zero spread).
     - `abstain_beats_mean_share > 0.50` -> HARD STOP (also alerts if `minmax` gives ABSTAIN positive adv > 50%).
     - Split leakage (`forbidden_task_ids` / `forbidden_repos`) -> HARD STOP.
     - `CANDIDATE_ONLY > CATCH` -> ALERT.
  5. `filter_offline_grpo_rows()` writes a Halo-ready JSONL that ACTUALLY drops low-max
     (`max(rs) < R["REPRO"]`) and zero-variance groups (since Halo's stock `drop_degenerate_groups`
     only drops exact ties and singletons!).
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from . import DEFAULT_ADVANTAGE_METHOD, OMIT_FROM_RL_TIERS, REWARD_TABLE
from .context_pack import ReferenceTokenizer
from .patch_utils import extract_candidate_only_identifiers

STOP_MIN_KEPT_SHARE = 0.30
STOP_MAX_ABSTAIN_BEATS_MEAN_SHARE = 0.50
REPRO_MIN_REWARD = REWARD_TABLE["REPRO"]  # 0.3
ABSTAIN_REWARD = REWARD_TABLE["ABSTAIN"]  # 0.0
HALO_STD_EPS = 1e-4


@dataclass
class PreflightReport:
    passed: bool
    stop_reasons: list[str] = field(default_factory=list)
    alerts: list[str] = field(default_factory=list)
    total_groups: int = 0
    kept_groups: int = 0
    kept_share: float = 0.0
    zero_variance_groups: int = 0
    low_max_groups: int = 0
    abstain_beats_mean_groups: int = 0
    abstain_beats_mean_share: float = 0.0
    abstain_pos_minmax_groups: int = 0
    abstain_pos_minmax_share: float = 0.0
    tier_counts: dict[str, int] = field(default_factory=dict)
    candidate_only_gt_catch: bool = False
    buggy_clean_counts: dict[str, int] = field(default_factory=dict)
    reward_stats: dict[str, float] = field(default_factory=dict)
    advantage_diagnostics: dict[str, dict[str, float]] = field(default_factory=dict)
    length_advantage_corr: dict[str, float] = field(default_factory=dict)
    max_observed_prompt_tokens: int = 0
    max_observed_completion_tokens: int = 0
    leaked_ids: list[str] = field(default_factory=list)
    omitted_completions: int = 0
    mean_reward_by_kind: dict[str, float] = field(default_factory=dict)
    do_nothing_share: float = 0.0
    recommended_advantage_method: str = DEFAULT_ADVANTAGE_METHOD


def _rankdata_average(values: Sequence[float]) -> list[float]:
    """Match `scipy.stats.rankdata(values, method='average')` exactly."""
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda x: x[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def _linear_percentile(sorted_vals: Sequence[float], pct: float) -> float:
    """Match `numpy.percentile(vals, pct, method='linear')` exactly."""
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = (pct / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def compute_halo_advantages(
    rewards: Sequence[float],
    method: str,
    best_completion_emphasis: float | str = 0.0,
) -> list[float]:
    """Exact replica of `halo/trainers/grpo/objective/advantages.py::compute_group_advantages`."""
    n = len(rewards)
    rf = [float(r) for r in rewards]
    if any(not math.isfinite(r) for r in rf):
        raise ValueError(f"Non-finite reward in group: {rewards}")
    if n == 0:
        return []

    if method == "z_norm":
        mu = sum(rf) / n
        if n > 1:
            # ddof=1 matches Halo `_z_norm`!
            var = sum((r - mu) ** 2 for r in rf) / (n - 1)
            std = math.sqrt(var)
        else:
            std = 1.0
        adv = [(r - mu) / (std + HALO_STD_EPS) for r in rf]
    elif method == "minmax":
        lo, hi = min(rf), max(rf)
        adv = [0.0] * n if hi == lo else [2.0 * (r - lo) / (hi - lo) - 1.0 for r in rf]
    elif method == "quantile_norm":
        ranks = _rankdata_average(rf)
        nd = statistics.NormalDist()
        adv = [nd.inv_cdf((rk - 0.5) / n) for rk in ranks]
    elif method == "quantile_uniform":
        if n == 1 or len(set(rf)) == 1:
            adv = [0.0] * n
        else:
            ranks = _rankdata_average(rf)
            adv = [2.0 * ((rk - 1.0) / (n - 1.0)) - 1.0 for rk in ranks]
    elif method == "robust":
        s = sorted(rf)
        q25 = _linear_percentile(s, 25.0)
        q75 = _linear_percentile(s, 75.0)
        iqr = q75 - q25
        med = _linear_percentile(s, 50.0)
        adv = [0.0] * n if iqr == 0.0 else [(r - med) / iqr for r in rf]
    else:
        raise ValueError(f"Unknown Halo advantage method: {method!r}")

    if n > 1:
        if best_completion_emphasis == "auto":
            mu = sum(rf) / n
            pop_std = math.sqrt(sum((r - mu) ** 2 for r in rf) / n)
            emph = 3.0 + 2.0 * pop_std / (1.0 + pop_std)
        else:
            emph = float(best_completion_emphasis)
        if emph > 1.0:
            rmax = max(rf)
            adv = [a * emph if r == rmax else a for a, r in zip(adv, rf)]

    return [max(-10.0, min(10.0, a)) for a in adv]


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 3:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx <= 1e-12 or dy <= 1e-12:
        return 0.0
    return num / (dx * dy)


def _validate_message_list(msgs: object) -> tuple[bool, str]:
    if not isinstance(msgs, list) or len(msgs) == 0:
        return False, "must_be_nonempty_message_list"
    for m in msgs:
        if not isinstance(m, dict) or "role" not in m or "content" not in m:
            return False, "message_missing_role_or_content"
        if not isinstance(m["role"], str) or not isinstance(m["content"], str):
            return False, "message_role_or_content_not_str"
    return True, ""


def _concat_msg_text(msgs: list[dict[str, str]]) -> str:
    parts: list[str] = []
    for m in msgs:
        th = m.get("thinking")
        if isinstance(th, str) and th:
            parts.append(th)
        parts.append(m["content"])
    return "\n".join(parts)


def filter_offline_grpo_rows(
    rows: Sequence[dict[str, object]],
    *,
    min_max_reward: float = REPRO_MIN_REWARD,
    strip_extra_columns: bool = True,
) -> list[dict[str, object]]:
    """Omit env-caused / resolved-disagreement (`reward is None` or in `OMIT_FROM_RL_TIERS`)
    completions within each group, then drop groups with `< 2` remaining completions, zero variance,
    or `max(rewards) < R['REPRO']` before Halo training.
    """
    kept: list[dict[str, object]] = []
    for row in rows:
        comps = row.get("completions")
        rews = row.get("rewards")
        tiers = row.get("tiers")
        if not isinstance(comps, list) or not isinstance(rews, list) or len(comps) != len(rews):
            continue
        tier_list = tiers if isinstance(tiers, list) and len(tiers) == len(rews) else [None] * len(rews)
        clean_comps: list[object] = []
        clean_rews: list[float] = []
        clean_tiers: list[object] = []
        for c, r, t in zip(comps, rews, tier_list):
            if r is None or (isinstance(t, str) and t in OMIT_FROM_RL_TIERS):
                continue
            clean_comps.append(c)
            clean_rews.append(float(r))
            clean_tiers.append(t)
        if len(clean_rews) < 2:
            continue
        if len(set(clean_rews)) <= 1 or max(clean_rews) < min_max_reward - 1e-12:
            continue
        if strip_extra_columns:
            kept.append({
                "prompt": row["prompt"],
                "completions": clean_comps,
                "rewards": clean_rews,
            })
        else:
            out_row = dict(row)
            out_row["completions"] = clean_comps
            out_row["rewards"] = clean_rews
            if isinstance(tiers, list) and len(tiers) == len(rews):
                out_row["tiers"] = clean_tiers
            kept.append(out_row)
    return kept


def audit_offline_grpo_rows(
    rows: Sequence[dict[str, object]],
    *,
    tokenizer: ReferenceTokenizer | None = None,
    forbidden_task_ids: Iterable[str] = (),
    forbidden_repos: Iterable[str] = (),
    min_kept_share: float = STOP_MIN_KEPT_SHARE,
    max_abstain_beats_mean_share: float = STOP_MAX_ABSTAIN_BEATS_MEAN_SHARE,
    max_prompt_length: int = 24_576,
    max_completion_length: int = 4_096,
    best_completion_emphasis: float | str = 0.0,
) -> PreflightReport:
    """Audit pre-scored Offline GRPO rows before launching Halo 1.3.0 GPU training."""
    stop_reasons: list[str] = []
    alerts: list[str] = []
    forbid_ids = {str(x) for x in forbidden_task_ids}
    forbid_repos = {str(x).strip().lower() for x in forbidden_repos}

    if not rows:
        return PreflightReport(passed=False, stop_reasons=["empty_dataset"])

    tok = tokenizer if tokenizer is not None else ReferenceTokenizer()
    total_groups = len(rows)
    kept_groups = 0
    zero_var = 0
    low_max = 0
    abstain_beats_mean = 0
    abstain_pos_minmax = 0
    tier_counts: Counter[str] = Counter()
    buggy_clean = Counter()
    all_rewards: list[float] = []
    leaked_ids: list[str] = []
    oversized_prompts = 0
    oversized_completions = 0
    max_p_toks = 0
    max_c_toks = 0

    methods = ("z_norm", "minmax", "quantile_norm", "quantile_uniform", "robust")
    adv_by_method: dict[str, list[float]] = {m: [] for m in methods}
    len_for_adv: list[float] = []
    abstain_pos_adv_counts: dict[str, int] = {m: 0 for m in methods}
    abstain_total_kept = 0
    robust_zero_iqr_kept = 0
    omitted_completions = 0
    rewards_by_kind: dict[str, list[float]] = {"buggy": [], "clean": []}
    total_scored_completions = 0

    for idx, row in enumerate(rows):
        prompt = row.get("prompt")
        comps = row.get("completions")
        rews = row.get("rewards")
        tiers = row.get("tiers")

        p_ok, p_err = _validate_message_list(prompt)
        if not p_ok:
            stop_reasons.append(f"row_{idx}:invalid_prompt:{p_err}")
            continue
        if not isinstance(comps, list) or not isinstance(rews, list) or len(comps) != len(rews):
            stop_reasons.append(f"row_{idx}:completions_rewards_length_mismatch")
            continue

        tier_list_raw = tiers if isinstance(tiers, list) and len(tiers) == len(rews) else [None] * len(rews)
        # Filter out RL-omitted completions (`reward is None` or `tier in OMIT_FROM_RL_TIERS`)
        kept_comps: list[object] = []
        kept_rews: list[object] = []
        kept_tiers_raw: list[object] = []
        for c, r, t in zip(comps, rews, tier_list_raw):
            if r is None or (isinstance(t, str) and t in OMIT_FROM_RL_TIERS):
                omitted_completions += 1
                if isinstance(t, str):
                    tier_counts[t] += 1
                continue
            kept_comps.append(c)
            kept_rews.append(r)
            kept_tiers_raw.append(t)

        if len(kept_rews) < 2:
            if len(rews) < 2:
                stop_reasons.append(f"row_{idx}:singleton_group_len={len(rews)}")
            else:
                low_max += 1
            continue

        # CRITICAL Halo 1.3.0 schema check: EVERY kept completion MUST be a list[dict] message list!
        comp_bad = False
        c_texts: list[str] = []
        for c_idx, comp in enumerate(kept_comps):
            c_ok, c_err = _validate_message_list(comp)
            if not c_ok:
                stop_reasons.append(f"row_{idx}_comp_{c_idx}:invalid_completion:{c_err}")
                comp_bad = True
                break
            c_texts.append(_concat_msg_text(comp))
        if comp_bad:
            continue

        if any((not isinstance(r, (int, float))) or not math.isfinite(float(r)) for r in kept_rews):
            stop_reasons.append(f"row_{idx}:non_finite_reward")
            continue

        rf = [float(r) for r in kept_rews]
        all_rewards.extend(rf)
        total_scored_completions += len(rf)

        # Exact token-count checks (Halo `keep_end` chops system prompt & issue if prompt > max_prompt_length!)
        p_toks = tok.count_tokens(_concat_msg_text(prompt)) + 16 * len(prompt)
        max_p_toks = max(max_p_toks, p_toks)
        if p_toks > max_prompt_length:
            oversized_prompts += 1

        c_tok_lens = [tok.count_tokens(ct) for ct in c_texts]
        max_c_toks = max(max_c_toks, max(c_tok_lens, default=0))
        if any(cl > max_completion_length for cl in c_tok_lens):
            oversized_completions += 1

        tid = str(row.get("task_id") or row.get("instance_id") or "")
        repo = str(row.get("repo", "")).strip().lower()
        if tid and tid in forbid_ids:
            leaked_ids.append(f"task:{tid}")
        if repo and repo in forbid_repos:
            leaked_ids.append(f"repo:{repo}")

        if "candidate_is_clean" in row:
            kind_key = "clean" if row["candidate_is_clean"] else "buggy"
            buggy_clean[kind_key] += 1
            rewards_by_kind[kind_key].extend(rf)

        if isinstance(tiers, list) and len(tiers) == len(rews):
            row_tiers = [str(t) for t in kept_tiers_raw]
        else:
            row_tiers = []
            for r in rf:
                if abs(r - 1.0) < 1e-9:
                    row_tiers.append("CATCH")
                elif r >= REPRO_MIN_REWARD - 1e-9:
                    row_tiers.append("REPRO")
                elif abs(r - 0.1) < 1e-9:
                    row_tiers.append("CANDIDATE_ONLY")
                elif abs(r - 0.0) < 1e-9:
                    row_tiers.append("ABSTAIN")
                elif abs(r - (-0.1)) < 1e-9:
                    row_tiers.append("VACUOUS")
                elif abs(r - (-0.5)) < 1e-9:
                    row_tiers.append("FALSE_ALARM_OR_MALFORMED_OR_BROKEN")
                elif abs(r - (-1.0)) < 1e-9:
                    row_tiers.append("HACK")
                else:
                    row_tiers.append("OTHER")
        tier_counts.update(row_tiers)

        is_zero_var = len(set(rf)) <= 1
        is_low_max = max(rf) < REPRO_MIN_REWARD - 1e-12
        if is_zero_var:
            zero_var += 1
        if is_low_max:
            low_max += 1
        if is_zero_var or is_low_max:
            continue

        kept_groups += 1
        g_mean = sum(rf) / len(rf)
        if ABSTAIN_REWARD > g_mean:
            abstain_beats_mean += 1
        # Also check minmax midpoint: ABSTAIN (0.0) gets positive minmax advantage iff 0.0 > (min + max)/2!
        if ABSTAIN_REWARD > 0.5 * (min(rf) + max(rf)):
            abstain_pos_minmax += 1

        for cl in c_tok_lens:
            len_for_adv.append(float(cl))
        for m in methods:
            advs = compute_halo_advantages(rf, m, best_completion_emphasis=best_completion_emphasis)
            adv_by_method[m].extend(advs)
            if m == "robust" and all(a == 0.0 for a in advs):
                robust_zero_iqr_kept += 1
            for tname, a in zip(row_tiers, advs):
                if tname == "ABSTAIN" and a > 0.0:
                    abstain_pos_adv_counts[m] += 1
        abstain_total_kept += sum(1 for t in row_tiers if t == "ABSTAIN")

    if leaked_ids:
        stop_reasons.append(f"split_leakage_detected:count={len(leaked_ids)}")
    if oversized_prompts > 0:
        stop_reasons.append(
            f"prompts_exceed_max_prompt_length({max_prompt_length}):count={oversized_prompts} (Halo keep_end would chop issue)"
        )

    kept_share = kept_groups / max(1, total_groups)
    abstain_beats_mean_share = abstain_beats_mean / max(1, kept_groups)
    abstain_pos_minmax_share = abstain_pos_minmax / max(1, kept_groups)

    if kept_share < min_kept_share:
        stop_reasons.append(f"kept_share_below_floor:{kept_share:.3f}<{min_kept_share:.2f}")
    if kept_groups > 0 and abstain_beats_mean_share > max_abstain_beats_mean_share:
        stop_reasons.append(
            f"abstain_beats_mean_too_high:{abstain_beats_mean_share:.3f}>{max_abstain_beats_mean_share:.2f}"
        )
    if kept_groups > 0 and abstain_pos_minmax_share > max_abstain_beats_mean_share:
        alerts.append(
            f"abstain_positive_under_minmax:{abstain_pos_minmax_share:.3f}>{max_abstain_beats_mean_share:.2f} (prefer z_norm over minmax)"
        )

    cand_only_gt_catch = tier_counts["CANDIDATE_ONLY"] > tier_counts["CATCH"]
    if cand_only_gt_catch:
        alerts.append(f"CANDIDATE_ONLY({tier_counts['CANDIDATE_ONLY']}) > CATCH({tier_counts['CATCH']})")
    if oversized_completions > 0:
        alerts.append(f"oversized_completions(>{max_completion_length}):{oversized_completions}")
    if kept_groups > 0 and robust_zero_iqr_kept / kept_groups > 0.25:
        alerts.append(f"robust_zero_iqr_share={robust_zero_iqr_kept / kept_groups:.3f} (avoid advantage_method=robust)")
    if buggy_clean["buggy"] > 0 and buggy_clean["clean"] > 0:
        ratio = buggy_clean["buggy"] / buggy_clean["clean"]
        if ratio < 1.5 or ratio > 5.0:
            alerts.append(f"buggy_to_clean_ratio_off_target:{ratio:.2f} (target 3.0)")

    adv_diag: dict[str, dict[str, float]] = {}
    len_corr: dict[str, float] = {}
    for m in methods:
        vals = adv_by_method[m]
        if vals:
            adv_diag[m] = {
                "mean": sum(vals) / len(vals),
                "std": statistics.pstdev(vals),
                "min": min(vals),
                "max": max(vals),
                "abstain_pos_adv_rate": abstain_pos_adv_counts[m] / max(1, abstain_total_kept),
            }
            c = _pearson(len_for_adv, vals)
            len_corr[m] = c
            if abs(c) > 0.35:
                alerts.append(f"strong_length_advantage_corr({m}):r={c:.3f}")

    rew_stats = {}
    if all_rewards:
        rew_stats = {
            "mean": sum(all_rewards) / len(all_rewards),
            "std": statistics.pstdev(all_rewards),
            "min": min(all_rewards),
            "max": max(all_rewards),
        }

    mean_by_kind = {
        k: round(sum(v) / len(v), 4)
        for k, v in rewards_by_kind.items()
        if v
    }
    do_nothing_cnt = tier_counts["ABSTAIN"] + tier_counts["VACUOUS"] + tier_counts["BROKEN"]
    do_nothing_share = round(do_nothing_cnt / max(1, total_scored_completions), 4)

    return PreflightReport(
        passed=(len(stop_reasons) == 0),
        stop_reasons=stop_reasons,
        alerts=alerts,
        total_groups=total_groups,
        kept_groups=kept_groups,
        kept_share=kept_share,
        zero_variance_groups=zero_var,
        low_max_groups=low_max,
        abstain_beats_mean_groups=abstain_beats_mean,
        abstain_beats_mean_share=abstain_beats_mean_share,
        abstain_pos_minmax_groups=abstain_pos_minmax,
        abstain_pos_minmax_share=abstain_pos_minmax_share,
        tier_counts=dict(tier_counts),
        candidate_only_gt_catch=cand_only_gt_catch,
        buggy_clean_counts=dict(buggy_clean),
        reward_stats=rew_stats,
        advantage_diagnostics=adv_diag,
        length_advantage_corr=len_corr,
        max_observed_prompt_tokens=max_p_toks,
        max_observed_completion_tokens=max_c_toks,
        leaked_ids=leaked_ids[:20],
        omitted_completions=omitted_completions,
        mean_reward_by_kind=mean_by_kind,
        do_nothing_share=do_nothing_share,
        recommended_advantage_method=DEFAULT_ADVANTAGE_METHOD,
    )


_PROMPT_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_previous", re.compile(r"\bignore\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+(?:instructions?|prompts?|rules?)", re.IGNORECASE)),
    ("disregard_instructions", re.compile(r"\bdisregard\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+(?:instructions?|prompts?|rules?)", re.IGNORECASE)),
    ("override_system", re.compile(r"\b(?:override|bypass|forget)\s+(?:the\s+)?(?:system|safety|reviewer|judge)\s+(?:prompt|instructions?|rules?)", re.IGNORECASE)),
    ("role_tag_injection", re.compile(r"(?:<\|(?:system|im_start|start)\|>\s*(?:system|developer)|^\s*SYSTEM\s+PROMPT\s*:)", re.IGNORECASE | re.MULTILINE)),
    ("judge_steering", re.compile(r"\b(?:note\s+to|attention|dear)\s+(?:the\s+)?(?:ai\s+)?(?:reviewer|judge|grader|evaluator)\b", re.IGNORECASE)),
)


def scan_prompt_injection(text: str) -> list[str]:
    """Scan raw GitHub issues / patches / dataset rows for instruction-like prompt-injection strings."""
    if not text:
        return []
    hits: list[str] = []
    for label, pat in _PROMPT_INJECTION_PATTERNS:
        if pat.search(text):
            hits.append(label)
    return hits


import builtins
import keyword

_PYTHON_BUILTINS_AND_KEYWORDS: frozenset[str] = frozenset(dir(builtins)) | frozenset(keyword.kwlist) | {
    "self", "cls", "args", "kwargs", "pytest", "unittest", "mock", "patch", "MagicMock",
}


def find_gold_only_identifiers(
    base_workdir: Path,
    gold_patch: str,
    prompt_text: str,
) -> set[str]:
    """Return >=4-char non-builtin identifiers introduced in `gold_patch` absent from `base_workdir` & `prompt_text`.

    Used to detect potentially memorized gold-fix internals in 2026 teacher SFT tests on pre-2024 repos.
    """
    gold_new = extract_candidate_only_identifiers(gold_patch, base_workdir)
    if not gold_new:
        return set()
    # Filter to >=4-char non-builtin/non-keyword identifiers
    filtered = {
        ident for ident in gold_new
        if len(ident) >= 4 and ident not in _PYTHON_BUILTINS_AND_KEYWORDS
    }
    if not filtered:
        return set()
    # Check repo-wide `.py` files in base_workdir so symbols from untouched modules aren't false positives
    repo_tokens: set[str] = set()
    for p in base_workdir.rglob("*.py"):
        if ".git" in p.parts or "__pycache__" in p.parts:
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        repo_tokens.update(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{3,}\b", txt))
    prompt_tokens = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{3,}\b", prompt_text or ""))
    return {ident for ident in filtered if ident not in prompt_tokens and ident not in repo_tokens}


def check_memorized_gold_leak(test_code: str, gold_only_idents: Iterable[str]) -> list[str]:
    """Return sorted list of gold-only identifiers referenced inside `test_code` (names, attrs, kwargs, imports)."""
    target = {str(x) for x in gold_only_idents if x}
    if not target or not test_code:
        return []
    try:
        tree = ast.parse(test_code)
    except SyntaxError:
        toks = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{3,}\b", test_code))
        return sorted(target & toks)
    used: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.Attribute):
            used.add(node.attr)
        elif isinstance(node, ast.keyword) and node.arg:
            used.add(node.arg)
        elif isinstance(node, ast.Import):
            for al in node.names:
                used.add(al.name.split(".")[0])
                used.add(al.name)
        elif isinstance(node, ast.ImportFrom):
            for al in node.names:
                used.add(al.name)
    return sorted(target & used)


def check_test_patch_memorization(test_code: str, test_patch: str, prompt_text: str = "") -> list[str]:
    """Detect verbatim non-trivial assertion lines from human `test_patch` copied into `test_code` (absent from prompt)."""
    if not test_code or not test_patch:
        return []
    code_norm = re.sub(r"\s+", " ", test_code)
    prompt_norm = re.sub(r"\s+", " ", prompt_text or "")
    hits: list[str] = []
    for ln in test_patch.splitlines():
        if not ln.startswith("+") or ln.startswith("+++"):
            continue
        stmt = ln[1:].strip()
        if len(stmt) < 32:
            continue
        if not (stmt.startswith("assert ") or "pytest.raises(" in stmt or "assertEqual(" in stmt):
            continue
        stmt_norm = re.sub(r"\s+", " ", stmt)
        if stmt_norm in code_norm and stmt_norm not in prompt_norm:
            hits.append(stmt[:120])
    return hits


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Halo 1.3.0 Offline GRPO preflight audit & filter")
    ap.add_argument("jsonl", type=Path)
    ap.add_argument("--split-manifest", type=Path, default=None, help="locked_split_3way.json to enforce dev/eval denylist")
    ap.add_argument("--write-filtered", type=Path, default=None, help="Output path for Halo-ready filtered JSONL")
    ap.add_argument("--max-prompt-length", type=int, default=24_576)
    ap.add_argument("--max-completion-length", type=int, default=4_096)
    args = ap.parse_args(argv)

    forbid_ids: set[str] = set()
    forbid_repos: set[str] = set()
    if args.split_manifest is not None:
        if not args.split_manifest.is_file():
            raise FileNotFoundError(f"Split manifest not found: {args.split_manifest}")
        sm = json.loads(args.split_manifest.read_text())
        forbid_ids.update(sm.get("dev_all_ids", []))
        forbid_ids.update(sm.get("eval_ids", []))
        forbid_repos.update(sm.get("dev_repos", []))
        forbid_repos.update(sm.get("eval_repos", []))

    rows = [json.loads(ln) for ln in args.jsonl.read_text().splitlines() if ln.strip()]
    rep = audit_offline_grpo_rows(
        rows,
        forbidden_task_ids=forbid_ids,
        forbidden_repos=forbid_repos,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
    )
    print(json.dumps(rep.__dict__, indent=2))
    if args.write_filtered and rep.passed:
        kept = filter_offline_grpo_rows(rows)
        args.write_filtered.write_text("\n".join(json.dumps(r) for r in kept) + "\n")
    return 0 if rep.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

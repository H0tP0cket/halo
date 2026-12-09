"""Build a clean, balanced Self-DPO preference dataset (`dpo_self_b1`) from on-policy 20B K=4 rollouts.

Enforces every verifier & Halo 1.3.0 DPO contract invariant:
  - Uses ONLY prompts with BOTH >=1 verified exact win (`CATCH` on broken, `REPRO` on clean;
    `antihack_passed=True`, `not gold_leak_flagged`, non-empty `reasoning_content` & `content`,
    zero stray Harmony control tokens) AND >=1 valid losing rollout on that same prompt
    (`tier` not in `ENV_BROKEN`/`TIMEOUT`/`RESOLVED_AGENT_DISAGREEMENT`, non-empty `content` so
    Halo's `drop_empty_reply_pairs` keeps 100% of rows and Harmony never emits a bogus empty
    `final` channel, zero stray Harmony control tokens).
  - Slice balance (deterministic `seed=42`):
      * Keeps ALL eligible `OH_broken` prompts (up to 2 distinct `(chosen, rejected)` pairs per OH
        prompt when >=2 distinct non-truncated losing rollouts exist, using distinct wins whenever
        available so OH is well-represented).
      * Keeps ALL eligible `SWE_broken` prompts (1 pair/prompt).
      * Samples eligible `clean` prompts (1 pair/prompt, preferring non-truncated losers) so
        broken vs clean is ~50/50 to 55/45.
  - Strict rejected priority per prompt:
      * Broken: `COPYING` (`FALSE_ALARM` with `base_outcome=FAIL, cand_outcome=PASS`) >
        other `FALSE_ALARM` > `REPRO` > `VACUOUS`/`BROKEN`/`HACK`/`CANDIDATE_ONLY`/`ABSTAIN` >
        `TRUNCATED`/`MALFORMED` (globally capped `< 10%` across entire dataset).
      * Clean: `FALSE_ALARM` (`COPYING` first, then other `FALSE_ALARM`) >
        `VACUOUS`/`BROKEN`/`HACK`/`ABSTAIN` > `TRUNCATED`/`MALFORMED` (`< 10%` global cap).
  - Enforces strict 0-overlap against Val tasks/repos and 0 pairs exceeding `max_length=24576`.
  - Saves:
      * `self_dpo_b1_train.jsonl`
      * `self_dpo_b1_smoke_longest16.jsonl` (16 longest pairs by `prompt_tokens + max(chosen, rejected)`)
      * `self_dpo_b1_summary.json` (slice counts, rejected breakdown, token stats, 2 Harmony previews)
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

OMIT_LOSER_TIERS = frozenset({"ENV_BROKEN", "TIMEOUT", "RESOLVED_AGENT_DISAGREEMENT"})
TRUNC_MALFORMED_TIERS = frozenset({"TRUNCATED", "MALFORMED"})
HARMONY_CONTROL_TOKENS = (
    "<|start|>",
    "<|end|>",
    "<|channel|>",
    "<|message|>",
    "<|return|>",
    "<|call|>",
    "<|endoftext|>",
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _has_control_tokens(text: str) -> bool:
    return any(tok in text for tok in HARMONY_CONTROL_TOKENS)


def _slice_of(prompt_row: dict[str, Any]) -> str:
    if prompt_row["candidate_is_clean"]:
        return "clean"
    src = str(prompt_row.get("candidate_source") or "").lower()
    return "OH_broken" if "openhands" in src else "SWE_broken"


def _is_copying(row: dict[str, Any]) -> bool:
    return (
        row.get("tier") == "FALSE_ALARM"
        and row.get("base_outcome") == "FAIL"
        and row.get("cand_outcome") == "PASS"
    )


def _rejected_label(row: dict[str, Any]) -> str:
    if _is_copying(row):
        return "COPYING"
    return str(row.get("tier") or "UNKNOWN")


def _rejected_priority(row: dict[str, Any], *, is_clean: bool) -> int:
    tier = str(row.get("tier") or "")
    if not is_clean:
        if _is_copying(row):
            return 0
        if tier == "FALSE_ALARM":
            return 1
        if tier == "REPRO":
            return 2
        if tier in {"VACUOUS", "BROKEN", "HACK", "CANDIDATE_ONLY", "ABSTAIN"}:
            return 3
        if tier in TRUNC_MALFORMED_TIERS:
            return 4
        return 5
    # Clean prompts: FALSE_ALARM (COPYING or other) > VACUOUS/BROKEN/HACK > TRUNCATED/MALFORMED
    if _is_copying(row):
        return 0
    if tier == "FALSE_ALARM":
        return 1
    if tier in {"VACUOUS", "BROKEN", "HACK", "ABSTAIN", "CANDIDATE_ONLY"}:
        return 2
    if tier in TRUNC_MALFORMED_TIERS:
        return 3
    return 4


def _is_valid_win(row: dict[str, Any], *, want_tier: str) -> bool:
    if row.get("ok") is not True:
        return False
    if row.get("tier") != want_tier:
        return False
    if row.get("antihack_passed") is not True:
        return False
    if row.get("gold_leak_flagged"):
        return False
    if row.get("truncated_length") or row.get("is_truncated"):
        return False
    rc = str(row.get("reasoning_content") or "").strip()
    ct = str(row.get("content") or "").strip()
    if not rc or not ct:
        return False
    if _has_control_tokens(rc) or _has_control_tokens(ct):
        return False
    return True


def _is_valid_loser(row: dict[str, Any], *, win_tier: str) -> bool:
    if row.get("ok") is not True:
        return False
    tier = str(row.get("tier") or "")
    if tier in OMIT_LOSER_TIERS or tier == win_tier:
        return False
    rc = str(row.get("reasoning_content") or "").strip()
    ct = str(row.get("content") or "").strip()
    # Halo's `drop_empty_reply_pairs` drops rows with blank assistant `content`, and Harmony
    # requires both analysis + final text to avoid fabricating a bogus empty final channel.
    if not rc or not ct:
        return False
    if _has_control_tokens(rc) or _has_control_tokens(ct):
        return False
    return True


def _est_tokens(prompt_row: dict[str, Any], chosen: dict[str, Any], rejected: dict[str, Any]) -> tuple[int, int, int, int]:
    pt = max(
        int(prompt_row.get("total_tokens") or 0),
        int(chosen.get("prompt_tokens") or 0),
        int(rejected.get("prompt_tokens") or 0),
    )
    ct = int(chosen.get("completion_tokens") or 0)
    rt = int(rejected.get("completion_tokens") or 0)
    # Small Harmony wrapper cushion (~16 tokens for channel markers)
    max_total = pt + max(ct, rt)
    return pt, ct, rt, max_total


def _make_dpo_row(
    prompt_row: dict[str, Any],
    chosen: dict[str, Any],
    rejected: dict[str, Any],
    *,
    slice_name: str,
    pair_rank: int,
) -> dict[str, Any]:
    pt, ct, rt, max_total = _est_tokens(prompt_row, chosen, rejected)
    return {
        "prompt": [
            {"role": "system", "content": str(prompt_row["system_content"])},
            {"role": "user", "content": str(prompt_row["user_content"])},
        ],
        "chosen": [
            {
                "role": "assistant",
                "thinking": str(chosen["reasoning_content"]).strip(),
                "content": str(chosen["content"]).strip(),
            }
        ],
        "rejected": [
            {
                "role": "assistant",
                "thinking": str(rejected["reasoning_content"]).strip(),
                "content": str(rejected["content"]).strip(),
            }
        ],
        "prompt_idx": int(prompt_row["prompt_idx"]),
        "instance_id": str(prompt_row["instance_id"]),
        "repo": str(prompt_row["repo"]),
        "slice": slice_name,
        "candidate_is_clean": bool(prompt_row["candidate_is_clean"]),
        "pair_rank": int(pair_rank),
        "chosen_sample_idx": int(chosen["sample_idx"]),
        "rejected_sample_idx": int(rejected["sample_idx"]),
        "chosen_tier": str(chosen["tier"]),
        "rejected_tier": _rejected_label(rejected),
        "rejected_raw_tier": str(rejected["tier"]),
        "est_prompt_tokens": int(pt),
        "est_chosen_tokens": int(ct),
        "est_rejected_tokens": int(rt),
        "est_max_total_tokens": int(max_total),
    }


def _render_harmony_preview(row: dict[str, Any]) -> dict[str, str]:
    """Mirror `gpt-oss-harmony-verifier.jinja` exactly for offline human inspection."""
    sys_msg = row["prompt"][0]["content"]
    usr_msg = row["prompt"][1]["content"]
    prompt_str = (
        "<|start|>system<|message|>"
        "You are ChatGPT, a large language model trained by OpenAI.\n"
        "Knowledge cutoff: 2024-06\n"
        "Current date: 2026-12-08\n\n"
        "Reasoning: medium\n\n"
        "# Valid channels: analysis, commentary, final. Channel must be included for every message."
        "<|end|>"
        "<|start|>developer<|message|># Instructions\n\n"
        f"{sys_msg}<|end|>"
        f"<|start|>user<|message|>{usr_msg}<|end|>"
    )
    ch = row["chosen"][0]
    rj = row["rejected"][0]
    chosen_str = (
        f"<|start|>assistant<|channel|>analysis<|message|>{ch['thinking']}<|end|>"
        f"<|start|>assistant<|channel|>final<|message|>{ch['content']}<|return|>"
    )
    rejected_str = (
        f"<|start|>assistant<|channel|>analysis<|message|>{rj['thinking']}<|end|>"
        f"<|start|>assistant<|channel|>final<|message|>{rj['content']}<|return|>"
    )
    return {
        "prompt_idx": str(row["prompt_idx"]),
        "instance_id": row["instance_id"],
        "slice": row["slice"],
        "chosen_tier": row["chosen_tier"],
        "rejected_tier": row["rejected_tier"],
        "prompt_head": prompt_str[:420],
        "prompt_tail": prompt_str[-240:],
        "chosen_head": chosen_str[:320],
        "chosen_tail": chosen_str[-220:],
        "rejected_head": rejected_str[:320],
        "rejected_tail": rejected_str[-220:],
        "has_pinned_date": str("Current date: 2026-12-08\n\n" in prompt_str),
        "has_reasoning_medium": str("Reasoning: medium\n\n" in prompt_str),
        "has_tool_channel_line": str("commentary channel: 'functions'" in prompt_str),
    }


def _dedup_rollouts(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, Any]] = []
    for r in rows:
        key = (str(r.get("reasoning_content") or "").strip(), str(r.get("content") or "").strip())
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def _percentiles(values: list[int]) -> dict[str, float | int]:
    if not values:
        return {"min": 0, "p50": 0, "p90": 0, "p95": 0, "p99": 0, "max": 0, "mean": 0.0}
    s = sorted(values)
    n = len(s)

    def pct(p: float) -> int:
        idx = min(n - 1, int(round((p / 100.0) * (n - 1))))
        return s[idx]

    return {
        "min": s[0],
        "p50": pct(50),
        "p90": pct(90),
        "p95": pct(95),
        "p99": pct(99),
        "max": s[-1],
        "mean": round(sum(s) / n, 1),
    }


def build_dataset(
    *,
    rollouts_path: Path,
    prompts_path: Path,
    tasks_path: Path,
    val_tasks_path: Path | None,
    out_dir: Path,
    max_length: int = 24576,
    oh_max_pairs_per_prompt: int = 2,
    target_broken_share: float = 0.52,
    max_trunc_malformed_share: float = 0.10,
    seed: int = 42,
) -> dict[str, Any]:
    rng = random.Random(seed)

    prompts = {int(r["prompt_idx"]): r for r in _load_jsonl(prompts_path)}
    tasks = {str(r["instance_id"]): r for r in _load_jsonl(tasks_path)}
    rollouts = _load_jsonl(rollouts_path)

    forbid_ids: set[str] = set()
    forbid_repos: set[str] = set()
    if val_tasks_path and val_tasks_path.is_file():
        val_tasks = _load_jsonl(val_tasks_path)
        forbid_ids = {str(t["instance_id"]) for t in val_tasks}
        forbid_repos = {str(t["repo"]).lower() for t in val_tasks}

    by_prompt: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rollouts:
        by_prompt[int(r["prompt_idx"])].append(r)

    oh_pairs: list[dict[str, Any]] = []
    swe_pairs: list[dict[str, Any]] = []
    clean_candidates_nontrunc: list[dict[str, Any]] = []
    clean_candidates_trunc: list[dict[str, Any]] = []

    eligible_prompt_counts: Counter[str] = Counter()
    filter_stats: Counter[str] = Counter()

    for pidx, pr in sorted(prompts.items()):
        iid = str(pr["instance_id"])
        if iid not in tasks:
            filter_stats["missing_train_task"] += 1
            continue
        if iid in forbid_ids or str(pr["repo"]).lower() in forbid_repos:
            raise RuntimeError(f"Split leakage detected on {iid} ({pr['repo']})")

        rlist = by_prompt.get(pidx, [])
        if not rlist:
            filter_stats["no_rollouts"] += 1
            continue

        is_clean = bool(pr["candidate_is_clean"])
        sl = _slice_of(pr)
        want = "REPRO" if is_clean else "CATCH"

        wins = [r for r in rlist if _is_valid_win(r, want_tier=want)]
        losers = [r for r in rlist if _is_valid_loser(r, win_tier=want)]

        if not wins:
            filter_stats[f"{sl}_no_valid_win"] += 1
            continue
        if not losers:
            filter_stats[f"{sl}_no_valid_loser"] += 1
            continue

        # Sort wins by conciseness (completion_tokens, then char length, then sample_idx)
        wins.sort(
            key=lambda r: (
                int(r.get("completion_tokens") or 0),
                len(str(r.get("reasoning_content") or "")) + len(str(r.get("content") or "")),
                int(r.get("sample_idx") or 0),
            )
        )
        wins = _dedup_rollouts(wins)

        # Sort losers by strict priority, then shorter completion_tokens, then sample_idx
        losers.sort(
            key=lambda r: (
                _rejected_priority(r, is_clean=is_clean),
                int(r.get("completion_tokens") or 0),
                int(r.get("sample_idx") or 0),
            )
        )
        losers = _dedup_rollouts(losers)

        # Enforce max_length token budget before keeping any candidate pair
        valid_pairs_for_prompt: list[dict[str, Any]] = []
        if sl == "OH_broken":
            # Up to `oh_max_pairs_per_prompt` distinct pairs:
            # pair 0 = best win + highest-priority loser;
            # pair 1 = distinct 2nd win (if available, else best win) + 2nd distinct non-truncated loser.
            max_k = min(oh_max_pairs_per_prompt, len(losers))
            for k_idx in range(max_k):
                rej = losers[k_idx]
                if k_idx > 0 and str(rej.get("tier") or "") in TRUNC_MALFORMED_TIERS:
                    continue
                ch = wins[k_idx] if k_idx < len(wins) else wins[0]
                row = _make_dpo_row(pr, ch, rej, slice_name=sl, pair_rank=k_idx)
                if row["est_max_total_tokens"] > max_length:
                    filter_stats["exceeded_max_length"] += 1
                    continue
                valid_pairs_for_prompt.append(row)
        else:
            row = _make_dpo_row(pr, wins[0], losers[0], slice_name=sl, pair_rank=0)
            if row["est_max_total_tokens"] > max_length:
                filter_stats["exceeded_max_length"] += 1
                continue
            valid_pairs_for_prompt.append(row)

        if not valid_pairs_for_prompt:
            continue

        eligible_prompt_counts[sl] += 1
        if sl == "OH_broken":
            oh_pairs.extend(valid_pairs_for_prompt)
        elif sl == "SWE_broken":
            swe_pairs.extend(valid_pairs_for_prompt)
        else:
            row0 = valid_pairs_for_prompt[0]
            if row0["rejected_raw_tier"] in TRUNC_MALFORMED_TIERS:
                clean_candidates_trunc.append(row0)
            else:
                clean_candidates_nontrunc.append(row0)

    broken_pairs = oh_pairs + swe_pairs
    n_broken = len(broken_pairs)
    # Target broken share ~50%-55% (default 52% -> clean ~ 48%)
    n_clean_target = int(round(n_broken * (1.0 - target_broken_share) / target_broken_share))

    # Sample clean pairs prioritizing non-truncated losers (and preferring tasks also in broken for paired signal)
    broken_iids = {r["instance_id"] for r in broken_pairs}
    clean_shared = [r for r in clean_candidates_nontrunc if r["instance_id"] in broken_iids]
    clean_other = [r for r in clean_candidates_nontrunc if r["instance_id"] not in broken_iids]
    rng.shuffle(clean_shared)
    rng.shuffle(clean_other)
    clean_pool = clean_shared + clean_other

    if len(clean_pool) >= n_clean_target:
        selected_clean = clean_pool[:n_clean_target]
    else:
        selected_clean = list(clean_pool)
        need = n_clean_target - len(selected_clean)
        rng.shuffle(clean_candidates_trunc)
        selected_clean.extend(clean_candidates_trunc[:need])

    all_pairs = broken_pairs + selected_clean

    # Verify global TRUNCATED + MALFORMED cap (< 10%)
    trunc_rows = [r for r in all_pairs if r["rejected_raw_tier"] in TRUNC_MALFORMED_TIERS]
    trunc_share = len(trunc_rows) / max(1, len(all_pairs))
    if trunc_share >= max_trunc_malformed_share:
        # Deterministically cap excess TRUNCATED/MALFORMED rows (dropping clean first, then SWE)
        max_allowed = int(max_trunc_malformed_share * len(all_pairs)) - 1
        keep_non_trunc = [r for r in all_pairs if r["rejected_raw_tier"] not in TRUNC_MALFORMED_TIERS]
        trunc_rows.sort(key=lambda r: (0 if r["slice"] == "OH_broken" else 1 if r["slice"] == "SWE_broken" else 2, r["prompt_idx"]))
        all_pairs = keep_non_trunc + trunc_rows[: max(0, max_allowed)]
        trunc_rows = [r for r in all_pairs if r["rejected_raw_tier"] in TRUNC_MALFORMED_TIERS]
        trunc_share = len(trunc_rows) / max(1, len(all_pairs))

    rng.shuffle(all_pairs)

    # Assert strict invariants
    over_cap = [r for r in all_pairs if r["est_max_total_tokens"] > max_length]
    assert not over_cap, f"{len(over_cap)} pairs exceed max_length={max_length}"
    assert trunc_share < max_trunc_malformed_share, f"TRUNCATED+MALFORMED share {trunc_share:.4f} >= {max_trunc_malformed_share}"

    # Build 16-longest VRAM stress-test smoke split (sorted longest-first so step 1 hits max VRAM immediately!)
    longest16 = sorted(
        all_pairs,
        key=lambda r: (-int(r["est_max_total_tokens"]), -int(r["est_prompt_tokens"]), int(r["prompt_idx"])),
    )[:16]

    out_dir.mkdir(parents=True, exist_ok=True)
    train_out = out_dir / "self_dpo_b1_train.jsonl"
    smoke_out = out_dir / "self_dpo_b1_smoke_longest16.jsonl"
    summary_out = out_dir / "self_dpo_b1_summary.json"

    _write_jsonl(train_out, all_pairs)
    _write_jsonl(smoke_out, longest16)

    # Choose 2 previews: 1 OH_broken (preferring COPYING) and 1 clean
    preview_rows: list[dict[str, Any]] = []
    oh_copy = [r for r in all_pairs if r["slice"] == "OH_broken" and r["rejected_tier"] == "COPYING"]
    oh_any = [r for r in all_pairs if r["slice"] == "OH_broken"]
    clean_any = [r for r in all_pairs if r["slice"] == "clean"]
    if oh_copy:
        preview_rows.append(oh_copy[0])
    elif oh_any:
        preview_rows.append(oh_any[0])
    if clean_any:
        preview_rows.append(clean_any[0])

    slice_counts = dict(Counter(r["slice"] for r in all_pairs))
    slice_unique_prompts = {
        sl: len({r["prompt_idx"] for r in all_pairs if r["slice"] == sl})
        for sl in sorted(slice_counts)
    }
    rejected_by_slice = {
        sl: dict(Counter(r["rejected_tier"] for r in all_pairs if r["slice"] == sl))
        for sl in sorted(slice_counts)
    }

    summary = {
        "seed": seed,
        "max_length": max_length,
        "outputs": {
            "train_jsonl": str(train_out),
            "smoke_longest16_jsonl": str(smoke_out),
            "summary_json": str(summary_out),
        },
        "total_pairs": len(all_pairs),
        "unique_prompts": len({r["prompt_idx"] for r in all_pairs}),
        "unique_tasks": len({r["instance_id"] for r in all_pairs}),
        "unique_repos": len({r["repo"].lower() for r in all_pairs}),
        "broken_pairs": sum(1 for r in all_pairs if not r["candidate_is_clean"]),
        "clean_pairs": sum(1 for r in all_pairs if r["candidate_is_clean"]),
        "broken_share": round(sum(1 for r in all_pairs if not r["candidate_is_clean"]) / max(1, len(all_pairs)), 4),
        "slice_pair_counts": slice_counts,
        "slice_unique_prompt_counts": slice_unique_prompts,
        "eligible_prompt_counts_before_sampling": dict(eligible_prompt_counts),
        "rejected_tier_counts_all": dict(Counter(r["rejected_tier"] for r in all_pairs)),
        "rejected_tier_counts_by_slice": rejected_by_slice,
        "trunc_plus_malformed_count": len(trunc_rows),
        "trunc_plus_malformed_share": round(trunc_share, 4),
        "pairs_exceeding_max_length": len(over_cap),
        "token_length_stats": {
            "est_prompt_tokens": _percentiles([r["est_prompt_tokens"] for r in all_pairs]),
            "est_chosen_tokens": _percentiles([r["est_chosen_tokens"] for r in all_pairs]),
            "est_rejected_tokens": _percentiles([r["est_rejected_tokens"] for r in all_pairs]),
            "est_max_total_tokens": _percentiles([r["est_max_total_tokens"] for r in all_pairs]),
            "smoke_longest16_max_total_tokens": _percentiles([r["est_max_total_tokens"] for r in longest16]),
        },
        "filter_stats": dict(filter_stats),
        "rendered_harmony_previews": [_render_harmony_preview(r) for r in preview_rows],
    }
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Build clean balanced Self-DPO B1 dataset from splits_v3 K=4 rollouts.")
    default_root = Path.home() / ".halo_verifier_runs" / "splits_v3"
    ap.add_argument(
        "--rollouts",
        type=Path,
        default=default_root / "rollouts" / "self_gptoss20b_v3_pre_plus_diff_k4_graded.jsonl",
    )
    ap.add_argument(
        "--prompts",
        type=Path,
        default=default_root / "train_prompts_pre_plus_diff.jsonl",
    )
    ap.add_argument(
        "--tasks",
        type=Path,
        default=default_root / "train_tasks.jsonl",
    )
    ap.add_argument(
        "--val-tasks",
        type=Path,
        default=default_root / "val_tasks.jsonl",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=default_root / "dpo_self_b1",
    )
    ap.add_argument("--max-length", type=int, default=24576)
    ap.add_argument("--oh-max-pairs", type=int, default=2)
    ap.add_argument("--target-broken-share", type=float, default=0.52)
    ap.add_argument("--max-trunc-share", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    summary = build_dataset(
        rollouts_path=args.rollouts,
        prompts_path=args.prompts,
        tasks_path=args.tasks,
        val_tasks_path=args.val_tasks,
        out_dir=args.out_dir,
        max_length=args.max_length,
        oh_max_pairs_per_prompt=args.oh_max_pairs,
        target_broken_share=args.target_broken_share,
        max_trunc_malformed_share=args.max_trunc_share,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

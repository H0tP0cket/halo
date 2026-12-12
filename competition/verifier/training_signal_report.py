r"""Read-only binary Offline GRPO signal report for L4 and C1. Prints JSON on stdout.

From the archive's splits_v4 directory, set REPORT to this script's absolute path.
    A=l4_7/arm_a_rl2
    python "$REPORT" --dataset "$A/datasets/l4_1_binary_grpo.jsonl" --source "$A/graded.jsonl" "$A/regrade.jsonl"
    python "$REPORT" --dataset l4_1/datasets/l4_1_binary_grpo.jsonl --source l4_1/train_core_{graded,regrade}.jsonl
    python "$REPORT" --dataset c1_v43/datasets/c1_v43_brk3to1_binary_grpo.jsonl \
        --source l4_1/train_core_{graded,regrade}.jsonl --source c1_v43/v43_base_{graded,regrade}.jsonl
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

if __package__:
    from . import hf_train_halo
    from .harness.preflight import compute_halo_advantages
else:
    import hf_train_halo
    from harness.preflight import compute_halo_advantages

Row = dict[str, Any]


def _rows(path: Path) -> Iterator[Row]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _source(raw: str) -> str:
    name = raw.lower().replace("_", "-")
    if "openhands" in name:
        return "OH"
    if "swe-agent" in name:
        return "SWE"
    if "nvidia" in name:
        return "NVIDIA"
    return raw or "unknown"


def _completion_key(row: Row) -> tuple[str, str]:
    """Recover the stripped, re-fenced answer saved by both binary dataset builders."""
    code = (row.get("extracted_code") or "").strip()
    final = (row.get("content") or "").strip()
    if code:
        final = code if code == "PASS" else f"```python\n{code}\n```"
    return (row.get("reasoning_content") or "").strip(), final


def _key(row: Row) -> tuple[int, int]:
    return int(row["prompt_idx"]), int(row["sample_idx"])


def _join(groups: list[Row], sources: list[tuple[Path, Path]]) -> Row:
    """Attach telemetry only on unambiguous completion matches. Never reassign rewards."""
    selected = {int(g["prompt_idx"]): g for g in groups}
    if not groups or len(selected) != len(groups):
        raise ValueError("Empty dataset or duplicate prompt_idx")
    excluded = Counter()
    seen = set()
    for graded, replay in sources:
        checks = {}
        for check in _rows(replay):
            key = _key(check)
            if key in checks:
                raise ValueError(f"Duplicate replay {key} in {replay}")
            checks[key] = check
        for row in _rows(graded):
            key = _key(row)
            if key in seen:
                raise ValueError(f"Duplicate grade {key} in {graded}")
            seen.add(key)
            check = checks.pop(key, None)
            if check and any(check[k] != row[k] for k in ("instance_id", "candidate_is_clean", "tier")):
                raise ValueError(f"Replay identity mismatch for {key}")
            group = selected.get(key[0])
            if group is None:
                excluded[row["tier"]] += 1
                continue
            if (group["task_id"], group["candidate_is_clean"], group["repo"].lower()) != (
                row["instance_id"],
                row["candidate_is_clean"],
                row["repo"].lower(),
            ):
                raise ValueError(f"Grade identity mismatch for {key}")
            for field in ("candidate_source", "candidate_patch_sha256", "pack_sha256", "model"):
                if group.setdefault(field, row[field]) != row[field]:
                    raise ValueError(f"Inconsistent {field} for {key}")
            group.setdefault("samples", defaultdict(list))[_completion_key(row)].append((row, check))
        if checks:
            raise ValueError(f"Replay without grade {next(iter(checks))} in {replay}")

    for group in groups:
        idx = group["prompt_idx"]
        samples = group.pop("samples", {})
        group["telemetry"] = []
        if len(group["rewards"]) < 2 or not set(group["rewards"]) <= {-1, 1}:
            raise ValueError(f"Expected binary +/-1 group of at least two completions at {idx}")
        for messages, tier, _ in zip(group["completions"], group["tiers"], group["rewards"], strict=True):
            (msg,) = messages
            candidates = samples.get((msg["thinking"], msg["content"]), [])
            allowed = ("CATCH", "REPRO") if tier == "BRITTLE_CLEAN_SIBLING_FAIL" else (tier,)
            hits = [x for x in candidates if x[0]["tier"] in allowed]
            if len(hits) != 1:
                raise ValueError(f"Expected one matching grade for prompt {idx}, tier {tier}, got {len(hits)}")
            samples[(msg["thinking"], msg["content"])].remove(hits[0])
            group["telemetry"].append(hits[0])
        excluded.update(row["tier"] for remaining in samples.values() for row, _ in remaining)
    return {"graded": len(seen), "excluded_by_original_tier": excluded}


def _summarize(groups: list[Row]) -> Row:
    counts = Counter()
    negative = Counter()
    coverage = Counter()
    tokens = Counter()
    for g in groups:
        side = "clean" if g["candidate_is_clean"] else "broken"
        counts[side] += 1
        rewards = g["rewards"]
        mixed = len(set(rewards)) > 1
        counts["mixed"] += int(mixed)
        counts["catch_vs_valid_miss"] += int(mixed and side == "broken" and {"CATCH", "REPRO"} <= set(g["tiers"]))
        counts["tied_or_empty_without_cuts"] += int(
            len({v for v, t in zip(rewards, g["tiers"], strict=True) if t != "TRUNCATED"}) < 2
        )
        adv = compute_halo_advantages(rewards, "z_norm")
        triple = False
        for value, tier, reward, (row, check) in zip(adv, g["tiers"], rewards, g["telemetry"], strict=True):
            counts["completions"] += 1
            counts["truncated"] += int(tier == "TRUNCATED")
            if value < 0:
                negative[f"{side}/{tier}"] += -value / len(adv)
            if row.get("output_tokens") is not None:
                tokens["positive" if reward > 0 else "negative"] += row["output_tokens"]
            else:
                tokens["missing_rows"] += 1
            triple |= all(row.get(f"{k}_outcome") == "FAIL" for k in ("base", "gold", "cand"))
            if row.get("raw_text_len") is not None:
                saved = len(row.get("reasoning_content") or "") + len(row.get("content") or "")
                counts["raw_gap_over_1000_chars"] += int(row["raw_text_len"] - saved > 1000)
            if reward > 0:
                outcomes = (check or {}).get("outcomes") or {}
                primary = outcomes.get("clean" if side == "clean" else "buggy")
                coverage[f"primary_{primary or 'missing'}"] += 1
                panel = list((check or {}).get("pool_outcomes") or [])
                if side == "broken" and outcomes.get("clean"):
                    panel.append(outcomes["clean"])
                if not panel:
                    status = "untested" if outcomes else "unknown"
                elif "FAIL" in panel:
                    status = "fail"
                else:
                    status = "pass" if all(v == "PASS" for v in panel) else "error"
                coverage[f"independent_clean_{status}"] += 1
        counts["clean_win_vs_triple_fail"] += int(side == "clean" and mixed and triple and "REPRO" in g["tiers"])
    total = sum(negative.values())
    return {
        "groups": len(groups),
        "repos": len({g["repo"].lower() for g in groups}),
        "tasks": len({g["task_id"] for g in groups}),
        **counts,
        "negative_coefficient": total,
        "negative_share_pct": {k: round(100 * v / total, 2) for k, v in negative.items()},
        "winner_replay": coverage,
        "generated_token_proxy": tokens,
    }


def build_report(dataset: Path, sources: list[tuple[Path, Path]], seed: int = 42, eval_frac: float = 0.05) -> Row:
    """Measure the saved groups and reproduce the launcher's repository split."""
    if not 0 <= eval_frac < 1:
        raise ValueError("eval_frac must be in [0, 1)")
    groups = list(_rows(dataset))
    audit = _join(groups, sources)
    with contextlib.redirect_stdout(sys.stderr):
        train, held = hf_train_halo._repo_disjoint_split(groups, seed=seed, eval_frac=eval_frac)
    report = {
        "seed": seed,
        "eval_frac": eval_frac,
        "archive": audit,
        "notes": [
            "Negative share uses abs(z_norm advantage) / group size before token weighting, KL and clipping.",
            "Generated token counts approximate supervision. Exact collator masks and supervised counts unavailable.",
            "Exclusions count original grades outside the saved dataset, including entire dropped prompts.",
            "Independent clean coverage excludes the shown candidate on clean prompts.",
        ],
    }
    for name, rows in (("saved", groups), ("train", train), ("internal_eval", held)):
        by_source = defaultdict(list)
        for g in rows:
            by_source[_source(g["candidate_source"])].append(g)
        report[name] = {**_summarize(rows), "by_source": {k: _summarize(v) for k, v in by_source.items()}}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--source", action="append", nargs=2, type=Path, required=True, metavar=("GRADED", "REGRADE"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-frac", type=float, default=0.05)
    args = parser.parse_args()
    json.dump(build_report(args.dataset, args.source, args.seed, args.eval_frac), sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()

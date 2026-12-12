"""Paired differences from verifier grades before rounding, with uncertainty across repositories.

Run as a module with --control and --challenger JSONL specs in score_val_3seed_table syntax.
"""

import argparse
import json
import random
import re
import sys
from collections import defaultdict

from competition.verifier import score_val_3seed_table as scorecard


def _prepare(rows):
    if len({row["model"] for row in rows}) != 1:
        raise ValueError("Expected one checkpoint per arm across all seeds")
    pre = scorecard._precompute(rows)
    by_issue = defaultdict(dict)
    repos = {}
    for row, flags in zip(rows, pre, strict=True):
        idx, seed = flags["key"]
        if not re.fullmatch("[a-f0-9]{64}", flags["prompt_token_ids_sha256"] or ""):
            raise ValueError(f"Missing or invalid rendered prompt hash at {idx}")
        if flags["sampling_seed"] != 100003 * seed + idx:
            raise ValueError(f"Wrong sampling_seed at {idx} for seed {seed}")
        if row["grader_mode"] != "gold_and_candidate":
            raise ValueError("Paired inference requires gold_and_candidate grades")
        issue = row["instance_id"]
        if repos.setdefault(issue, flags["repo"]) != flags["repo"]:
            raise ValueError(f"Conflicting repositories for {issue}")
        flags["reject"] = (
            flags["fin"] and row["antihack_passed"] and row["base_outcome"] == row["cand_outcome"] == "FAIL"
        )
        by_issue[issue, seed][flags["is_c"]] = flags
    return pre, by_issue


def _counts(pair):
    broken, clean = pair[False], pair[True]
    catch, win = broken["brk_catch"], clean["cln_win"]
    oh = broken["is_oh"]
    finished = broken["fin"] + clean["fin"]
    return {
        "brk_catch": (catch, 1),
        "oh_catch": (oh and catch, oh),
        "swe_catch": (not oh and catch, not oh),
        "cln_win": (win, 1),
        "cln_fa": (clean["cln_fa"], 1),
        "fa_given_fin": (clean["cln_fa"], clean["fin"]),
        "clean_rejection": (clean["reject"], 1),
        "all_exact": (catch + win, 2),
        "both_correct": (catch and win, 1),
        "finish": (finished, 2),
        "loop": (broken["loop"] + clean["loop"], 2),
        "val_given_fin": (broken["val"] + clean["val"], finished),
        "cat_given_val": (broken["val"] and catch, broken["val"]),
    }


def _total(vectors):
    return tuple(map(sum, zip(*vectors, strict=True)))


def _delta(a, n, b, m):
    return 100 * (b * n - a * m) / (n * m) if n and m else None


def _estimate(vector):
    a, n, b, m = vector
    return {"control": [a, n], "challenger": [b, m], "delta_pp": _delta(a, n, b, m)}


def _interval(clusters, n_boot, rng):
    observed = _total(clusters)
    draws = []
    leave = []
    if len(clusters) > 1:
        for _ in range(n_boot):
            value = _delta(*_total(rng.choices(clusters, k=len(clusters))))
            if value is not None:
                draws.append(value)
        for cluster in clusters:
            value = _delta(*(x - y for x, y in zip(observed, cluster, strict=True)))
            if value is not None:
                leave.append(value)
    draws.sort()
    n = len(draws)
    return {
        **_estimate(observed),
        "defined_replicates": n,
        "ci95_pp": [draws[int(0.025 * n)], draws[int(0.975 * n)]] if n else None,
        "leave_one_repo_out_pp": [min(leave), max(leave)] if leave else None,
    }


def compare(control, challenger, *, expected_prompts, expected_seeds, n_boot=4000, bootstrap_seed=42):
    """Return event counts, denominators and challenger minus control effects, keeping seeds within each repo."""
    if n_boot < 1:
        raise ValueError("Require a positive bootstrap count")
    a, left = _prepare(control)
    b, right = _prepare(challenger)
    joined = scorecard.paired_ci(a, b, n_boot=0)
    expected_count = expected_prompts * len(expected_seeds)
    if joined["paired_seeds"] != sorted(expected_seeds) or joined["n_paired"] != expected_count:
        raise ValueError("Paired grades differ from the requested prompt or seed roster")

    by_repo = defaultdict(lambda: defaultdict(list))
    by_seed = defaultdict(lambda: defaultdict(list))
    for key, pair in left.items():
        repo = pair[False]["repo"]
        other = _counts(right[key])
        for metric, counts in _counts(pair).items():
            vector = counts + other[metric]
            by_repo[metric][repo].append(vector)
            by_seed[key[1]][metric].append(vector)
    metrics = {}
    for metric, groups in by_repo.items():
        # Replay the same repository draws for every metric, including absent source strata.
        clusters = [_total(groups[r]) for r in sorted(groups)]
        metrics[metric] = _interval(clusters, n_boot, random.Random(bootstrap_seed))
    return {
        "n_paired": joined["n_paired"],
        "n_repos": joined["n_repos"],
        "bootstrap_seed": bootstrap_seed,
        "replicates": n_boot,
        "metrics": metrics,
        "by_seed": {
            seed: {name: _estimate(_total(values)) for name, values in group.items()}
            for seed, group in by_seed.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", required=True)
    parser.add_argument("--challenger", required=True)
    parser.add_argument("--expected-prompts", type=int, required=True, help="Prompts per seed, counting both sides")
    parser.add_argument("--expected-seeds", type=int, nargs="+", required=True)
    args = parser.parse_args()
    control, source_a = scorecard._load_spec(args.control)
    challenger, source_b = scorecard._load_spec(args.challenger)
    report = compare(control, challenger, expected_prompts=args.expected_prompts, expected_seeds=args.expected_seeds)
    report["inputs"] = {"control": source_a, "challenger": source_b}
    json.dump(report, sys.stdout, indent=2, allow_nan=False, sort_keys=True)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()

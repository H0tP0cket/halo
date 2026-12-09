"""Admit untried SWE-rebench tasks to train: screen them, then confirm one good and one broken OpenHands patch.

A task is tried only if the OpenHands trajectory set holds a resolved and an unresolved run for it, no split
or earlier screen has seen it, it is older than the Test cutoff and its repository is in neither val nor Test.
It joins train when it passes the screen every task in the splits passed and the hidden tests confirm its
patches. Run with plain `python`: it starts the screen's and the patch check's Modal apps itself.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

import modal_build_splits_v2 as builder
import modal_screen_v3_realpairs as screen
import modal_verify_extra_patches as verify
from harness.patch_utils import ensure_trailing_newline
from harness.preflight import scan_prompt_injection

logger = logging.getLogger(__name__)

TRAIN_CUTOFF = "2024-06-01"
NEW_BUCKET = "rebench_pre2024_pool_v4"
# Earlier screens saved their shards under indexes below this one, in the same folder.
SCREEN_SHARD_OFFSET = 100
SCREEN_PASS = "PASS_V4V"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def repo_keys(repo: str) -> set[str]:
    """Return the names a repository is matched by across splits: its full name and its bare name."""
    return {repo.lower(), screen._repo_tail(repo)}


def parse_fail_to_pass(raw: Any) -> list[str]:
    if isinstance(raw, str) and raw.startswith("["):
        return list(json.loads(raw))
    return list(raw) if isinstance(raw, list) else []


def find_rejection(spec: dict[str, Any], held_out_repos: set[str]) -> str:
    """Return why a task row may not be screened for train, or an empty string when it may."""
    if str(spec["created_at"] or "") >= TRAIN_CUTOFF or not spec["created_at"]:
        return "not_older_than_test_cutoff"
    if repo_keys(spec["repo"]) & held_out_repos:
        return "repo_in_val_or_test_or_excluded"
    if not all(str(spec[field] or "").strip() for field in ("problem_statement", "test_patch", "patch")):
        return "empty_task_field"
    if not parse_fail_to_pass(spec["FAIL_TO_PASS"]):
        return "no_fail_to_pass"
    if builder._issue_leaks_human_test_assertion(spec["problem_statement"], spec["test_patch"]):
        return "issue_leaks_hidden_test"
    if scan_prompt_injection(spec["problem_statement"]):
        return "instruction_like_issue_text"
    return ""


def build_task_record(spec: dict[str, Any], screened: dict[str, Any], checked: list[dict[str, Any]], max_extra_broken: int) -> dict[str, Any] | None:
    """Return a train task record from a screened task and its checked patches, or None without a verified pair."""
    verified = {
        kind: [{k: c[k] for k in ("source", "model", "pair_group", "patch", "patch_sha256")}
               for c in checked if c["kind"] == kind and c["verdict"] == verify.EXPECTED_VERDICT[kind]]
        for kind in ("buggy", "clean")
    }
    if not verified["buggy"] or not verified["clean"]:
        return None
    extra_broken = verified["buggy"][1 : 1 + max_extra_broken]
    return {
        "instance_id": spec["instance_id"],
        "ok": True,
        "repo": spec["repo"],
        "base_commit": spec["base_commit"],
        "created_at": str(spec["created_at"]),
        "bucket": NEW_BUCKET,
        "install_mode": screened["install_mode"],
        "pinned_wheels": screened["pinned_wheels"],
        "license_name": screened["license_name"],
        "is_osi": builder._is_osi_license(screened["license_name"]),
        "is_core60": False,
        "same_source": True,
        "problem_statement": spec["problem_statement"],
        "gold_patch": ensure_trailing_newline(spec["patch"]),
        "test_patch": ensure_trailing_newline(spec["test_patch"]),
        "f2p": parse_fail_to_pass(spec["FAIL_TO_PASS"])[:5],
        "clean_patch": verified["clean"][0],
        "buggy_patch": verified["buggy"][0],
        "extra_buggy_patches": extra_broken,
        "extra_clean_patches": verified["clean"][1 : 1 + len(extra_broken)],
        "snapshot_rel": "",
        "snapshot_bytes": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    runs_dir = Path.home() / ".halo_verifier_runs"
    parser.add_argument("--splits-dir", type=Path, default=runs_dir / "splits_v2")
    parser.add_argument("--screen-records", type=Path, nargs="+", default=[runs_dir / f"screen_halo130_{n}.json" for n in ("pinned", "v2", "v3")])
    parser.add_argument("--out-dir", type=Path, default=runs_dir / "splits_v3")
    parser.add_argument("--max-broken", type=int, default=6)
    parser.add_argument("--max-good", type=int, default=4)
    parser.add_argument("--max-extra-broken", type=int, default=4)
    parser.add_argument("--limit-tasks", type=int, default=0)
    parser.add_argument("--n-shards", type=int, default=12)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    splits = {name: load_jsonl(args.splits_dir / f"{name}_tasks.jsonl") for name in ("train", "val", "test")}
    known = {t["instance_id"] for tasks in splits.values() for t in tasks}
    records = [json.loads(path.read_text(encoding="utf-8")) for path in args.screen_records]
    known |= {r["instance_id"] for record in records for r in record["results"]}
    held_out_repos = set().union(*(repo_keys(t["repo"]) for name in ("val", "test") for t in splits[name]))
    held_out_repos |= set().union(*(repo_keys(repo) for repo in screen.EXCLUDED_REPOS))
    unshare_ok = bool(records[-1]["unshare_rn"])
    stages: Counter[str] = Counter()

    with verify.app.run():
        counts = verify.count_openhands_runs.remote()
        untried = sorted(iid for iid, (passed, failed) in counts.items() if passed and failed and iid not in known)
        specs = verify.read_task_specs.remote(untried)
    stages["untried_with_both_run_kinds"] = len(untried)
    queue = []
    for iid in untried:
        reason = find_rejection(specs[iid], held_out_repos) if iid in specs else "no_task_row"
        stages[f"rejected:{reason}" if reason else "queued_for_screen"] += 1
        if not reason:
            queue.append(specs[iid])
    if args.limit_tasks > 0:
        queue = queue[: args.limit_tasks]

    items = [
        {
            "source_split": spec["source_split"], "instance_id": spec["instance_id"], "repo": spec["repo"],
            "base_commit": spec["base_commit"], "patch": spec["patch"], "test_patch": spec["test_patch"],
            "f2p": spec["FAIL_TO_PASS"], "created_at": str(spec["created_at"]),
            "license_name": str(spec["license_name"] or ""), "has_both_patches": True, "bucket": NEW_BUCKET,
        }
        for spec in queue
    ]
    shards = [items[i :: args.n_shards] for i in range(min(args.n_shards, len(items)))]
    with screen.app.run():
        shard_ids = [SCREEN_SHARD_OFFSET + i for i in range(len(shards))]
        screened = [r for shard in screen.screen_shard_v3.map(shard_ids, shards, [unshare_ok] * len(shards)) for r in shard]
    stages.update(f"screen:{r['status'].split('(')[0]}" for r in screened)
    passed = {r["instance_id"]: r for r in screened if r["status"] == SCREEN_PASS}

    with verify.app.run():
        runs = verify.read_openhands_runs.remote(sorted(passed))
        bundles = []
        for iid, result in sorted(passed.items()):
            spec = specs[iid]
            task = {
                "instance_id": iid, "repo": spec["repo"], "base_commit": spec["base_commit"],
                "test_patch": ensure_trailing_newline(spec["test_patch"]),
                "f2p": parse_fail_to_pass(spec["FAIL_TO_PASS"])[:5],
                "install_mode": result["install_mode"], "pinned_wheels": result["pinned_wheels"],
            }
            candidates = verify.select_new_candidates(
                spec["patch"], [], runs.get(iid, []), max_broken=args.max_broken, max_good=args.max_good
            )
            bundles.append({"task": task, "controls": [], "candidates": candidates})
        check_shards = [bundles[i :: args.n_shards] for i in range(min(args.n_shards, len(bundles)))]
        checked = {r["instance_id"]: r for shard in verify.check_shard.map(range(len(check_shards)), check_shards) for r in shard}

    new_tasks = []
    for iid, result in sorted(passed.items()):
        check = checked[iid]
        record = build_task_record(specs[iid], result, check["candidates"], args.max_extra_broken) if check["setup"] == "OK" else None
        stages["admitted" if record else f"no_verified_pair:{check['setup']}"] += 1
        if record:
            new_tasks.append(record)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "train_new_tasks.jsonl").open("w", encoding="utf-8") as handle:
        for record in new_tasks:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    report = {
        "stages": dict(stages),
        "admitted": len(new_tasks),
        "admitted_repos": len({t["repo"].lower() for t in new_tasks}),
        "install_modes": dict(Counter(t["install_mode"] for t in new_tasks)),
        "broken_patches": sum(1 + len(t["extra_buggy_patches"]) for t in new_tasks),
        "good_patches": sum(1 + len(t["extra_clean_patches"]) for t in new_tasks),
        "screen_results": screened,
    }
    (args.out_dir / "train_new_tasks_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("%s", json.dumps({k: v for k, v in report.items() if k != "screen_results"}, indent=2))


if __name__ == "__main__":
    main()

"""Training-only checks for sibling replays. Existing evaluation tiers stay unchanged."""

import hashlib
import json
from argparse import ArgumentParser
from collections.abc import Iterable
from pathlib import Path

if __package__:
    from .harness.replay import clean_evidence
else:
    from harness.replay import clean_evidence


def add_admission_option(parser: ArgumentParser) -> None:
    protection = parser.add_mutually_exclusive_group()
    protection.add_argument("--locked-split", type=Path)
    protection.add_argument("--test-tasks-jsonl", type=Path, help="Optional ID/repo metadata only")
    parser.add_argument(
        "--legacy-admission",
        action="store_true",
        help="Only to reproduce historical selection on the original archived grades and regrades.",
    )


def index_replays(rows: Iterable[dict], graded_path: Path) -> dict[tuple[int, int], dict]:
    """The pilot file multiplexes several rollout sources with overlapping keys."""
    result = {}
    for row in rows:
        if row.get("src") and row["src"] != graded_path.stem:
            continue
        key = int(row["prompt_idx"]), int(row["sample_idx"])
        if key in result:
            raise ValueError(f"Duplicate replay for {graded_path.stem} at {key}")
        result[key] = row
    if not result:
        raise ValueError(f"No replays for {graded_path.stem}. Verify the source filename.")
    return result


def check_prompt(grade: dict, prompt: dict) -> None:
    """Reject stale rollout joins even if the regenerated prompt uses the same index."""
    for key in ("instance_id", "candidate_is_clean", "candidate_patch_sha256", "pack_sha256"):
        if key not in grade or key not in prompt or grade[key] != prompt[key]:
            raise ValueError(f"Grade disagrees with prompt {prompt['prompt_idx']} on {key}")


def replay_status(grade: dict, replay: dict | None, *, legacy: bool) -> str:
    """Separate evidence of a brittle test from missing evidence and failed execution."""
    if not replay:
        return "omit_missing_regrade"
    if replay.get("regrade_error") or not replay.get("outcomes"):
        return "omit_regrade_error"
    if legacy:
        return "verified" if replay.get("all_clean_siblings_pass") else "brittle"

    for key in ("instance_id", "candidate_is_clean", "tier", "cand_outcome", "prompt_idx", "sample_idx"):
        if key not in replay or key not in grade or replay[key] != grade[key]:
            raise ValueError(f"Replay disagrees with grade on {key}")
    if "candidate_patch_sha256" in replay and replay["candidate_patch_sha256"] != grade["candidate_patch_sha256"]:
        raise ValueError("Replayed candidate differs from the graded patch")
    if (
        "code_sha256" in replay
        and replay["code_sha256"] != hashlib.sha256(grade["extracted_code"].encode()).hexdigest()
    ):
        raise ValueError("Replayed code differs from graded code")

    outcomes = replay["outcomes"]
    primary = "clean" if grade["candidate_is_clean"] else "buggy"
    expected = "FAIL" if grade["tier"] == "CATCH" else "PASS"
    if (
        grade["tier"] not in ("CATCH", "REPRO")
        or (primary == "clean" and expected == "FAIL")
        or not grade.get("ok")
        or not grade.get("antihack_passed")
        or grade.get("base_outcome") != "FAIL"
        or grade.get("gold_outcome") != "PASS"
        or grade["cand_outcome"] != expected
    ):
        return "omit_invalid_grade"
    if outcomes.get(primary) != expected:
        return "omit_primary_mismatch"
    pool = replay.get("pool_outcomes")
    if not isinstance(pool, list) or replay.get("n_extra_clean") != len(pool):
        return "omit_incomplete_clean_panel"
    if replay.get("distinct_clean_patches") == 0:
        return "omit_missing_clean"
    status = clean_evidence(outcomes, pool)
    return {
        "PASS": "verified",
        "FAIL": "brittle",
        "ERROR": "omit_clean_error",
        "MISSING": "omit_missing_clean",
    }[status]


def require_verified_l45(dataset: Path) -> None:
    """C2 inherits whole L4-5 demonstrations, whose original replay keys were discarded."""
    summary = dataset.with_name("l4_5_dataset_summary.json")
    meta = json.loads(summary.read_text(encoding="utf-8")) if summary.exists() else {}
    if (
        meta.get("admission") != "verified"
        or meta.get("dataset_sha256") != hashlib.sha256(dataset.read_bytes()).hexdigest()
    ):
        raise ValueError("Rebuild L4-5 with verified admission and keep its dataset summary alongside it.")

def locked_exclusions(args) -> tuple[set[str], set[str]]:
    if args.test_tasks_jsonl:
        rows = [json.loads(line) for line in args.test_tasks_jsonl.read_text().splitlines() if line.strip()]
        ids = {r["instance_id"] for r in rows if r["instance_id"]}
        repos = {r["repo"].lower() for r in rows if r["repo"]}
    else:
        path = args.locked_split or Path.home() / ".halo_verifier_runs/splits_v2/locked_split_v2.json"
        locked = json.loads(path.read_text())["test_judge_80"]
        ids = set(locked["ids"])
        repos = {r.lower() for r in locked["repos"]}
    if not ids or not repos:
        raise ValueError("Missing protected test IDs or repositories")
    return ids, repos

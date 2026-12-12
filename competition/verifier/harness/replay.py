"""Replay training winners against all available sibling patches."""

from __future__ import annotations

import hashlib
from typing import Any

from .env_provisioner import ProvisionedTaskEnv, ProvisionedVariant
from .grader import Outcome, RunResult, VerifierGrader
from .patch_utils import strip_test_hunks


def clean_evidence(outcomes: dict[str, str], pool_outcomes: list[str]) -> str:
    """Distinguish absent and inconclusive panels from observed clean passes and failures."""
    checks = list(pool_outcomes)
    if outcomes.get("clean"):
        checks.append(outcomes["clean"])
    if not checks:
        return "MISSING"
    if "FAIL" in checks:
        return "FAIL"
    return "PASS" if all(c == "PASS" for c in checks) else "ERROR"


def replay_winner(
    grader: VerifierGrader, env: ProvisionedTaskEnv, task: dict[str, Any], winner: dict[str, Any]
) -> dict[str, Any]:
    """Run each sibling once and repeat unresolved execution errors once with a fresh cache."""
    code = winner["extracted_code"]
    sha = hashlib.sha256(code.encode()).hexdigest()
    row = {k: v for k, v in winner.items() if k != "extracted_code"}
    own = "clean" if winner["candidate_is_clean"] else "buggy"
    patch = (task.get(f"{own}_patch") or {}).get("patch")
    expected = winner.get("candidate_patch_sha256")
    if expected and (patch is None or hashlib.sha256(patch.encode()).hexdigest() != expected):
        return {**row, "outcomes": {}, "regrade_error": "shown patch differs from primary replay patch"}
    if winner.get("code_sha256", sha) != sha:
        return {**row, "outcomes": {}, "regrade_error": "replay code hash mismatch"}

    attempts: dict[str, list[dict[str, Any]]] = {}

    def execute(slot: str, variant: ProvisionedVariant | None) -> str:
        if variant is None:
            return ""
        worker = grader
        for attempt in range(2):
            try:
                result, cached = worker._run_test_code_on_variant(
                    env=env, variant=variant, test_code=code, test_sha=sha
                )
            except OSError as exc:
                result = RunResult(Outcome.ERROR, f"{type(exc).__name__}: {str(exc)[:200]}", -1, 0, 0, 1, 0, 0.0)
                cached = False
            if attempt or result.outcome == Outcome.ERROR:
                attempts.setdefault(slot, []).append(
                    {"outcome": result.outcome.value, "reason": result.reason, "cached": cached}
                )
            # The harness already reruns timeouts and checks for flakiness. Never retry away those verdicts.
            if (
                attempt
                or result.outcome != Outcome.ERROR
                or result.reason.startswith(("confirmed_timeout", "flaky:", "patch_apply_failed:"))
            ):
                break
            worker = VerifierGrader(
                provisioner=grader.provisioner,
                timeout_sec=grader.timeout_sec,
                check_flaky=grader.check_flaky,
                block_network=grader.block_network,
            )
        return result.outcome.value

    outcomes = {"buggy": execute("buggy", env.candidate), "clean": execute("clean", env.clean_candidate)}
    others = [execute(f"other_buggy[{i}]", v) for i, v in enumerate(env.other_buggy)]
    pool = [execute(f"pool[{i}]", v) for i, v in enumerate(env.pool)]
    outcomes.update(extra_buggy=others[0] if others else "", extra_clean=pool[0] if pool else "")
    evidence = clean_evidence(outcomes, pool)
    # A second run of the maintainer's own patch is not evidence of portability.
    if "gold_patch" in task:
        clean = ([task["clean_patch"]] if task.get("clean_patch") else []) + (task.get("extra_clean_patches") or [])
        gold = strip_test_hunks(task["gold_patch"])[0].strip()
        distinct = {strip_test_hunks(p["patch"])[0].strip() for p in clean} - {gold, ""}
        row["distinct_clean_patches"] = len(distinct)
        if len(pool) != len(task.get("extra_clean_patches") or []) or bool(outcomes["clean"]) != bool(
            task.get("clean_patch")
        ):
            row["regrade_error"] = "incomplete provisioned clean panel"
    killed = others.count("FAIL")
    row.update(
        outcomes=outcomes,
        other_buggy_outcomes=others,
        pool_outcomes=pool,
        n_other_buggy=len(others),
        n_other_buggy_killed=killed,
        other_buggy_kill_rate=killed / len(others) if others else None,
        n_extra_clean=len(pool),
        clean_evidence=evidence,
        all_clean_siblings_pass=evidence == "PASS",
        replay_error_attempts=attempts,
    )
    if outcomes[own] not in ("PASS", "FAIL") or evidence == "ERROR":
        row["regrade_error"] = "unresolved primary or clean replay"
    return row

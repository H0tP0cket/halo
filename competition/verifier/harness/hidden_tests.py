"""Runs a task's hidden fail-to-pass tests on a candidate patch: the check that labels a patch good or broken.

It repeats, step for step, the check the split builder used to admit each task's patches, so a patch judged
here carries the same meaning as the ones already in the splits.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from .base_tree import apply_patch, fetch_base_tree

HIDDEN_TEST_TIMEOUT_SEC = 25
MAX_HIDDEN_TESTS = 3

# The patch's verdict on the hidden tests. UNCLEAR: the run ended with neither a clean pass nor a failed test.
VERDICT_PASS = "PASS"
VERDICT_FAIL = "FAIL"
VERDICT_APPLY_FAIL = "APPLY_FAIL"
VERDICT_TIMEOUT = "TIMEOUT"
VERDICT_UNCLEAR = "UNCLEAR"

_SECRET_ENV_PARTS = ("KEY", "TOKEN", "SECRET", "PASS", "AWS_", "MODAL_", "HF_", "CREDENTIAL", "AUTH")
_DROPPED_ENV_NAMES = frozenset({"PYTHONPATH", "PYTHONSTARTUP", "PYTHONHOME", "GIT_DIR", "GIT_WORK_TREE"})
_SOURCE_SUBDIRS = ("src", "lib", "python")


class HiddenTestSetupError(RuntimeError):
    """The task's repository could not be made ready; `reason` names the step that failed."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class HiddenTestRun:
    verdict: str
    returncode: int | None = None
    failed: int = 0
    errors: int = 0
    executed: int = 0


@dataclass(frozen=True)
class HiddenTestBench:
    """A task's repository at its base commit with the hidden tests applied."""

    root: Path
    tests_dir: Path
    wheel_dir: Path | None
    targets: tuple[str, ...]
    pytest_prefix: tuple[str, ...]


def _count_junit_cases(xml_path: Path) -> tuple[int, int, int]:
    """Return (failed, errors, executed) from a junit file; all zero when it is missing or unreadable."""
    if not xml_path.is_file():
        return 0, 0, 0
    try:
        cases = list(ET.parse(xml_path).getroot().iter("testcase"))
    except ET.ParseError:
        return 0, 0, 0
    failed = errors = skipped = 0
    for case in cases:
        if case.find("error") is not None:
            errors += 1
        elif case.find("failure") is not None:
            failed += 1
        elif case.find("skipped") is not None:
            skipped += 1
    return failed, errors, len(cases) - skipped


def _pytest_env(bench: HiddenTestBench, workdir: Path) -> dict[str, str]:
    python_path = [str(workdir)]
    for sub in _SOURCE_SUBDIRS:
        if (workdir / sub).is_dir():
            python_path.insert(0, str(workdir / sub))
    if bench.wheel_dir is not None:
        python_path.append(str(bench.wheel_dir))
    env = {
        name: value
        for name, value in os.environ.items()
        if not any(part in name.upper() for part in _SECRET_ENV_PARTS) and name.upper() not in _DROPPED_ENV_NAMES
    }
    env.update(
        PYTHONPATH=":".join(python_path), PYTHONDONTWRITEBYTECODE="1", HOME=str(bench.root), TMPDIR=str(bench.root)
    )
    return env


def build_hidden_test_bench(
    *,
    repo: str,
    base_commit: str,
    test_patch: str,
    fail_to_pass: list[str],
    pinned_wheels: list[str],
    root: Path,
    uv_bin: str,
    uv_cache_dir: Path,
    pytest_prefix: tuple[str, ...] = (),
) -> HiddenTestBench:
    """Fetch `repo` at `base_commit` from GitHub into `root`, install `pinned_wheels` and apply the hidden tests.

    Raises HiddenTestSetupError with reason FETCH_FAIL, WHEEL_INSTALL_FAIL or TP_APPLY_FAIL.
    """
    tests_dir = root / "base_with_tests"
    if not fetch_base_tree(repo, base_commit, tests_dir):
        raise HiddenTestSetupError("FETCH_FAIL")

    wheel_dir: Path | None = None
    if pinned_wheels:
        wheel_dir = root / "_wheels"
        wheel_dir.mkdir()
        installed = subprocess.run(
            [
                uv_bin, "pip", "install", "--only-binary=:all:", "--no-build-isolation",
                "--cache-dir", str(uv_cache_dir), "--target", str(wheel_dir), *pinned_wheels,
            ],
            capture_output=True, text=True, timeout=45,
        )
        if installed.returncode != 0:
            raise HiddenTestSetupError("WHEEL_INSTALL_FAIL")

    if not apply_patch(test_patch, tests_dir):
        raise HiddenTestSetupError("TP_APPLY_FAIL")
    return HiddenTestBench(
        root=root,
        tests_dir=tests_dir,
        wheel_dir=wheel_dir,
        targets=tuple(fail_to_pass[:MAX_HIDDEN_TESTS]),
        pytest_prefix=pytest_prefix,
    )


def run_hidden_tests(bench: HiddenTestBench, patch: str, tag: str) -> HiddenTestRun:
    """Apply `patch` to a fresh copy of the bench and run the hidden tests on it.

    PASS: every hidden test ran and passed. FAIL: pytest failed with at least one failed or errored test.
    """
    workdir = bench.root / f"cand_{tag}"
    shutil.copytree(bench.tests_dir, workdir, symlinks=True)
    try:
        if not apply_patch(patch, workdir):
            return HiddenTestRun(VERDICT_APPLY_FAIL)
        junit = bench.root / f"junit_{tag}.xml"
        try:
            done = subprocess.run(
                [
                    *bench.pytest_prefix, sys.executable, "-m", "pytest", "-q", "--tb=short",
                    "-p", "no:cacheprovider", "-p", "no:rerunfailures", "-p", "no:shard",
                    "-o", "addopts=", "-o", "junit_family=xunit2", f"--junitxml={junit}", *bench.targets,
                ],
                cwd=workdir, env=_pytest_env(bench, workdir), capture_output=True, text=True,
                timeout=HIDDEN_TEST_TIMEOUT_SEC,
            )
        except subprocess.TimeoutExpired:
            return HiddenTestRun(VERDICT_TIMEOUT)
        failed, errors, executed = _count_junit_cases(junit)
        if done.returncode == 0 and failed == 0 and errors == 0 and executed >= 1:
            verdict = VERDICT_PASS
        elif done.returncode != 0 and (failed > 0 or errors > 0):
            verdict = VERDICT_FAIL
        else:
            verdict = VERDICT_UNCLEAR
        return HiddenTestRun(verdict, done.returncode, failed, errors, executed)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

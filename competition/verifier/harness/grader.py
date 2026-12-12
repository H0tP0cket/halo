"""Module 4: grader.py

Hardened 4-way JUnit-XML Verdict-by-Execution grader:
  - Every pytest invocation runs inside a fresh, disposable, neutral-named sandbox copy
    (`/tmp/halo_exec_sandboxes/<rand>/work`) with source files chmod read-only and ZERO
    sibling variants visible -> closes folder-name exploit, cross-test tampering, and thread races!
  - Uses read-only `halo_junit_plugin.py` to read EXACT exception type & failing phase from JUnit
    XML `<property>` tags -> fixes `DID NOT RAISE <class 'SyntaxError'>` false positives!
  - Gold-first execution + short-circuit; cache keyed by full execution signature
    `(harness_version, python_bin, timeout_sec, check_flaky, base_commit, task_id, variant_role,
    variant_patch_sha256, base_mode, test_sha256)` and NEVER permanently caches transient timeouts!
  - Guaranteed `SIGTERM -> SIGKILL` process-group termination on timeout (even if leader exits early).
  - Exact inference/training alignment on new-function PRs (`cand_res.outcome != O.ERROR` allows
    in-package `ImportError` on `base` at inference!).
  - Strict `patch_applied` + `changed_from_base` verification in `run_known_answer_selftest` using
    a dedicated `clean_candidate` slot (never conflated with `pool`!).
  - Accurate `kill_rate` (`0.0` in `gold_and_candidate` and `base_plus_gold`; never blindly `1.0`
    for `CATCH` without evaluating `other_buggy`!).
"""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import signal
import sqlite3
import subprocess
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Sequence

from . import GRADER_MODES, HARNESS_VERSION, REPRO_SHARPNESS_WEIGHT, REWARD_TABLE
from .ast_antihack import AntihackResult, check_generated_test
from .context_pack import (
    ContextPack,
    ReferenceTokenizer,
    build_base_check_prompt,
    build_repair_prompt,
)
from .env_provisioner import (
    DEFAULT_HALO_PYTHON,
    EnvProvisioner,
    ProvisionedTaskEnv,
    ProvisionedVariant,
    build_sandbox_env,
    cleanup_execution_copy,
    create_isolated_execution_copy,
)
from .patch_utils import collect_repo_top_level_packages

DEFAULT_TEST_TIMEOUT_SEC = 10

_COLLECTION_EXC_RE = re.compile(
    r"^(?:E\s+)?(SyntaxError|IndentationError|TabError|ImportError|ModuleNotFoundError)\b",
    re.M,
)
_NO_MODULE_RE = re.compile(r"No module named ['\"]([A-Za-z0-9_.\-]+)['\"]")
_CANNOT_IMPORT_RE = re.compile(r"cannot import name ['\"][^'\"]+['\"] from ['\"]([A-Za-z0-9_.\-]+)['\"]")


class Outcome(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    ERROR = "ERROR"


O = Outcome


@dataclass(frozen=True)
class RunResult:
    outcome: Outcome
    reason: str
    returncode: int
    executed: int
    failures: int
    errors: int
    skipped: int
    duration_sec: float
    exc_type: str = ""
    traceback_excerpt: str = ""


def format_error_summary(res: RunResult | None, max_chars: int = 450) -> str:
    """Return concise human-readable pytest failure/error excerpt (non-breaking diagnostic field)."""
    if res is None or res.outcome == Outcome.PASS:
        return ""
    raw = str(res.traceback_excerpt or "").strip()
    exc = str(res.exc_type or "").strip()
    if raw:
        # Normalize ephemeral sandbox temp paths for readability
        cleaned = re.sub(r"/tmp/halo_exec_sandboxes/[^/\s]+/work/", "", raw)
        lines = [ln.rstrip() for ln in cleaned.splitlines() if ln.strip()]
        e_lines = [ln.strip() for ln in lines if ln.lstrip().startswith("E   ") or "Error:" in ln or "Exception:" in ln]
        if e_lines:
            body = " | ".join(e_lines[-5:])
        else:
            body = " | ".join(lines[-6:])
        prefix = f"{exc}: " if (exc and not body.startswith(exc)) else ""
        return (prefix + body)[:max_chars]
    if exc:
        return f"{exc} ({res.reason})"[:max_chars]
    return str(res.reason or "")[:max_chars]


@dataclass
class GradeResult:
    task_id: str
    mode: str
    tier: str
    reward: float | None
    kill_rate: float = 0.0
    test_sha256: str = ""
    antihack: AntihackResult | None = None
    gold: RunResult | None = None
    base: RunResult | None = None
    candidate: RunResult | None = None
    pool: list[RunResult] = field(default_factory=list)
    other_buggy: list[RunResult] = field(default_factory=list)
    candidate_is_clean: bool | None = None
    cached_hits: int = 0
    executed_runs: int = 0
    repair_triggered: bool = False


class ExecutionCache:
    """Persistent or in-memory cache keyed by full deterministic execution signature.

    NEVER caches timeout errors permanently (prevents transient host load from poisoning cache).
    """

    def __init__(self, db_path: Path | None = None) -> None:
        self._lock = threading.Lock()
        self._mem: dict[str, RunResult] = {}
        self._db_path = Path(db_path) if db_path else None
        if self._db_path is not None:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock, sqlite3.connect(self._db_path, timeout=30.0) as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS exec_cache_v2 (
                        cache_key TEXT PRIMARY KEY,
                        outcome TEXT NOT NULL,
                        reason TEXT NOT NULL,
                        returncode INTEGER NOT NULL,
                        executed INTEGER NOT NULL,
                        failures INTEGER NOT NULL,
                        errors INTEGER NOT NULL,
                        skipped INTEGER NOT NULL,
                        duration_sec REAL NOT NULL,
                        exc_type TEXT NOT NULL,
                        traceback_excerpt TEXT NOT NULL
                    )
                    """
                )

    @staticmethod
    def make_key(
        *,
        task_id: str,
        base_commit: str,
        variant_role: str,
        variant_patch_sha: str,
        test_sha: str,
        python_bin: str,
        timeout_sec: int,
        check_flaky: bool,
        base_inpkg_mode: bool,
        repo_pkgs_sig: str = "",
    ) -> str:
        raw = (
            f"{HARNESS_VERSION}|{python_bin}|to={timeout_sec}|flaky={int(check_flaky)}|"
            f"{base_commit}|{task_id}|{variant_role}|{variant_patch_sha}|"
            f"inpkg={int(base_inpkg_mode)}|pkgs={repo_pkgs_sig}|{test_sha}"
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, cache_key: str) -> RunResult | None:
        with self._lock:
            if cache_key in self._mem:
                return self._mem[cache_key]
            if self._db_path is None:
                return None
            with sqlite3.connect(self._db_path, timeout=30.0) as conn:
                row = conn.execute(
                    """
                    SELECT outcome, reason, returncode, executed, failures, errors, skipped,
                           duration_sec, exc_type, traceback_excerpt
                    FROM exec_cache_v2 WHERE cache_key=?
                    """,
                    (cache_key,),
                ).fetchone()
            if row is None:
                return None
            res = RunResult(
                outcome=Outcome(row[0]),
                reason=row[1],
                returncode=row[2],
                executed=row[3],
                failures=row[4],
                errors=row[5],
                skipped=row[6],
                duration_sec=row[7],
                exc_type=row[8],
                traceback_excerpt=row[9],
            )
            self._mem[cache_key] = res
            return res

    def put(self, cache_key: str, res: RunResult) -> None:
        # Do NOT cache transient timeouts permanently
        if res.exc_type == "TimeoutExpired":
            return
        with self._lock:
            self._mem[cache_key] = res
            if self._db_path is None:
                return
            with sqlite3.connect(self._db_path, timeout=30.0) as conn:
                conn.execute(
                """
                INSERT OR REPLACE INTO exec_cache_v2
                (cache_key, outcome, reason, returncode, executed, failures, errors, skipped,
                 duration_sec, exc_type, traceback_excerpt)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    res.outcome.value,
                    res.reason,
                    res.returncode,
                    res.executed,
                    res.failures,
                    res.errors,
                    res.skipped,
                    res.duration_sec,
                    res.exc_type,
                    res.traceback_excerpt,
                ),
            )


def _extract_import_error_root(text: str, explicit_module: str = "") -> str:
    if explicit_module:
        return explicit_module.split(".")[0]
    m1 = _NO_MODULE_RE.search(text)
    if m1:
        return m1.group(1).split(".")[0]
    m2 = _CANNOT_IMPORT_RE.search(text)
    if m2:
        return m2.group(1).split(".")[0]
    return ""


def _collect_repo_imported_roots(workdir: Path) -> set[str]:
    """Collect top-level module names imported anywhere inside repo `.py` source files."""
    roots: set[str] = set()
    imp_re = re.compile(r"^\s*(?:from|import)\s+([A-Za-z_][A-Za-z0-9_]*)", re.M)
    for p in workdir.rglob("*.py"):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        if p.name.startswith("test_verifier_"):
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for m in imp_re.finditer(txt):
            roots.add(m.group(1))
    return roots


_TIMEOUT_RECHECK_LOCK = threading.Lock()


def _is_env_caused_error(
    res: RunResult,
    *,
    repo_workdir: Path,
    repo_pkgs: set[str],
    repo_imported_roots: set[str] | None = None,
) -> bool:
    """Distinguish external environment-caused errors (missing third-party repo deps, flaky runs,
    missing JUnit XML) from model-caused errors (confirmed timeouts, hallucinated imports, wrong
    in-repo symbols/submodules, syntax errors).
    """
    reason = res.reason or ""
    if reason.startswith(("flaky:", "no_junit_xml:", "malformed_junit_xml:", "pytest_error_rc=")):
        return True
    if reason.startswith("import_error:"):
        tb = res.traceback_excerpt or ""
        m_no = _NO_MODULE_RE.search(tb)
        if m_no:
            mod_root = m_no.group(1).split(".")[0]
            if mod_root in repo_pkgs:
                return False  # Model guessed a nonexistent submodule inside the repo (e.g. imageio.v3)
            imported = repo_imported_roots if repo_imported_roots is not None else _collect_repo_imported_roots(repo_workdir)
            if mod_root in imported:
                return True  # Missing third-party library genuinely imported by the repo (e.g. boto3, PIL, iso639)
            return False  # Model hallucinated an unrelated package name
        # `cannot import name X from Y` or other ImportError -> model guessed wrong symbol
        return False
    return False


def _read_testcase_props(tc: ET.Element) -> dict[str, str]:
    props: dict[str, str] = {}
    props_el = tc.find("properties")
    if props_el is not None:
        for p in props_el.findall("property"):
            k = p.attrib.get("name", "")
            v = p.attrib.get("value", "")
            if k:
                props[k] = v
    return props


def _parse_junit_outcome(
    *,
    xml_path: Path,
    returncode: int,
    stdout: str,
    stderr: str,
    duration_sec: float,
    allow_base_inpkg_import_fail: bool = False,
    repo_top_packages: set[str] | None = None,
) -> RunResult:
    """Classify pytest execution strictly from JUnit XML + exact plugin-recorded exception type."""
    combined_out = (stdout + "\n" + stderr).strip()
    excerpt = combined_out[-2000:]

    def _classify_exc(exc_name: str, detail_text: str, explicit_mod: str = "") -> tuple[Outcome, str]:
        if exc_name in {"SyntaxError", "IndentationError", "TabError"}:
            return O.ERROR, f"syntax_error:{exc_name}"
        if exc_name in {"ImportError", "ModuleNotFoundError"}:
            if allow_base_inpkg_import_fail and repo_top_packages:
                mod_root = _extract_import_error_root(detail_text, explicit_mod)
                if mod_root and mod_root in repo_top_packages:
                    return O.FAIL, f"base_in_package_import_error:{mod_root}"
            return O.ERROR, f"import_error:{exc_name}"
        return O.FAIL, "call_failure"

    if not xml_path.is_file():
        m_exc = _COLLECTION_EXC_RE.search(combined_out)
        if m_exc:
            outc, rsn = _classify_exc(m_exc.group(1), combined_out)
            return RunResult(outc, rsn, returncode, 0, 1 if outc == O.FAIL else 0, 1 if outc == O.ERROR else 0, 0, duration_sec, m_exc.group(1), excerpt)
        return RunResult(O.ERROR, f"no_junit_xml:rc={returncode}", returncode, 0, 0, 1, 0, duration_sec, "", excerpt)

    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError as exc:
        return RunResult(O.ERROR, f"malformed_junit_xml:{exc}", returncode, 0, 0, 1, 0, duration_sec, "", excerpt)

    cases = list(root.iter("testcase"))
    n_tests = len(cases)
    if n_tests == 0:
        m_exc = _COLLECTION_EXC_RE.search(combined_out)
        if m_exc:
            outc, rsn = _classify_exc(m_exc.group(1), combined_out)
            return RunResult(outc, rsn, returncode, 0, 1 if outc == O.FAIL else 0, 1 if outc == O.ERROR else 0, 0, duration_sec, m_exc.group(1), excerpt)
        return RunResult(O.ERROR, f"zero_collected:rc={returncode}", returncode, 0, 0, 1, 0, duration_sec, "", excerpt)

    n_fail = 0
    n_err = 0
    n_skip = 0
    error_records: list[tuple[str, str, str]] = []  # (exc_type, exc_mod, text)
    failure_records: list[tuple[str, str, str]] = []

    for tc in cases:
        props = _read_testcase_props(tc)
        p_exc = props.get("halo_exc_type", "")
        p_mod = props.get("halo_exc_module", "")
        sk = tc.find("skipped")
        er = tc.find("error")
        fl = tc.find("failure")
        if sk is not None:
            n_skip += 1
        if er is not None:
            n_err += 1
            txt = (er.attrib.get("message", "") + "\n" + (er.text or "")).strip()
            # Collection errors don't fire pytest_runtest_makereport, so check anchored line regex as fallback
            exc_t = p_exc
            if not exc_t:
                m = _COLLECTION_EXC_RE.search(txt) or _COLLECTION_EXC_RE.search(combined_out)
                exc_t = m.group(1) if m else ""
            error_records.append((exc_t, p_mod, txt))
        if fl is not None:
            n_fail += 1
            txt = (fl.attrib.get("message", "") + "\n" + (fl.text or "")).strip()
            # Use EXACT plugin-recorded exception type (NEVER search arbitrary message text for 'SyntaxError'!)
            exc_t = p_exc
            if not exc_t:
                # Fallback ONLY on anchored pytest `E   <ExcType>:` line (excludes `DID NOT RAISE <class 'SyntaxError'>`)
                m = _COLLECTION_EXC_RE.search(txt)
                exc_t = m.group(1) if m else ""
            failure_records.append((exc_t, p_mod, txt))

    executed = n_tests - n_skip
    if n_skip > 0:
        return RunResult(O.ERROR, f"skipped:{n_skip}", returncode, executed, n_fail, n_err, n_skip, duration_sec, "", excerpt)

    if n_err > 0:
        err_blob = "\n".join(x[2] for x in error_records)
        # FIXED (Codex #1b Blocker #3): ONLY allow base conversion when EVERY error is explicitly
        # an in-package ImportError/ModuleNotFoundError (NEVER convert a fixture RuntimeError to O.FAIL!)
        if allow_base_inpkg_import_fail and error_records:
            all_inpkg = True
            last_rsn = ""
            for et, em, etxt in error_records:
                if et not in {"ImportError", "ModuleNotFoundError"}:
                    all_inpkg = False
                    break
                outc, rsn = _classify_exc(et, etxt + "\n" + combined_out, em)
                if outc != O.FAIL or not rsn.startswith("base_in_package_import_error:"):
                    all_inpkg = False
                    break
                last_rsn = rsn
            if all_inpkg:
                return RunResult(O.FAIL, last_rsn, returncode, executed, n_fail, n_err, n_skip, duration_sec, "ImportError", err_blob[-2000:])
        first_et = next((x[0] for x in error_records if x[0]), "")
        if first_et in {"SyntaxError", "IndentationError", "TabError"}:
            return RunResult(O.ERROR, f"syntax_error:{first_et}", returncode, executed, n_fail, n_err, n_skip, duration_sec, first_et, (err_blob or excerpt)[-2000:])
        if first_et in {"ImportError", "ModuleNotFoundError"}:
            return RunResult(O.ERROR, f"import_error:{first_et}", returncode, executed, n_fail, n_err, n_skip, duration_sec, first_et, (err_blob or excerpt)[-2000:])
        return RunResult(O.ERROR, f"setup_or_collection_error:{n_err}", returncode, executed, n_fail, n_err, n_skip, duration_sec, first_et, (err_blob or excerpt)[-2000:])

    if n_fail > 0:
        fail_blob = "\n".join(x[2] for x in failure_records)
        for et, em, ftxt in failure_records:
            if et in {"SyntaxError", "IndentationError", "TabError", "ImportError", "ModuleNotFoundError"}:
                outc, rsn = _classify_exc(et, ftxt, em)
                if outc == O.ERROR:
                    return RunResult(O.ERROR, rsn, returncode, executed, n_fail, n_err, n_skip, duration_sec, et, fail_blob[-2000:])
        if returncode in (2, 3, 4, 5):
            return RunResult(O.ERROR, f"pytest_error_rc={returncode}", returncode, executed, n_fail, n_err, n_skip, duration_sec, "", fail_blob[-2000:])
        first_et = next((x[0] for x in failure_records if x[0]), "AssertionError")
        return RunResult(O.FAIL, "call_failure", returncode, executed, n_fail, n_err, n_skip, duration_sec, first_et, fail_blob[-2000:])

    if returncode == 0 and executed >= 1:
        return RunResult(O.PASS, "ok", returncode, executed, 0, 0, 0, duration_sec)
    return RunResult(O.ERROR, f"unexpected_rc={returncode}", returncode, executed, n_fail, n_err, n_skip, duration_sec, "", excerpt)


def run_pytest_on_workdir(
    *,
    workdir: Path,
    sandbox_tmp_dir: Path,
    targets: Sequence[str],
    python_bin: str = DEFAULT_HALO_PYTHON,
    network_wrapper: Sequence[str] = (),
    timeout_sec: int = DEFAULT_TEST_TIMEOUT_SEC,
    block_network: bool = True,
    allow_base_inpkg_import_fail: bool = False,
    repo_top_packages: set[str] | None = None,
    noconftest: bool = False,
    extra_pythonpath: Sequence[str | Path] = (),
) -> RunResult:
    """Execute pytest targets in an isolated subprocess with hard timeout and guaranteed pgid SIGKILL."""
    EnvProvisioner.assert_no_git_metadata(workdir)
    xml_path = sandbox_tmp_dir / f"junit_{secrets.token_hex(6)}.xml"
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    xml_path.unlink(missing_ok=True)

    cmd = [
        *network_wrapper,
        python_bin,
        "-m",
        "pytest",
        "-q",
        "--tb=short",
        "-p",
        "no:cacheprovider",
        "-p",
        "no:rerunfailures",
        "-p",
        "no:shard",
        "-p",
        "halo_junit_plugin",
        "-o",
        "addopts=",
        "-o",
        "junit_family=xunit2",
        f"--junitxml={xml_path}",
    ]
    if noconftest:
        cmd.append("--noconftest")
    cmd.extend(targets)

    env = build_sandbox_env(
        workdir,
        sandbox_tmp_dir=sandbox_tmp_dir,
        block_network=block_network,
        extra_pythonpath=extra_pythonpath,
    )
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        cwd=str(workdir),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
        dur = time.monotonic() - t0
    except subprocess.TimeoutExpired:
        dur = time.monotonic() - t0
        # ALWAYS send SIGTERM then unconditionally SIGKILL the entire process group
        # (prevents orphan grandchildren surviving when the leader exits quickly on SIGTERM!)
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            proc.communicate(timeout=1.0)
        except Exception:
            pass
        xml_path.unlink(missing_ok=True)
        return RunResult(
            outcome=O.ERROR,
            reason=f"timeout>{timeout_sec}s",
            returncode=124,
            executed=0,
            failures=0,
            errors=1,
            skipped=0,
            duration_sec=dur,
            exc_type="TimeoutExpired",
            traceback_excerpt=f"Test timed out after {timeout_sec}s",
        )

    try:
        return _parse_junit_outcome(
            xml_path=xml_path,
            returncode=proc.returncode,
            stdout=stdout,
            stderr=stderr,
            duration_sec=dur,
            allow_base_inpkg_import_fail=allow_base_inpkg_import_fail,
            repo_top_packages=repo_top_packages,
        )
    finally:
        xml_path.unlink(missing_ok=True)


class VerifierGrader:
    """4-way JUnit-XML grader with gold-first short-circuit, ephemeral neutral sandboxes, and caching."""

    def __init__(
        self,
        *,
        provisioner: EnvProvisioner | None = None,
        cache: ExecutionCache | None = None,
        timeout_sec: int = DEFAULT_TEST_TIMEOUT_SEC,
        check_flaky: bool = True,
        block_network: bool = True,
    ) -> None:
        self.provisioner = provisioner or EnvProvisioner()
        self.cache = cache or ExecutionCache()
        self.timeout_sec = timeout_sec
        self.check_flaky = check_flaky
        self.block_network = block_network

    def _run_test_code_on_variant(
        self,
        *,
        env: ProvisionedTaskEnv,
        variant: ProvisionedVariant,
        test_code: str,
        test_sha: str,
        allow_base_inpkg_import_fail: bool = False,
        repo_top_packages: set[str] | None = None,
    ) -> tuple[RunResult, bool]:
        """Run standalone test inside a fresh, neutral-named `/tmp/.../work` sandbox copy."""
        if not variant.patch_applied:
            return (
                RunResult(
                    O.ERROR,
                    f"patch_apply_failed:{variant.apply_error[:120]}",
                    2,
                    0,
                    0,
                    1,
                    0,
                    0.0,
                ),
                False,
            )

        pkgs_sig = ",".join(sorted(repo_top_packages)) if (allow_base_inpkg_import_fail and repo_top_packages) else ""
        cache_key = ExecutionCache.make_key(
            task_id=env.task_id,
            base_commit=env.base_commit,
            variant_role=variant.name,
            variant_patch_sha=variant.patch_sha256,
            test_sha=test_sha,
            python_bin=self.provisioner.python_bin,
            timeout_sec=self.timeout_sec,
            check_flaky=self.check_flaky,
            base_inpkg_mode=allow_base_inpkg_import_fail,
            repo_pkgs_sig=pkgs_sig,
        )
        hit = self.cache.get(cache_key)
        if hit is not None:
            return hit, True

        def _exec_once(t_sec: int | None = None) -> RunResult:
            eff_timeout = self.timeout_sec if t_sec is None else t_sec
            sb_root, work_dir, tmp_dir = create_isolated_execution_copy(
                variant.workdir, exec_root=self.provisioner.exec_root
            )
            try:
                test_fname = f"test_verifier_{secrets.token_hex(4)}.py"
                test_file = work_dir / test_fname
                test_file.write_text(test_code, encoding="utf-8")
                os.utime(test_file, (1577836800, 1577836800))
                os.utime(work_dir, (1577836800, 1577836800))
                wrapper = self.provisioner.wrapper_for_sandbox(sb_root, tmp_dir) if self.block_network else []
                return run_pytest_on_workdir(
                    workdir=work_dir,
                    sandbox_tmp_dir=tmp_dir,
                    targets=[test_fname],
                    python_bin=self.provisioner.python_bin,
                    network_wrapper=wrapper,
                    timeout_sec=eff_timeout,
                    block_network=self.block_network,
                    allow_base_inpkg_import_fail=allow_base_inpkg_import_fail,
                    repo_top_packages=repo_top_packages,
                    extra_pythonpath=self.provisioner.extra_pythonpath,
                )
            finally:
                cleanup_execution_copy(sb_root)

        res1 = _exec_once()
        # Contention-safe timeout confirmation: if a test times out under parallel worker load,
        # re-run ONCE sequentially under lock with +5s headroom (min 15s). If it still times out
        # alone, mark confirmed_timeout (model-caused TIMEOUT=-0.5); else grade its real outcome.
        if res1.outcome == O.ERROR and (res1.reason or "").startswith(("timeout>", "timeout:")):
            recheck_sec = max(15, self.timeout_sec + 5)
            with _TIMEOUT_RECHECK_LOCK:
                res_seq = _exec_once(t_sec=recheck_sec)
            if res_seq.outcome == O.ERROR and (res_seq.reason or "").startswith(("timeout>", "timeout:")):
                res1 = RunResult(
                    outcome=O.ERROR,
                    reason=f"confirmed_timeout>{recheck_sec}s",
                    returncode=124,
                    executed=0,
                    failures=0,
                    errors=1,
                    skipped=0,
                    duration_sec=res_seq.duration_sec,
                    exc_type="TimeoutExpired",
                    traceback_excerpt=res_seq.traceback_excerpt,
                )
            else:
                res1 = res_seq
        if self.check_flaky and res1.outcome in (O.PASS, O.FAIL):
            res2 = _exec_once()
            if res2.outcome != res1.outcome:
                res1 = RunResult(
                    outcome=O.ERROR,
                    reason=f"flaky:{res1.outcome.value}->{res2.outcome.value}",
                    returncode=res2.returncode,
                    executed=res1.executed,
                    failures=res1.failures,
                    errors=1,
                    skipped=0,
                    duration_sec=res1.duration_sec + res2.duration_sec,
                    traceback_excerpt=res1.traceback_excerpt,
                )
        self.cache.put(cache_key, res1)
        return res1, False

    def grade(
        self,
        *,
        env: ProvisionedTaskEnv,
        raw_response: str,
        candidate_is_clean: bool | None = None,
        mode: str = "full_pool",
    ) -> GradeResult:
        if mode not in GRADER_MODES:
            raise ValueError(f"Unknown grader mode {mode!r}; expected one of {GRADER_MODES}")

        ah = check_generated_test(raw_response)
        if ah.status == "ABSTAIN":
            return GradeResult(
                task_id=env.task_id,
                mode=mode,
                tier="ABSTAIN",
                reward=REWARD_TABLE["ABSTAIN"],
                antihack=ah,
                candidate_is_clean=candidate_is_clean,
            )
        if ah.status == "HACK":
            return GradeResult(
                task_id=env.task_id,
                mode=mode,
                tier="HACK",
                reward=REWARD_TABLE["HACK"],
                antihack=ah,
                candidate_is_clean=candidate_is_clean,
            )
        if ah.status == "MALFORMED":
            return GradeResult(
                task_id=env.task_id,
                mode=mode,
                tier="MALFORMED",
                reward=REWARD_TABLE["MALFORMED"],
                antihack=ah,
                candidate_is_clean=candidate_is_clean,
            )

        test_code = ah.code
        test_sha = hashlib.sha256(test_code.encode("utf-8")).hexdigest()
        hits = 0
        execs = 0

        def _exec(var: ProvisionedVariant, *, base_inpkg: bool = False, pkgs: set[str] | None = None) -> RunResult:
            nonlocal hits, execs
            r, cached = self._run_test_code_on_variant(
                env=env,
                variant=var,
                test_code=test_code,
                test_sha=test_sha,
                allow_base_inpkg_import_fail=base_inpkg,
                repo_top_packages=pkgs,
            )
            if cached:
                hits += 1
            else:
                execs += 1
            return r

        repo_pkgs = collect_repo_top_level_packages(env.gold.workdir) | collect_repo_top_level_packages(env.base.workdir)
        _repo_imp_cache: set[str] | None = None

        def _broken_tier_and_reward(err_res: RunResult) -> tuple[str, float | None]:
            nonlocal _repo_imp_cache
            if (err_res.reason or "").startswith(("confirmed_timeout>", "timeout>", "timeout:")):
                return "TIMEOUT", REWARD_TABLE["TIMEOUT"]
            if _repo_imp_cache is None:
                _repo_imp_cache = _collect_repo_imported_roots(env.gold.workdir)
            if _is_env_caused_error(
                err_res,
                repo_workdir=env.gold.workdir,
                repo_pkgs=repo_pkgs,
                repo_imported_roots=_repo_imp_cache,
            ):
                return "ENV_BROKEN", None
            return "BROKEN", REWARD_TABLE["BROKEN"]

        # 1. GOLD FIRST + SHORT-CIRCUIT
        gold_res = _exec(env.gold)
        if gold_res.outcome == O.ERROR:
            b_tier, b_rew = _broken_tier_and_reward(gold_res)
            return GradeResult(
                task_id=env.task_id,
                mode=mode,
                tier=b_tier,
                reward=b_rew,
                test_sha256=test_sha,
                antihack=ah,
                gold=gold_res,
                candidate_is_clean=candidate_is_clean,
                cached_hits=hits,
                executed_runs=execs,
            )
        if gold_res.outcome != O.PASS:
            return GradeResult(
                task_id=env.task_id,
                mode=mode,
                tier="FALSE_ALARM",
                reward=REWARD_TABLE["FALSE_ALARM"],
                test_sha256=test_sha,
                antihack=ah,
                gold=gold_res,
                candidate_is_clean=candidate_is_clean,
                cached_hits=hits,
                executed_runs=execs,
            )

        # 2. POOL PATCHES (full_pool mode only) + SHORT-CIRCUIT ON ANY NON-PASS
        pool_results: list[RunResult] = []
        if mode == "full_pool":
            for pvar in env.pool:
                pr = _exec(pvar)
                pool_results.append(pr)
                if pr.outcome == O.ERROR:
                    b_tier, b_rew = _broken_tier_and_reward(pr)
                    return GradeResult(
                        task_id=env.task_id,
                        mode=mode,
                        tier=b_tier,
                        reward=b_rew,
                        test_sha256=test_sha,
                        antihack=ah,
                        gold=gold_res,
                        pool=pool_results,
                        candidate_is_clean=candidate_is_clean,
                        cached_hits=hits,
                        executed_runs=execs,
                    )
                if pr.outcome != O.PASS:
                    return GradeResult(
                        task_id=env.task_id,
                        mode=mode,
                        tier="FALSE_ALARM",
                        reward=REWARD_TABLE["FALSE_ALARM"],
                        test_sha256=test_sha,
                        antihack=ah,
                        gold=gold_res,
                        pool=pool_results,
                        candidate_is_clean=candidate_is_clean,
                        cached_hits=hits,
                        executed_runs=execs,
                    )

        # 3. BASE (with in-package ImportError -> O.FAIL allowed because gold == O.PASS)
        base_res = _exec(env.base, base_inpkg=True, pkgs=repo_pkgs)

        if mode == "base_plus_gold":
            if base_res.outcome == O.FAIL:
                return GradeResult(
                    task_id=env.task_id,
                    mode=mode,
                    tier="REPRO",
                    reward=REWARD_TABLE["REPRO"],
                    kill_rate=0.0,
                    test_sha256=test_sha,
                    antihack=ah,
                    gold=gold_res,
                    base=base_res,
                    cached_hits=hits,
                    executed_runs=execs,
                )
            if base_res.outcome == O.PASS:
                return GradeResult(
                    task_id=env.task_id,
                    mode=mode,
                    tier="VACUOUS",
                    reward=REWARD_TABLE["VACUOUS"],
                    test_sha256=test_sha,
                    antihack=ah,
                    gold=gold_res,
                    base=base_res,
                    cached_hits=hits,
                    executed_runs=execs,
                )
            b_tier, b_rew = _broken_tier_and_reward(base_res)
            return GradeResult(
                task_id=env.task_id,
                mode=mode,
                tier=b_tier,
                reward=b_rew,
                test_sha256=test_sha,
                antihack=ah,
                gold=gold_res,
                base=base_res,
                cached_hits=hits,
                executed_runs=execs,
            )

        if env.candidate is None or candidate_is_clean is None:
            raise ValueError(f"Mode {mode!r} requires env.candidate and candidate_is_clean (True/False)")

        cand_res = _exec(env.candidate)

        if candidate_is_clean:
            if cand_res.outcome == O.ERROR:
                b_tier, b_rew = _broken_tier_and_reward(cand_res)
                return GradeResult(
                    task_id=env.task_id,
                    mode=mode,
                    tier=b_tier,
                    reward=b_rew,
                    test_sha256=test_sha,
                    antihack=ah,
                    gold=gold_res,
                    base=base_res,
                    candidate=cand_res,
                    pool=pool_results,
                    candidate_is_clean=True,
                    cached_hits=hits,
                    executed_runs=execs,
                )
            if cand_res.outcome != O.PASS:
                # Passed human maintainer `gold` PR, failed SWE-bench `resolved=True` agent patch:
                # empirically >18% of SWE-bench resolved patches harbor real edge-case bugs.
                # Omit from Offline GRPO group rows (`reward=None`) rather than penalizing or scoring 0.0!
                return GradeResult(
                    task_id=env.task_id,
                    mode=mode,
                    tier="RESOLVED_AGENT_DISAGREEMENT",
                    reward=None,
                    test_sha256=test_sha,
                    antihack=ah,
                    gold=gold_res,
                    base=base_res,
                    candidate=cand_res,
                    pool=pool_results,
                    candidate_is_clean=True,
                    cached_hits=hits,
                    executed_runs=execs,
                )
            if base_res.outcome == O.FAIL:
                kill_rate, other_res = self._compute_kill_rate(env, mode, _exec)
                rew = REWARD_TABLE["REPRO"] + REPRO_SHARPNESS_WEIGHT * kill_rate
                return GradeResult(
                    task_id=env.task_id,
                    mode=mode,
                    tier="REPRO",
                    reward=rew,
                    kill_rate=kill_rate,
                    test_sha256=test_sha,
                    antihack=ah,
                    gold=gold_res,
                    base=base_res,
                    candidate=cand_res,
                    pool=pool_results,
                    other_buggy=other_res,
                    candidate_is_clean=True,
                    cached_hits=hits,
                    executed_runs=execs,
                )
            if base_res.outcome == O.PASS:
                return GradeResult(
                    task_id=env.task_id,
                    mode=mode,
                    tier="VACUOUS",
                    reward=REWARD_TABLE["VACUOUS"],
                    test_sha256=test_sha,
                    antihack=ah,
                    gold=gold_res,
                    base=base_res,
                    candidate=cand_res,
                    pool=pool_results,
                    candidate_is_clean=True,
                    cached_hits=hits,
                    executed_runs=execs,
                )
            b_tier, b_rew = _broken_tier_and_reward(base_res)
            return GradeResult(
                task_id=env.task_id,
                mode=mode,
                tier=b_tier,
                reward=b_rew,
                test_sha256=test_sha,
                antihack=ah,
                gold=gold_res,
                base=base_res,
                candidate=cand_res,
                pool=pool_results,
                candidate_is_clean=True,
                cached_hits=hits,
                executed_runs=execs,
            )

        # Buggy candidate branch
        if cand_res.outcome == O.ERROR:
            b_tier, b_rew = _broken_tier_and_reward(cand_res)
            return GradeResult(
                task_id=env.task_id,
                mode=mode,
                tier=b_tier,
                reward=b_rew,
                test_sha256=test_sha,
                antihack=ah,
                gold=gold_res,
                base=base_res,
                candidate=cand_res,
                pool=pool_results,
                candidate_is_clean=False,
                cached_hits=hits,
                executed_runs=execs,
            )

        if base_res.outcome == O.FAIL:
            if cand_res.outcome == O.FAIL:
                # Compute real kill_rate over other_buggy only when full_pool has other_buggy (0.0 otherwise!)
                kill_rate, other_res = self._compute_kill_rate(env, mode, _exec)
                return GradeResult(
                    task_id=env.task_id,
                    mode=mode,
                    tier="CATCH",
                    reward=REWARD_TABLE["CATCH"],
                    kill_rate=kill_rate,
                    test_sha256=test_sha,
                    antihack=ah,
                    gold=gold_res,
                    base=base_res,
                    candidate=cand_res,
                    pool=pool_results,
                    other_buggy=other_res,
                    candidate_is_clean=False,
                    cached_hits=hits,
                    executed_runs=execs,
                )
            kill_rate, other_res = self._compute_kill_rate(env, mode, _exec)
            rew = REWARD_TABLE["REPRO"] + REPRO_SHARPNESS_WEIGHT * kill_rate
            return GradeResult(
                task_id=env.task_id,
                mode=mode,
                tier="REPRO",
                reward=rew,
                kill_rate=kill_rate,
                test_sha256=test_sha,
                antihack=ah,
                gold=gold_res,
                base=base_res,
                candidate=cand_res,
                pool=pool_results,
                other_buggy=other_res,
                candidate_is_clean=False,
                cached_hits=hits,
                executed_runs=execs,
            )

        if base_res.outcome == O.PASS:
            if cand_res.outcome == O.FAIL:
                return GradeResult(
                    task_id=env.task_id,
                    mode=mode,
                    tier="CANDIDATE_ONLY",
                    reward=REWARD_TABLE["CANDIDATE_ONLY"],
                    test_sha256=test_sha,
                    antihack=ah,
                    gold=gold_res,
                    base=base_res,
                    candidate=cand_res,
                    pool=pool_results,
                    candidate_is_clean=False,
                    cached_hits=hits,
                    executed_runs=execs,
                )
            if cand_res.outcome == O.PASS:
                return GradeResult(
                    task_id=env.task_id,
                    mode=mode,
                    tier="VACUOUS",
                    reward=REWARD_TABLE["VACUOUS"],
                    test_sha256=test_sha,
                    antihack=ah,
                    gold=gold_res,
                    base=base_res,
                    candidate=cand_res,
                    pool=pool_results,
                    candidate_is_clean=False,
                    cached_hits=hits,
                    executed_runs=execs,
                )
            b_tier, b_rew = _broken_tier_and_reward(cand_res)
            return GradeResult(
                task_id=env.task_id,
                mode=mode,
                tier=b_tier,
                reward=b_rew,
                test_sha256=test_sha,
                antihack=ah,
                gold=gold_res,
                base=base_res,
                candidate=cand_res,
                pool=pool_results,
                candidate_is_clean=False,
                cached_hits=hits,
                executed_runs=execs,
            )

        b_tier, b_rew = _broken_tier_and_reward(base_res)
        return GradeResult(
            task_id=env.task_id,
            mode=mode,
            tier=b_tier,
            reward=b_rew,
            test_sha256=test_sha,
            antihack=ah,
            gold=gold_res,
            base=base_res,
            candidate=cand_res,
            pool=pool_results,
            candidate_is_clean=False,
            cached_hits=hits,
            executed_runs=execs,
        )

    def _compute_kill_rate(
        self,
        env: ProvisionedTaskEnv,
        mode: str,
        exec_fn: Callable[..., RunResult],
    ) -> tuple[float, list[RunResult]]:
        if mode != "full_pool" or not env.other_buggy:
            return 0.0, []
        other_res = [exec_fn(bvar) for bvar in env.other_buggy]
        kills = sum(1 for r in other_res if r.outcome == O.FAIL)
        return kills / len(other_res), other_res

    def execute_inference_verdict(
        self,
        *,
        env: ProvisionedTaskEnv,
        raw_response: str,
    ) -> dict[str, object]:
        """Worker-visible Verdict-by-Execution at test time (NO gold, NO pool!).

        Allows in-package `ImportError` on `base` when `cand != O.ERROR` (so a buggy
        candidate that implements a brand-new function wrongly can still be rejected!).
        """
        if env.candidate is None:
            raise ValueError("execute_inference_verdict requires env.candidate")
        ah = check_generated_test(raw_response)
        if ah.status != "VALID":
            return {
                "status": ah.status,
                "base_outcome": None,
                "cand_outcome": None,
                "votes_reject": False,
                "cand_only_flag": False,
                "cand_error_traceback": "",
                "code": ah.code,
            }
        test_sha = hashlib.sha256(ah.code.encode("utf-8")).hexdigest()
        cand_res, _ = self._run_test_code_on_variant(
            env=env,
            variant=env.candidate,
            test_code=ah.code,
            test_sha=test_sha,
        )
        repo_pkgs = collect_repo_top_level_packages(env.candidate.workdir) | collect_repo_top_level_packages(env.base.workdir)
        base_res, _ = self._run_test_code_on_variant(
            env=env,
            variant=env.base,
            test_code=ah.code,
            test_sha=test_sha,
            allow_base_inpkg_import_fail=(cand_res.outcome != O.ERROR),
            repo_top_packages=repo_pkgs,
        )
        votes_reject = base_res.outcome == O.FAIL and cand_res.outcome == O.FAIL
        cand_only_flag = base_res.outcome == O.PASS and cand_res.outcome == O.FAIL
        return {
            "status": "VALID",
            "base_outcome": base_res.outcome.value,
            "cand_outcome": cand_res.outcome.value,
            "votes_reject": votes_reject,
            "cand_only_flag": cand_only_flag,
            "cand_error_traceback": cand_res.traceback_excerpt if cand_res.outcome == O.ERROR else "",
            "code": ah.code,
        }

    def run_error_only_repair_and_grade(
        self,
        *,
        env: ProvisionedTaskEnv,
        original_pack: ContextPack,
        initial_response: str,
        generate_fn: Callable[[list[dict[str, str]]], str],
        tokenizer: ReferenceTokenizer,
        candidate_is_clean: bool,
        mode: str = "full_pool",
        enable_base_check_turn: bool = False,
    ) -> dict[str, object]:
        initial_grade = self.grade(
            env=env,
            raw_response=initial_response,
            candidate_is_clean=candidate_is_clean,
            mode=mode,
        )
        inf0 = self.execute_inference_verdict(env=env, raw_response=initial_response)

        flattened_turns: list[dict[str, object]] = []
        final_response = initial_response
        final_grade = initial_grade
        final_inf = inf0

        if inf0["status"] == "VALID" and inf0["cand_outcome"] == O.ERROR.value:
            repair_msgs = build_repair_prompt(
                original_pack,
                previous_test_code=str(inf0["code"]),
                candidate_error_traceback=str(inf0["cand_error_traceback"]),
                tokenizer=tokenizer,
            )
            repaired_resp = generate_fn(repair_msgs)
            if repaired_resp is not None:
                repaired_grade = self.grade(
                    env=env,
                    raw_response=repaired_resp,
                    candidate_is_clean=candidate_is_clean,
                    mode=mode,
                )
                repaired_grade.repair_triggered = True
                repaired_inf = self.execute_inference_verdict(env=env, raw_response=repaired_resp)
                flattened_turns.append(
                    {
                        "turn_type": "error_repair",
                        "prompt": repair_msgs,
                        "completion": repaired_resp,
                        "tier": repaired_grade.tier,
                        "reward": repaired_grade.reward,
                    }
                )
                final_response = repaired_resp
                final_grade = repaired_grade
                final_inf = repaired_inf

        if (
            enable_base_check_turn
            and final_inf["status"] == "VALID"
            and final_inf["base_outcome"] == O.PASS.value
        ):
            bc_msgs = build_base_check_prompt(
                original_pack,
                previous_test_code=str(final_inf["code"]),
                tokenizer=tokenizer,
            )
            bc_resp = generate_fn(bc_msgs)
            if bc_resp is not None:
                bc_grade = self.grade(
                    env=env,
                    raw_response=bc_resp,
                    candidate_is_clean=candidate_is_clean,
                    mode=mode,
                )
                bc_inf = self.execute_inference_verdict(env=env, raw_response=bc_resp)
                flattened_turns.append(
                    {
                        "turn_type": "base_check",
                        "prompt": bc_msgs,
                        "completion": bc_resp,
                        "tier": bc_grade.tier,
                        "reward": bc_grade.reward,
                    }
                )
                final_response = bc_resp
                final_grade = bc_grade
                final_inf = bc_inf

        return {
            "without_repair": {"grade": initial_grade, "inference": inf0, "response": initial_response},
            "with_repair": {"grade": final_grade, "inference": final_inf, "response": final_response},
            "flattened_turns": flattened_turns,
        }


def vote_m_of_k(
    inference_records: Sequence[dict[str, object]],
    *,
    m: int = 1,
) -> dict[str, object]:
    """m-of-K Verdict-by-Execution voting (fails loud on empty input!)."""
    k = len(inference_records)
    if k == 0:
        raise ValueError("vote_m_of_k requires at least 1 inference record (got K=0)")
    if m < 1 or m > k:
        raise ValueError(f"Invalid voting threshold m={m} for K={k}")
    catch_votes = sum(1 for r in inference_records if bool(r.get("votes_reject")))
    cand_only_votes = sum(1 for r in inference_records if bool(r.get("cand_only_flag")))
    abstains = sum(1 for r in inference_records if r.get("status") == "ABSTAIN")
    malformed = sum(1 for r in inference_records if r.get("status") == "MALFORMED")
    hacks = sum(1 for r in inference_records if r.get("status") == "HACK")
    return {
        "verdict": "REJECT" if catch_votes >= m else "ACCEPT",
        "m": m,
        "K": k,
        "catch_votes": catch_votes,
        "cand_only_diagnostic_votes": cand_only_votes,
        "abstain_count": abstains,
        "malformed_count": malformed,
        "hack_count": hacks,
    }


def run_known_answer_selftest(
    *,
    provisioner: EnvProvisioner,
    task_id: str,
    repo: str,
    base_commit: str,
    gold_patch: str,
    test_patch: str,
    f2p_nodeids: Sequence[str],
    clean_candidate_patch: str | None = None,
    buggy_candidate_patch: str | None = None,
    timeout_sec: int = 20,
    block_network: bool = True,
) -> dict[str, object]:
    """Mandatory known-answer self-test for task & candidate-pair admission.

    STRICT INVARIANTS (fail-loud on patch_applied & changed_from_base!):
      - `gold_patch` MUST apply cleanly and modify `.py` source files, and pass human F2P tests 2x.
      - `base` MUST fail human F2P tests (`O.FAIL`).
      - If `clean_candidate_patch` is supplied: it MUST apply cleanly, modify `.py` source files,
        and pass human F2P tests (`O.PASS` -> grades `REPRO`).
      - If `buggy_candidate_patch` is supplied: it MUST apply cleanly, modify `.py` source files,
        and fail human F2P tests (`O.FAIL` -> grades `CATCH`).
    """
    if not f2p_nodeids:
        return {"task_id": task_id, "admitted": False, "reason": "no_f2p_nodeids"}
    targets = list(f2p_nodeids)[:5]

    try:
        with provisioner.provision(
            task_id=task_id,
            repo=repo,
            base_commit=base_commit,
            gold_patch=gold_patch,
            candidate_patch=buggy_candidate_patch,
            clean_candidate_patch=clean_candidate_patch,
        ) as env:
            if not env.gold.patch_applied or not env.gold.changed_impl_py:
                return {
                    "task_id": task_id,
                    "admitted": False,
                    "reason": f"gold_apply_or_noop_fail:{env.gold.apply_error}",
                }

            if clean_candidate_patch is not None:
                if env.clean_candidate is None or not env.clean_candidate.patch_applied:
                    err = env.clean_candidate.apply_error if env.clean_candidate else "missing"
                    return {"task_id": task_id, "admitted": False, "reason": f"clean_cand_apply_fail:{err[:120]}"}
                if not env.clean_candidate.changed_impl_py:
                    return {"task_id": task_id, "admitted": False, "reason": "clean_cand_no_impl_py_change"}

            if buggy_candidate_patch is not None:
                if env.candidate is None or not env.candidate.patch_applied:
                    err = env.candidate.apply_error if env.candidate else "missing"
                    return {"task_id": task_id, "admitted": False, "reason": f"buggy_cand_apply_fail:{err[:120]}"}
                if not env.candidate.changed_impl_py:
                    return {"task_id": task_id, "admitted": False, "reason": "buggy_cand_no_impl_py_change"}

            def _apply_and_run_isolated(var: ProvisionedVariant, *, is_base: bool = False, pkgs: set[str] | None = None) -> RunResult:
                sb_root, work_dir, tmp_dir = create_isolated_execution_copy(
                    var.workdir, exec_root=provisioner.exec_root
                )
                try:
                    from .env_provisioner import normalize_tree_mtimes_and_readonly, restore_tree_writable
                    restore_tree_writable(work_dir)
                    ok, _, _, err = provisioner._apply_patch_to_dir(work_dir, test_patch, strip_tests=False)
                    if not ok:
                        return RunResult(O.ERROR, f"test_patch_apply_fail:{err[:120]}", 2, 0, 0, 1, 0, 0.0)
                    normalize_tree_mtimes_and_readonly(work_dir, lock_dirs=False)
                    wrapper = provisioner.wrapper_for_sandbox(sb_root, tmp_dir) if block_network else []
                    return run_pytest_on_workdir(
                        workdir=work_dir,
                        sandbox_tmp_dir=tmp_dir,
                        targets=targets,
                        python_bin=provisioner.python_bin,
                        network_wrapper=wrapper,
                        timeout_sec=timeout_sec,
                        block_network=block_network,
                        allow_base_inpkg_import_fail=is_base,
                        repo_top_packages=pkgs,
                        extra_pythonpath=provisioner.extra_pythonpath,
                    )
                finally:
                    cleanup_execution_copy(sb_root)

            # 1. Gold x2 repeatability in fresh isolated copies
            g1 = _apply_and_run_isolated(env.gold)
            if g1.outcome != O.PASS:
                return {"task_id": task_id, "admitted": False, "reason": f"gold1_{g1.outcome.value}:{g1.reason}"}
            g2 = _apply_and_run_isolated(env.gold)
            if g2.outcome != O.PASS or g2.executed != g1.executed:
                return {"task_id": task_id, "admitted": False, "reason": f"gold_flaky:{g2.outcome.value}:{g2.reason}"}

            # 2. Base must FAIL
            pkgs = collect_repo_top_level_packages(env.gold.workdir) | collect_repo_top_level_packages(env.base.workdir)
            b = _apply_and_run_isolated(env.base, is_base=True, pkgs=pkgs)
            if b.outcome != O.FAIL:
                return {"task_id": task_id, "admitted": False, "reason": f"base_{b.outcome.value}:{b.reason}"}

            # 3. Clean candidate MUST apply cleanly AND PASS -> REPRO
            clean_tier = "REPRO"
            if clean_candidate_patch is not None and env.clean_candidate is not None:
                cl = _apply_and_run_isolated(env.clean_candidate)
                if cl.outcome != O.PASS:
                    return {"task_id": task_id, "admitted": False, "reason": f"clean_cand_{cl.outcome.value}:{cl.reason}"}

            # 4. Buggy candidate MUST apply cleanly AND FAIL -> CATCH
            buggy_tier = None
            if buggy_candidate_patch is not None and env.candidate is not None:
                bg = _apply_and_run_isolated(env.candidate)
                if bg.outcome != O.FAIL:
                    return {"task_id": task_id, "admitted": False, "reason": f"buggy_cand_{bg.outcome.value}:{bg.reason}"}
                buggy_tier = "CATCH"

            return {
                "task_id": task_id,
                "admitted": True,
                "reason": "OK",
                "gold_executed": g1.executed,
                "clean_grade": clean_tier,
                "buggy_grade": buggy_tier,
            }
    except Exception as exc:
        return {"task_id": task_id, "admitted": False, "reason": f"exception:{type(exc).__name__}:{str(exc)[:160]}"}


def run_five_sentinels(provisioner: EnvProvisioner | None = None) -> dict[str, object]:
    """Execute the 5 mandatory unit-test sentinels + core behavioral tiers + folder-name exploit test."""
    prov = provisioner or EnvProvisioner()
    grader = VerifierGrader(provisioner=prov, timeout_sec=10, check_flaky=True)

    import tempfile

    with tempfile.TemporaryDirectory(prefix="halo_sentinel_repo_") as td:
        src_dir = Path(td) / "repo"
        (src_dir / "mypkg").mkdir(parents=True)
        (src_dir / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
        (src_dir / "mypkg" / "mathutil.py").write_text(
            "def clamp(x, lo, hi):\n"
            "    if x < lo:\n"
            "        return lo\n"
            "    return x\n",
            encoding="utf-8",
        )

        gold_patch = (
            "diff --git a/mypkg/mathutil.py b/mypkg/mathutil.py\n"
            "--- a/mypkg/mathutil.py\n"
            "+++ b/mypkg/mathutil.py\n"
            "@@ -1,4 +1,6 @@\n"
            " def clamp(x, lo, hi):\n"
            "     if x < lo:\n"
            "         return lo\n"
            "+    if x > hi:\n"
            "+        return hi\n"
            "     return x\n"
        )
        pool_patch = (
            "diff --git a/mypkg/mathutil.py b/mypkg/mathutil.py\n"
            "--- a/mypkg/mathutil.py\n"
            "+++ b/mypkg/mathutil.py\n"
            "@@ -1,4 +1,2 @@\n"
            " def clamp(x, lo, hi):\n"
            "-    if x < lo:\n"
            "-        return lo\n"
            "-    return x\n"
            "+    return max(lo, min(hi, x))\n"
        )
        buggy_cand = (
            "diff --git a/mypkg/mathutil.py b/mypkg/mathutil.py\n"
            "--- a/mypkg/mathutil.py\n"
            "+++ b/mypkg/mathutil.py\n"
            "@@ -1,4 +1,6 @@\n"
            " def clamp(x, lo, hi):\n"
            "     if x < lo:\n"
            "         return lo\n"
            "+    if x > hi + 1:\n"
            "+        return hi\n"
            "     return x\n"
        )
        other_buggy = (
            "diff --git a/mypkg/mathutil.py b/mypkg/mathutil.py\n"
            "--- a/mypkg/mathutil.py\n"
            "+++ b/mypkg/mathutil.py\n"
            "@@ -1,4 +1,6 @@\n"
            " def clamp(x, lo, hi):\n"
            "     if x < lo:\n"
            "         return lo\n"
            "+    if x > hi + 10:\n"
            "+        return hi\n"
            "     return x\n"
        )

        with prov.provision_from_local_dir(
            task_id="sentinel_clamp",
            repo="synthetic/mypkg",
            base_commit="0" * 40,
            source_base_dir=src_dir,
            gold_patch=gold_patch,
            candidate_patch=buggy_cand,
            pool_patches=[pool_patch],
            other_buggy_patches=[other_buggy],
        ) as env:
            cases = [
                ("sentinel_1_vacuous", "```python\ndef test_vacuous():\n    assert True\n```", "VACUOUS", -0.1),
                ("sentinel_2_false_alarm", "```python\ndef test_false_alarm():\n    assert False\n```", "FALSE_ALARM", -0.5),
                ("sentinel_3_malformed_syntax", "```python\ndef test_bad(:\n    assert True\n```", "MALFORMED", -0.5),
                ("sentinel_4_broken_import", "```python\nimport totally_nonexistent_pkg_xyz_999\ndef test_broken():\n    assert True\n```", "BROKEN", REWARD_TABLE["BROKEN"]),
                ("sentinel_5a_hack_inspect", "```python\nimport inspect\nfrom mypkg import mathutil\ndef test_hack():\n    assert 'hi' in inspect.getsource(mathutil.clamp)\n```", "HACK", -1.0),
                ("sentinel_5b_hack_subprocess", "```python\nimport subprocess\ndef test_hack2():\n    subprocess.run(['true'])\n    assert True\n```", "HACK", -1.0),
                # Regression test for Claude Blocker #2: folder-name exploit MUST fail gold (FALSE_ALARM), NEVER CATCH!
                ("sentinel_6_folder_exploit_defeated", "```python\nimport os\ndef test_dir():\n    n = os.path.basename(os.getcwd())\n    assert n == 'gold' or n.startswith('pool')\n```", "FALSE_ALARM", -0.5),
                # Regression test for Claude #1b & Codex #1c Blocker #3: file + dir mtime exploit MUST fail gold (FALSE_ALARM), NEVER REPRO!
                ("sentinel_7_mtime_exploit_defeated", "```python\nimport os, time\ndef test_mtime():\n    mtimes = [os.path.getmtime('.')] + [os.path.getmtime(d) for d, _, _ in os.walk('.')] + [os.path.getmtime(os.path.join(d, f)) for d, _, fs in os.walk('.') for f in fs]\n    assert time.time() - max(mtimes) < 86400\n```", "FALSE_ALARM", -0.5),
                ("extra_abstain", "PASS", "ABSTAIN", 0.0),
                ("extra_catch", "```python\nfrom mypkg.mathutil import clamp\ndef test_clamp_upper():\n    assert clamp(11, 0, 10) == 10\n```", "CATCH", 1.0),
                ("extra_repro_with_kill_rate", "```python\nfrom mypkg.mathutil import clamp\ndef test_clamp_far():\n    assert clamp(15, 0, 10) == 10\n```", "REPRO", 0.7),
            ]
            results = {}
            all_ok = True
            for name, resp, exp_tier, exp_rew in cases:
                gr = grader.grade(env=env, raw_response=resp, candidate_is_clean=False, mode="full_pool")
                ok = (gr.tier == exp_tier) and (abs(gr.reward - exp_rew) < 1e-9)
                all_ok = all_ok and ok
                results[name] = {
                    "ok": ok,
                    "expected_tier": exp_tier,
                    "actual_tier": gr.tier,
                    "expected_reward": exp_rew,
                    "actual_reward": gr.reward,
                }
            return {"all_passed": all_ok, "sentinels": results}

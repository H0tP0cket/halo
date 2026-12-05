"""Module 1: env_provisioner.py

Hardened against ALL Audit #1 & #1b sandbox, mtime, JUnit-plugin, and patch-integrity findings:
  - Fixed JUnit plugin writes to `item.user_properties` (serialized cleanly by pytest teardown!).
  - Constant-mtime normalization (`2020-01-01T00:00:00Z`) on every file/dir in every execution
    copy -> completely closes the `os.path.getmtime` side-channel reward hack!
  - Per-run macOS Seatbelt profile with `(deny file-write*)` by default (writes allowed ONLY to
    the run's private `tmp_dir` and `/dev/null`!) and reads denied for all caches, sibling live
    sandboxes, scratch/label dirs, `.env*`, `.aws`, `.ssh`, `.netrc`, `.modal.toml`, `.config`!
  - Verifies `changed_existing_or_pkg_py`: candidate patches MUST modify an existing `.py` file
    or add a `.py` file inside an existing package directory (blocks fake root-scratch patches!).
  - Independent OS-level network probe verifies specifically `EPERM`/`EACCES`/`ENETUNREACH`
    (never accepts a timeout as proof of OS network block!).
"""

from __future__ import annotations

import ast
import errno
import fcntl
import hashlib
import os
import platform
import re
import secrets
import shutil
import stat
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

from .patch_utils import ensure_trailing_newline, strip_test_hunks


def _resolve_default_python() -> str:
    env_py = os.environ.get("HALO_VERIFIER_PYTHON", "").strip()
    if env_py:
        return env_py
    local_match = Path("/tmp/halo_match_venv/bin/python")
    if local_match.is_file():
        return str(local_match)
    return sys.executable


DEFAULT_HALO_PYTHON = _resolve_default_python()
DEFAULT_REPO_CACHE_DIR = Path("/tmp/halo_repo_cache")
DEFAULT_WORK_ROOT = Path("/tmp/halo_eval_work")
DEFAULT_EXEC_ROOT = Path("/tmp/halo_exec_sandboxes")
FIXED_MTIME_EPOCH = 1577836800  # 2020-01-01T00:00:00Z
_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")

SECRET_ENV_PATTERNS = (
    "KEY",
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "CRED",
    "AUTH",
    "COOKIE",
    "SESSION",
    "DATABASE",
    "POSTGRES",
    "MYSQL",
    "REDIS",
    "MONGO",
    "_URL",
    "_URI",
    "_DSN",
    "OPENAI",
    "ANTHROPIC",
    "OPENROUTER",
    "MODAL",
    "NEBIUS",
    "BASETEN",
    "MISTRAL",
    "WHITECIRCLE",
    "FIRECRAWL",
    "HF_",
    "HUGGING_FACE",
    "GITHUB_",
    "GH_",
    "AWS_",
    "GCP_",
    "GOOGLE_",
    "AZURE_",
)

_SITECUSTOMIZE_NETBLOCK = '''"""Defense-in-depth Python socket/network blocker for Halo verifier subprocesses."""
import os
import socket

if os.environ.get("HALO_BLOCK_NETWORK") == "1":
    _orig_socket_connect = socket.socket.connect
    _orig_socket_connect_ex = socket.socket.connect_ex
    _orig_socket_bind = socket.socket.bind
    _orig_socket_sendto = socket.socket.sendto
    _orig_getaddrinfo = socket.getaddrinfo
    _orig_create_connection = socket.create_connection

    def _is_unix(sock):
        return getattr(sock, "family", None) == getattr(socket, "AF_UNIX", -1)

    def _blocked_connect(self, address):
        if _is_unix(self):
            return _orig_socket_connect(self, address)
        raise PermissionError(f"Network access blocked by Halo verifier sandbox: {address!r}")

    def _blocked_connect_ex(self, address):
        if _is_unix(self):
            return _orig_socket_connect_ex(self, address)
        raise PermissionError(f"Network access blocked by Halo verifier sandbox: {address!r}")

    def _blocked_bind(self, address):
        if _is_unix(self):
            return _orig_socket_bind(self, address)
        raise PermissionError(f"Network bind blocked by Halo verifier sandbox: {address!r}")

    def _blocked_sendto(self, data, *args):
        if _is_unix(self):
            return _orig_socket_sendto(self, data, *args)
        raise PermissionError("Network sendto blocked by Halo verifier sandbox")

    def _blocked_getaddrinfo(*args, **kwargs):
        raise PermissionError("DNS resolution blocked by Halo verifier sandbox")

    def _blocked_create_connection(address, *args, **kwargs):
        raise PermissionError(f"Network access blocked by Halo verifier sandbox: {address!r}")

    socket.socket.connect = _blocked_connect
    socket.socket.connect_ex = _blocked_connect_ex
    socket.socket.bind = _blocked_bind
    socket.socket.sendto = _blocked_sendto
    socket.getaddrinfo = _blocked_getaddrinfo
    socket.create_connection = _blocked_create_connection
'''

# FIXED: write properties to `item.user_properties` (NOT `rep.user_properties`), because
# pytest's junitxml plugin serializes `item.user_properties` during teardown!
_HALO_JUNIT_PLUGIN = '''"""Pytest plugin recording exact exception type & phase into JUnit XML via item.user_properties."""
import pytest


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if rep.failed and call.excinfo is not None:
        exc_type = call.excinfo.typename or type(call.excinfo.value).__name__
        exc_mod = getattr(call.excinfo.value, "name", "") or ""
        item.user_properties.append(("halo_fail_phase", str(rep.when)))
        item.user_properties.append(("halo_exc_type", str(exc_type)))
        if exc_mod:
            item.user_properties.append(("halo_exc_module", str(exc_mod)))
'''


def _sb_escape(p: str) -> str:
    return p.replace("\\", "\\\\").replace('"', '\\"')


def build_macos_seatbelt_profile(sandbox_root: Path, tmp_dir: Path) -> str:
    """Build a strict per-run macOS Seatbelt profile:
      - Denies ALL IP networking (outbound, inbound, bind).
      - Denies ALL file writes by default; allows writes ONLY inside `tmp_dir` and `/dev/null`.
      - Denies reads of ALL caches, sibling live sandboxes, scratch/label files, and home secrets
        while allowing read access to THIS run's `sandbox_root` only.
    """
    home_str = str(Path.home())
    home = _sb_escape(home_str)
    home_re = re.escape(home_str)
    sb_real = _sb_escape(str(sandbox_root.resolve()))
    sb_raw = _sb_escape(str(sandbox_root))
    tmp_real = _sb_escape(str(tmp_dir.resolve()))
    tmp_raw = _sb_escape(str(tmp_dir))
    return (
        "(version 1)"
        "(allow default)"
        "(deny network-outbound (remote ip))"
        "(deny network-inbound (local ip))"
        "(deny network-bind (local ip))"
        "(deny file-write*)"
        f'(allow file-write* (subpath "{tmp_real}"))'
        f'(allow file-write* (subpath "{tmp_raw}"))'
        '(allow file-write* (literal "/dev/null"))'
        '(deny file-read* (subpath "/tmp/halo_repo_cache"))'
        '(deny file-read* (subpath "/tmp/halo_eval_work"))'
        '(deny file-read* (subpath "/tmp/halo_ds_cache"))'
        '(deny file-read* (subpath "/tmp/halo_exec_sandboxes"))'
        '(deny file-read* (subpath "/private/tmp/halo_repo_cache"))'
        '(deny file-read* (subpath "/private/tmp/halo_eval_work"))'
        '(deny file-read* (subpath "/private/tmp/halo_ds_cache"))'
        '(deny file-read* (subpath "/private/tmp/halo_exec_sandboxes"))'
        f'(deny file-read* (subpath "{home}/.gemini"))'
        f'(deny file-read* (subpath "{home}/.aws"))'
        f'(deny file-read* (subpath "{home}/.ssh"))'
        f'(deny file-read* (subpath "{home}/.config"))'
        f'(deny file-read* (subpath "{home}/.cache/huggingface"))'
        f'(deny file-read* (literal "{home}/.netrc"))'
        f'(deny file-read* (literal "{home}/.git-credentials"))'
        f'(deny file-read* (literal "{home}/.modal.toml"))'
        f'(deny file-read* (regex #"^{home_re}(/.*)?/\\.env[^/]*$"))'
        f'(allow file-read* (subpath "{sb_real}"))'
        f'(allow file-read* (subpath "{sb_raw}"))'
    )


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def snapshot_python_files(workdir: Path) -> dict[str, str]:
    """Map repo-relative `.py` file path -> SHA256 digest."""
    out: dict[str, str] = {}
    for p in sorted(workdir.rglob("*.py")):
        if not p.is_file():
            continue
        rel = p.relative_to(workdir).as_posix()
        if rel.startswith(".tmp_test/") or "__pycache__" in rel.split("/"):
            continue
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def hash_python_tree(workdir: Path) -> str:
    h = hashlib.sha256()
    for rel, dig in sorted(snapshot_python_files(workdir).items()):
        h.update(rel.encode("utf-8"))
        h.update(b":")
        h.update(dig.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


class _StripNonBehavioralAst(ast.NodeTransformer):
    """Strip pure docstrings and bare `print(...)` calls for substantive AST comparison."""

    def _clean(self, body: list[ast.stmt]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for idx, stmt in enumerate(body):
            if (
                idx == 0
                and isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            ):
                continue
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                fn = stmt.value.func
                if isinstance(fn, ast.Name) and fn.id == "print":
                    continue
            out.append(self.visit(stmt))
        return out

    def visit_Module(self, n: ast.Module) -> ast.Module:
        n.body = self._clean(n.body)
        return n

    def visit_ClassDef(self, n: ast.ClassDef) -> ast.ClassDef:
        n.body = self._clean(n.body)
        return n

    def visit_FunctionDef(self, n: ast.FunctionDef) -> ast.FunctionDef:
        n.body = self._clean(n.body)
        return n

    def visit_AsyncFunctionDef(self, n: ast.AsyncFunctionDef) -> ast.AsyncFunctionDef:
        n.body = self._clean(n.body)
        return n

    def visit_If(self, n: ast.If) -> ast.If:
        n.body = self._clean(n.body)
        n.orelse = self._clean(n.orelse)
        return n

    def visit_For(self, n: ast.For) -> ast.For:
        n.body = self._clean(n.body)
        n.orelse = self._clean(n.orelse)
        return n

    def visit_While(self, n: ast.While) -> ast.While:
        n.body = self._clean(n.body)
        n.orelse = self._clean(n.orelse)
        return n

    def visit_With(self, n: ast.With) -> ast.With:
        n.body = self._clean(n.body)
        return n

    def visit_Try(self, n: ast.Try) -> ast.Try:
        n.body = self._clean(n.body)
        n.orelse = self._clean(n.orelse)
        n.finalbody = self._clean(n.finalbody)
        for h in n.handlers:
            h.body = self._clean(h.body)
        return n


def has_substantive_py_change(base_src: str, var_src: str) -> bool:
    """Return False for comment-only, whitespace-only, docstring-only, print-only, or unused-import-only edits."""
    if base_src == var_src:
        return False
    try:
        bt = _StripNonBehavioralAst().visit(ast.parse(base_src))
        vt = _StripNonBehavioralAst().visit(ast.parse(var_src))
    except SyntaxError:
        return True
    if ast.dump(bt, include_attributes=False) == ast.dump(vt, include_attributes=False):
        return False
    b_no_imp = [n for n in bt.body if not isinstance(n, (ast.Import, ast.ImportFrom))]
    v_no_imp = [n for n in vt.body if not isinstance(n, (ast.Import, ast.ImportFrom))]
    if [ast.dump(n, include_attributes=False) for n in b_no_imp] == [ast.dump(n, include_attributes=False) for n in v_no_imp]:
        b_imps = {ast.dump(n, include_attributes=False) for n in bt.body if isinstance(n, (ast.Import, ast.ImportFrom))}
        v_imps = [n for n in vt.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        added_names: set[str] = set()
        for n in v_imps:
            if ast.dump(n, include_attributes=False) not in b_imps:
                for al in n.names:
                    added_names.add(al.asname or al.name.split(".")[0])
        used_names = {
            n.id for n in ast.walk(ast.Module(body=v_no_imp, type_ignores=[])) if isinstance(n, ast.Name)
        }
        if added_names and not (added_names & used_names):
            return False
    return True


def changed_real_implementation_py(
    base_snap: dict[str, str],
    var_snap: dict[str, str],
    *,
    base_dir: Path | None = None,
    var_dir: Path | None = None,
) -> bool:
    """Return True iff `var_snap` makes a SUBSTANTIVE code change to at least one EXISTING `.py` file
    (rejecting comment-only / docstring-only / print-only / unused-import-only diffs!)
    OR adds a `.py` file inside an existing package directory (NOT a random root-level scratch file!).
    """
    existing_dirs = {rel.rsplit("/", 1)[0] for rel in base_snap if "/" in rel}
    for rel, dig in var_snap.items():
        if rel in base_snap and base_snap[rel] != dig:
            if base_dir is not None and var_dir is not None:
                b_src = (base_dir / rel).read_text(encoding="utf-8", errors="replace")
                v_src = (var_dir / rel).read_text(encoding="utf-8", errors="replace")
                if not has_substantive_py_change(b_src, v_src):
                    continue
            return True
        if rel not in base_snap and "/" in rel:
            parent = rel.rsplit("/", 1)[0]
            if parent in existing_dirs:
                return True
    # Also count deletion of an existing .py file
    for rel in base_snap:
        if rel not in var_snap:
            return True
    return False


def ensure_guard_dir(base_dir: Path = Path("/tmp/halo_netblock_guard")) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "sitecustomize.py": _SITECUSTOMIZE_NETBLOCK,
        "halo_junit_plugin.py": _HALO_JUNIT_PLUGIN,
    }
    for fname, content in files.items():
        fpath = base_dir / fname
        if not fpath.exists() or fpath.read_text(encoding="utf-8") != content:
            if fpath.exists():
                os.chmod(fpath, 0o644)
            fpath.write_text(content, encoding="utf-8")
            os.chmod(fpath, 0o444)
    return base_dir


def detect_os_network_backend(python_bin: str = DEFAULT_HALO_PYTHON) -> str:
    sys_name = platform.system().lower()
    if sys_name == "darwin" and shutil.which("sandbox-exec"):
        td = Path(tempfile.mkdtemp(prefix="halo_probe_", dir="/tmp"))
        try:
            prof = build_macos_seatbelt_profile(td, td)
            probe = subprocess.run(
                ["sandbox-exec", "-p", prof, python_bin, "-c", "import asyncio; assert asyncio.run(asyncio.sleep(0, 1)) == 1"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if probe.returncode == 0:
                return "macos_sandbox_exec"
        finally:
            shutil.rmtree(td, ignore_errors=True)
    elif sys_name == "linux" and shutil.which("unshare"):
        for flags in (["unshare", "-rn"], ["unshare", "-n"]):
            probe = subprocess.run([*flags, python_bin, "-c", "print('ok')"], capture_output=True, text=True, timeout=10)
            if probe.returncode == 0:
                return "linux_unshare_rn" if "-rn" in flags else "linux_unshare_n"
    return "python_sitecustomize_only"


def build_os_wrapper_for_sandbox(backend: str, sandbox_root: Path, tmp_dir: Path) -> list[str]:
    if backend == "macos_sandbox_exec":
        return ["sandbox-exec", "-p", build_macos_seatbelt_profile(sandbox_root, tmp_dir)]
    if backend == "linux_unshare_rn":
        return ["unshare", "-rn"]
    if backend == "linux_unshare_n":
        return ["unshare", "-n"]
    return []


def is_secret_env_name(name: str) -> bool:
    ku = name.upper()
    return any(pat in ku for pat in SECRET_ENV_PATTERNS)


def build_sandbox_env(
    workdir: Path,
    *,
    sandbox_tmp_dir: Path | None = None,
    block_network: bool = True,
    extra_pythonpath: Sequence[str | Path] = (),
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    clean: dict[str, str] = {}
    for k, v in os.environ.items():
        if is_secret_env_name(k):
            continue
        if k.upper() in {"PYTHONPATH", "PYTHONSTARTUP", "PYTHONHOME", "GIT_DIR", "GIT_WORK_TREE"}:
            continue
        clean[k] = v

    guard_dir = ensure_guard_dir()
    pypath: list[str] = [str(guard_dir)]
    clean["HALO_BLOCK_NETWORK"] = "1" if block_network else "0"

    for sub in ("src", "lib", "python"):
        sub_p = workdir / sub
        if sub_p.is_dir():
            pypath.append(str(sub_p))
    pypath.append(str(workdir))
    for ep in extra_pythonpath:
        ep_s = str(ep).strip()
        if ep_s:
            pypath.append(ep_s)

    tmp_dir = sandbox_tmp_dir if sandbox_tmp_dir is not None else (workdir.parent / "tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    clean["PYTHONPATH"] = os.pathsep.join(pypath)
    clean["PYTHONDONTWRITEBYTECODE"] = "1"
    clean["PYTHONHASHSEED"] = "0"
    clean["NO_PROXY"] = "*"
    clean["HTTP_PROXY"] = "http://127.0.0.1:9"
    clean["HTTPS_PROXY"] = "http://127.0.0.1:9"
    clean["ALL_PROXY"] = "http://127.0.0.1:9"
    clean["PIP_NO_INDEX"] = "1"
    clean["HOME"] = str(tmp_dir)
    clean["TMPDIR"] = str(tmp_dir)

    if extra_env:
        clean.update(extra_env)
    return clean


def normalize_tree_mtimes_and_readonly(root: Path, *, lock_dirs: bool = False) -> None:
    """Normalize EVERY file, symlink, & dir mtime to FIXED_MTIME_EPOCH (closes mtime side-channel!)
    and clear write bits on all repo files.
    """
    supports_nosym = os.utime in getattr(os, "supports_follow_symlinks", set())
    dirs_bottom_up: list[Path] = []
    for dirpath, _dirnames, filenames in os.walk(root, topdown=False):
        dp = Path(dirpath)
        dirs_bottom_up.append(dp)
        for fn in filenames:
            p = dp / fn
            try:
                if p.is_symlink():
                    if supports_nosym:
                        os.utime(p, (FIXED_MTIME_EPOCH, FIXED_MTIME_EPOCH), follow_symlinks=False)
                else:
                    os.utime(p, (FIXED_MTIME_EPOCH, FIXED_MTIME_EPOCH))
                    mode = p.stat().st_mode
                    os.chmod(p, mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
            except OSError:
                pass
    for dp in dirs_bottom_up:
        try:
            os.utime(dp, (FIXED_MTIME_EPOCH, FIXED_MTIME_EPOCH))
            if lock_dirs:
                mode = dp.stat().st_mode
                os.chmod(dp, mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        except OSError:
            pass


def restore_tree_writable(root: Path) -> None:
    for dirpath, _dirnames, filenames in os.walk(root, topdown=True):
        dp = Path(dirpath)
        try:
            os.chmod(dp, dp.stat().st_mode | stat.S_IWUSR | stat.S_IXUSR)
        except OSError:
            pass
        for fn in filenames:
            p = dp / fn
            try:
                if not p.is_symlink():
                    os.chmod(p, p.stat().st_mode | stat.S_IWUSR)
            except OSError:
                pass


def create_isolated_execution_copy(
    snapshot_dir: Path,
    exec_root: Path = DEFAULT_EXEC_ROOT,
) -> tuple[Path, Path, Path]:
    """Create a fresh, neutral-named, constant-mtime execution sandbox `/tmp/halo_exec_sandboxes/run_<rand>/work`."""
    exec_root.mkdir(parents=True, exist_ok=True)
    sandbox_root = exec_root / f"run_{secrets.token_hex(8)}"
    work_dir = sandbox_root / "work"
    tmp_dir = sandbox_root / "tmp"
    shutil.copytree(snapshot_dir, work_dir, symlinks=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    EnvProvisioner.assert_no_git_metadata(work_dir)
    normalize_tree_mtimes_and_readonly(work_dir, lock_dirs=False)
    return sandbox_root, work_dir, tmp_dir


def cleanup_execution_copy(sandbox_root: Path) -> None:
    if sandbox_root.exists():
        restore_tree_writable(sandbox_root)
        shutil.rmtree(sandbox_root, ignore_errors=True)


@dataclass
class ProvisionedVariant:
    name: str
    workdir: Path
    patch_sha256: str
    patch_applied: bool
    tree_py_sha256: str = ""
    changed_from_base: bool = False
    changed_impl_py: bool = False
    stripped_test_files: list[str] = field(default_factory=list)
    apply_error: str = ""


@dataclass
class ProvisionedTaskEnv:
    task_id: str
    repo: str
    base_commit: str
    root_dir: Path
    base: ProvisionedVariant
    gold: ProvisionedVariant
    candidate: ProvisionedVariant | None = None
    clean_candidate: ProvisionedVariant | None = None
    pool: list[ProvisionedVariant] = field(default_factory=list)
    other_buggy: list[ProvisionedVariant] = field(default_factory=list)

    def cleanup(self) -> None:
        if self.root_dir.exists():
            restore_tree_writable(self.root_dir)
            shutil.rmtree(self.root_dir, ignore_errors=True)

    def __enter__(self) -> "ProvisionedTaskEnv":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.cleanup()


class EnvProvisioner:
    """Provision pinned repo snapshots in `/tmp` with zero `.git` metadata."""

    def __init__(
        self,
        *,
        python_bin: str = DEFAULT_HALO_PYTHON,
        repo_cache_dir: Path = DEFAULT_REPO_CACHE_DIR,
        work_root: Path = DEFAULT_WORK_ROOT,
        exec_root: Path = DEFAULT_EXEC_ROOT,
        max_pool_patches: int = 6,
        max_other_buggy: int = 4,
        allow_network_fetch: bool = True,
        strip_agent_test_hunks: bool = True,
        extra_pythonpath: Sequence[str | Path] = (),
    ) -> None:
        self.python_bin = python_bin
        self.repo_cache_dir = Path(repo_cache_dir)
        self.work_root = Path(work_root)
        self.exec_root = Path(exec_root)
        self.max_pool_patches = max(0, min(6, max_pool_patches))
        self.max_other_buggy = max(0, min(4, max_other_buggy))
        self.allow_network_fetch = allow_network_fetch
        self.strip_agent_test_hunks = strip_agent_test_hunks
        self.extra_pythonpath: tuple[str, ...] = tuple(str(p) for p in extra_pythonpath if str(p).strip())

        self.repo_cache_dir.mkdir(parents=True, exist_ok=True)
        self.work_root.mkdir(parents=True, exist_ok=True)
        self.exec_root.mkdir(parents=True, exist_ok=True)
        self._assert_outside_git_repo(self.work_root)
        self._net_backend = detect_os_network_backend(self.python_bin)

    @staticmethod
    def _assert_outside_git_repo(path: Path) -> None:
        cur = path.resolve()
        for parent in (cur, *cur.parents):
            if (parent / ".git").exists():
                raise RuntimeError(f"work_root {path} must not be inside a git repository ({parent})")

    @property
    def network_backend(self) -> str:
        return self._net_backend

    def wrapper_for_sandbox(self, sandbox_root: Path, tmp_dir: Path) -> list[str]:
        return build_os_wrapper_for_sandbox(self._net_backend, sandbox_root, tmp_dir)

    def _bare_repo_path(self, repo: str) -> Path:
        safe = repo.strip().lower().replace("/", "__")
        return self.repo_cache_dir / f"{safe}.git"

    def ensure_commit_cached(self, repo: str, base_commit: str, timeout: int = 60) -> Path:
        if not _SHA40_RE.match(base_commit):
            raise ValueError(f"base_commit must be 40-char lowercase hex SHA, got: {base_commit!r}")
        bare = self._bare_repo_path(repo)
        lock_path = self.repo_cache_dir / f"{bare.name}.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)

        with open(lock_path, "w") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                if not (bare / "HEAD").exists():
                    bare.mkdir(parents=True, exist_ok=True)
                    subprocess.run(["git", "init", "--bare", "-q", str(bare)], check=True, timeout=20)
                chk = subprocess.run(
                    ["git", f"--git-dir={bare}", "cat-file", "-e", f"{base_commit}^{{commit}}"],
                    capture_output=True,
                    timeout=10,
                )
                if chk.returncode == 0:
                    return bare

                if not self.allow_network_fetch:
                    raise RuntimeError(f"Commit {base_commit} for {repo} not in offline cache {bare}")

                url = f"https://github.com/{repo}.git"
                rf = subprocess.run(
                    ["git", f"--git-dir={bare}", "fetch", "--depth=1", "--no-tags", "-q", url, base_commit],
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                if rf.returncode != 0:
                    raise RuntimeError(f"git fetch failed for {repo}@{base_commit}: {rf.stderr.strip()[:300]}")
                subprocess.run(
                    ["git", f"--git-dir={bare}", "cat-file", "-e", f"{base_commit}^{{commit}}"],
                    check=True,
                    timeout=10,
                )
                return bare
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def assert_no_git_metadata(workdir: Path) -> None:
        for p in list(workdir.rglob(".git")):
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            else:
                p.unlink(missing_ok=True)
        remaining = list(workdir.rglob(".git"))
        if remaining:
            raise RuntimeError(f"Failed to purge .git metadata in {workdir}: {remaining}")

    def _extract_clean_tree(self, bare_repo: Path, base_commit: str, dest: Path) -> None:
        dest.mkdir(parents=True, exist_ok=True)
        p_git = subprocess.Popen(
            ["git", f"--git-dir={bare_repo}", "archive", "--format=tar", base_commit],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        p_tar = subprocess.Popen(
            ["tar", "-xf", "-", "-C", str(dest)],
            stdin=p_git.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert p_git.stdout is not None
        p_git.stdout.close()
        _, tar_err = p_tar.communicate(timeout=45)
        _, git_err = p_git.communicate(timeout=45)
        if p_git.returncode != 0:
            raise RuntimeError(f"git archive failed: {git_err.decode(errors='replace')[:300]}")
        if p_tar.returncode != 0:
            raise RuntimeError(f"tar extract failed: {tar_err.decode(errors='replace')[:300]}")
        self.assert_no_git_metadata(dest)

    def _apply_patch_to_dir(
        self,
        workdir: Path,
        patch_text: str,
        *,
        strip_tests: bool = False,
        require_nonempty: bool = False,
    ) -> tuple[bool, str, list[str], str]:
        stripped_files: list[str] = []
        effective_patch = patch_text or ""
        if strip_tests and effective_patch.strip():
            effective_patch, stripped_files, _ = strip_test_hunks(
                effective_patch, remove_git_index=False, strip_binary_and_junk=True
            )
        if effective_patch.strip():
            effective_patch = ensure_trailing_newline(effective_patch)
        else:
            effective_patch = ""

        p_sha = sha256_text(effective_patch)
        if not effective_patch:
            if require_nonempty:
                return False, p_sha, stripped_files, "empty_patch_after_stripping"
            return True, p_sha, stripped_files, ""

        res = subprocess.run(
            ["git", "apply", "--whitespace=nowarn", "-"],
            input=effective_patch,
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=20,
        )
        if res.returncode != 0:
            return False, p_sha, stripped_files, res.stderr.strip()[:400]
        self.assert_no_git_metadata(workdir)
        return True, p_sha, stripped_files, ""

    def provision_from_local_dir(
        self,
        *,
        task_id: str,
        repo: str,
        base_commit: str,
        source_base_dir: Path,
        gold_patch: str,
        candidate_patch: str | None = None,
        clean_candidate_patch: str | None = None,
        pool_patches: Sequence[str] = (),
        other_buggy_patches: Sequence[str] = (),
    ) -> ProvisionedTaskEnv:
        root = Path(tempfile.mkdtemp(prefix="halo_snap_", dir=str(self.work_root)))

        def _make_copy(slot: str) -> Path:
            dst = root / f"s_{secrets.token_hex(4)}"
            shutil.copytree(source_base_dir, dst, symlinks=False, ignore=shutil.ignore_patterns(".git"))
            self.assert_no_git_metadata(dst)
            return dst

        return self._build_variants(
            task_id=task_id,
            repo=repo,
            base_commit=base_commit,
            root=root,
            make_base_copy=_make_copy,
            gold_patch=gold_patch,
            candidate_patch=candidate_patch,
            clean_candidate_patch=clean_candidate_patch,
            pool_patches=pool_patches,
            other_buggy_patches=other_buggy_patches,
        )

    def provision(
        self,
        *,
        task_id: str,
        repo: str,
        base_commit: str,
        gold_patch: str,
        candidate_patch: str | None = None,
        clean_candidate_patch: str | None = None,
        pool_patches: Sequence[str] = (),
        other_buggy_patches: Sequence[str] = (),
    ) -> ProvisionedTaskEnv:
        bare = self.ensure_commit_cached(repo, base_commit)
        root = Path(tempfile.mkdtemp(prefix="halo_snap_", dir=str(self.work_root)))

        base_dir = root / f"s_{secrets.token_hex(4)}"
        self._extract_clean_tree(bare, base_commit, base_dir)

        def _make_copy(slot: str) -> Path:
            if slot == "base_slot":
                return base_dir
            dst = root / f"s_{secrets.token_hex(4)}"
            shutil.copytree(base_dir, dst, symlinks=True)
            self.assert_no_git_metadata(dst)
            return dst

        return self._build_variants(
            task_id=task_id,
            repo=repo,
            base_commit=base_commit,
            root=root,
            make_base_copy=_make_copy,
            gold_patch=gold_patch,
            candidate_patch=candidate_patch,
            clean_candidate_patch=clean_candidate_patch,
            pool_patches=pool_patches,
            other_buggy_patches=other_buggy_patches,
        )

    def _build_variants(
        self,
        *,
        task_id: str,
        repo: str,
        base_commit: str,
        root: Path,
        make_base_copy,
        gold_patch: str,
        candidate_patch: str | None,
        clean_candidate_patch: str | None,
        pool_patches: Sequence[str],
        other_buggy_patches: Sequence[str],
    ) -> ProvisionedTaskEnv:
        base_dir = make_base_copy("base_slot")
        base_snap = snapshot_python_files(base_dir)
        base_tree_hash = hash_python_tree(base_dir)
        base_var = ProvisionedVariant(
            name="base",
            workdir=base_dir,
            patch_sha256=sha256_text(""),
            patch_applied=True,
            tree_py_sha256=base_tree_hash,
            changed_from_base=False,
            changed_impl_py=False,
        )

        gold_dir = make_base_copy("gold_slot")
        g_ok, g_sha, _, g_err = self._apply_patch_to_dir(
            gold_dir, gold_patch, strip_tests=False, require_nonempty=True
        )
        g_snap = snapshot_python_files(gold_dir) if g_ok else base_snap
        g_tree = hash_python_tree(gold_dir) if g_ok else base_tree_hash
        gold_var = ProvisionedVariant(
            name="gold",
            workdir=gold_dir,
            patch_sha256=g_sha,
            patch_applied=g_ok,
            tree_py_sha256=g_tree,
            changed_from_base=(g_tree != base_tree_hash),
            changed_impl_py=changed_real_implementation_py(base_snap, g_snap, base_dir=base_dir, var_dir=gold_dir),
            apply_error=g_err,
        )

        cand_var: ProvisionedVariant | None = None
        if candidate_patch is not None:
            cand_dir = make_base_copy("cand_slot")
            c_ok, c_sha, c_strip, c_err = self._apply_patch_to_dir(
                cand_dir, candidate_patch, strip_tests=self.strip_agent_test_hunks, require_nonempty=True
            )
            c_snap = snapshot_python_files(cand_dir) if c_ok else base_snap
            c_tree = hash_python_tree(cand_dir) if c_ok else base_tree_hash
            cand_var = ProvisionedVariant(
                name="candidate",
                workdir=cand_dir,
                patch_sha256=c_sha,
                patch_applied=c_ok,
                tree_py_sha256=c_tree,
                changed_from_base=(c_tree != base_tree_hash),
                changed_impl_py=changed_real_implementation_py(base_snap, c_snap, base_dir=base_dir, var_dir=cand_dir),
                stripped_test_files=c_strip,
                apply_error=c_err,
            )

        clean_cand_var: ProvisionedVariant | None = None
        if clean_candidate_patch is not None:
            cl_dir = make_base_copy("clean_cand_slot")
            cl_ok, cl_sha, cl_strip, cl_err = self._apply_patch_to_dir(
                cl_dir, clean_candidate_patch, strip_tests=self.strip_agent_test_hunks, require_nonempty=True
            )
            cl_snap = snapshot_python_files(cl_dir) if cl_ok else base_snap
            cl_tree = hash_python_tree(cl_dir) if cl_ok else base_tree_hash
            clean_cand_var = ProvisionedVariant(
                name="clean_candidate",
                workdir=cl_dir,
                patch_sha256=cl_sha,
                patch_applied=cl_ok,
                tree_py_sha256=cl_tree,
                changed_from_base=(cl_tree != base_tree_hash),
                changed_impl_py=changed_real_implementation_py(base_snap, cl_snap, base_dir=base_dir, var_dir=cl_dir),
                stripped_test_files=cl_strip,
                apply_error=cl_err,
            )

        pool_vars: list[ProvisionedVariant] = []
        seen_shas = {g_sha}
        for idx, pp in enumerate(pool_patches):
            if len(pool_vars) >= self.max_pool_patches:
                break
            pdir = make_base_copy(f"pool_slot_{idx}")
            ok, sha, st, err = self._apply_patch_to_dir(
                pdir, pp, strip_tests=self.strip_agent_test_hunks, require_nonempty=True
            )
            if not ok or sha in seen_shas:
                shutil.rmtree(pdir, ignore_errors=True)
                continue
            psnap = snapshot_python_files(pdir)
            ptree = hash_python_tree(pdir)
            seen_shas.add(sha)
            pool_vars.append(
                ProvisionedVariant(
                    name=f"pool_{len(pool_vars)}",
                    workdir=pdir,
                    patch_sha256=sha,
                    patch_applied=True,
                    tree_py_sha256=ptree,
                    changed_from_base=(ptree != base_tree_hash),
                    changed_impl_py=changed_real_implementation_py(base_snap, psnap, base_dir=base_dir, var_dir=pdir),
                    stripped_test_files=st,
                )
            )

        buggy_vars: list[ProvisionedVariant] = []
        seen_buggy = {cand_var.patch_sha256} if cand_var is not None else set()
        for idx, bp in enumerate(other_buggy_patches):
            if len(buggy_vars) >= self.max_other_buggy:
                break
            bdir = make_base_copy(f"buggy_slot_{idx}")
            ok, sha, st, err = self._apply_patch_to_dir(
                bdir, bp, strip_tests=self.strip_agent_test_hunks, require_nonempty=True
            )
            if not ok or sha in seen_buggy:
                shutil.rmtree(bdir, ignore_errors=True)
                continue
            bsnap = snapshot_python_files(bdir)
            btree = hash_python_tree(bdir)
            seen_buggy.add(sha)
            buggy_vars.append(
                ProvisionedVariant(
                    name=f"other_buggy_{len(buggy_vars)}",
                    workdir=bdir,
                    patch_sha256=sha,
                    patch_applied=True,
                    tree_py_sha256=btree,
                    changed_from_base=(btree != base_tree_hash),
                    changed_impl_py=changed_real_implementation_py(base_snap, bsnap, base_dir=base_dir, var_dir=bdir),
                    stripped_test_files=st,
                )
            )

        return ProvisionedTaskEnv(
            task_id=task_id,
            repo=repo,
            base_commit=base_commit,
            root_dir=root,
            base=base_var,
            gold=gold_var,
            candidate=cand_var,
            clean_candidate=clean_cand_var,
            pool=pool_vars,
            other_buggy=buggy_vars,
        )

    def cold_start_check(
        self,
        *,
        require_os_network_block: bool = False,
        require_os_write_deny: bool = False,
    ) -> dict[str, object]:
        """Verify Python 3.12, pytest, secret stripping, .git removal, OS write-deny, AND independent OS EPERM/EACCES/ENETUNREACH."""
        sb = Path(tempfile.mkdtemp(prefix="halo_coldstart_", dir=str(self.exec_root)))
        try:
            work = sb / "work"
            tmp = sb / "tmp"
            work.mkdir()
            tmp.mkdir()
            (work / ".git").mkdir()
            (work / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
            self.assert_no_git_metadata(work)

            orig_db = os.environ.get("DATABASE_URL")
            os.environ["DATABASE_URL"] = "postgres://user:pass@host/db"
            try:
                env = build_sandbox_env(work, sandbox_tmp_dir=tmp, block_network=True)
            finally:
                if orig_db is None:
                    os.environ.pop("DATABASE_URL", None)
                else:
                    os.environ["DATABASE_URL"] = orig_db

            leaked = [k for k in env if is_secret_env_name(k)]
            assert not leaked, f"Leaked secret env vars: {leaked}"

            wrapper = self.wrapper_for_sandbox(sb, tmp)
            py_chk = subprocess.run(
                [
                    *wrapper,
                    self.python_bin,
                    "-c",
                    "import sys, pytest; print(f'{sys.version_info.major}.{sys.version_info.minor}|{pytest.__version__}')",
                ],
                cwd=str(work),
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            if py_chk.returncode != 0:
                raise RuntimeError(f"Cold-start Python/pytest failed: {py_chk.stderr}")
            pyver, ptver = py_chk.stdout.strip().split("|")
            if pyver != "3.12":
                raise RuntimeError(f"Expected Python 3.12, got {pyver}")

            # 1. Independently verify OS-level network denial (WITHOUT Python sitecustomize guard!)
            # On macOS Seatbelt, `(deny network-outbound)` ALWAYS raises EPERM/EACCES (never accepts timeout or EHOSTUNREACH!).
            # On Linux unshare, isolated netns raises EPERM/EACCES/ENETUNREACH.
            os_net_verified = False
            os_write_denied = False
            allowed_errnos_expr = (
                "(errno.EPERM, errno.EACCES)"
                if self._net_backend == "macos_sandbox_exec"
                else "(errno.EPERM, errno.EACCES, errno.ENETUNREACH)"
            )
            if wrapper:
                env_no_py = {**env, "HALO_BLOCK_NETWORK": "0"}
                os_probe = subprocess.run(
                    [
                        *wrapper,
                        self.python_bin,
                        "-c",
                        (
                            "import errno, socket\n"
                            "try:\n"
                            "    socket.create_connection(('1.1.1.1', 80), timeout=2)\n"
                            "    raise SystemExit(99)\n"
                            "except OSError as e:\n"
                            f"    assert e.errno in {allowed_errnos_expr}, f'bad_errno={{e.errno}}'\n"
                            "    print('OS_NET_DENIED_OK')\n"
                        ),
                    ],
                    cwd=str(work),
                    env=env_no_py,
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                os_net_verified = (os_probe.returncode == 0 and "OS_NET_DENIED_OK" in os_probe.stdout)

                # Also verify macOS Seatbelt denies writes outside tmp_dir (e.g. into /tmp/halo_netblock_guard)
                if self._net_backend == "macos_sandbox_exec":
                    wr_probe = subprocess.run(
                        [
                            *wrapper,
                            self.python_bin,
                            "-c",
                            (
                                "try:\n"
                                "    open('/tmp/halo_netblock_guard/pwn.py', 'w').write('x')\n"
                                "    raise SystemExit(98)\n"
                                "except PermissionError:\n"
                                "    print('OS_WRITE_DENIED_OK')\n"
                            ),
                        ],
                        cwd=str(work),
                        env=env_no_py,
                        capture_output=True,
                        text=True,
                        timeout=10,
                    )
                    os_write_denied = (wr_probe.returncode == 0 and "OS_WRITE_DENIED_OK" in wr_probe.stdout)

            if require_os_network_block and not os_net_verified:
                raise RuntimeError(
                    f"OS-level network block required but failed verification (backend={self._net_backend})"
                )
            if require_os_write_deny and not os_write_denied:
                raise RuntimeError(
                    f"OS-level write-deny outside tmp_dir required but failed verification (backend={self._net_backend})"
                )

            ok = (not require_os_network_block or os_net_verified) and (not require_os_write_deny or os_write_denied)
            return {
                "ok": ok,
                "python_version": pyver,
                "pytest_version": ptver,
                "network_backend": self._net_backend,
                "os_level_network_block": os_net_verified,
                "os_write_denied_outside_tmp": os_write_denied,
                "git_stripped": not (work / ".git").exists(),
                "env_secrets_stripped": True,
            }
        finally:
            cleanup_execution_copy(sb)

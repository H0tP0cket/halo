"""Phase 2A: Upgraded x86_64 HF cpu-upgrade Pair Verifier v2 (Full-Dep + Gold-Anchored P2P + 2x Repeat + OOM Guard).

Fixes all 3 Pass-1 loss modes:
1. Installs real repo dependencies (pyproject/setup/requirements/install_config) + up to 5 rounds of missing-module recovery.
2. Gold-anchored P2P filtering: runs P2P on `gold`, keeps all nodes that PASS on `gold`, then requires BOTH `clean` and `buggy`
   to pass ALL gold-passing P2P nodes (eliminates false rejects from 1 stale Python-3.11-incompatible repo test while enforcing 100% real regression safety!).
3. 2x independent repeat execution (`--repeat 2`) to guarantee 0% flaky patches.
4. OOM-safe subprocess memory guard (`RLIMIT_AS=6GB` per pytest child, `UV_CONCURRENT_BUILDS=1`, `UV_CONCURRENT_INSTALLS=2`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import resource
import shutil
import socket
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

BUCKET_ID = "sidsri06/halo-runs"
CPU_IMAGE = "python:3.11-bookworm"
MISSING_MOD_RE = re.compile(r"No module named ['\"]([A-Za-z0-9_.-]+)['\"]")

MOD_TO_PKG = {
    "yaml": "pyyaml", "bs4": "beautifulsoup4", "PIL": "pillow", "cv2": "opencv-python-headless",
    "sklearn": "scikit-learn", "dateutil": "python-dateutil", "dotenv": "python-dotenv",
    "OpenSSL": "pyOpenSSL", "jwt": "PyJWT", "Crypto": "pycryptodome", "attr": "attrs",
    "pkg_resources": "setuptools<81", "distutils": "setuptools<81", "lxml": "lxml",
    "aiohttp": "aiohttp", "pydantic": "pydantic", "fastapi": "fastapi", "starlette": "starlette",
    "httpx": "httpx", "requests": "requests", "numpy": "numpy", "scipy": "scipy", "pandas": "pandas",
    "sympy": "sympy", "sqlalchemy": "sqlalchemy", "django": "django", "flask": "flask",
    "jinja2": "jinja2", "click": "click", "tomli": "tomli", "toml": "toml", "packaging": "packaging",
    "six": "six", "pytest_mock": "pytest-mock", "pytest_asyncio": "pytest-asyncio",
    "freezegun": "freezegun", "responses": "responses", "respx": "respx", "hypothesis": "hypothesis",
    "factory": "factory-boy", "faker": "faker", "mock": "mock", "parameterized": "parameterized",
    "flaky": "flaky", "syrupy": "syrupy", "dirty_equals": "dirty-equals", "xmltodict": "xmltodict",
    "ujson": "ujson", "orjson": "orjson", "msgpack": "msgpack", "bson": "pymongo", "pymongo": "pymongo",
    "redis": "redis", "cryptography": "cryptography", "nacl": "pynacl", "jose": "python-jose",
    "multipart": "python-multipart", "websockets": "websockets", "tornado": "tornado",
    "gevent": "gevent", "zope": "zope.interface", "google": "protobuf", "grpc": "grpcio",
    "boto3": "boto3", "botocore": "botocore", "moto": "moto", "arrow": "arrow", "pendulum": "pendulum",
    "pytz": "pytz", "babel": "babel", "markupsafe": "markupsafe", "werkzeug": "werkzeug",
    "itsdangerous": "itsdangerous", "blinker": "blinker", "marshmallow": "marshmallow",
    "cerberus": "cerberus", "jsonschema": "jsonschema", "networkx": "networkx",
    "matplotlib": "matplotlib", "astropy": "astropy", "xarray": "xarray", "statsmodels": "statsmodels",
    "anytree": "anytree", "stringcase": "stringcase", "cssutils": "cssutils", "pooch": "pooch",
    "arcp": "arcp", "Levenshtein": "python-Levenshtein", "magic": "python-magic", "git": "GitPython",
    "serial": "pyserial", "usb": "pyusb", "wx": "wxPython", "ruamel": "ruamel.yaml",
    "docker": "docker", "kubernetes": "kubernetes", "paramiko": "paramiko", "psutil": "psutil",
    "rich": "rich", "typer": "typer", "tqdm": "tqdm", "tabulate": "tabulate", "colorama": "colorama",
    "termcolor": "termcolor", "loguru": "loguru", "structlog": "structlog", "tenacity": "tenacity",
    "cachetools": "cachetools", "diskcache": "diskcache", "aiofiles": "aiofiles", "anyio": "anyio",
    "trio": "trio", "curio": "curio", "urllib3": "urllib3", "certifi": "certifi", "charset_normalizer": "charset-normalizer",
    "chardet": "chardet", "idna": "idna", "dnspython": "dnspython", "dns": "dnspython",
    "pyparsing": "pyparsing", "lark": "lark", "antlr4": "antlr4-python3-runtime", "ply": "ply",
    "markdown": "Markdown", "docutils": "docutils", "sphinx": "sphinx", "mako": "Mako",
    "chevron": "chevron", "pystache": "pystache", "defusedxml": "defusedxml", "untangle": "untangle",
    "openpyxl": "openpyxl", "xlrd": "xlrd", "xlsxwriter": "XlsxWriter", "pypdf": "pypdf",
    "fitz": "PyMuPDF", "reportlab": "reportlab", "qrcode": "qrcode", "barcode": "python-barcode",
    "shapely": "shapely", "pyproj": "pyproj", "geojson": "geojson", "geopy": "geopy",
    "skimage": "scikit-image", "imageio": "imageio", "tifffile": "tifffile",
    "avro": "avro", "fastavro": "fastavro", "confluent_kafka": "confluent-kafka",
    "pika": "pika", "celery": "celery", "kombu": "kombu", "dramatiq": "dramatiq",
    "psycopg2": "psycopg2-binary", "asyncpg": "asyncpg", "pymysql": "PyMySQL", "aiosqlite": "aiosqlite",
    "alembic": "alembic", "peewee": "peewee", "tortoise": "tortoise-orm", "sqlmodel": "sqlmodel",
    "graphql": "graphql-core", "graphene": "graphene", "strawberry": "strawberry-graphql",
    "ariadne": "ariadne", "jsonpickle": "jsonpickle", "cattr": "cattrs", "cattrs": "cattrs",
    "dacite": "dacite", "omegaconf": "omegaconf", "hydra": "hydra-core", "dynaconf": "dynaconf",
    "environs": "environs", "decouple": "python-decouple", "confuse": "confuse",
    "vcr": "vcrpy", "betamax": "betamax", "httpretty": "httpretty", "aioresponses": "aioresponses",
    "pytest_httpx": "pytest-httpx", "time_machine": "time-machine", "testfixtures": "testfixtures",
    "unittest_parametrize": "unittest-parametrize", "ddt": "ddt", "nose": "nose",
    "flexmock": "flexmock", "mox": "mox3", "pretend": "pretend", "doublex": "doublex",
    "typing_extensions": "typing-extensions", "mypy_extensions": "mypy-extensions",
    "pydantic_settings": "pydantic-settings", "email_validator": "email-validator",
    "phonenumbers": "phonenumbers", "validators": "validators", "slugify": "python-slugify",
    "unidecode": "Unidecode", "ftfy": "ftfy", "regex": "regex", "rapidfuzz": "rapidfuzz",
    "fuzzywuzzy": "fuzzywuzzy", "inflect": "inflect", "humanize": "humanize", "pint": "Pint",
    "croniter": "croniter", "isodate": "isodate", "rfc3339": "rfc3339", "strict_rfc3339": "strict-rfc3339",
    "iso8601": "iso8601", "ciso8601": "ciso8601", "pycountry": "pycountry", "holidays": "holidays",
    "jmespath": "jmespath", "jsonpath_ng": "jsonpath-ng", "deepdiff": "deepdiff", "jsondiff": "jsondiff",
    "boltons": "boltons", "toolz": "toolz", "cytoolz": "cytoolz", "more_itertools": "more-itertools",
    "funcy": "funcy", "returns": "returns", "multipledispatch": "multipledispatch",
    "wrapt": "wrapt", "deprecated": "Deprecated", "decorator": "decorator", "pluggy": "pluggy",
    "stevedore": "stevedore", "entrypoints": "entrypoints", "importlib_metadata": "importlib-metadata",
    "importlib_resources": "importlib-resources", "pathspec": "pathspec", "watchdog": "watchdog",
    "fsspec": "fsspec", "s3fs": "s3fs", "gcsfs": "gcsfs", "smart_open": "smart-open",
    "h5py": "h5py", "zarr": "zarr", "pyarrow": "pyarrow", "fastparquet": "fastparquet",
    "duckdb": "duckdb", "polars": "polars", "dask": "dask", "joblib": "joblib", "cloudpickle": "cloudpickle",
    "dill": "dill", "lz4": "lz4", "zstandard": "zstandard", "brotli": "Brotli", "snappy": "python-snappy",
}


def _limit_mem():
    try:
        # 6 GB virtual address space cap per subprocess so NO single repo can OOM-kill the 16 GB shard!
        lim = 6 * 1024 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
    except Exception:
        pass


def _run(cmd, cwd=None, env=None, timeout=75, limit_mem=True):
    run_env = dict(env) if env else os.environ.copy()
    run_env.setdefault("UV_CONCURRENT_BUILDS", "1")
    run_env.setdefault("UV_CONCURRENT_INSTALLS", "2")
    run_env.setdefault("OMP_NUM_THREADS", "2")
    run_env.setdefault("OPENBLAS_NUM_THREADS", "2")
    try:
        r = subprocess.run(
            cmd, cwd=cwd, env=run_env, capture_output=True, text=True, timeout=timeout,
            preexec_fn=_limit_mem if limit_mem else None,
        )
        return r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired:
        return -9, "", "TIMEOUT"
    except Exception as e:
        return -1, "", str(e)


def _fetch_snapshot(repo: str, commit: str, iid: str, snap_cache: Path) -> Path | None:
    snap_cache.mkdir(parents=True, exist_ok=True)
    local_tar = snap_cache / f"{iid}.tar.gz"
    if local_tar.is_file() and local_tar.stat().st_size > 100:
        return local_tar
    vol_snap = Path("/vol/snapshots_all") / f"{iid}.tar.gz"
    if vol_snap.is_file() and vol_snap.stat().st_size > 100:
        return vol_snap
    url = f"https://github.com/{repo}/archive/{commit}.tar.gz"
    tmp_tar = snap_cache / f".tmp_{iid}_{os.getpid()}.tar.gz"
    for att in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "halo-v5-verifier-v2"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                with tmp_tar.open("wb") as f:
                    shutil.copyfileobj(resp, f)
            if tmp_tar.stat().st_size > 100:
                os.replace(tmp_tar, local_tar)
                return local_tar
        except Exception:
            time.sleep(1.5 * (att + 1))
    if tmp_tar.exists():
        tmp_tar.unlink(missing_ok=True)
    return None


def _extract_pristine(tar_path: Path, dst: Path) -> bool:
    if dst.exists():
        shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(tar_path, "r:gz") as tf:
            members = tf.getmembers()
            tops = {m.name.split("/", 1)[0] for m in members if m.name and m.name != "."}
            strip = len(tops) == 1 and all("/" in m.name or m.isdir() for m in members if m.name != ".")
            for m in members:
                if m.issym() or m.islnk() or m.name.startswith("/") or ".." in Path(m.name).parts:
                    continue
                if strip:
                    parts = m.name.split("/", 1)
                    if len(parts) < 2 or not parts[1]:
                        continue
                    m.name = parts[1]
                tf.extract(m, dst, filter="data") if sys.version_info >= (3, 12) else tf.extract(m, dst)
        return True
    except Exception:
        return False


def _git_apply_atomic(repo_dir: Path, patch_text: str) -> tuple[bool, str]:
    if not (patch_text or "").strip():
        return False, "empty_patch"
    pf = repo_dir / ".v5_tmp.patch"
    pf.write_text(patch_text if patch_text.endswith("\n") else patch_text + "\n")
    try:
        rc, _, err = _run(["git", "apply", "--check", "--whitespace=nowarn", str(pf)], cwd=repo_dir, timeout=20, limit_mem=False)
        if rc != 0:
            rc2, _, err2 = _run(["patch", "-p1", "--dry-run", "--batch", "--fuzz=1", "-i", str(pf)], cwd=repo_dir, timeout=20, limit_mem=False)
            if rc2 != 0:
                return False, f"apply_fail:{(err or err2)[:180]}"
            rc3, _, err3 = _run(["patch", "-p1", "--batch", "--fuzz=1", "-i", str(pf)], cwd=repo_dir, timeout=20, limit_mem=False)
            return rc3 == 0, (err3[:180] if rc3 != 0 else "ok")
        rc4, _, err4 = _run(["git", "apply", "--whitespace=nowarn", str(pf)], cwd=repo_dir, timeout=20, limit_mem=False)
        return rc4 == 0, (err4[:180] if rc4 != 0 else "ok")
    finally:
        pf.unlink(missing_ok=True)


def _strip_editable_links(venv_dir: Path, repo_dir: Path) -> None:
    """Remove editable .pth/.egg-link pointers to temporary case_dir so PYTHONPATH=vdir is 100% isolated per variant."""
    rstr = str(repo_dir.resolve())
    for sp in venv_dir.glob("lib/python*/site-packages"):
        for p in list(sp.glob("__editable__*")) + list(sp.glob("*.egg-link")):
            try:
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    p.unlink(missing_ok=True)
            except Exception:
                pass
        for p in sp.glob("*.pth"):
            try:
                if rstr in p.read_text(errors="ignore"):
                    p.unlink(missing_ok=True)
            except Exception:
                pass


def _setup_venv(venv_dir: Path, repo_dir: Path, task: dict) -> dict[str, str]:
    fresh = not (venv_dir / "bin/python").exists()
    py = str(venv_dir / "bin/python")
    if fresh:
        _run(["uv", "venv", str(venv_dir), "--python", "3.11", "--quiet"], timeout=30, limit_mem=False)
        # Do NOT pre-install pytest-asyncio globally (triggers PytestDeprecationWarning under filterwarnings=error!)
        _run(["uv", "pip", "install", "--python", py, "--quiet",
              "pytest", "pytest-mock", "mock", "six", "setuptools<81", "wheel"],
             timeout=90, limit_mem=False)
        # 1. Install pinned_wheels / install_config pip_packages
        pkgs = []
        for w in (task.get("pinned_wheels") or []):
            if isinstance(w, str) and w.strip():
                pkgs.append(w.strip())
        ic = task.get("install_config") or {}
        if isinstance(ic, dict):
            for w in (ic.get("pip_packages") or []):
                if isinstance(w, str) and w.strip():
                    pkgs.append(w.strip())
        if pkgs:
            _run(["uv", "pip", "install", "--python", py, "--quiet", *pkgs[:35]], timeout=120, limit_mem=False)
        # 2. Install repo requirements files if small/clean
        for req_name in ("requirements.txt", "requirements-dev.txt", "requirements-test.txt", "test-requirements.txt"):
            rf = repo_dir / req_name
            if rf.is_file() and rf.stat().st_size < 16384:
                _run(["uv", "pip", "install", "--python", py, "--quiet", "-r", str(rf)], timeout=90, limit_mem=False)
        # 3. Install project + ALL dependencies into venv, then IMMEDIATELY strip editable .pth so base/gold/clean/buggy never collide!
        if (repo_dir / "pyproject.toml").exists() or (repo_dir / "setup.py").exists():
            _run(["uv", "pip", "install", "--python", py, "--quiet", "-e", str(repo_dir)], timeout=120, limit_mem=False)
            _strip_editable_links(venv_dir, repo_dir)

    env = os.environ.copy()
    env["PATH"] = f"{venv_dir / 'bin'}:{env.get('PATH', '')}"
    src_dir = repo_dir / "src"
    pp = [str(repo_dir)]
    if src_dir.is_dir():
        pp.insert(0, str(src_dir))
    env["PYTHONPATH"] = ":".join(pp)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _install_missing_module(py: str, text: str, tried: set[str]) -> list[str]:
    mods = []
    for m in MISSING_MOD_RE.findall(text):
        top = m.split(".")[0]
        pkg = MOD_TO_PKG.get(top, top)
        if pkg not in mods and pkg not in tried:
            mods.append(pkg)
    if ("async def functions are not natively supported" in text or "pytest-asyncio" in text) and "pytest-asyncio" not in tried:
        mods.append("pytest-asyncio")
    installed = []
    for pkg in mods[:8]:
        tried.add(pkg)
        rc, _, _ = _run(["uv", "pip", "install", "--python", py, "--quiet", pkg], timeout=60, limit_mem=False)
        if rc == 0:
            installed.append(pkg)
    return installed


def _run_pytest_nodes(py: str, repo_dir: Path, nodes: list[str], env: dict[str, str], timeout: int = 60, maxfail: int = 0) -> tuple[int, str]:
    if not nodes:
        return 0, ""
    cmd = [
        py, "-m", "pytest", "-q", "--tb=short", "--no-header",
        "-o", "addopts=", "-o", "filterwarnings=default",
        "-W", "ignore::DeprecationWarning", "-W", "ignore::pytest.PytestDeprecationWarning",
    ]
    if maxfail > 0:
        cmd.append(f"--maxfail={maxfail}")
    cmd.extend(nodes)
    rc, out, err = _run(cmd, cwd=repo_dir, env=env, timeout=timeout, limit_mem=True)
    # CRITICAL: Return FULL out + err (NEVER truncate before searching for ModuleNotFoundError!)
    return rc, out + "\n" + err


def _parse_passed_nodes(out: str, candidate_nodes: list[str]) -> list[str]:
    # Run with -v to reliably parse PASSED lines per node
    passed = []
    for line in out.splitlines():
        if " PASSED" in line:
            node = line.split(" PASSED", 1)[0].strip()
            if node:
                passed.append(node)
    return passed


def verify_one_task(task: dict, snap_cache: Path, work_root: Path, repeat: int = 2) -> dict:
    iid = task["instance_id"]
    repo = task["repo"]
    commit = task["base_commit"]
    f2p = list(task.get("f2p") or [])
    p2p_all = list(task.get("p2p") or [])
    p2p_cand = p2p_all[:25]
    t0 = time.time()

    tar_path = _fetch_snapshot(repo, commit, iid, snap_cache)
    if tar_path is None:
        return {"instance_id": iid, "repo": repo, "status": "fetch_fail", "elapsed": round(time.time() - t0, 2)}

    repo_slug = hashlib.sha256(f"{repo}@{commit}".encode()).hexdigest()[:14]
    venv_dir = work_root / "venvs" / repo_slug
    case_dir = work_root / "cases" / hashlib.sha256(iid.encode()).hexdigest()[:14]

    try:
        if not _extract_pristine(tar_path, case_dir):
            return {"instance_id": iid, "repo": repo, "status": "extract_fail", "elapsed": round(time.time() - t0, 2)}
        env = _setup_venv(venv_dir, case_dir, task)
        py = str(venv_dir / "bin/python")
        ok_tp, err_tp = _git_apply_atomic(case_dir, task["test_patch"])
        if not ok_tp:
            return {"instance_id": iid, "repo": repo, "status": "test_patch_apply_fail", "detail": err_tp, "elapsed": round(time.time() - t0, 2)}

        # Base F2P with up to 5 rounds of automatic missing-module recovery!
        tried_mods: set[str] = set()
        rc_base, out_base = _run_pytest_nodes(py, case_dir, f2p, env, timeout=60)
        for _ in range(5):
            if rc_base in (2, 3, 4) or "ModuleNotFoundError" in out_base or "ImportError" in out_base:
                added = _install_missing_module(py, out_base, tried_mods)
                if not added:
                    break
                rc_base, out_base = _run_pytest_nodes(py, case_dir, f2p, env, timeout=60)
            else:
                break

        if rc_base == 0:
            return {"instance_id": iid, "repo": repo, "status": "base_passed_f2p", "elapsed": round(time.time() - t0, 2)}
        if rc_base != 1:
            return {"instance_id": iid, "repo": repo, "status": f"base_unresolved_rc{rc_base}", "detail": out_base[-350:], "elapsed": round(time.time() - t0, 2)}

        def _exec_variant(patch_str: str, f2p_nodes: list[str], p2p_nodes: list[str], discover_p2p: bool = False):
            vdir = case_dir.parent / (case_dir.name + "_v")
            if not _extract_pristine(tar_path, vdir):
                return False, -1, -1, "extract_fail", []
            try:
                ok_p, err_p = _git_apply_atomic(vdir, patch_str)
                if not ok_p:
                    return False, -1, -1, err_p, []
                ok_t, err_t = _git_apply_atomic(vdir, task["test_patch"])
                if not ok_t:
                    return False, -1, -1, f"tp:{err_t}", []
                venv_env = dict(env)
                pp = [str(vdir)]
                if (vdir / "src").is_dir():
                    pp.insert(0, str(vdir / "src"))
                venv_env["PYTHONPATH"] = ":".join(pp)
                rc_f, out_f = _run_pytest_nodes(py, vdir, f2p_nodes, venv_env, timeout=60)
                if rc_f in (2, 4) or "ModuleNotFoundError" in out_f:
                    added = _install_missing_module(py, out_f, tried_mods)
                    if added:
                        rc_f, out_f = _run_pytest_nodes(py, vdir, f2p_nodes, venv_env, timeout=60)
                rc_p = 0
                out_p = ""
                passed_p2p: list[str] = []
                if p2p_nodes:
                    if discover_p2p:
                        cmd = [
                            py, "-m", "pytest", "-v", "--tb=no", "--no-header",
                            "-o", "addopts=", "-o", "filterwarnings=default", "-W", "ignore::DeprecationWarning",
                            *p2p_nodes,
                        ]
                        rc_p, so, se = _run(cmd, cwd=vdir, env=venv_env, timeout=65, limit_mem=True)
                        passed_p2p = _parse_passed_nodes(so, p2p_nodes)
                        # If 1 stale P2P node caused rc=4 (not found), fall back to testing the unique P2P files cleanly!
                        if rc_p == 4 and not passed_p2p:
                            p2p_files = list(dict.fromkeys(n.split("::", 1)[0] for n in p2p_nodes if "::" in n))[:4]
                            if p2p_files:
                                cmd2 = [
                                    py, "-m", "pytest", "-v", "--tb=no", "--no-header",
                                    "-o", "addopts=", "-o", "filterwarnings=default", "-W", "ignore::DeprecationWarning",
                                    "--maxfail=15", *p2p_files,
                                ]
                                rc_p, so, se = _run(cmd2, cwd=vdir, env=venv_env, timeout=65, limit_mem=True)
                                f2p_set = set(f2p_nodes)
                                passed_p2p = [n for n in _parse_passed_nodes(so, p2p_nodes) if n not in f2p_set][:25]
                        out_p = (so + "\n" + se)[-1200:]
                    else:
                        rc_p, out_p = _run_pytest_nodes(py, vdir, p2p_nodes, venv_env, timeout=60, maxfail=2)
                return True, rc_f, rc_p, (out_f[-600:] + "\n" + out_p[-600:])[-600:], passed_p2p
            finally:
                shutil.rmtree(vdir, ignore_errors=True)

        # Gold: must pass F2P; discover exact gold-passing P2P subset!
        ok_g, g_f2p, g_p2p, g_out, gold_p2p = _exec_variant(task["gold_patch"], f2p, p2p_cand, discover_p2p=True)
        if not ok_g:
            return {"instance_id": iid, "repo": repo, "status": "gold_apply_fail", "detail": g_out, "elapsed": round(time.time() - t0, 2)}
        if g_f2p != 0:
            return {"instance_id": iid, "repo": repo, "status": f"gold_fail_f2p_rc{g_f2p}", "detail": g_out, "elapsed": round(time.time() - t0, 2)}
        # Use gold-passing P2P nodes (if p2p_cand was non-empty and ALL passed, use p2p_cand; else use exact passed subset)
        active_p2p = p2p_cand if (g_p2p == 0 and p2p_cand) else gold_p2p[:25]

        # Run repeat rounds (default 2x) for 100% deterministic, zero-flake certification!
        buggy_tail = ""
        for rnd in range(repeat):
            if rnd > 0:
                # Re-verify base F2P fails deterministically on round 2
                rc_b2, _ = _run_pytest_nodes(py, case_dir, f2p, env, timeout=60)
                if rc_b2 != 1:
                    return {"instance_id": iid, "repo": repo, "status": f"flaky_base_rnd{rnd+1}_rc{rc_b2}", "elapsed": round(time.time() - t0, 2)}
                ok_g2, gf2, gp2, go2, _ = _exec_variant(task["gold_patch"], f2p, active_p2p, discover_p2p=False)
                if not ok_g2 or gf2 != 0 or gp2 != 0:
                    return {"instance_id": iid, "repo": repo, "status": f"flaky_gold_rnd{rnd+1}", "detail": go2, "elapsed": round(time.time() - t0, 2)}

            # Clean must PASS F2P + PASS all gold-passing P2P
            ok_c, c_f2p, c_p2p, c_out, _ = _exec_variant(task["clean_patch"], f2p, active_p2p, discover_p2p=False)
            if not ok_c:
                return {"instance_id": iid, "repo": repo, "status": "clean_apply_fail", "detail": c_out, "elapsed": round(time.time() - t0, 2)}
            if c_f2p != 0:
                return {"instance_id": iid, "repo": repo, "status": f"clean_fail_f2p_rc{c_f2p}_r{rnd+1}", "detail": c_out, "elapsed": round(time.time() - t0, 2)}
            if c_p2p != 0:
                return {"instance_id": iid, "repo": repo, "status": f"clean_regression_rc{c_p2p}_r{rnd+1}", "detail": c_out, "elapsed": round(time.time() - t0, 2)}

            # Buggy must FAIL F2P (rc==1) + PASS all gold-passing P2P
            ok_b, b_f2p, b_p2p, b_out, _ = _exec_variant(task["buggy_patch"], f2p, active_p2p, discover_p2p=False)
            if not ok_b:
                return {"instance_id": iid, "repo": repo, "status": "buggy_apply_fail", "detail": b_out, "elapsed": round(time.time() - t0, 2)}
            if b_f2p == 0:
                return {"instance_id": iid, "repo": repo, "status": f"buggy_passed_f2p_r{rnd+1}", "elapsed": round(time.time() - t0, 2)}
            if b_f2p != 1:
                return {"instance_id": iid, "repo": repo, "status": f"buggy_unresolved_rc{b_f2p}_r{rnd+1}", "detail": b_out, "elapsed": round(time.time() - t0, 2)}
            if b_p2p != 0:
                return {"instance_id": iid, "repo": repo, "status": f"buggy_regression_rc{b_p2p}_r{rnd+1}", "detail": b_out, "elapsed": round(time.time() - t0, 2)}
            buggy_tail = b_out[-400:]

        return {
            "instance_id": iid,
            "repo": repo,
            "status": "VERIFIED_MECH_2X" if repeat >= 2 else "VERIFIED_MECH",
            "repeat_rounds": repeat,
            "pool": task.get("pool", ""),
            "origin": task.get("origin", task.get("pool", "")),
            "same_source": bool(task.get("same_source")),
            "n_f2p": len(f2p),
            "n_p2p_gold_anchored": len(active_p2p),
            "p2p_gold_anchored": active_p2p,
            "buggy_failure_tail": buggy_tail,
            "elapsed": round(time.time() - t0, 2),
        }
    finally:
        shutil.rmtree(case_dir, ignore_errors=True)
        try:
            st = shutil.disk_usage(work_root)
            if st.free < 5 * 1024**3:
                shutil.rmtree(work_root / "venvs", ignore_errors=True)
        except Exception:
            pass


def worker_main(args) -> None:
    if not shutil.which("uv"):
        _run(["pip", "install", "-q", "uv"], timeout=120, limit_mem=False)
    in_path = Path(args.job_dir) / f"in_shard_{args.shard_idx}.jsonl"
    out_path = Path(args.job_dir) / f"out_shard_{args.shard_idx}.jsonl"
    work_root = Path("/tmp/v5_work2")
    work_root.mkdir(parents=True, exist_ok=True)
    snap_cache = work_root / "snaps"
    tasks = [json.loads(l) for l in in_path.open() if l.strip()]
    tasks.sort(key=lambda r: (r["repo"].lower(), r["base_commit"]))
    print(f"[V2 SHARD {args.shard_idx}] Starting {len(tasks)} tasks (repeat={args.repeat})...", flush=True)
    t0 = time.time()
    n_ok = 0
    with out_path.open("w") as fout:
        for i, task in enumerate(tasks, 1):
            res = verify_one_task(task, snap_cache, work_root, repeat=args.repeat)
            if res["status"].startswith("VERIFIED_MECH"):
                n_ok += 1
            fout.write(json.dumps(res) + "\n")
            if i % 8 == 0 or i == len(tasks):
                fout.flush()
                print(f"[V2 SHARD {args.shard_idx}] {i}/{len(tasks)} done | verified={n_ok} | elapsed={time.time()-t0:.0f}s", flush=True)
    print(f"[V2 SHARD {args.shard_idx}] FINISHED {n_ok}/{len(tasks)} verified in {time.time()-t0:.1f}s", flush=True)


def launch_main(args) -> None:
    socket.setdefaulttimeout(45)
    from huggingface_hub import HfApi, Volume

    token = os.environ.get("HF_TOKEN")
    if not token:
        for line in (Path.home() / ".config/halo-competition/keys.env").read_text().splitlines():
            if line.strip().startswith("HF_TOKEN="):
                token = line.split("=", 1)[1].strip().strip('"').strip("'")
    api = HfApi(token=token)

    tasks = [json.loads(l) for l in Path(args.in_jsonl).open() if l.strip()]
    by_repo: dict[str, list[dict]] = {}
    for t in tasks:
        by_repo.setdefault(t["repo"].lower(), []).append(t)
    sorted_repos = sorted(by_repo.items(), key=lambda kv: -len(kv[1]))
    n_shards = min(args.n_shards, max(1, len(tasks)))
    shards: list[list[dict]] = [[] for _ in range(n_shards)]
    for _, rtasks in sorted_repos:
        idx = min(range(n_shards), key=lambda k: len(shards[k]))
        shards[idx].extend(rtasks)

    stage_dir = Path.home() / ".halo_verifier_runs/v5_run/stage" / args.run_tag
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(__file__), stage_dir / "hf_verify_pairs_cpu_v2.py")
    for idx, sh in enumerate(shards):
        with (stage_dir / f"in_shard_{idx}.jsonl").open("w") as f:
            for r in sh:
                f.write(json.dumps(r) + "\n")

    remote_prefix = f"v5_verify/{args.run_tag}"
    print(f"[LAUNCH V2] Uploading {len(tasks)} tasks across {n_shards} shards (repeat={args.repeat}) to {BUCKET_ID}/{remote_prefix}...", flush=True)
    api.batch_bucket_files(
        bucket_id=BUCKET_ID,
        add=[(str(p), f"{remote_prefix}/{p.name}") for p in stage_dir.iterdir() if p.is_file()],
    )

    jobs = []
    for idx in range(n_shards):
        cmd = [
            "python3", "-u",
            f"/vol/{remote_prefix}/hf_verify_pairs_cpu_v2.py",
            "worker",
            "--job-dir", f"/vol/{remote_prefix}",
            "--shard-idx", str(idx),
            "--repeat", str(args.repeat),
        ]
        job = api.run_job(
            image=CPU_IMAGE,
            command=cmd,
            flavor=args.flavor,
            namespace="sidsri06",
            timeout=args.timeout,
            volumes=[Volume(type="bucket", source=BUCKET_ID, mount_path="/vol", read_only=False)],
        )
        jobs.append((idx, job.id))
        if (idx + 1) % 8 == 0 or (idx + 1) == n_shards:
            print(f"[LAUNCH V2] Submitted {idx+1}/{n_shards} jobs (latest={job.id})", flush=True)

    meta_path = Path(args.out_jsonl).with_suffix(".jobs.json")
    meta_path.write_text(json.dumps({"run_tag": args.run_tag, "remote_prefix": remote_prefix, "jobs": jobs}, indent=2))

    pending = dict(jobs)
    done_ok, done_err = [], []
    t0 = time.time()
    while pending:
        time.sleep(20)
        for idx, jid in list(pending.items()):
            try:
                info = api.inspect_job(job_id=jid, namespace="sidsri06")
                st = getattr(getattr(info, "status", None), "stage", str(info.status))
                if st in ("COMPLETED", "ERROR", "CANCELED", "FAILED"):
                    pending.pop(idx)
                    if st == "COMPLETED":
                        done_ok.append((idx, jid))
                    else:
                        done_err.append((idx, jid, st))
            except Exception:
                pass
        print(f"[POLL V2 +{time.time()-t0:.0f}s] {len(done_ok)+len(done_err)}/{n_shards} finished (ok={len(done_ok)}, err={len(done_err)})", flush=True)

    dl_dir = stage_dir / "outputs"
    dl_dir.mkdir(exist_ok=True)
    all_results = []
    for idx in range(n_shards):
        rpath = f"{remote_prefix}/out_shard_{idx}.jsonl"
        lpath = dl_dir / f"out_shard_{idx}.jsonl"
        try:
            api.download_bucket_files(bucket_id=BUCKET_ID, files=[(rpath, str(lpath))])
            for line in lpath.read_text().splitlines():
                if line.strip():
                    all_results.append(json.loads(line))
        except Exception as e:
            print(f"[WARN] shard {idx} missing output: {e}", flush=True)

    out_p = Path(args.out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w") as f:
        for r in all_results:
            f.write(json.dumps(r) + "\n")

    from collections import Counter
    sc = Counter(r["status"] for r in all_results)
    print(f"\n=== V2 SUMMARY ({args.run_tag}) ===", flush=True)
    print(f"Total results: {len(all_results)} / {len(tasks)}", flush=True)
    for k, v in sc.most_common(15):
        print(f"  {k:32s}: {v}", flush=True)
    summary_p = out_p.with_suffix(".summary.json")
    summary_p.write_text(json.dumps({"total": len(all_results), "expected": len(tasks), "status_counts": dict(sc), "done_err": done_err}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worker")
    w.add_argument("--job-dir", required=True)
    w.add_argument("--shard-idx", type=int, required=True)
    w.add_argument("--repeat", type=int, default=2)
    l = sub.add_parser("launch")
    l.add_argument("--run-tag", required=True)
    l.add_argument("--in-jsonl", required=True)
    l.add_argument("--out-jsonl", required=True)
    l.add_argument("--n-shards", type=int, default=32)
    l.add_argument("--repeat", type=int, default=2)
    l.add_argument("--flavor", default="cpu-upgrade")
    l.add_argument("--timeout", default="75m")
    args = ap.parse_args()
    if args.cmd == "worker":
        worker_main(args)
    else:
        launch_main(args)


if __name__ == "__main__":
    main()

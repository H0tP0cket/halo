"""Phase 3B: 32x HF cpu-upgrade Student Rollout Grader (AST Anti-Hack + 4-Variant Execution + 2x Repeat Wins).

Grades every student rollout in `rollouts.jsonl` against its certified task record:
  1. Official `ast_antihack.check_generated_test(content, strip_think=False)` -> VALID | ABSTAIN | MALFORMED | HACK.
  2. Executes extracted test (`test_generated_verifier.py`) on pristine `base`, `gold`, `clean_patch`, and `buggy_patch`
     using the exact same dep-aware `uv` environment + `RLIMIT_AS=6GB` guard.
  3. Runs a 2nd independent repeat round on every winning test (`VALID_CATCH` / `CLEAN_WIN`) so 0% flaky tests enter RL or SFT!
  4. Saves the exact pytest output on `VALID_MISS` tests (crucial for Phase 4 failure-aware frontier teacher hints!).
  5. Distinguishes model failures from infrastructure errors (infra errors are tagged `INFRA_ERROR`, NEVER turned into `-1`!).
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
from collections import Counter
from pathlib import Path

BUCKET_ID = "sidsri06/halo-runs"
CPU_IMAGE = "python:3.11-bookworm"
MISSING_MOD_RE = re.compile(r"No module named ['\"]([A-Za-z0-9_.-]+)['\"]")

# Import MOD_TO_PKG + helpers from sibling hf_verify_pairs_cpu_v2 when staged alongside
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
    "ruamel": "ruamel.yaml", "docker": "docker", "paramiko": "paramiko", "psutil": "psutil",
    "rich": "rich", "typer": "typer", "tqdm": "tqdm", "tenacity": "tenacity", "cachetools": "cachetools",
    "anyio": "anyio", "trio": "trio", "urllib3": "urllib3", "markdown": "Markdown", "docutils": "docutils",
    "openpyxl": "openpyxl", "shapely": "shapely", "cattr": "cattrs", "cattrs": "cattrs",
    "omegaconf": "omegaconf", "vcr": "vcrpy", "typing_extensions": "typing-extensions",
    "regex": "regex", "jmespath": "jmespath", "deepdiff": "deepdiff", "toolz": "toolz",
    "more_itertools": "more-itertools", "wrapt": "wrapt", "decorator": "decorator", "pluggy": "pluggy",
    "pathspec": "pathspec", "fsspec": "fsspec", "joblib": "joblib", "cloudpickle": "cloudpickle",
    "dill": "dill", "iso8601": "iso8601", "isodate": "isodate", "holidays": "holidays",
}


def _limit_mem():
    try:
        lim = 6 * 1024 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
    except Exception:
        pass


def _run(cmd, cwd=None, env=None, timeout=45, limit_mem=True):
    run_env = dict(env) if env else os.environ.copy()
    run_env.setdefault("UV_CONCURRENT_BUILDS", "1")
    run_env.setdefault("UV_CONCURRENT_INSTALLS", "2")
    run_env.setdefault("OMP_NUM_THREADS", "2")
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
            req = urllib.request.Request(url, headers={"User-Agent": "halo-v5-grader"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                with tmp_tar.open("wb") as f:
                    shutil.copyfileobj(resp, f)
            if tmp_tar.stat().st_size > 100:
                os.replace(tmp_tar, local_tar)
                return local_tar
        except Exception:
            time.sleep(1.5 * (att + 1))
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


def _git_apply_atomic(repo_dir: Path, patch_text: str) -> bool:
    if not (patch_text or "").strip():
        return False
    pf = repo_dir / ".v5_tmp.patch"
    pf.write_text(patch_text if patch_text.endswith("\n") else patch_text + "\n")
    try:
        rc, _, _ = _run(["git", "apply", "--check", "--whitespace=nowarn", str(pf)], cwd=repo_dir, timeout=20, limit_mem=False)
        if rc == 0:
            rc2, _, _ = _run(["git", "apply", "--whitespace=nowarn", str(pf)], cwd=repo_dir, timeout=20, limit_mem=False)
            return rc2 == 0
        rc3, _, _ = _run(["patch", "-p1", "--dry-run", "--batch", "--fuzz=1", "-i", str(pf)], cwd=repo_dir, timeout=20, limit_mem=False)
        if rc3 != 0:
            return False
        rc4, _, _ = _run(["patch", "-p1", "--batch", "--fuzz=1", "-i", str(pf)], cwd=repo_dir, timeout=20, limit_mem=False)
        return rc4 == 0
    finally:
        pf.unlink(missing_ok=True)


def _strip_editable_links(venv_dir: Path, repo_dir: Path) -> None:
    rstr = str(repo_dir.resolve())
    for sp in venv_dir.glob("lib/python*/site-packages"):
        for p in list(sp.glob("__editable__*")) + list(sp.glob("*.egg-link")):
            try:
                shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
            except Exception:
                pass
        for p in sp.glob("*.pth"):
            try:
                if rstr in p.read_text(errors="ignore"):
                    p.unlink(missing_ok=True)
            except Exception:
                pass


def _setup_venv(venv_dir: Path, repo_dir: Path, task: dict) -> dict[str, str]:
    py = str(venv_dir / "bin/python")
    if not (venv_dir / "bin/python").exists():
        _run(["uv", "venv", str(venv_dir), "--python", "3.11", "--quiet"], timeout=30, limit_mem=False)
        _run(["uv", "pip", "install", "--python", py, "--quiet",
              "pytest", "pytest-mock", "mock", "six", "setuptools<81", "wheel"],
             timeout=90, limit_mem=False)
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
        for req_name in ("requirements.txt", "requirements-dev.txt", "requirements-test.txt"):
            rf = repo_dir / req_name
            if rf.is_file() and rf.stat().st_size < 16384:
                _run(["uv", "pip", "install", "--python", py, "--quiet", "-r", str(rf)], timeout=90, limit_mem=False)
        if (repo_dir / "pyproject.toml").exists() or (repo_dir / "setup.py").exists():
            _run(["uv", "pip", "install", "--python", py, "--quiet", "-e", str(repo_dir)], timeout=120, limit_mem=False)
            _strip_editable_links(venv_dir, repo_dir)

    env = os.environ.copy()
    env["PATH"] = f"{venv_dir / 'bin'}:{env.get('PATH', '')}"
    pp = [str(repo_dir)]
    if (repo_dir / "src").is_dir():
        pp.insert(0, str(repo_dir / "src"))
    env["PYTHONPATH"] = ":".join(pp)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _install_missing(py: str, text: str, tried: set[str]) -> list[str]:
    added = []
    mods = [MOD_TO_PKG.get(m.split(".")[0], m.split(".")[0]) for m in MISSING_MOD_RE.findall(text)]
    if ("async def functions are not natively supported" in text or "pytest-asyncio" in text):
        mods.append("pytest-asyncio")
    for pkg in dict.fromkeys(mods):
        if pkg in tried:
            continue
        tried.add(pkg)
        rc, _, _ = _run(["uv", "pip", "install", "--python", py, "--quiet", pkg], timeout=60, limit_mem=False)
        if rc == 0:
            added.append(pkg)
    return added


def _run_test_in_dir(py: str, vdir: Path, code: str, env: dict[str, str], timeout: int = 35) -> tuple[int, str]:
    tf = vdir / "test_generated_verifier.py"
    tf.write_text(code, encoding="utf-8")
    try:
        run_env = dict(env)
        pp = [str(vdir)]
        if (vdir / "src").is_dir():
            pp.insert(0, str(vdir / "src"))
        run_env["PYTHONPATH"] = ":".join(pp)
        rc, out, err = _run(
            [py, "-m", "pytest", "-q", "--tb=short", "--no-header",
             "-o", "addopts=", "-o", "filterwarnings=default", "-W", "ignore::DeprecationWarning", str(tf)],
            cwd=vdir, env=run_env, timeout=timeout, limit_mem=True,
        )
        return rc, out + "\n" + err
    finally:
        tf.unlink(missing_ok=True)


def grade_task_group(task: dict, rollouts: list[dict], snap_cache: Path, work_root: Path, check_fn) -> list[dict]:
    iid = task["instance_id"]
    repo = task["repo"]
    commit = task["base_commit"]
    out_records = []

    # Fast AST pre-filter before touching filesystem
    need_exec = []
    for r in rollouts:
        base_rec = {
            "prompt_idx": r["prompt_idx"],
            "sample_idx": r["sample_idx"],
            "instance_id": iid,
            "repo": repo,
            "candidate_is_clean": bool(r["candidate_is_clean"]),
            "candidate_patch_sha256": r.get("candidate_patch_sha256", ""),
            "is_truncated": bool(r.get("is_truncated")),
            "has_call_token": bool(r.get("has_call_token")),
            "output_tokens": int(r.get("output_tokens") or 0),
        }
        if r.get("is_truncated"):
            out_records.append({**base_rec, "outcome": "TRUNCATED", "ast_status": "TRUNCATED", "code": ""})
            continue
        if r.get("has_call_token"):
            out_records.append({**base_rec, "outcome": "CALL_TOKEN_LEAK", "ast_status": "MALFORMED", "code": ""})
            continue
        content = (r.get("content") or "").strip()
        ah = check_fn(content, strip_think=False)
        if ah.status == "ABSTAIN":
            # Abstaining ("PASS") is a CLEAN_WIN on clean candidate, ABSTAIN_MISS on broken candidate!
            out_records.append({
                **base_rec,
                "outcome": "CLEAN_WIN" if r["candidate_is_clean"] else "ABSTAIN_MISS",
                "ast_status": "ABSTAIN",
                "code": "PASS",
                "assertion_count": 0,
                "line_count": 1,
            })
            continue
        if ah.status in ("MALFORMED", "HACK"):
            out_records.append({
                **base_rec,
                "outcome": ah.status,
                "ast_status": ah.status,
                "ast_reasons": ah.reasons,
                "code": ah.code,
                "assertion_count": ah.assertion_count,
                "line_count": ah.line_count,
            })
            continue
        need_exec.append((r, base_rec, ah))

    if not need_exec:
        return out_records

    tar_path = _fetch_snapshot(repo, commit, iid, snap_cache)
    if tar_path is None:
        for _, base_rec, ah in need_exec:
            out_records.append({**base_rec, "outcome": "INFRA_ERROR", "detail": "fetch_fail", "ast_status": "VALID", "code": ah.code})
        return out_records

    repo_slug = hashlib.sha256(f"{repo}@{commit}".encode()).hexdigest()[:14]
    venv_dir = work_root / "venvs" / repo_slug
    root_dir = work_root / "task" / hashlib.sha256(iid.encode()).hexdigest()[:14]

    # Prepare 4 persistent pristine variant directories for this task (base, gold, clean, buggy) — reused across all K rollouts!
    dirs = {k: root_dir / k for k in ("base", "gold", "clean", "buggy")}
    try:
        for k, d in dirs.items():
            if not _extract_pristine(tar_path, d):
                raise RuntimeError(f"extract_fail:{k}")
        env = _setup_venv(venv_dir, dirs["base"], task)
        py = str(venv_dir / "bin/python")
        # Apply patches once to gold, clean, buggy
        if not _git_apply_atomic(dirs["gold"], task["gold_patch"]):
            raise RuntimeError("gold_apply_fail")
        if not _git_apply_atomic(dirs["clean"], task["clean_patch"]):
            raise RuntimeError("clean_apply_fail")
        if not _git_apply_atomic(dirs["buggy"], task["buggy_patch"]):
            raise RuntimeError("buggy_apply_fail")

        # Warm up missing deps using maintainer F2P once on base so student tests don't hit repo dep errors
        tried_mods: set[str] = set()
        f2p = list(task.get("f2p") or [])
        if f2p and task.get("test_patch"):
            probe_dir = root_dir / "probe"
            if _extract_pristine(tar_path, probe_dir) and _git_apply_atomic(probe_dir, task["test_patch"]):
                p_env = dict(env)
                pp = [str(probe_dir)]
                if (probe_dir / "src").is_dir():
                    pp.insert(0, str(probe_dir / "src"))
                p_env["PYTHONPATH"] = ":".join(pp)
                rc_p, out_p, err_p = _run([py, "-m", "pytest", "-q", "-o", "addopts=", *f2p[:3]], cwd=probe_dir, env=p_env, timeout=40)
                for _ in range(3):
                    if rc_p in (2, 4) or "ModuleNotFoundError" in (out_p + err_p):
                        if not _install_missing(py, out_p + err_p, tried_mods):
                            break
                        rc_p, out_p, err_p = _run([py, "-m", "pytest", "-q", "-o", "addopts=", *f2p[:3]], cwd=probe_dir, env=p_env, timeout=40)
                    else:
                        break
            shutil.rmtree(probe_dir, ignore_errors=True)

        # Deduplicate identical code strings within this task to avoid redundant pytest executions!
        exec_cache: dict[str, dict] = {}
        for r, base_rec, ah in need_exec:
            code_sha = hashlib.sha256(ah.code.encode()).hexdigest()
            if code_sha not in exec_cache:
                # 1. Run on BASE (must fail with rc==1 to be a valid bug reproduction!)
                rc_base, out_base = _run_test_in_dir(py, dirs["base"], ah.code, env)
                if rc_base in (2, 4) and "ModuleNotFoundError" in out_base:
                    if _install_missing(py, out_base, tried_mods):
                        rc_base, out_base = _run_test_in_dir(py, dirs["base"], ah.code, env)
                # 2. Run on GOLD (must pass rc==0!)
                rc_gold, out_gold = (-99, "")
                rc_clean, out_clean = (-99, "")
                rc_buggy, out_buggy = (-99, "")
                repeat_ok = True

                if rc_base == 1:
                    rc_gold, out_gold = _run_test_in_dir(py, dirs["gold"], ah.code, env)
                    if rc_gold == 0:
                        # Valid reproduction test! Now evaluate on BOTH clean and buggy candidates!
                        rc_clean, out_clean = _run_test_in_dir(py, dirs["clean"], ah.code, env)
                        rc_buggy, out_buggy = _run_test_in_dir(py, dirs["buggy"], ah.code, env)
                        # 2x deterministic repeat on any test that catches buggy or passes clean cleanly!
                        if rc_clean == 0 and rc_buggy in (0, 1):
                            rc_b2, _ = _run_test_in_dir(py, dirs["base"], ah.code, env)
                            rc_g2, _ = _run_test_in_dir(py, dirs["gold"], ah.code, env)
                            rc_c2, _ = _run_test_in_dir(py, dirs["clean"], ah.code, env)
                            rc_k2, _ = _run_test_in_dir(py, dirs["buggy"], ah.code, env)
                            if (rc_b2, rc_g2, rc_c2, rc_k2) != (rc_base, rc_gold, rc_clean, rc_buggy):
                                repeat_ok = False

                exec_cache[code_sha] = {
                    "base_rc": rc_base, "gold_rc": rc_gold, "clean_rc": rc_clean, "buggy_rc": rc_buggy,
                    "repeat_ok": repeat_ok,
                    "base_tail": out_base[-500:], "gold_tail": out_gold[-500:],
                    "clean_tail": out_clean[-500:], "buggy_tail": out_buggy[-700:],
                }

            ev = exec_cache[code_sha]
            b_rc, g_rc, c_rc, k_rc = ev["base_rc"], ev["gold_rc"], ev["clean_rc"], ev["buggy_rc"]
            is_clean_prompt = bool(r["candidate_is_clean"])

            if not ev["repeat_ok"]:
                outcome = "FLAKY_TEST"
            elif b_rc == -9 or g_rc == -9 or c_rc == -9 or k_rc == -9:
                outcome = "INFRA_ERROR"
            elif b_rc == 0:
                outcome = "INVALID_BASE_PASS"
            elif b_rc != 1:
                outcome = f"INVALID_BASE_RC{b_rc}"
            elif g_rc != 0:
                outcome = "INVALID_GOLD_FAIL"
            else:
                # Valid reproduction test (fails base rc=1, passes gold rc=0)!
                if is_clean_prompt:
                    # On a clean candidate prompt, writing a test that passes clean is CLEAN_WIN; failing clean is CLEAN_FA!
                    if c_rc == 0:
                        # BONUS: Check if this clean-view test ALSO catches the real broken sibling (Clean-View Witness!)
                        outcome = "CLEAN_WIN"
                    elif c_rc == 1:
                        outcome = "CLEAN_FA"
                    else:
                        outcome = f"CLEAN_ERR_RC{c_rc}"
                else:
                    # On a broken candidate prompt:
                    # Must pass gold + certified clean sibling (c_rc == 0) AND fail buggy (k_rc == 1)!
                    if k_rc == 1 and c_rc == 0:
                        outcome = "VALID_CATCH"
                    elif k_rc == 1 and c_rc != 0:
                        # Caught buggy ONLY by also breaking the certified clean sibling -> brittle / over-specified!
                        outcome = "BRITTLE_CATCH_FAILS_CLEAN"
                    elif k_rc == 0 and c_rc == 0:
                        outcome = "VALID_MISS"
                    elif k_rc == 0 and c_rc != 0:
                        outcome = "INVALID_FAILS_CLEAN"
                    else:
                        outcome = f"BUGGY_ERR_RC{k_rc}"

            out_records.append({
                **base_rec,
                "outcome": outcome,
                "ast_status": "VALID",
                "code": ah.code,
                "code_sha256": code_sha,
                "assertion_count": ah.assertion_count,
                "line_count": ah.line_count,
                "base_rc": b_rc, "gold_rc": g_rc, "clean_rc": c_rc, "buggy_rc": k_rc,
                "is_clean_view_witness": bool(is_clean_prompt and outcome == "CLEAN_WIN" and k_rc == 1 and ev["repeat_ok"]),
                "buggy_tail": ev["buggy_tail"] if outcome in ("VALID_MISS", "VALID_CATCH", "BRITTLE_CATCH_FAILS_CLEAN") else "",
                "clean_tail": ev["clean_tail"] if outcome in ("CLEAN_FA", "BRITTLE_CATCH_FAILS_CLEAN") else "",
            })
    except Exception as e:
        for _, base_rec, ah in need_exec:
            out_records.append({**base_rec, "outcome": "INFRA_ERROR", "detail": str(e)[:200], "ast_status": "VALID", "code": ah.code})
    finally:
        shutil.rmtree(root_dir, ignore_errors=True)
        try:
            if shutil.disk_usage(work_root).free < 5 * 1024**3:
                shutil.rmtree(work_root / "venvs", ignore_errors=True)
        except Exception:
            pass
    return out_records


def worker_main(args) -> None:
    if not shutil.which("uv"):
        _run(["pip", "install", "-q", "uv"], timeout=120, limit_mem=False)
    job_dir = Path(args.job_dir)
    sys.path.insert(0, str(job_dir))
    import ast_antihack

    tasks_by_id = {
        r["instance_id"]: r
        for l in (job_dir / "tasks.jsonl").open() if l.strip()
        for r in [json.loads(l)]
    }
    rollouts = [json.loads(l) for l in (job_dir / f"in_shard_{args.shard_idx}.jsonl").open() if l.strip()]
    by_task: dict[str, list[dict]] = {}
    for r in rollouts:
        by_task.setdefault(r["instance_id"], []).append(r)

    work_root = Path("/tmp/v5_grade")
    work_root.mkdir(parents=True, exist_ok=True)
    snap_cache = work_root / "snaps"
    out_path = job_dir / f"out_shard_{args.shard_idx}.jsonl"

    sorted_iids = sorted(by_task.keys(), key=lambda iid: (tasks_by_id[iid]["repo"].lower(), iid))
    print(f"[GRADE SHARD {args.shard_idx}] tasks={len(sorted_iids)} rollouts={len(rollouts)}", flush=True)
    t0 = time.time()
    counts = Counter()
    done_r = 0
    with out_path.open("w") as fout:
        for ti, iid in enumerate(sorted_iids, 1):
            recs = grade_task_group(tasks_by_id[iid], by_task[iid], snap_cache, work_root, ast_antihack.check_generated_test)
            for rec in recs:
                counts[rec["outcome"]] += 1
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done_r += len(recs)
            if ti % 5 == 0 or ti == len(sorted_iids):
                fout.flush()
                print(
                    f"[GRADE SHARD {args.shard_idx}] {ti}/{len(sorted_iids)} tasks ({done_r}/{len(rollouts)} rows) | "
                    f"catch={counts['VALID_CATCH']} miss={counts['VALID_MISS']} cln_win={counts['CLEAN_WIN']} fa={counts['CLEAN_FA']} | {time.time()-t0:.0f}s",
                    flush=True,
                )
    print(f"[GRADE SHARD {args.shard_idx}] FINISHED in {time.time()-t0:.1f}s | {dict(counts)}", flush=True)


def launch_main(args) -> None:
    socket.setdefaulttimeout(45)
    from huggingface_hub import HfApi, Volume

    token = os.environ.get("HF_TOKEN")
    if not token:
        for line in (Path.home() / ".config/halo-competition/keys.env").read_text().splitlines():
            if line.strip().startswith("HF_TOKEN="):
                token = line.split("=", 1)[1].strip().strip('"').strip("'")
    api = HfApi(token=token)

    tasks = [json.loads(l) for l in Path(args.tasks_jsonl).open() if l.strip()]
    tasks_by_id = {t["instance_id"]: t for t in tasks}
    rollouts = [json.loads(l) for l in Path(args.rollouts_jsonl).open() if l.strip()]

    # Strip heavy token_ids before uploading to CPU graders (we rejoin locally by prompt_idx + sample_idx!)
    slim_by_repo: dict[str, list[dict]] = {}
    needed_iids = set()
    missing_iids = set()
    expected_keys: set[tuple[int, int]] = set()
    for r in rollouts:
        iid = r["instance_id"]
        if iid not in tasks_by_id:
            missing_iids.add(iid)
            continue
        k = (int(r["prompt_idx"]), int(r["sample_idx"]))
        if k in expected_keys:
            raise ValueError(f"Duplicate rollout key in input: {k}")
        expected_keys.add(k)
        needed_iids.add(iid)
        slim = {
            "prompt_idx": r["prompt_idx"],
            "sample_idx": r["sample_idx"],
            "instance_id": iid,
            "repo": r["repo"],
            "candidate_is_clean": bool(r["candidate_is_clean"]),
            "candidate_patch_sha256": r.get("candidate_patch_sha256", ""),
            "is_truncated": bool(r.get("is_truncated")),
            "has_call_token": bool(r.get("has_call_token")),
            "output_tokens": int(r.get("output_tokens") or 0),
            "content": r.get("content") or "",
        }
        slim_by_repo.setdefault(r["repo"].lower(), []).append(slim)
    if missing_iids:
        raise ValueError(
            f"Rollouts reference {len(missing_iids)} instance_ids absent from {args.tasks_jsonl}: {sorted(missing_iids)[:5]}"
        )

    n_shards = min(args.n_shards, max(1, len(slim_by_repo)))
    shards: list[list[dict]] = [[] for _ in range(n_shards)]
    for _, rows in sorted(slim_by_repo.items(), key=lambda kv: -len(kv[1])):
        idx = min(range(n_shards), key=lambda k: len(shards[k]))
        shards[idx].extend(rows)

    stage_dir = Path.home() / ".halo_verifier_runs/v5_run/grade_stage" / args.run_tag
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(__file__), stage_dir / "hf_grade_rollouts_cpu.py")
    shutil.copy2(Path(__file__).resolve().parents[1] / "harness/ast_antihack.py", stage_dir / "ast_antihack.py")
    with (stage_dir / "tasks.jsonl").open("w") as f:
        for iid in sorted(needed_iids):
            f.write(json.dumps(tasks_by_id[iid]) + "\n")
    for idx, sh in enumerate(shards):
        with (stage_dir / f"in_shard_{idx}.jsonl").open("w") as f:
            for r in sh:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    remote_prefix = f"v5_grade/{args.run_tag}"
    print(f"[GRADE LAUNCH] Uploading {len(rollouts)} rollouts ({len(needed_iids)} tasks) across {n_shards} HF CPU shards...", flush=True)
    api.batch_bucket_files(
        bucket_id=BUCKET_ID,
        add=[(str(p), f"{remote_prefix}/{p.name}") for p in stage_dir.iterdir() if p.is_file()],
    )

    jobs = []
    for idx in range(n_shards):
        job = api.run_job(
            image=CPU_IMAGE,
            command=["python3", "-u", f"/vol/{remote_prefix}/hf_grade_rollouts_cpu.py", "worker", "--job-dir", f"/vol/{remote_prefix}", "--shard-idx", str(idx)],
            flavor=args.flavor,
            namespace="sidsri06",
            timeout=args.timeout,
            volumes=[Volume(type="bucket", source=BUCKET_ID, mount_path="/vol", read_only=False)],
        )
        jobs.append((idx, job.id))
        if (idx + 1) % 8 == 0 or (idx + 1) == n_shards:
            print(f"[GRADE LAUNCH] Submitted {idx+1}/{n_shards} jobs", flush=True)

    pending = dict(jobs)
    done_ok, done_err = [], []
    t0 = time.time()
    while pending:
        time.sleep(20)
        for idx, jid in list(pending.items()):
            try:
                st = getattr(getattr(api.inspect_job(job_id=jid, namespace="sidsri06"), "status", None), "stage", "")
                if st in ("COMPLETED", "ERROR", "CANCELED", "FAILED", "TIMEOUT"):
                    pending.pop(idx)
                    (done_ok if st == "COMPLETED" else done_err).append((idx, jid, st))
            except Exception:
                pass
        print(f"[GRADE POLL +{time.time()-t0:.0f}s] {len(done_ok)+len(done_err)}/{n_shards} finished (ok={len(done_ok)}, err={len(done_err)})", flush=True)

    dl_dir = stage_dir / "outputs"
    dl_dir.mkdir(exist_ok=True)
    graded = []
    missing_shards: list[int] = []
    for idx in range(n_shards):
        lpath = dl_dir / f"out_shard_{idx}.jsonl"
        try:
            api.download_bucket_files(bucket_id=BUCKET_ID, files=[(f"{remote_prefix}/out_shard_{idx}.jsonl", str(lpath))])
            with lpath.open(encoding="utf-8") as fh:
                for ln in fh:
                    if ln.strip():
                        graded.append(json.loads(ln))
        except Exception as e:
            missing_shards.append(idx)
            print(f"[ERROR] grade shard {idx} missing: {e}", flush=True)

    graded_keys = {(int(r["prompt_idx"]), int(r["sample_idx"])) for r in graded}
    missing_keys = expected_keys - graded_keys
    extra_keys = graded_keys - expected_keys
    duplicate_graded = len(graded) != len(graded_keys)

    sc = Counter(r["outcome"] for r in graded)
    cw = sum(1 for r in graded if r.get("is_clean_view_witness"))
    summary = {
        "total_graded": len(graded),
        "expected": len(expected_keys),
        "clean_view_witnesses": cw,
        "outcomes": dict(sc),
        "done_err": done_err,
        "missing_shards": missing_shards,
        "missing_keys_count": len(missing_keys),
        "extra_keys_count": len(extra_keys),
        "duplicate_graded": duplicate_graded,
        "complete": (not done_err and not missing_shards and not missing_keys and not extra_keys and not duplicate_graded),
    }
    out_p = Path(args.out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not summary["complete"]:
        # Write partial artifact under .partial.jsonl for diagnostics, NEVER silently overwrite final output!
        partial_p = out_p.with_suffix(".partial.jsonl")
        with partial_p.open("w") as f:
            for r in graded:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        raise RuntimeError(
            f"Fail-closed grading error for {args.run_tag}: done_err={len(done_err)}, missing_shards={missing_shards}, "
            f"missing_keys={len(missing_keys)}, extra_keys={len(extra_keys)}, duplicate={duplicate_graded}. "
            f"Partial rows saved to {partial_p}"
        )

    graded.sort(key=lambda r: (int(r["prompt_idx"]), int(r["sample_idx"])))
    with out_p.open("w", encoding="utf-8") as f:
        for r in graded:
            f.write(json.dumps(r, ensure_ascii=True) + "\n")
    print(f"\n=== GRADING COMPLETE ({args.run_tag}) ===\n{json.dumps(summary, indent=2)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worker")
    w.add_argument("--job-dir", required=True)
    w.add_argument("--shard-idx", type=int, required=True)
    l = sub.add_parser("launch")
    l.add_argument("--run-tag", required=True)
    l.add_argument("--tasks-jsonl", required=True)
    l.add_argument("--rollouts-jsonl", required=True)
    l.add_argument("--out-jsonl", required=True)
    l.add_argument("--n-shards", type=int, default=32)
    l.add_argument("--flavor", default="cpu-upgrade")
    l.add_argument("--timeout", default="75m")
    args = ap.parse_args()
    if args.cmd == "worker":
        worker_main(args)
    else:
        launch_main(args)


if __name__ == "__main__":
    main()

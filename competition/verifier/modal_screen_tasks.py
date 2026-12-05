"""Modal CPU screen inside public.ecr.aws/whitecircle/halo:blackwell-1.3.0.

Verifies Linux sandbox capabilities (`unshare -rn`), dumps Halo's real pre-installed
package list, and screens `python_spring2026` + modern 2025-2026 `SWE-rebench` tasks
using Halo's pre-installed packages plus fast pinned pure-Python wheels (`uv pip install
--only-binary=:all: --target <tmp>` — strictly allowed per competition dependency ruling,
zero image rebuild, zero mutation of Halo's Python).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VOL_NAME = "halo-verifier-vol"

app = modal.App("halo-verifier-cpu-screen")
image = modal.Image.from_registry(HALO_IMAGE)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

IMPORT_TO_PYPI: dict[str, str] = {
    "yaml": "PyYAML",
    "bs4": "beautifulsoup4",
    "dateutil": "python-dateutil",
    "dotenv": "python-dotenv",
    "jwt": "PyJWT",
    "PIL": "Pillow",
    "attr": "attrs",
    "serial": "pyserial",
    "iso639": "python-iso639",
    "magic": "python-magic",
    "Crypto": "pycryptodome",
    "OpenSSL": "pyOpenSSL",
    "dns": "dnspython",
    "toml": "toml",
    "tomli": "tomli",
    "tomli_w": "tomli-w",
    "ruamel": "ruamel.yaml",
    "pydantic": "pydantic",
    "httpx": "httpx",
    "aiohttp": "aiohttp",
    "aiofiles": "aiofiles",
    "anyio": "anyio",
    "trio": "trio",
    "freezegun": "freezegun",
    "responses": "responses",
    "respx": "respx",
    "hypothesis": "hypothesis",
    "pytest_mock": "pytest-mock",
    "pytest_asyncio": "pytest-asyncio",
    "pytest_httpx": "pytest-httpx",
    "click": "click",
    "typer": "typer",
    "rich": "rich",
    "jinja2": "Jinja2",
    "markupsafe": "MarkupSafe",
    "werkzeug": "Werkzeug",
    "starlette": "starlette",
    "fastapi": "fastapi",
    "flask": "Flask",
    "sqlalchemy": "SQLAlchemy",
    "alembic": "alembic",
    "pydantic_settings": "pydantic-settings",
    "email_validator": "email-validator",
    "msgpack": "msgpack",
    "orjson": "orjson",
    "ujson": "ujson",
    "cachetools": "cachetools",
    "tenacity": "tenacity",
    "structlog": "structlog",
    "loguru": "loguru",
    "tabulate": "tabulate",
    "colorama": "colorama",
    "packaging": "packaging",
    "semver": "semver",
    "croniter": "croniter",
    "pendulum": "pendulum",
    "arrow": "arrow",
    "babel": "Babel",
    "pytz": "pytz",
    "tzdata": "tzdata",
    "chardet": "chardet",
    "charset_normalizer": "charset-normalizer",
    "idna": "idna",
    "urllib3": "urllib3",
    "requests": "requests",
    "requests_mock": "requests-mock",
    "certifi": "certifi",
    "networkx": "networkx",
    "sympy": "sympy",
    "mpmath": "mpmath",
    "lxml": "lxml",
    "xmltodict": "xmltodict",
    "defusedxml": "defusedxml",
    "markdown": "Markdown",
    "docutils": "docutils",
    "pygments": "Pygments",
    "sqlparse": "sqlparse",
    "lark": "lark",
    "pyparsing": "pyparsing",
    "ply": "ply",
    "antlr4": "antlr4-python3-runtime",
    "jsonschema": "jsonschema",
    "jsonpointer": "jsonpointer",
    "jsonpatch": "jsonpatch",
    "jmespath": "jmespath",
    "deepdiff": "deepdiff",
    "faker": "Faker",
    "factory": "factory-boy",
    "dirty_equals": "dirty-equals",
    "syrupy": "syrupy",
    "inline_snapshot": "inline-snapshot",
    "polyfactory": "polyfactory",
    "litellm": "litellm",
    "tiktoken": "tiktoken",
    "anthropic": "anthropic",
    "openai": "openai",
    "boto3": "boto3",
    "botocore": "botocore",
    "moto": "moto",
    "redis": "redis",
    "fakeredis": "fakeredis",
    "pymongo": "pymongo",
    "mongomock": "mongomock",
    "duckdb": "duckdb",
    "polars": "polars",
    "scipy": "scipy",
    "sklearn": "scikit-learn",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "cryptography": "cryptography",
    "nacl": "PyNaCl",
    "paramiko": "paramiko",
    "ecdsa": "ecdsa",
    "jose": "python-jose",
    "passlib": "passlib",
    "bcrypt": "bcrypt",
    "argon2": "argon2-cffi",
    "watchdog": "watchdog",
    "psutil": "psutil",
    "filelock": "filelock",
    "platformdirs": "platformdirs",
    "appdirs": "appdirs",
    "pluggy": "pluggy",
    "iniconfig": "iniconfig",
    "tomllib": "",
}

DISALLOWED_HEAVY_PKGS = {
    "torch",
    "torchvision",
    "torchaudio",
    "tensorflow",
    "jax",
    "jaxlib",
    "scipy",
    "scikit-learn",
    "sklearn",
    "opencv-python",
    "opencv-python-headless",
    "cv2",
    "psycopg2",
    "mysqlclient",
    "grpcio",
    "ray",
    "dask",
    "pyspark",
    "transformers",
    "vllm",
    "sglang",
    "triton",
    "bitsandbytes",
    "flash-attn",
    "deepspeed",
    "playwright",
    "selenium",
    "duckdb",
    "polars",
    "matplotlib",
    "pyarrow",
    "pandas",
    "numpy",
    "pytest",
    "pluggy",
    "iniconfig",
    "packaging",
    "pip",
    "setuptools",
    "wheel",
}

EXCLUDED_REPOS = {
    "astropy/astropy",
    "django/django",
    "matplotlib/matplotlib",
    "mwaskom/seaborn",
    "pallets/flask",
    "psf/requests",
    "pydata/xarray",
    "pylint-dev/pylint",
    "pytest-dev/pytest",
    "scikit-learn/scikit-learn",
    "sphinx-doc/sphinx",
    "sympy/sympy",
    "jelmer/dulwich",
    "virtuslab/git-machete",
    "amoffat/sh",
    "pipxproject/pipx",
    "pytest-dev/pluggy",
    "pre-commit/pre-commit-hooks",
    "svenevs/ci_exec",
    "smarkets/marge-bot",
    "asottile/all-repos",
    "facebookincubator/ptr",
    "xonsh/xonsh",
    "pypa/packaging",
    "wbond/asn1crypto",
    "beartype/beartype",
    "algorand/pyteal",
    "azure/autorest.python",
}


@app.function(
    image=image,
    cpu=8.0,
    memory=16384,
    timeout=2400,
    volumes={"/vol": vol},
)
def probe_and_screen(
    dev_repos: list[str],
    train_repos: list[str],
    eval_repos: list[str],
    existing_dev_ids: list[str],
    existing_eval_ids: list[str],
    existing_train_ids: list[str],
    max_rebench_post24: int = 200,
    max_rebench_train: int = 250,
) -> dict[str, Any]:
    import importlib.metadata
    import os
    import re
    import shutil
    import subprocess
    import sys
    import tempfile
    import time
    import urllib.request
    import xml.etree.ElementTree as ET
    from collections import Counter, defaultdict
    from concurrent.futures import ThreadPoolExecutor, as_completed

    import fsspec
    import pyarrow as pa
    import pyarrow.parquet as pq

    t0 = time.monotonic()

    # --- Phase 1: Container & sandbox environment probe ---
    installed_pkgs = sorted(
        f"{d.metadata['Name']}=={d.version}"
        for d in importlib.metadata.distributions()
        if d.metadata.get("Name")
    )
    unshare_rn_ok = False
    unshare_n_ok = False
    for flg in (["unshare", "-rn"], ["unshare", "-n"]):
        try:
            pr = subprocess.run([*flg, sys.executable, "-c", "print('ok')"], capture_output=True, text=True, timeout=10)
            if pr.returncode == 0:
                if "-rn" in flg:
                    unshare_rn_ok = True
                else:
                    unshare_n_ok = True
        except Exception:
            pass

    uv_bin = shutil.which("uv") or ""
    env_probe = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "uv": uv_bin,
        "git": shutil.which("git") or "",
        "unshare_rn": unshare_rn_ok,
        "unshare_n": unshare_n_ok,
        "installed_pkg_count": len(installed_pkgs),
        "sample_installed": [
            p for p in installed_pkgs
            if any(p.lower().startswith(x) for x in ("pytest==", "boto3==", "pillow==", "lxml==", "fastapi==", "cryptography==", "jsonschema==", "pyyaml==", "requests==", "httpx==", "torch==", "transformers==", "trl==", "peft=="))
        ],
    }
    print(f"[ENV PROBE] {json.dumps(env_probe)}", flush=True)

    # --- Helper functions for HF parquet streaming ---
    def get_json(url: str) -> dict:
        req = urllib.request.Request(url, headers={"User-Agent": "halo-modal-screen"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode("utf-8"))

    def read_cols(ds: str, cfg: str, split: str, cols: list[str]) -> pa.Table:
        files = [
            f
            for f in get_json(
                f"https://datasets-server.huggingface.co/parquet?dataset={ds}&config={cfg}&split={split}"
            ).get("parquet_files", [])
            if f.get("split") == split
        ]

        def _one(u: str) -> pa.Table:
            fs = fsspec.filesystem("https", block_size=256 * 1024, client_kwargs={"headers": {"User-Agent": "halo-modal-screen"}})
            with fs.open(u, "rb") as fh:
                pf = pq.ParquetFile(fh)
                av = set(pf.schema_arrow.names)
                return pf.read(columns=[c for c in cols if c in av])

        tables: list[pa.Table | None] = [None] * len(files)
        with ThreadPoolExecutor(max_workers=min(8, max(1, len(files)))) as ex:
            futs = {ex.submit(_one, f["url"]): i for i, f in enumerate(files)}
            for fut in as_completed(futs):
                tables[futs[fut]] = fut.result()
        clean_tables = [t for t in tables if t is not None]
        return pa.concat_tables(clean_tables, promote_options="default") if clean_tables else pa.table({})

    def repo_tail(r: str) -> str:
        s = str(r or "").strip().lower()
        return s.split("/")[-1] if "/" in s else s

    def parse_junit(xml_path: str) -> dict[str, Any]:
        empty = {
            "tests": 0,
            "failures": 0,
            "errors": 0,
            "skipped": 0,
            "executed": 0,
            "passed_cases": set(),
            "failed_cases": set(),
            "errored_cases": set(),
            "skipped_cases": set(),
        }
        if not os.path.exists(xml_path):
            return empty
        try:
            root = ET.parse(xml_path).getroot()
        except Exception:
            empty["errors"] = 1
            return empty
        cases = list(root.iter("testcase"))
        passed_cases: set[str] = set()
        failed_cases: set[str] = set()
        errored_cases: set[str] = set()
        skipped_cases: set[str] = set()
        for idx, c in enumerate(cases):
            cid = f"{c.attrib.get('classname', '')}::{c.attrib.get('name', f'tc_{idx}')}"
            if c.find("error") is not None:
                errored_cases.add(cid)
            elif c.find("failure") is not None:
                failed_cases.add(cid)
            elif c.find("skipped") is not None:
                skipped_cases.add(cid)
            else:
                passed_cases.add(cid)
        return {
            "tests": len(cases),
            "failures": len(failed_cases),
            "errors": len(errored_cases),
            "skipped": len(skipped_cases),
            "executed": len(cases) - len(skipped_cases),
            "passed_cases": passed_cases,
            "failed_cases": failed_cases,
            "errored_cases": errored_cases,
            "skipped_cases": skipped_cases,
        }

    no_mod_re = re.compile(r"No module named ['\"]([A-Za-z0-9_.\-]+)['\"]")

    # --- Phase 2: Load candidate tasks from HF ---
    print("[LOAD] Streaming HF parquet metadata...", flush=True)
    with ThreadPoolExecutor(max_workers=5) as ex:
        f_lb_traj = ex.submit(
            read_cols, "nebius/SWE-rebench-leaderboard-trajectories", "python_spring2026", "train",
            ["instance_id", "repo", "resolved", "exit_status"],
        )
        f_lb_tasks = ex.submit(
            read_cols, "nebius/SWE-rebench-leaderboard", "default", "test",
            ["instance_id", "repo", "base_commit", "patch", "test_patch", "FAIL_TO_PASS", "created_at", "problem_statement"],
        )
        f_reb = ex.submit(
            read_cols, "nebius/SWE-rebench", "default", "filtered",
            ["instance_id", "repo", "base_commit", "patch", "test_patch", "FAIL_TO_PASS", "created_at", "install_config", "problem_statement"],
        )
        f_oh = ex.submit(
            read_cols, "nebius/SWE-rebench-openhands-trajectories", "default", "train",
            ["instance_id", "resolved"],
        )
        f_sat = ex.submit(
            read_cols, "nebius/SWE-agent-trajectories", "default", "train",
            ["instance_id", "target"],
        )
        t_lb_traj, t_lb_tasks, t_reb, t_oh, t_sat = (
            f_lb_traj.result(), f_lb_tasks.result(), f_reb.result(), f_oh.result(), f_sat.result()
        )

    # Identify python_spring2026 tasks with >=1 resolved and >=1 unresolved
    lb_pf = defaultdict(lambda: [0, 0])
    lb_all_iids = set()
    for iid, res_flag in zip(t_lb_traj["instance_id"].to_pylist(), t_lb_traj["resolved"].to_pylist()):
        lb_all_iids.add(iid)
        lb_pf[iid][0 if bool(res_flag) else 1] += 1
    lb_both_iids = {iid for iid, (p, f) in lb_pf.items() if p >= 1 and f >= 1}

    reb_pf = defaultdict(lambda: [0, 0])
    for iid, res_flag in zip(t_oh["instance_id"].to_pylist(), t_oh["resolved"].to_pylist()):
        reb_pf[iid][0 if bool(res_flag) else 1] += 1
    for iid, tgt in zip(t_sat["instance_id"].to_pylist(), t_sat["target"].to_pylist()):
        reb_pf[iid][0 if str(tgt).lower() == "true" else 1] += 1
    reb_both_iids = {iid for iid, (p, f) in reb_pf.items() if p >= 1 and f >= 1}

    dev_repo_set = {r.lower() for r in dev_repos}
    dev_tail_set = {repo_tail(r) for r in dev_repo_set}
    train_repo_set = {r.lower() for r in train_repos}
    train_tail_set = {repo_tail(r) for r in train_repo_set}
    eval_repo_set = {r.lower() for r in eval_repos}
    eval_tail_set = {repo_tail(r) for r in eval_repo_set}
    excl_repos = {r.lower() for r in EXCLUDED_REPOS}
    excl_tails = {repo_tail(r) for r in excl_repos}
    existing_all_ids = set(existing_dev_ids) | set(existing_eval_ids) | set(existing_train_ids)

    queue: list[dict[str, Any]] = []
    spring_repos: set[str] = set()
    for i in range(t_lb_tasks.num_rows):
        iid = t_lb_tasks["instance_id"][i].as_py()
        if iid not in lb_all_iids or iid in existing_all_ids:
            continue
        repo = str(t_lb_tasks["repo"][i].as_py())
        rlow = repo.lower()
        rt = repo_tail(rlow)
        if (
            rlow in excl_repos
            or rt in excl_tails
            or rlow in dev_repo_set
            or rt in dev_tail_set
            or rlow in train_repo_set
            or rt in train_tail_set
        ):
            continue
        spring_repos.add(rlow)
        queue.append({
            "bucket": "python_spring2026",
            "instance_id": iid,
            "repo": repo,
            "base_commit": t_lb_tasks["base_commit"][i].as_py(),
            "patch": t_lb_tasks["patch"][i].as_py(),
            "test_patch": t_lb_tasks["test_patch"][i].as_py(),
            "f2p": t_lb_tasks["FAIL_TO_PASS"][i].as_py(),
            "created_at": str(t_lb_tasks["created_at"][i].as_py() or ""),
            "has_both_patches": iid in lb_both_iids,
        })

    spring_tails = {repo_tail(r) for r in spring_repos}
    bad_sys = ("apt-get", "conda", "cmake", "gcc", "g++", "cargo", "rustc", "docker", "postgres", "mysql", "mongodb", "sudo")

    # Gather post-2024-06 SWE-rebench tasks (new Eval expansion) and pre-2024-06 Train tasks (new Train expansion)
    post24_per_repo: Counter[str] = Counter()
    train_per_repo: Counter[str] = Counter()
    post24_cands: list[dict[str, Any]] = []
    train_cands: list[dict[str, Any]] = []

    for i in range(t_reb.num_rows):
        iid = t_reb["instance_id"][i].as_py()
        if iid in existing_all_ids or iid not in reb_both_iids:
            continue
        repo = str(t_reb["repo"][i].as_py())
        rlow = repo.lower()
        rt = repo_tail(rlow)
        if rlow in excl_repos or rt in excl_tails or rlow in dev_repo_set or rt in dev_tail_set or rlow in spring_repos or rt in spring_tails:
            continue
        created = str(t_reb["created_at"][i].as_py() or "")
        # Strict repo-disjointness between Train and Eval!
        if created >= "2024-06-01" and (rlow in train_repo_set or rt in train_tail_set):
            continue
        if created < "2024-06-01" and (rlow in eval_repo_set or rt in eval_tail_set):
            continue
        ic = t_reb["install_config"][i].as_py()
        ic_low = (json.dumps(ic) if isinstance(ic, dict) else str(ic or "")).lower()
        if "pytest" not in ic_low or any(b in ic_low for b in bad_sys):
            continue
        row = {
            "bucket": "rebench_post2024_eval" if created >= "2024-06-01" else "rebench_pre2024_train",
            "instance_id": iid,
            "repo": repo,
            "base_commit": t_reb["base_commit"][i].as_py(),
            "patch": t_reb["patch"][i].as_py(),
            "test_patch": t_reb["test_patch"][i].as_py(),
            "f2p": t_reb["FAIL_TO_PASS"][i].as_py(),
            "created_at": created,
            "has_both_patches": True,
        }
        if created >= "2024-06-01":
            if post24_per_repo[rlow] < 3 and len(post24_cands) < max_rebench_post24:
                post24_per_repo[rlow] += 1
                post24_cands.append(row)
        else:
            if train_per_repo[rlow] < 3 and len(train_cands) < max_rebench_train:
                train_per_repo[rlow] += 1
                train_cands.append(row)

    queue.extend(post24_cands)
    queue.extend(train_cands)
    print(f"[QUEUE] Screening {len(queue)} tasks: {dict(Counter(x['bucket'] for x in queue))}", flush=True)

    # Shared wheel cache dir on container disk (not mutating Halo's Python!)
    uv_cache = "/tmp/uv_wheel_cache"
    os.makedirs(uv_cache, exist_ok=True)

    def dir_size_mb(p: str) -> float:
        tot = 0
        for dp, _, fns in os.walk(p):
            for fn in fns:
                fp = os.path.join(dp, fn)
                try:
                    if not os.path.islink(fp):
                        tot += os.path.getsize(fp)
                except OSError:
                    pass
        return tot / (1024 * 1024)

    def read_pinned_versions(wheel_dir: str) -> list[str]:
        pinned = []
        for entry in sorted(os.listdir(wheel_dir)):
            if entry.endswith(".dist-info"):
                meta_p = os.path.join(wheel_dir, entry, "METADATA")
                if os.path.isfile(meta_p):
                    name = ver = ""
                    for ln in open(meta_p, encoding="utf-8", errors="ignore"):
                        if ln.startswith("Name: "):
                            name = ln[6:].strip()
                        elif ln.startswith("Version: "):
                            ver = ln[9:].strip()
                        if name and ver:
                            break
                    if name and ver:
                        pinned.append(f"{name}=={ver}")
        return pinned

    def screen_one(item: dict[str, Any]) -> dict[str, Any]:
        iid = item["instance_id"]
        repo = item["repo"]
        tmp = tempfile.mkdtemp(prefix="hscr_")
        wheel_dir = os.path.join(tmp, "_wheels")
        os.makedirs(wheel_dir, exist_ok=True)
        out: dict[str, Any] = {
            "instance_id": iid,
            "repo": repo,
            "bucket": item["bucket"],
            "created_at": item["created_at"],
            "has_both_patches": item["has_both_patches"],
            "install_mode": "zero_install",
            "pinned_wheels": [],
            "wheel_dir_mb": 0.0,
        }
        try:
            repo_dir = os.path.join(tmp, "repo")
            os.makedirs(repo_dir, exist_ok=True)
            subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True, timeout=15)
            subprocess.run(["git", "remote", "add", "origin", f"https://github.com/{repo}.git"], cwd=repo_dir, check=True, timeout=15)
            rf = subprocess.run(["git", "fetch", "--depth=1", "-q", "origin", item["base_commit"]], cwd=repo_dir, capture_output=True, text=True, timeout=30)
            if rf.returncode != 0:
                out["status"] = "FETCH_FAIL"
                return out
            subprocess.run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=repo_dir, check=True, timeout=15)

            tp = subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], input=item["test_patch"] or "", cwd=repo_dir, capture_output=True, text=True, timeout=15)
            if tp.returncode != 0:
                out["status"] = "TP_FAIL"
                return out

            f2p = item["f2p"]
            f2p_list = json.loads(f2p) if isinstance(f2p, str) and f2p.startswith("[") else (f2p if isinstance(f2p, list) else [])
            if not f2p_list:
                out["status"] = "NO_F2P"
                return out
            targets = f2p_list[:3]

            # Strip .git and duplicate into separate base_dir + gold_dir so base can ALWAYS be rerun
            # under identical wheels if gold introduces a new dependency!
            shutil.rmtree(os.path.join(repo_dir, ".git"), ignore_errors=True)
            base_dir = os.path.join(tmp, "base_repo")
            gold_dir = os.path.join(tmp, "gold_repo")
            shutil.move(repo_dir, base_dir)
            shutil.copytree(base_dir, gold_dir, symlinks=True)

            gp = subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], input=item["patch"] or "", cwd=gold_dir, capture_output=True, text=True, timeout=15)
            if gp.returncode != 0:
                out["status"] = "GP_FAIL"
                return out

            # Build repo-local top-level package names so we never try pip-installing the repo itself!
            repo_top = set()
            for base_d in (base_dir, os.path.join(base_dir, "src"), os.path.join(base_dir, "lib")):
                if os.path.isdir(base_d):
                    for e in os.listdir(base_d):
                        if e.endswith(".py"):
                            repo_top.add(e[:-3])
                        elif os.path.isdir(os.path.join(base_d, e)) and not e.startswith("."):
                            repo_top.add(e)

            secret_pats = ("KEY", "TOKEN", "SECRET", "PASS", "AWS_", "MODAL_", "HF_", "CREDENTIAL", "AUTH")
            pytest_prefix = (["unshare", "-rn"] if unshare_rn_ok else (["unshare", "-n"] if unshare_n_ok else []))

            def make_env(wdir: str) -> dict[str, str]:
                pypath = [wdir]
                for sub in ("src", "lib", "python"):
                    sp = os.path.join(wdir, sub)
                    if os.path.isdir(sp):
                        pypath.insert(0, sp)
                pypath.append(wheel_dir)
                clean_env = {
                    k: v
                    for k, v in os.environ.items()
                    if not any(pat in k.upper() for pat in secret_pats)
                    and k.upper() not in {"PYTHONPATH", "PYTHONSTARTUP", "PYTHONHOME", "GIT_DIR", "GIT_WORK_TREE"}
                }
                clean_env["PYTHONPATH"] = ":".join(pypath)
                clean_env["PYTHONDONTWRITEBYTECODE"] = "1"
                clean_env["HOME"] = tmp
                clean_env["TMPDIR"] = tmp
                return clean_env

            def run_junit(wdir: str, tag: str) -> tuple[int, dict[str, Any], str]:
                xp = os.path.join(tmp, f"junit_{tag}.xml")
                if os.path.exists(xp):
                    os.remove(xp)
                r = subprocess.run(
                    [
                        *pytest_prefix,
                        sys.executable,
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
                        "-o",
                        "addopts=",
                        "-o",
                        "junit_family=xunit2",
                        f"--junitxml={xp}",
                        *targets,
                    ],
                    cwd=wdir,
                    env=make_env(wdir),
                    capture_output=True,
                    text=True,
                    timeout=25,
                )
                return r.returncode, parse_junit(xp), (r.stdout + "\n" + r.stderr)

            def try_install_missing_wheel(output_txt: str, installed_reqs: list[str]) -> bool:
                m = no_mod_re.search(output_txt)
                if not m or not uv_bin:
                    return False
                mod_root = m.group(1).split(".")[0]
                if mod_root in repo_top:
                    return False
                pkg_name = IMPORT_TO_PYPI.get(mod_root, mod_root.replace("_", "-"))
                if not pkg_name or pkg_name.lower() in DISALLOWED_HEAVY_PKGS or mod_root.lower() in DISALLOWED_HEAVY_PKGS:
                    out["missing_disallowed"] = mod_root
                    return False
                if pkg_name in installed_reqs:
                    return False
                ins = subprocess.run(
                    [
                        uv_bin, "pip", "install",
                        "--only-binary=:all:",
                        "--no-build-isolation",
                        "--cache-dir", uv_cache,
                        "--target", wheel_dir,
                        pkg_name,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                if ins.returncode != 0:
                    out["wheel_install_fail"] = f"{pkg_name}:{ins.stderr.strip()[:120]}"
                    return False
                wmb = dir_size_mb(wheel_dir)
                if wmb > 40.0:
                    out["wheel_too_large_mb"] = round(wmb, 1)
                    return False
                installed_reqs.append(pkg_name)
                out["install_mode"] = "pinned_wheels"
                return True

            # Try running base; if missing pure-Python dep, attempt up to 4 fast binary-wheel installs into wheel_dir
            installed_reqs: list[str] = []
            rc_b, jb, out_b = run_junit(base_dir, "base")
            for _attempt in range(4):
                if not (rc_b in (2, 3, 4) or jb["errors"] > 0 or jb["executed"] == 0):
                    break
                if not try_install_missing_wheel(out_b, installed_reqs):
                    break
                rc_b, jb, out_b = run_junit(base_dir, "base")

            if rc_b in (2, 3, 4) or jb["errors"] > 0 or not jb["failed_cases"] or jb["executed"] < 1:
                out["status"] = f"BASE_FAIL(rc={rc_b},f={jb['failures']},e={jb['errors']})"
                m = no_mod_re.search(out_b)
                if m:
                    out["last_missing_mod"] = m.group(1)
                return out

            rc_g1, jg1, out_g1 = run_junit(gold_dir, "gold1")
            gold_added_wheel = False
            for _g_att in range(2):
                if not (rc_g1 != 0 or jg1["errors"] > 0):
                    break
                if not try_install_missing_wheel(out_g1, installed_reqs):
                    break
                gold_added_wheel = True
                rc_g1, jg1, out_g1 = run_junit(gold_dir, "gold1")

            # CRITICAL: if gold installed ANY additional wheel, ALWAYS rerun base under identical wheels!
            if gold_added_wheel:
                rc_b, jb, out_b = run_junit(base_dir, "base_recheck")
                if rc_b in (2, 3, 4) or jb["errors"] > 0 or not jb["failed_cases"] or jb["executed"] < 1:
                    out["status"] = f"BASE_RECHECK_FAIL(rc={rc_b},f={jb['failures']},e={jb['errors']})"
                    return out

            # Strict per-testcase V4V verdict: the EXACT same test(s) must FAIL on base and PASS (not skip!) on gold!
            f2p_verified = jb["failed_cases"] & jg1["passed_cases"]
            if rc_g1 != 0 or jg1["failures"] > 0 or jg1["errors"] > 0 or not f2p_verified:
                out["status"] = f"GOLD1_FAIL(rc={rc_g1},f={jg1['failures']},e={jg1['errors']},f2p={len(f2p_verified)})"
                return out

            rc_g2, jg2, _ = run_junit(gold_dir, "gold2")
            if rc_g2 != 0 or jg2["failures"] > 0 or jg2["errors"] > 0 or jg2["passed_cases"] != jg1["passed_cases"]:
                out["status"] = "FLAKY_GOLD"
                return out

            out["status"] = "PASS_V4V"
            out["executed_f2p"] = jg1["executed"]
            out["verified_f2p_count"] = len(f2p_verified)
            out["pinned_wheels"] = read_pinned_versions(wheel_dir) if installed_reqs else []
            out["wheel_dir_mb"] = round(dir_size_mb(wheel_dir), 2) if installed_reqs else 0.0
            return out
        except subprocess.TimeoutExpired:
            out["status"] = "TIMEOUT"
            return out
        except Exception as exc:
            out["status"] = f"EXC:{type(exc).__name__}"
            return out
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    results: list[dict[str, Any]] = []
    done = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(screen_one, it) for it in queue]
        for fut in as_completed(futs):
            results.append(fut.result())
            done += 1
            if done % 25 == 0 or done == len(queue):
                n_ok = sum(1 for r in results if r["status"] == "PASS_V4V")
                n_zi = sum(1 for r in results if r["status"] == "PASS_V4V" and r["install_mode"] == "zero_install")
                n_pw = sum(1 for r in results if r["status"] == "PASS_V4V" and r["install_mode"] == "pinned_wheels")
                print(f"[PROGRESS] {done}/{len(queue)} | PASS_V4V={n_ok} (zero={n_zi}, wheels={n_pw}) | {time.monotonic()-t0:.0f}s", flush=True)
                Path("/vol/screen_halo130_pinned_partial.json").write_text(
                    json.dumps({"done": done, "total": len(queue), "env_probe": env_probe, "results": results}, indent=2),
                    encoding="utf-8",
                )
                vol.commit()

    summary_by_bucket: dict[str, Any] = {}
    for b in ("python_spring2026", "rebench_post2024_eval", "rebench_pre2024_train"):
        sub = [r for r in results if r["bucket"] == b]
        ok = [r for r in sub if r["status"] == "PASS_V4V"]
        ok_both = [r for r in ok if r["has_both_patches"]]
        summary_by_bucket[b] = {
            "screened": len(sub),
            "pass_v4v": len(ok),
            "pass_v4v_zero_install": sum(1 for r in ok if r["install_mode"] == "zero_install"),
            "pass_v4v_pinned_wheels": sum(1 for r in ok if r["install_mode"] == "pinned_wheels"),
            "pass_v4v_with_both_patches": len(ok_both),
            "unique_repos": len({r["repo"].lower() for r in ok}),
            "top_statuses": Counter(r["status"].split("(")[0] for r in sub).most_common(6),
            "top_missing_mods": Counter(r["last_missing_mod"] for r in sub if r.get("last_missing_mod")).most_common(10),
        }

    payload = {
        "image": HALO_IMAGE,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "env_probe": env_probe,
        "summary_by_bucket": summary_by_bucket,
        "results": results,
    }
    Path("/vol/screen_halo130_pinned.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    vol.commit()
    return payload


@app.local_entrypoint()
def main(
    split_path: str = "",
    out_path: str = "/tmp/halo_verifier_runs/screen_halo130_pinned.json",
    max_rebench_post24: int = 200,
    max_rebench_train: int = 250,
) -> None:
    dev_repos: list[str] = []
    train_repos: list[str] = []
    eval_repos: list[str] = []
    dev_ids: list[str] = []
    eval_ids: list[str] = []
    train_ids: list[str] = []
    if split_path:
        sp = Path(split_path)
        if not sp.is_file():
            raise FileNotFoundError(f"Split manifest not found: {split_path}")
        sm = json.loads(sp.read_text(encoding="utf-8"))
        dev_repos = list(sm.get("dev_repos", []))
        train_repos = list(sm.get("train_repos", []))
        eval_repos = list(sm.get("eval_repos", []))
        dev_ids = list(sm.get("dev_all_ids", []))
        eval_ids = list(sm.get("eval_ids", []))
        train_ids = list(sm.get("train_ids", []))
    res = probe_and_screen.remote(
        dev_repos=dev_repos,
        train_repos=train_repos,
        eval_repos=eval_repos,
        existing_dev_ids=dev_ids,
        existing_eval_ids=eval_ids,
        existing_train_ids=train_ids,
        max_rebench_post24=max_rebench_post24,
        max_rebench_train=max_rebench_train,
    )
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({"env_probe": res["env_probe"], "summary_by_bucket": res["summary_by_bucket"], "elapsed_sec": res["elapsed_sec"], "saved_to": str(out_p)}, indent=2))

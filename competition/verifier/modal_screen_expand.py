"""Parallel Modal CPU Dataset Expansion Screener (v2, fanned out via `.map()`).

Screens ~2,000 unscreened repo-disjoint tasks inside real `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`:
  1. `nebius/SWE-rebench-leaderboard-trajectories` (`multilingual_2026_07`, Python only) -> July 2026 Eval!
  2. `nebius/SWE-rebench` (`filtered` + `test`, post-2024-06-01 with both resolved & unresolved patches) -> Eval!
  3. `nebius/SWE-rebench` (`filtered` + `test`, pre-2024-06-01 with both patches, <=2/repo) -> Dev (+90) & Train (~900+)!

Audit invariants preserved:
  - Separate `base_dir` & `gold_dir`; if `gold` adds a wheel, `base_dir` ALWAYS reruns under identical wheels.
  - Strict per-testcase V4V: `failed_cases_base & passed_cases_gold1` non-empty + deterministic `gold2 == gold1`.
  - Runs under `unshare -rn` with `-p no:cacheprovider -p no:rerunfailures -p no:shard -o addopts=`.
  - Records SPDX / OSI license (from HF `license_name` + in-repo `LICENSE*` scan) for Eval snapshot redistribution.
  - Checks whether `vllm` / `sglang` are pre-installed in Halo 1.3.0 for fast `eval_submission.py` planning.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VOL_NAME = "halo-verifier-vol"

app = modal.App("halo-verifier-cpu-expand-v2")
image = modal.Image.from_registry(HALO_IMAGE)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

IMPORT_TO_PYPI: dict[str, str] = {
    "yaml": "PyYAML", "bs4": "beautifulsoup4", "dateutil": "python-dateutil",
    "dotenv": "python-dotenv", "jwt": "PyJWT", "PIL": "Pillow", "attr": "attrs",
    "serial": "pyserial", "iso639": "python-iso639", "magic": "python-magic",
    "Crypto": "pycryptodome", "OpenSSL": "pyOpenSSL", "dns": "dnspython",
    "toml": "toml", "tomli": "tomli", "tomli_w": "tomli-w", "ruamel": "ruamel.yaml",
    "pydantic": "pydantic", "httpx": "httpx", "aiohttp": "aiohttp", "aiofiles": "aiofiles",
    "anyio": "anyio", "trio": "trio", "freezegun": "freezegun", "responses": "responses",
    "respx": "respx", "hypothesis": "hypothesis", "pytest_mock": "pytest-mock",
    "pytest_asyncio": "pytest-asyncio", "pytest_httpx": "pytest-httpx", "click": "click",
    "typer": "typer", "rich": "rich", "jinja2": "Jinja2", "markupsafe": "MarkupSafe",
    "werkzeug": "Werkzeug", "starlette": "starlette", "fastapi": "fastapi", "flask": "Flask",
    "sqlalchemy": "SQLAlchemy", "alembic": "alembic", "pydantic_settings": "pydantic-settings",
    "email_validator": "email-validator", "msgpack": "msgpack", "orjson": "orjson",
    "ujson": "ujson", "cachetools": "cachetools", "tenacity": "tenacity", "structlog": "structlog",
    "loguru": "loguru", "tabulate": "tabulate", "colorama": "colorama", "semver": "semver",
    "croniter": "croniter", "pendulum": "pendulum", "arrow": "arrow", "babel": "Babel",
    "pytz": "pytz", "tzdata": "tzdata", "chardet": "chardet", "charset_normalizer": "charset-normalizer",
    "idna": "idna", "urllib3": "urllib3", "requests": "requests", "requests_mock": "requests-mock",
    "certifi": "certifi", "networkx": "networkx", "sympy": "sympy", "mpmath": "mpmath",
    "lxml": "lxml", "xmltodict": "xmltodict", "defusedxml": "defusedxml", "markdown": "Markdown",
    "docutils": "docutils", "pygments": "Pygments", "sqlparse": "sqlparse", "lark": "lark",
    "pyparsing": "pyparsing", "ply": "ply", "antlr4": "antlr4-python3-runtime",
    "jsonschema": "jsonschema", "jsonpointer": "jsonpointer", "jsonpatch": "jsonpatch",
    "jmespath": "jmespath", "deepdiff": "deepdiff", "faker": "Faker", "factory": "factory-boy",
    "dirty_equals": "dirty-equals", "syrupy": "syrupy", "inline_snapshot": "inline-snapshot",
    "polyfactory": "polyfactory", "litellm": "litellm", "tiktoken": "tiktoken",
    "anthropic": "anthropic", "openai": "openai", "boto3": "boto3", "botocore": "botocore",
    "moto": "moto", "redis": "redis", "fakeredis": "fakeredis", "pymongo": "pymongo",
    "mongomock": "mongomock", "cryptography": "cryptography", "nacl": "PyNaCl",
    "paramiko": "paramiko", "ecdsa": "ecdsa", "jose": "python-jose", "passlib": "passlib",
    "bcrypt": "bcrypt", "argon2": "argon2-cffi", "watchdog": "watchdog", "psutil": "psutil",
    "filelock": "filelock", "platformdirs": "platformdirs", "appdirs": "appdirs",
    "vcr": "vcrpy", "box": "python-box", "xmlschema": "xmlschema", "tomllib": "",
}

DISALLOWED_HEAVY_PKGS = {
    "torch", "torchvision", "torchaudio", "tensorflow", "jax", "jaxlib", "scipy",
    "scikit-learn", "sklearn", "opencv-python", "opencv-python-headless", "cv2",
    "psycopg2", "mysqlclient", "grpcio", "ray", "dask", "pyspark", "transformers",
    "vllm", "sglang", "triton", "bitsandbytes", "flash-attn", "deepspeed", "playwright",
    "selenium", "duckdb", "polars", "matplotlib", "pyarrow", "pandas", "numpy",
    "pytest", "pluggy", "iniconfig", "packaging", "pip", "setuptools", "wheel",
}

EXCLUDED_REPOS = {
    "astropy/astropy", "django/django", "matplotlib/matplotlib", "mwaskom/seaborn",
    "pallets/flask", "psf/requests", "pydata/xarray", "pylint-dev/pylint",
    "pytest-dev/pytest", "scikit-learn/scikit-learn", "sphinx-doc/sphinx", "sympy/sympy",
    "jelmer/dulwich", "virtuslab/git-machete", "amoffat/sh", "pipxproject/pipx",
    "pytest-dev/pluggy", "pre-commit/pre-commit-hooks", "svenevs/ci_exec",
    "smarkets/marge-bot", "asottile/all-repos", "facebookincubator/ptr", "xonsh/xonsh",
    "pypa/packaging", "wbond/asn1crypto", "beartype/beartype", "algorand/pyteal",
    "azure/autorest.python",
}


def _repo_tail(r: str) -> str:
    s = str(r or "").strip().lower()
    return s.split("/")[-1] if "/" in s else s


@app.function(
    image=image,
    cpu=8.0,
    memory=16384,
    timeout=900,
    volumes={"/vol": vol},
)
def build_expansion_queue(
    dev_repos: list[str],
    train_repos: list[str],
    eval_repos: list[str],
    already_seen_ids: list[str],
    already_screened_eval_repos: list[str],
    already_screened_train_repos: list[str],
    max_rebench_post24: int = 400,
    max_rebench_pre24: int = 1800,
) -> dict[str, Any]:
    import importlib.metadata
    import shutil
    import subprocess
    import sys
    import time
    import urllib.request
    from collections import Counter, defaultdict
    from concurrent.futures import ThreadPoolExecutor, as_completed

    import fsspec
    import pyarrow as pa
    import pyarrow.parquet as pq

    t0 = time.monotonic()

    installed = {
        d.metadata["Name"].lower(): d.version
        for d in importlib.metadata.distributions()
        if d.metadata.get("Name")
    }
    unshare_rn_ok = False
    try:
        pr = subprocess.run(["unshare", "-rn", sys.executable, "-c", "print('ok')"], capture_output=True, text=True, timeout=10)
        unshare_rn_ok = pr.returncode == 0
    except Exception:
        pass
    env_probe = {
        "python": sys.version.split()[0],
        "unshare_rn": unshare_rn_ok,
        "installed_pkg_count": len(installed),
        "has_vllm": installed.get("vllm", ""),
        "has_sglang": installed.get("sglang", ""),
        "has_flash_attn": installed.get("flash-attn", "") or installed.get("flash_attn", ""),
        "torch": installed.get("torch", ""),
        "transformers": installed.get("transformers", ""),
        "uv": shutil.which("uv") or "",
    }
    print(f"[ENV PROBE V2] {json.dumps(env_probe)}", flush=True)

    def get_json(url: str) -> dict:
        req = urllib.request.Request(url, headers={"User-Agent": "halo-modal-expand"})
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
            fs = fsspec.filesystem("https", block_size=256 * 1024, client_kwargs={"headers": {"User-Agent": "halo-modal-expand"}})
            with fs.open(u, "rb") as fh:
                pf = pq.ParquetFile(fh)
                av = set(pf.schema_arrow.names)
                return pf.read(columns=[c for c in cols if c in av])

        tables: list[pa.Table | None] = [None] * len(files)
        with ThreadPoolExecutor(max_workers=min(10, max(1, len(files)))) as ex:
            futs = {ex.submit(_one, f["url"]): i for i, f in enumerate(files)}
            for fut in as_completed(futs):
                tables[futs[fut]] = fut.result()
        clean = [t for t in tables if t is not None]
        return pa.concat_tables(clean, promote_options="default") if clean else pa.table({})

    print("[LOAD] Streaming HF parquet tables in parallel...", flush=True)
    reb_cols = ["instance_id", "repo", "base_commit", "patch", "test_patch", "FAIL_TO_PASS", "created_at", "install_config", "license_name"]
    with ThreadPoolExecutor(max_workers=6) as ex:
        f_m26 = ex.submit(
            read_cols, "nebius/SWE-rebench-leaderboard-trajectories", "multilingual_2026_07", "train",
            ["instance_id", "repo", "programming_language", "resolved"],
        )
        f_lb = ex.submit(
            read_cols, "nebius/SWE-rebench-leaderboard", "default", "test",
            ["instance_id", "repo", "base_commit", "patch", "test_patch", "FAIL_TO_PASS", "created_at"],
        )
        f_reb_filt = ex.submit(read_cols, "nebius/SWE-rebench", "default", "filtered", reb_cols)
        f_reb_test = ex.submit(read_cols, "nebius/SWE-rebench", "default", "test", reb_cols)
        f_oh = ex.submit(read_cols, "nebius/SWE-rebench-openhands-trajectories", "default", "train", ["instance_id", "resolved"])
        f_sat = ex.submit(read_cols, "nebius/SWE-agent-trajectories", "default", "train", ["instance_id", "target"])
        t_m26, t_lb, t_rf, t_rt, t_oh, t_sat = (
            f_m26.result(), f_lb.result(), f_reb_filt.result(), f_reb_test.result(), f_oh.result(), f_sat.result()
        )
    print(f"[LOAD] Done in {time.monotonic()-t0:.1f}s: m26={t_m26.num_rows}, lb={t_lb.num_rows}, rf={t_rf.num_rows}, rt={t_rt.num_rows}", flush=True)

    # 1. July 2026 Python trajectories
    m26_pf = defaultdict(lambda: [0, 0])
    m26_py_iids: set[str] = set()
    for iid, lang, res_flag in zip(
        t_m26["instance_id"].to_pylist(),
        t_m26["programming_language"].to_pylist(),
        t_m26["resolved"].to_pylist(),
    ):
        if str(lang or "").strip().lower() == "python":
            m26_py_iids.add(iid)
            m26_pf[iid][0 if bool(res_flag) else 1] += 1
    m26_both_iids = {iid for iid, (p, f) in m26_pf.items() if p >= 1 and f >= 1}

    # 2. SWE-rebench trajectory coverage (both resolved >=1 and unresolved >=1)
    reb_pf = defaultdict(lambda: [0, 0])
    for iid, res_flag in zip(t_oh["instance_id"].to_pylist(), t_oh["resolved"].to_pylist()):
        reb_pf[iid][0 if bool(res_flag) else 1] += 1
    for iid, tgt in zip(t_sat["instance_id"].to_pylist(), t_sat["target"].to_pylist()):
        reb_pf[iid][0 if str(tgt).lower() == "true" else 1] += 1
    reb_both_iids = {iid for iid, (p, f) in reb_pf.items() if p >= 1 and f >= 1}
    print(f"[TRAJ] m26_py={len(m26_py_iids)} (both={len(m26_both_iids)}), reb_both={len(reb_both_iids)}", flush=True)

    seen_ids = set(already_seen_ids)
    dev_r = {r.lower() for r in dev_repos}
    dev_t = {_repo_tail(r) for r in dev_r}
    train_r = {r.lower() for r in train_repos} | {r.lower() for r in already_screened_train_repos}
    train_t = {_repo_tail(r) for r in train_r}
    eval_r = {r.lower() for r in eval_repos} | {r.lower() for r in already_screened_eval_repos}
    eval_t = {_repo_tail(r) for r in eval_r}
    excl_r = {r.lower() for r in EXCLUDED_REPOS}
    excl_t = {_repo_tail(r) for r in excl_r}

    queue: list[dict[str, Any]] = []
    m26_repos: set[str] = set()
    for i in range(t_lb.num_rows):
        iid = t_lb["instance_id"][i].as_py()
        if iid not in m26_py_iids or iid in seen_ids:
            continue
        repo = str(t_lb["repo"][i].as_py())
        rlow, rt = repo.lower(), _repo_tail(repo)
        if rlow in excl_r or rt in excl_t or rlow in dev_r or rt in dev_t or rlow in train_r or rt in train_t:
            continue
        seen_ids.add(iid)
        m26_repos.add(rlow)
        queue.append({
            "bucket": "python_july2026",
            "source_split": "leaderboard:test",
            "instance_id": iid,
            "repo": repo,
            "base_commit": t_lb["base_commit"][i].as_py(),
            "patch": t_lb["patch"][i].as_py(),
            "test_patch": t_lb["test_patch"][i].as_py(),
            "f2p": t_lb["FAIL_TO_PASS"][i].as_py(),
            "created_at": str(t_lb["created_at"][i].as_py() or ""),
            "license_name": "",
            "has_both_patches": iid in m26_both_iids,
        })

    m26_t = {_repo_tail(r) for r in m26_repos}
    bad_sys = ("apt-get", "conda", "cmake", "gcc", "g++", "cargo", "rustc", "docker", "postgres", "mysql", "mongodb", "sudo")

    post24_per_repo: Counter[str] = Counter()
    pre24_per_repo: Counter[str] = Counter()
    post24_cands: list[dict[str, Any]] = []
    pre24_cands: list[dict[str, Any]] = []
    post24_new_repos: set[str] = set()
    post24_new_tails: set[str] = set()

    # Scan `filtered` first (cleaner), then `test` split!
    for sp_name, tbl in (("rebench:filtered", t_rf), ("rebench:test", t_rt)):
        has_lic = "license_name" in tbl.schema.names
        for i in range(tbl.num_rows):
            iid = tbl["instance_id"][i].as_py()
            if iid in seen_ids or iid not in reb_both_iids:
                continue
            repo = str(tbl["repo"][i].as_py())
            rlow, rt = repo.lower(), _repo_tail(repo)
            if rlow in excl_r or rt in excl_t or rlow in dev_r or rt in dev_t or rlow in m26_repos or rt in m26_t:
                continue
            ic = tbl["install_config"][i].as_py()
            ic_low = (json.dumps(ic) if isinstance(ic, dict) else str(ic or "")).lower()
            if "pytest" not in ic_low or any(b in ic_low for b in bad_sys):
                continue
            created = str(tbl["created_at"][i].as_py() or "")
            lic = str(tbl["license_name"][i].as_py() or "") if has_lic else ""
            if created >= "2024-06-01":
                if rlow in train_r or rt in train_t:
                    continue
                if post24_per_repo[rlow] < 3 and len(post24_cands) < max_rebench_post24:
                    seen_ids.add(iid)
                    post24_per_repo[rlow] += 1
                    post24_new_repos.add(rlow)
                    post24_new_tails.add(rt)
                    post24_cands.append({
                        "bucket": "rebench_post2024_eval_v2",
                        "source_split": sp_name,
                        "instance_id": iid,
                        "repo": repo,
                        "base_commit": tbl["base_commit"][i].as_py(),
                        "patch": tbl["patch"][i].as_py(),
                        "test_patch": tbl["test_patch"][i].as_py(),
                        "f2p": tbl["FAIL_TO_PASS"][i].as_py(),
                        "created_at": created,
                        "license_name": lic,
                        "has_both_patches": True,
                    })
            else:
                if rlow in eval_r or rt in eval_t or rlow in post24_new_repos or rt in post24_new_tails:
                    continue
                # Cap <= 2 tasks/repo to maximize unique-repo diversity for Dev + Train!
                if pre24_per_repo[rlow] < 2 and len(pre24_cands) < max_rebench_pre24:
                    seen_ids.add(iid)
                    pre24_per_repo[rlow] += 1
                    pre24_cands.append({
                        "bucket": "rebench_pre2024_pool_v2",
                        "source_split": sp_name,
                        "instance_id": iid,
                        "repo": repo,
                        "base_commit": tbl["base_commit"][i].as_py(),
                        "patch": tbl["patch"][i].as_py(),
                        "test_patch": tbl["test_patch"][i].as_py(),
                        "f2p": tbl["FAIL_TO_PASS"][i].as_py(),
                        "created_at": created,
                        "license_name": lic,
                        "has_both_patches": True,
                    })

    queue.extend(post24_cands)
    queue.extend(pre24_cands)
    bucket_counts = dict(Counter(x["bucket"] for x in queue))
    unique_repos_queued = {b: len({x["repo"].lower() for x in queue if x["bucket"] == b}) for b in bucket_counts}
    print(f"[QUEUE V2] Total={len(queue)} | counts={bucket_counts} | unique_repos={unique_repos_queued}", flush=True)
    return {
        "env_probe": env_probe,
        "queue": queue,
        "bucket_counts": bucket_counts,
        "unique_repos_queued": unique_repos_queued,
    }


@app.function(
    image=image,
    cpu=8.0,
    memory=16384,
    timeout=1800,
    volumes={"/vol": vol},
)
def screen_shard(shard_idx: int, items: list[dict[str, Any]], unshare_rn_ok: bool) -> list[dict[str, Any]]:
    import os
    import re
    import shutil
    import subprocess
    import sys
    import tempfile
    import time
    import xml.etree.ElementTree as ET
    from concurrent.futures import ThreadPoolExecutor, as_completed

    t0 = time.monotonic()
    uv_bin = shutil.which("uv") or ""
    uv_cache = "/tmp/uv_wheel_cache"
    os.makedirs(uv_cache, exist_ok=True)
    no_mod_re = re.compile(r"No module named ['\"]([A-Za-z0-9_.\-]+)['\"]")
    secret_pats = ("KEY", "TOKEN", "SECRET", "PASS", "AWS_", "MODAL_", "HF_", "CREDENTIAL", "AUTH")
    pytest_prefix = ["unshare", "-rn"] if unshare_rn_ok else []

    def detect_license(wdir: str, hf_lic: str) -> str:
        if hf_lic and hf_lic.lower() not in {"none", "other", "unknown", ""}:
            return hf_lic.strip()
        for fn in ("LICENSE", "LICENSE.txt", "LICENSE.md", "LICENSE.rst", "COPYING", "COPYING.txt"):
            p = os.path.join(wdir, fn)
            if os.path.isfile(p):
                try:
                    txt = open(p, encoding="utf-8", errors="ignore").read(2000).lower()
                except OSError:
                    continue
                if "mit license" in txt or "permission is hereby granted, free of charge" in txt:
                    return "MIT"
                if "apache license" in txt and "2.0" in txt:
                    return "Apache-2.0"
                if "bsd 3-clause" in txt or "neither the name of" in txt:
                    return "BSD-3-Clause"
                if "bsd 2-clause" in txt or "redistributions in binary form" in txt:
                    return "BSD-2-Clause"
                if "isc license" in txt:
                    return "ISC"
                if "mozilla public license" in txt:
                    return "MPL-2.0"
                if "gnu general public license" in txt:
                    return "GPL"
                if "gnu lesser general public license" in txt:
                    return "LGPL"
        return hf_lic.strip() if hf_lic else "UNKNOWN"

    def parse_junit(xml_path: str) -> dict[str, Any]:
        empty = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0, "executed": 0, "passed_cases": set(), "failed_cases": set()}
        if not os.path.exists(xml_path):
            return empty
        try:
            root = ET.parse(xml_path).getroot()
        except Exception:
            empty["errors"] = 1
            return empty
        cases = list(root.iter("testcase"))
        passed_cases, failed_cases = set(), set()
        errors = skipped = 0
        for idx, c in enumerate(cases):
            cid = f"{c.attrib.get('classname', '')}::{c.attrib.get('name', f'tc_{idx}')}"
            if c.find("error") is not None:
                errors += 1
            elif c.find("failure") is not None:
                failed_cases.add(cid)
            elif c.find("skipped") is not None:
                skipped += 1
            else:
                passed_cases.add(cid)
        return {
            "tests": len(cases),
            "failures": len(failed_cases),
            "errors": errors,
            "skipped": skipped,
            "executed": len(cases) - skipped,
            "passed_cases": passed_cases,
            "failed_cases": failed_cases,
        }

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
        tmp = tempfile.mkdtemp(prefix=f"hscr{shard_idx}_")
        wheel_dir = os.path.join(tmp, "_wheels")
        os.makedirs(wheel_dir, exist_ok=True)
        out: dict[str, Any] = {
            "instance_id": iid,
            "repo": repo,
            "bucket": item["bucket"],
            "source_split": item["source_split"],
            "created_at": item["created_at"],
            "license_name": item.get("license_name", ""),
            "has_both_patches": bool(item["has_both_patches"]),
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
            out["license_name"] = detect_license(repo_dir, item.get("license_name", ""))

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

            shutil.rmtree(os.path.join(repo_dir, ".git"), ignore_errors=True)
            base_dir = os.path.join(tmp, "base_repo")
            gold_dir = os.path.join(tmp, "gold_repo")
            shutil.move(repo_dir, base_dir)
            shutil.copytree(base_dir, gold_dir, symlinks=True)

            gp = subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], input=item["patch"] or "", cwd=gold_dir, capture_output=True, text=True, timeout=15)
            if gp.returncode != 0:
                out["status"] = "GP_FAIL"
                return out

            repo_top = set()
            for base_d in (base_dir, os.path.join(base_dir, "src"), os.path.join(base_dir, "lib")):
                if os.path.isdir(base_d):
                    for e in os.listdir(base_d):
                        if e.endswith(".py"):
                            repo_top.add(e[:-3])
                        elif os.path.isdir(os.path.join(base_d, e)) and not e.startswith("."):
                            repo_top.add(e)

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
                        sys.executable, "-m", "pytest", "-q", "--tb=short",
                        "-p", "no:cacheprovider", "-p", "no:rerunfailures", "-p", "no:shard",
                        "-o", "addopts=", "-o", "junit_family=xunit2",
                        f"--junitxml={xp}", *targets,
                    ],
                    cwd=wdir, env=make_env(wdir), capture_output=True, text=True, timeout=25,
                )
                return r.returncode, parse_junit(xp), (r.stdout + "\n" + r.stderr)

            def try_install(out_txt: str, installed_reqs: list[str]) -> bool:
                m = no_mod_re.search(out_txt)
                if not m or not uv_bin:
                    return False
                mod_root = m.group(1).split(".")[0]
                if mod_root in repo_top:
                    return False
                pkg_name = IMPORT_TO_PYPI.get(mod_root, mod_root.replace("_", "-"))
                if not pkg_name or pkg_name.lower() in DISALLOWED_HEAVY_PKGS or mod_root.lower() in DISALLOWED_HEAVY_PKGS or pkg_name in installed_reqs:
                    return False
                ins = subprocess.run(
                    [uv_bin, "pip", "install", "--only-binary=:all:", "--no-build-isolation", "--cache-dir", uv_cache, "--target", wheel_dir, pkg_name],
                    capture_output=True, text=True, timeout=20,
                )
                if ins.returncode != 0 or dir_size_mb(wheel_dir) > 40.0:
                    return False
                installed_reqs.append(pkg_name)
                out["install_mode"] = "pinned_wheels"
                return True

            installed_reqs: list[str] = []
            rc_b, jb, out_b = run_junit(base_dir, "base")
            for _ in range(4):
                if not (rc_b in (2, 3, 4) or jb["errors"] > 0 or jb["executed"] == 0):
                    break
                if not try_install(out_b, installed_reqs):
                    break
                rc_b, jb, out_b = run_junit(base_dir, "base")

            if rc_b in (2, 3, 4) or jb["errors"] > 0 or not jb["failed_cases"] or jb["executed"] < 1:
                out["status"] = f"BASE_FAIL(rc={rc_b},f={jb['failures']},e={jb['errors']})"
                return out

            rc_g1, jg1, out_g1 = run_junit(gold_dir, "gold1")
            gold_added = False
            for _ in range(2):
                if not (rc_g1 != 0 or jg1["errors"] > 0):
                    break
                if not try_install(out_g1, installed_reqs):
                    break
                gold_added = True
                rc_g1, jg1, out_g1 = run_junit(gold_dir, "gold1")

            if gold_added:
                rc_b, jb, out_b = run_junit(base_dir, "base_recheck")
                if rc_b in (2, 3, 4) or jb["errors"] > 0 or not jb["failed_cases"] or jb["executed"] < 1:
                    out["status"] = f"BASE_RECHECK_FAIL(rc={rc_b})"
                    return out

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
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(screen_one, it) for it in items]
        for done, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if done % 50 == 0 or done == len(items):
                ok = sum(1 for r in results if r["status"] == "PASS_V4V")
                zi = sum(1 for r in results if r["status"] == "PASS_V4V" and r["install_mode"] == "zero_install")
                print(f"[SHARD {shard_idx}] {done}/{len(items)} | PASS_V4V={ok} (zero={zi}) | {time.monotonic()-t0:.0f}s", flush=True)

    Path(f"/vol/screen_expand_shard_{shard_idx}.json").write_text(json.dumps(results), encoding="utf-8")
    vol.commit()
    return results


@app.local_entrypoint()
def main(
    split_path: str,
    prev_screen_path: str,
    out_path: str = str(Path.home() / ".halo_verifier_runs" / "screen_halo130_v2.json"),
    n_shards: int = 8,
    max_rebench_post24: int = 400,
    max_rebench_pre24: int = 1800,
) -> None:
    from collections import Counter

    sp = Path(split_path)
    pp = Path(prev_screen_path)
    if not sp.is_file():
        raise FileNotFoundError(f"Split file missing: {sp}")
    if not pp.is_file():
        raise FileNotFoundError(f"Previous screen file missing: {pp}")

    sm = json.loads(sp.read_text(encoding="utf-8"))
    prev = json.loads(pp.read_text(encoding="utf-8"))
    prev_res = prev.get("results", [])

    already_seen_ids = sorted(
        set(sm.get("train_ids", []))
        | set(sm.get("dev_all_ids", []))
        | set(sm.get("eval_ids", []))
        | {r["instance_id"] for r in prev_res}
    )
    prev_eval_repos = sorted({
        r["repo"] for r in prev_res
        if r.get("status") == "PASS_V4V" and r.get("bucket") in {"python_spring2026", "rebench_post2024_eval"}
    })
    prev_train_repos = sorted({
        r["repo"] for r in prev_res
        if r.get("status") == "PASS_V4V" and r.get("bucket") == "rebench_pre2024_train"
    })

    qinfo = build_expansion_queue.remote(
        dev_repos=list(sm.get("dev_repos", [])),
        train_repos=list(sm.get("train_repos", [])),
        eval_repos=list(sm.get("eval_repos", [])),
        already_seen_ids=already_seen_ids,
        already_screened_eval_repos=prev_eval_repos,
        already_screened_train_repos=prev_train_repos,
        max_rebench_post24=max_rebench_post24,
        max_rebench_pre24=max_rebench_pre24,
    )
    queue = qinfo["queue"]
    shards: list[list[dict[str, Any]]] = [[] for _ in range(n_shards)]
    for idx, item in enumerate(queue):
        shards[idx % n_shards].append(item)
    nonempty = [(i, sh) for i, sh in enumerate(shards) if sh]

    all_results: list[dict[str, Any]] = []
    for sh_res in screen_shard.map(
        [i for i, _ in nonempty],
        [sh for _, sh in nonempty],
        [bool(qinfo["env_probe"]["unshare_rn"])] * len(nonempty),
    ):
        all_results.extend(sh_res)

    summary_by_bucket: dict[str, Any] = {}
    for b in sorted({r["bucket"] for r in all_results}):
        sub = [r for r in all_results if r["bucket"] == b]
        ok = [r for r in sub if r["status"] == "PASS_V4V"]
        summary_by_bucket[b] = {
            "screened": len(sub),
            "pass_v4v": len(ok),
            "pass_v4v_zero_install": sum(1 for r in ok if r["install_mode"] == "zero_install"),
            "pass_v4v_pinned_wheels": sum(1 for r in ok if r["install_mode"] == "pinned_wheels"),
            "pass_v4v_both_patches": sum(1 for r in ok if r["has_both_patches"]),
            "unique_repos": len({r["repo"].lower() for r in ok}),
            "licenses": Counter(r.get("license_name", "UNKNOWN") for r in ok).most_common(10),
        }

    payload = {
        "image": HALO_IMAGE,
        "env_probe": qinfo["env_probe"],
        "summary_by_bucket": summary_by_bucket,
        "results": all_results,
    }
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"env_probe": qinfo["env_probe"], "summary_by_bucket": summary_by_bucket, "saved_to": str(out_p)}, indent=2))

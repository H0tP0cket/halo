"""Phase 1B: 32x HF Jobs x86_64 cpu-upgrade Mass Pair Verifier (F2P + P2P + uv auto-deps).

Uses official Docker Hub `python:3.11-bookworm` (ZERO AWS ECR 429s, fast 5s boot!) at $0.03/hr
per shard ($0.96/hr for 32 shards!) mounted with `sidsri06/halo-runs` at `/vol`.
Verifies all 2,799 clean non-Llama 2-patch candidates (plus Strategy B/C pilot outputs!).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

BUCKET_ID = "sidsri06/halo-runs"
CPU_IMAGE = "python:3.11-bookworm"
MISSING_MOD_RE = re.compile(r"No module named ['\"]([A-Za-z0-9_.-]+)['\"]")

# Common PyPI import -> package name mappings
MOD_TO_PKG = {
    "yaml": "pyyaml",
    "bs4": "beautifulsoup4",
    "PIL": "pillow",
    "cv2": "opencv-python-headless",
    "sklearn": "scikit-learn",
    "dateutil": "python-dateutil",
    "dotenv": "python-dotenv",
    "OpenSSL": "pyOpenSSL",
    "jwt": "PyJWT",
    "Crypto": "pycryptodome",
    "attr": "attrs",
    "pkg_resources": "setuptools<81",
    "distutils": "setuptools<81",
    "lxml": "lxml",
    "aiohttp": "aiohttp",
    "pydantic": "pydantic",
    "fastapi": "fastapi",
    "starlette": "starlette",
    "httpx": "httpx",
    "requests": "requests",
    "numpy": "numpy",
    "scipy": "scipy",
    "pandas": "pandas",
    "sympy": "sympy",
    "sqlalchemy": "sqlalchemy",
    "django": "django",
    "flask": "flask",
    "jinja2": "jinja2",
    "click": "click",
    "tomli": "tomli",
    "toml": "toml",
    "packaging": "packaging",
    "six": "six",
    "pytest_mock": "pytest-mock",
    "pytest_asyncio": "pytest-asyncio",
    "freezegun": "freezegun",
    "responses": "responses",
    "respx": "respx",
    "hypothesis": "hypothesis",
    "factory": "factory-boy",
    "faker": "faker",
    "mock": "mock",
    "parameterized": "parameterized",
    "flaky": "flaky",
    "syrupy": "syrupy",
    "dirty_equals": "dirty-equals",
    "xmltodict": "xmltodict",
    "ujson": "ujson",
    "orjson": "orjson",
    "msgpack": "msgpack",
    "bson": "pymongo",
    "pymongo": "pymongo",
    "redis": "redis",
    "cryptography": "cryptography",
    "nacl": "pynacl",
    "jose": "python-jose",
    "multipart": "python-multipart",
    "websockets": "websockets",
    "tornado": "tornado",
    "gevent": "gevent",
    "zope": "zope.interface",
    "google": "protobuf",
    "grpc": "grpcio",
    "boto3": "boto3",
    "botocore": "botocore",
    "moto": "moto",
    "arrow": "arrow",
    "pendulum": "pendulum",
    "pytz": "pytz",
    "babel": "babel",
    "markupsafe": "markupsafe",
    "werkzeug": "werkzeug",
    "itsdangerous": "itsdangerous",
    "blinker": "blinker",
    "marshmallow": "marshmallow",
    "cerberus": "cerberus",
    "jsonschema": "jsonschema",
    "networkx": "networkx",
    "matplotlib": "matplotlib",
    "astropy": "astropy",
    "xarray": "xarray",
    "statsmodels": "statsmodels",
    "anytree": "anytree",
    "stringcase": "stringcase",
    "cssutils": "cssutils",
    "pooch": "pooch",
    "arcp": "arcp",
}


def _run(cmd, cwd=None, env=None, timeout=90):
    try:
        r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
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
            req = urllib.request.Request(url, headers={"User-Agent": "halo-v5-verifier"})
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
            # Detect single top-level directory (GitHub archive format) vs flat (snapshots_all format)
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
        # Use git apply --check first so it is 100% atomic!
        rc, _, err = _run(["git", "apply", "--check", "--whitespace=nowarn", str(pf)], cwd=repo_dir, timeout=20)
        if rc != 0:
            # Try patch -p1 --dry-run --batch --fuzz=1 as fallback (still atomic via dry-run!)
            rc2, _, err2 = _run(["patch", "-p1", "--dry-run", "--batch", "--fuzz=1", "-i", str(pf)], cwd=repo_dir, timeout=20)
            if rc2 != 0:
                return False, f"apply_fail:{(err or err2)[:180]}"
            rc3, _, err3 = _run(["patch", "-p1", "--batch", "--fuzz=1", "-i", str(pf)], cwd=repo_dir, timeout=20)
            return rc3 == 0, (err3[:180] if rc3 != 0 else "ok")
        rc4, _, err4 = _run(["git", "apply", "--whitespace=nowarn", str(pf)], cwd=repo_dir, timeout=20)
        return rc4 == 0, (err4[:180] if rc4 != 0 else "ok")
    finally:
        pf.unlink(missing_ok=True)


def _setup_venv(venv_dir: Path, repo_dir: Path, task: dict) -> dict[str, str]:
    if not (venv_dir / "bin/python").exists():
        _run(["uv", "venv", str(venv_dir), "--python", "3.11", "--quiet"], timeout=30)
        _run(["uv", "pip", "install", "--python", str(venv_dir / "bin/python"), "--quiet", "pytest", "pytest-asyncio", "pytest-mock", "mock", "six", "setuptools<81"], timeout=90)
    py = str(venv_dir / "bin/python")
    # Install pinned_wheels or install_config pip_packages if provided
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
        _run(["uv", "pip", "install", "--python", py, "--quiet", *pkgs[:30]], timeout=120)
    # Try editable install without deps first, or quick deps install if pyproject/setup exists
    if (repo_dir / "pyproject.toml").exists() or (repo_dir / "setup.py").exists():
        rc, _, _ = _run(["uv", "pip", "install", "--python", py, "--quiet", "--no-build-isolation", "--no-deps", "-e", str(repo_dir)], timeout=60)
        if rc != 0:
            _run(["uv", "pip", "install", "--python", py, "--quiet", "--no-deps", "-e", str(repo_dir)], timeout=60)
    env = os.environ.copy()
    env["PATH"] = f"{venv_dir / 'bin'}:{env.get('PATH', '')}"
    src_dir = repo_dir / "src"
    pp = [str(repo_dir)]
    if src_dir.is_dir():
        pp.insert(0, str(src_dir))
    env["PYTHONPATH"] = ":".join(pp)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _run_pytest_nodes(py: str, repo_dir: Path, nodes: list[str], env: dict[str, str], timeout: int = 75) -> tuple[int, str]:
    if not nodes:
        return 0, ""
    cmd = [py, "-m", "pytest", "-q", "--tb=short", "--no-header", "-o", "addopts=", *nodes]
    rc, out, err = _run(cmd, cwd=repo_dir, env=env, timeout=timeout)
    return rc, (out + "\n" + err)[-1500:]


def _install_missing_module(py: str, text: str) -> list[str]:
    mods = []
    for m in MISSING_MOD_RE.findall(text):
        top = m.split(".")[0]
        pkg = MOD_TO_PKG.get(top, top)
        if pkg not in mods:
            mods.append(pkg)
    installed = []
    for pkg in mods[:5]:
        rc, _, _ = _run(["uv", "pip", "install", "--python", py, "--quiet", pkg], timeout=60)
        if rc == 0:
            installed.append(pkg)
    return installed


def verify_one_task(task: dict, snap_cache: Path, work_root: Path) -> dict:
    iid = task["instance_id"]
    repo = task["repo"]
    commit = task["base_commit"]
    f2p = list(task.get("f2p") or [])
    p2p_all = list(task.get("p2p") or [])
    # Cap P2P to max 25 deterministic regression nodes so each task finishes in seconds while catching regressions
    p2p = p2p_all[:25]
    t0 = time.time()

    tar_path = _fetch_snapshot(repo, commit, iid, snap_cache)
    if tar_path is None:
        return {"instance_id": iid, "repo": repo, "status": "fetch_fail", "elapsed": round(time.time() - t0, 2)}

    repo_slug = hashlib.sha256(f"{repo}@{commit}".encode()).hexdigest()[:14]
    venv_dir = work_root / "venvs" / repo_slug
    case_dir = work_root / "cases" / hashlib.sha256(iid.encode()).hexdigest()[:14]

    try:
        # 1. Extract base + apply test_patch + setup venv
        if not _extract_pristine(tar_path, case_dir):
            return {"instance_id": iid, "repo": repo, "status": "extract_fail", "elapsed": round(time.time() - t0, 2)}
        env = _setup_venv(venv_dir, case_dir, task)
        py = str(venv_dir / "bin/python")
        ok_tp, err_tp = _git_apply_atomic(case_dir, task["test_patch"])
        if not ok_tp:
            return {"instance_id": iid, "repo": repo, "status": "test_patch_apply_fail", "detail": err_tp, "elapsed": round(time.time() - t0, 2)}

        # Run F2P on base; if collection/import error, auto-install missing modules up to 2 rounds!
        rc_base, out_base = _run_pytest_nodes(py, case_dir, f2p, env, timeout=75)
        for _ in range(2):
            if rc_base in (2, 4) or "ModuleNotFoundError" in out_base or "ImportError" in out_base:
                added = _install_missing_module(py, out_base)
                if not added:
                    break
                rc_base, out_base = _run_pytest_nodes(py, case_dir, f2p, env, timeout=75)
            else:
                break

        if rc_base == 0:
            return {"instance_id": iid, "repo": repo, "status": "base_passed_f2p", "elapsed": round(time.time() - t0, 2)}
        if rc_base not in (1,):  # 1 = test failed normally; 2/3/4/5/-9 = collection/usage/no-tests/timeout
            return {"instance_id": iid, "repo": repo, "status": f"base_unresolved_rc{rc_base}", "detail": out_base[-350:], "elapsed": round(time.time() - t0, 2)}

        # Helper to test a pristine variant (gold / clean / buggy)
        def _test_variant(patch_str: str, check_p2p: bool) -> tuple[bool, int, int, str]:
            vdir = case_dir.parent / (case_dir.name + "_v")
            if not _extract_pristine(tar_path, vdir):
                return False, -1, -1, "extract_fail"
            try:
                ok_p, err_p = _git_apply_atomic(vdir, patch_str)
                if not ok_p:
                    return False, -1, -1, err_p
                ok_t, err_t = _git_apply_atomic(vdir, task["test_patch"])
                if not ok_t:
                    return False, -1, -1, f"tp:{err_t}"
                venv_env = dict(env)
                pp = [str(vdir)]
                if (vdir / "src").is_dir():
                    pp.insert(0, str(vdir / "src"))
                venv_env["PYTHONPATH"] = ":".join(pp)
                rc_f, out_f = _run_pytest_nodes(py, vdir, f2p, venv_env, timeout=75)
                rc_p = 0
                out_p = ""
                if check_p2p and p2p:
                    rc_p, out_p = _run_pytest_nodes(py, vdir, p2p, venv_env, timeout=75)
                return True, rc_f, rc_p, (out_f + "\n" + out_p)[-400:]
            finally:
                shutil.rmtree(vdir, ignore_errors=True)

        # 2. Gold must PASS F2P + PASS P2P
        ok_g, g_f2p, g_p2p, g_out = _test_variant(task["gold_patch"], check_p2p=True)
        if not ok_g:
            return {"instance_id": iid, "repo": repo, "status": "gold_apply_fail", "detail": g_out, "elapsed": round(time.time() - t0, 2)}
        if g_f2p != 0:
            return {"instance_id": iid, "repo": repo, "status": f"gold_fail_f2p_rc{g_f2p}", "detail": g_out, "elapsed": round(time.time() - t0, 2)}
        if g_p2p != 0:
            # If gold failed P2P (env mismatch on some p2p), still record accurately
            return {"instance_id": iid, "repo": repo, "status": f"gold_fail_p2p_rc{g_p2p}", "detail": g_out, "elapsed": round(time.time() - t0, 2)}

        # 3. Clean candidate must PASS F2P + PASS P2P
        ok_c, c_f2p, c_p2p, c_out = _test_variant(task["clean_patch"], check_p2p=True)
        if not ok_c:
            return {"instance_id": iid, "repo": repo, "status": "clean_apply_fail", "detail": c_out, "elapsed": round(time.time() - t0, 2)}
        if c_f2p != 0:
            return {"instance_id": iid, "repo": repo, "status": f"clean_fail_f2p_rc{c_f2p}", "detail": c_out, "elapsed": round(time.time() - t0, 2)}
        if c_p2p != 0:
            return {"instance_id": iid, "repo": repo, "status": f"clean_regression_rc{c_p2p}", "detail": c_out, "elapsed": round(time.time() - t0, 2)}

        # 4. Buggy candidate must FAIL F2P (rc==1, normal pytest assertion failure — NOT collection/syntax error!) + PASS P2P
        ok_b, b_f2p, b_p2p, b_out = _test_variant(task["buggy_patch"], check_p2p=True)
        if not ok_b:
            return {"instance_id": iid, "repo": repo, "status": "buggy_apply_fail", "detail": b_out, "elapsed": round(time.time() - t0, 2)}
        if b_f2p == 0:
            return {"instance_id": iid, "repo": repo, "status": "buggy_passed_f2p", "elapsed": round(time.time() - t0, 2)}
        if b_f2p != 1:
            return {"instance_id": iid, "repo": repo, "status": f"buggy_unresolved_rc{b_f2p}", "detail": b_out, "elapsed": round(time.time() - t0, 2)}
        if b_p2p != 0:
            return {"instance_id": iid, "repo": repo, "status": f"buggy_regression_rc{b_p2p}", "detail": b_out, "elapsed": round(time.time() - t0, 2)}

        return {
            "instance_id": iid,
            "repo": repo,
            "status": "VERIFIED_MECH",
            "pool": task.get("pool", ""),
            "same_source": bool(task.get("same_source")),
            "n_f2p": len(f2p),
            "n_p2p_checked": len(p2p),
            "buggy_failure_tail": b_out[-400:],
            "elapsed": round(time.time() - t0, 2),
        }
    finally:
        shutil.rmtree(case_dir, ignore_errors=True)
        # Keep venv cached per repo_slug only if disk is healthy; clean if >15GB used
        try:
            st = shutil.disk_usage(work_root)
            if st.free < 4 * 1024**3:
                shutil.rmtree(work_root / "venvs", ignore_errors=True)
        except Exception:
            pass


def worker_main(args) -> None:
    # Install uv once quickly
    if not shutil.which("uv"):
        _run(["pip", "install", "-q", "uv"], timeout=120)
    in_path = Path(args.job_dir) / f"in_shard_{args.shard_idx}.jsonl"
    out_path = Path(args.job_dir) / f"out_shard_{args.shard_idx}.jsonl"
    work_root = Path("/tmp/v5_work")
    work_root.mkdir(parents=True, exist_ok=True)
    snap_cache = work_root / "snaps"
    tasks = [json.loads(l) for l in in_path.open() if l.strip()]
    # Sort by repo so venvs are reused across same-repo tasks!
    tasks.sort(key=lambda r: (r["repo"].lower(), r["base_commit"]))
    print(f"[SHARD {args.shard_idx}] Starting {len(tasks)} tasks...", flush=True)
    t0 = time.time()
    n_ok = 0
    with out_path.open("w") as fout:
        for i, task in enumerate(tasks, 1):
            res = verify_one_task(task, snap_cache, work_root)
            if res["status"] == "VERIFIED_MECH":
                n_ok += 1
            fout.write(json.dumps(res) + "\n")
            if i % 10 == 0 or i == len(tasks):
                fout.flush()
                print(f"[SHARD {args.shard_idx}] {i}/{len(tasks)} done | verified={n_ok} | elapsed={time.time()-t0:.0f}s", flush=True)
    print(f"[SHARD {args.shard_idx}] FINISHED {n_ok}/{len(tasks)} verified in {time.time()-t0:.1f}s", flush=True)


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
    # Group by repo across shards so each shard gets distinct repos & reuses venvs
    by_repo: dict[str, list[dict]] = {}
    for t in tasks:
        by_repo.setdefault(t["repo"].lower(), []).append(t)
    repo_groups = sorted(by_repo.values(), key=len, reverse=True)
    shards: list[list[dict]] = [[] for _ in range(args.n_shards)]
    for grp in repo_groups:
        idx = min(range(args.n_shards), key=lambda k: len(shards[k]))
        shards[idx].extend(grp)
    shards = [s for s in shards if s]
    n_shards = len(shards)

    job_rel = f"v5_verify/{args.run_tag}"
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"v5_{args.run_tag}_"))
    adds = [(str(Path(__file__).resolve()), f"{job_rel}/hf_verify_pairs_cpu.py")]
    for i, s in enumerate(shards):
        p = tmp_dir / f"in_shard_{i}.jsonl"
        p.write_text("\n".join(json.dumps(x) for x in s) + "\n")
        adds.append((str(p), f"{job_rel}/in_shard_{i}.jsonl"))

    print(f"[LAUNCH] Uploading {len(tasks)} tasks across {n_shards} shards to {BUCKET_ID}/{job_rel}...", flush=True)
    api.batch_bucket_files(bucket_id=BUCKET_ID, add=adds)

    jobs = []
    for i in range(n_shards):
        j = api.run_job(
            image=CPU_IMAGE,
            command=["python3", f"/vol/{job_rel}/hf_verify_pairs_cpu.py", "_worker", "--job-dir", f"/vol/{job_rel}", "--shard-idx", str(i)],
            flavor=args.flavor,
            timeout=args.timeout,
            namespace="sidsri06",
            volumes=[Volume(type="bucket", source=BUCKET_ID, mount_path="/vol")],
        )
        jobs.append((i, j.id))
        if (i + 1) % 8 == 0 or i == n_shards - 1:
            print(f"[LAUNCH] Submitted {i+1}/{n_shards} jobs (latest={j.id})", flush=True)

    # Poll until all complete
    t_poll = time.time()
    done = {}
    while len(done) < len(jobs):
        time.sleep(20)
        poll_api = HfApi(token=token)
        for i, jid in jobs:
            if i in done:
                continue
            try:
                info = poll_api.inspect_job(job_id=jid, namespace="sidsri06")
                st = getattr(getattr(info, "status", None), "stage", "UNKNOWN")
                if st in ("COMPLETED", "ERROR", "CANCELED", "TIMEOUT"):
                    done[i] = (jid, st)
            except Exception:
                pass
        comp = sum(1 for _, st in done.values() if st == "COMPLETED")
        err = sum(1 for _, st in done.values() if st != "COMPLETED")
        print(f"[POLL +{time.time()-t_poll:.0f}s] {len(done)}/{len(jobs)} finished (ok={comp}, err={err})", flush=True)

    # Download & merge outputs
    out_dir = Path(args.out_jsonl).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    dl_dir = tmp_dir / "dl"
    dl_dir.mkdir(exist_ok=True)
    files_to_dl = [(f"{job_rel}/out_shard_{i}.jsonl", str(dl_dir / f"out_shard_{i}.jsonl")) for i, (_, st) in done.items() if st == "COMPLETED"]
    if files_to_dl:
        api.download_bucket_files(bucket_id=BUCKET_ID, files=files_to_dl)

    merged = []
    for _, local_p in files_to_dl:
        if Path(local_p).is_file():
            for l in Path(local_p).open():
                if l.strip():
                    merged.append(json.loads(l))
    Path(args.out_jsonl).write_text("\n".join(json.dumps(x) for x in merged) + "\n")
    from collections import Counter
    cnt = Counter(x["status"] for x in merged)
    print(f"\n[DONE] Merged {len(merged)}/{len(tasks)} results -> {args.out_jsonl}", flush=True)
    print("Status breakdown:", json.dumps(dict(cnt.most_common(15)), indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("_worker")
    w.add_argument("--job-dir", required=True)
    w.add_argument("--shard-idx", type=int, required=True)

    l = sub.add_parser("launch")
    l.add_argument("--run-tag", required=True)
    l.add_argument("--in-jsonl", required=True)
    l.add_argument("--out-jsonl", required=True)
    l.add_argument("--n-shards", type=int, default=32)
    l.add_argument("--flavor", default="cpu-upgrade")
    l.add_argument("--timeout", default="90m")

    args = ap.parse_args()
    if args.cmd == "_worker":
        worker_main(args)
    else:
        launch_main(args)


if __name__ == "__main__":
    main()

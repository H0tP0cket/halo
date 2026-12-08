"""Modal CPU Builder for Locked v2 Train / Val / Test Splits + Offline Test Repo Snapshots.

Produces 100% Halo-1.3.0-verified, 100% real-agent-patch, repo- and repo-tail-disjoint splits:
  - Test (Judge `eval_command`): 80 zero-install, OSI-licensed, <=2/repo tasks (Slice A: strict
    post-June-2024 incl. Spring-2026; Slice B: newest unseen pre-cutoff repos 1/repo) + offline
    stripped base-commit `.tar.gz` snapshots (zero runtime GitHub cloning, zero pip installs).
  - Val: 150 unique zero-install repos (60 frozen `val_core60` + 90 new `val_ext90`) = 300 paired prompts.
  - Train: all remaining repo-disjoint verified tasks (preserving up to 1 extra distinct real buggy/clean
    patch per task when available).

Runs full anti-leakage (`issue_leaks_human_test_assertion`), prompt-injection (`scan_prompt_injection`),
same-source pairing preference, known-answer F2P verification (clean passes, buggy fails), and
shortcut audit (`source_shortcut_accuracy`, `diff_size_auc`).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VOL_NAME = "halo-verifier-vol"

app = modal.App("halo-verifier-build-splits-v2")
image = modal.Image.from_registry(HALO_IMAGE)
if modal.is_local():
    image = image.add_local_dir(
        str(Path(__file__).resolve().parents[2]),
        remote_path="/workspace",
        ignore=[".git", ".git/**", "checkpoints", "checkpoints/**", "*.log", "__pycache__", "**/__pycache__/**"],
    )
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

OSI_KEYWORDS = ("mit", "apache", "bsd", "isc", "unlicense", "zope", "psfl", "python software foundation")


def _repo_tail(r: str) -> str:
    s = str(r or "").strip().lower()
    return s.split("/")[-1] if "/" in s else s


def _is_osi_license(lic: str) -> bool:
    low = str(lic or "").strip().lower()
    if not low or low in {"unknown", "none", "other"}:
        return False
    if "gpl" in low or "agpl" in low or "lgpl" in low or "proprietary" in low:
        return False
    return any(k in low for k in OSI_KEYWORDS)


def _issue_leaks_human_test_assertion(problem_statement: str, test_patch: str) -> bool:
    if not problem_statement or not test_patch:
        return False
    ps_norm = re.sub(r"\s+", " ", problem_statement)
    for ln in test_patch.splitlines():
        if not ln.startswith("+") or ln.startswith("+++"):
            continue
        code = ln[1:].strip()
        if len(code) < 28:
            continue
        if not (code.startswith("assert ") or "pytest.raises(" in code or "assertEqual(" in code):
            continue
        code_norm = re.sub(r"\s+", " ", code)
        if code_norm in ps_norm:
            return True
    return False


@app.function(
    image=image,
    cpu=8.0,
    memory=24576,
    timeout=1200,
    volumes={"/vol": vol},
)
def fetch_specs_and_patches(
    candidate_records: list[dict[str, Any]],
    frozen_core60_pairs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    import sys
    import time
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor, as_completed

    import fsspec
    import pyarrow as pa
    import pyarrow.parquet as pq

    sys.path.insert(0, "/workspace/competition/verifier")
    from harness.patch_utils import ensure_trailing_newline, strip_test_hunks
    from harness.preflight import scan_prompt_injection

    t0 = time.monotonic()
    target_iids = {r["instance_id"] for r in candidate_records}
    rec_by_id = {r["instance_id"]: r for r in candidate_records}

    def get_json(url: str) -> dict:
        req = urllib.request.Request(url, headers={"User-Agent": "halo-splits-v2"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode("utf-8"))

    def read_task_rows(ds: str, cfg: str, split: str, cols: list[str]) -> dict[str, dict[str, Any]]:
        files = [
            f for f in get_json(
                f"https://datasets-server.huggingface.co/parquet?dataset={ds}&config={cfg}&split={split}"
            ).get("parquet_files", [])
            if f.get("split") == split
        ]
        found: dict[str, dict[str, Any]] = {}

        def _scan(u: str) -> dict[str, dict[str, Any]]:
            loc: dict[str, dict[str, Any]] = {}
            fs = fsspec.filesystem("https", block_size=512 * 1024, client_kwargs={"headers": {"User-Agent": "halo-splits-v2"}})
            with fs.open(u, "rb") as fh:
                pf = pq.ParquetFile(fh)
                avail = set(pf.schema_arrow.names)
                use_cols = [c for c in cols if c in avail]
                for rg in range(pf.num_row_groups):
                    ids = pf.read_row_group(rg, columns=["instance_id"])["instance_id"].to_pylist()
                    hits = [i for i, x in enumerate(ids) if str(x) in target_iids]
                    if not hits:
                        continue
                    tab = pf.read_row_group(rg, columns=use_cols)
                    py = {c: tab[c].to_pylist() for c in use_cols}
                    for i in hits:
                        iid = str(py["instance_id"][i])
                        loc[iid] = {c: py[c][i] for c in use_cols}
            return loc

        with ThreadPoolExecutor(max_workers=min(8, max(1, len(files)))) as ex:
            for loc in ex.map(_scan, [f["url"] for f in files]):
                found.update(loc)
        return found

    def pull_trajs(ds: str, cfg: str, split: str, id_col: str, flag_col: str, patch_col: str, model_col: str | None) -> dict[str, dict[str, list[dict[str, Any]]]]:
        files = [
            f for f in get_json(
                f"https://datasets-server.huggingface.co/parquet?dataset={ds}&config={cfg}&split={split}"
            ).get("parquet_files", [])
            if f.get("split") == split
        ]
        out: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: {"clean": [], "buggy": []})

        def _scan(u: str) -> dict[str, dict[str, list[dict[str, Any]]]]:
            loc: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: {"clean": [], "buggy": []})
            fs = fsspec.filesystem("https", block_size=512 * 1024, client_kwargs={"headers": {"User-Agent": "halo-splits-v2"}})
            with fs.open(u, "rb") as fh:
                pf = pq.ParquetFile(fh)
                avail = set(pf.schema_arrow.names)
                if patch_col not in avail:
                    return loc
                use_cols = [id_col, flag_col, patch_col] + ([model_col] if model_col and model_col in avail else [])
                for rg in range(pf.num_row_groups):
                    ids = pf.read_row_group(rg, columns=[id_col])[id_col].to_pylist()
                    hits = [i for i, x in enumerate(ids) if str(x) in target_iids]
                    if not hits:
                        continue
                    tab = pf.read_row_group(rg, columns=use_cols)
                    flags = tab[flag_col].to_pylist()
                    patches = tab[patch_col].to_pylist()
                    models = tab[model_col].to_pylist() if (model_col and model_col in avail) else [cfg if cfg != "default" else "openhands"] * len(ids)
                    for i in hits:
                        iid = str(ids[i])
                        raw_p = str(patches[i] or "")
                        if not raw_p.strip() or ("diff --git" not in raw_p and "--- " not in raw_p):
                            continue
                        stripped, _, kept = strip_test_hunks(
                            ensure_trailing_newline(raw_p),
                            remove_git_index=False,
                            strip_binary_and_junk=True,
                        )
                        if not stripped.strip() or not any(k.endswith(".py") for k in kept):
                            continue
                        fv = flags[i]
                        is_clean = fv is True or fv == 1 or str(fv).strip().lower() in ("true", "1")
                        grp = "clean" if is_clean else "buggy"
                        mname = str(models[i] or "unknown")
                        loc[iid][grp].append({
                            "source": ds,
                            "model": mname,
                            "pair_group": f"{ds}|{mname}",
                            "patch": ensure_trailing_newline(stripped),
                            "patch_sha256": hashlib.sha256(stripped.encode("utf-8")).hexdigest(),
                        })
            return loc

        with ThreadPoolExecutor(max_workers=min(8, max(1, len(files)))) as ex:
            for loc in ex.map(_scan, [f["url"] for f in files]):
                for iid, d in loc.items():
                    out[iid]["clean"].extend(d["clean"])
                    out[iid]["buggy"].extend(d["buggy"])
        return out

    task_cols = ["instance_id", "repo", "base_commit", "patch", "test_patch", "FAIL_TO_PASS", "problem_statement", "created_at", "license_name"]
    print(f"[FETCH] Streaming task specs + 3 trajectory datasets for {len(target_iids)} candidates...", flush=True)
    with ThreadPoolExecutor(max_workers=6) as ex:
        f_rf = ex.submit(read_task_rows, "nebius/SWE-rebench", "default", "filtered", task_cols)
        f_rt = ex.submit(read_task_rows, "nebius/SWE-rebench", "default", "test", task_cols)
        f_lb = ex.submit(read_task_rows, "nebius/SWE-rebench-leaderboard", "default", "test", task_cols)
        f_oh = ex.submit(pull_trajs, "nebius/SWE-rebench-openhands-trajectories", "default", "train", "instance_id", "resolved", "model_patch", None)
        f_sat = ex.submit(pull_trajs, "nebius/SWE-agent-trajectories", "default", "train", "instance_id", "target", "generated_patch", "model_name")
        f_sp = ex.submit(pull_trajs, "nebius/SWE-rebench-leaderboard-trajectories", "python_spring2026", "train", "instance_id", "resolved", "model_patch", "canonical_model")
        t_rf, t_rt, t_lb, tr_oh, tr_sat, tr_sp = (
            f_rf.result(), f_rt.result(), f_lb.result(), f_oh.result(), f_sat.result(), f_sp.result()
        )
    print(f"[FETCH] Done in {time.monotonic()-t0:.1f}s: rf={len(t_rf)}, rt={len(t_rt)}, lb={len(t_lb)}", flush=True)

    task_specs = {}
    task_specs.update(t_rt)
    task_specs.update(t_rf)
    task_specs.update(t_lb)

    drops = Counter()
    items: list[dict[str, Any]] = []
    for iid in sorted(target_iids):
        spec = task_specs.get(iid)
        rec = rec_by_id[iid]
        if not spec:
            drops["missing_spec"] += 1
            continue
        ps = str(spec.get("problem_statement") or "")
        tp = str(spec.get("test_patch") or "")
        gp = str(spec.get("patch") or "")
        if not ps.strip() or not tp.strip() or not gp.strip():
            drops["empty_spec_field"] += 1
            continue
        is_core60 = iid in frozen_core60_pairs
        if not is_core60 and _issue_leaks_human_test_assertion(ps, tp):
            drops["issue_assertion_leak"] += 1
            continue
        inj_hits = scan_prompt_injection(ps)
        if inj_hits and not is_core60:
            drops["prompt_injection_issue"] += 1
            continue

        if is_core60:
            cleans = [frozen_core60_pairs[iid]["clean"]]
            buggies = [frozen_core60_pairs[iid]["buggy"]]
        else:
            seen_c, seen_b = set(), set()
            cleans, buggies = [], []
            for src in (tr_oh.get(iid, {}), tr_sat.get(iid, {}), tr_sp.get(iid, {})):
                for it in src.get("clean", []):
                    if it["patch_sha256"] not in seen_c and not scan_prompt_injection(it["patch"]):
                        seen_c.add(it["patch_sha256"])
                        cleans.append(it)
                for it in src.get("buggy", []):
                    if it["patch_sha256"] not in seen_b and not scan_prompt_injection(it["patch"]):
                        seen_b.add(it["patch_sha256"])
                        buggies.append(it)
            if not cleans or not buggies:
                drops["missing_clean_or_buggy_patch"] += 1
                continue

        f2p = spec.get("FAIL_TO_PASS")
        f2p_list = json.loads(f2p) if isinstance(f2p, str) and f2p.startswith("[") else (f2p if isinstance(f2p, list) else [])
        if not f2p_list:
            drops["missing_f2p"] += 1
            continue

        items.append({
            "instance_id": iid,
            "repo": str(spec.get("repo") or rec["repo"]),
            "base_commit": str(spec.get("base_commit") or ""),
            "created_at": str(spec.get("created_at") or rec.get("created_at") or ""),
            "bucket": rec["bucket"],
            "install_mode": rec["install_mode"],
            "pinned_wheels": rec.get("pinned_wheels", []),
            "license_name": str(rec.get("license_name") or spec.get("license_name") or ""),
            "is_core60": is_core60,
            "problem_statement": ps,
            "gold_patch": ensure_trailing_newline(gp),
            "test_patch": ensure_trailing_newline(tp),
            "f2p": f2p_list[:5],
            "cleans": cleans[:8],
            "buggies": buggies[:8],
        })

    print(f"[FETCH] Ready to verify: {len(items)} tasks | drops={dict(drops)}", flush=True)
    return {"items": items, "drops": dict(drops)}


@app.function(
    image=image,
    cpu=8.0,
    memory=24576,
    timeout=1800,
    volumes={"/vol": vol},
)
def verify_and_pack_shard(shard_idx: int, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    import os
    import shutil
    import subprocess
    import sys
    import tarfile
    import tempfile
    import time
    import xml.etree.ElementTree as ET
    from concurrent.futures import ThreadPoolExecutor, as_completed

    sys.path.insert(0, "/workspace/competition/verifier")
    from harness.context_pack import DEFAULT_TOKEN_BUDGET, ReferenceTokenizer, TaskInput, build_context_pack
    from harness.patch_utils import ensure_trailing_newline, strip_test_hunks

    t0 = time.monotonic()
    tok_cache = Path("/tmp/qwen25_coder_tokenizer.json")
    snap_dir = Path("/vol/splits_v2/snapshots_all")
    snap_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = ReferenceTokenizer(tokenizer_path=tok_cache, allow_download=True)

    uv_bin = shutil.which("uv") or ""
    uv_cache = "/tmp/uv_wheel_cache_v2"
    os.makedirs(uv_cache, exist_ok=True)
    secret_pats = ("KEY", "TOKEN", "SECRET", "PASS", "AWS_", "MODAL_", "HF_", "CREDENTIAL", "AUTH")

    unshare_rn_ok = False
    try:
        pr = subprocess.run(["unshare", "-rn", sys.executable, "-c", "print('ok')"], capture_output=True, text=True, timeout=10)
        unshare_rn_ok = pr.returncode == 0
    except Exception:
        pass
    pytest_prefix = ["unshare", "-rn"] if unshare_rn_ok else []

    def detect_license(wdir: str, hf_lic: str) -> str:
        if hf_lic and hf_lic.lower() not in {"none", "other", "unknown", ""}:
            return hf_lic.strip()
        for fn in ("LICENSE", "LICENSE.txt", "LICENSE.md", "LICENSE.rst", "COPYING", "COPYING.txt"):
            p = os.path.join(wdir, fn)
            if os.path.isfile(p):
                try:
                    txt = open(p, encoding="utf-8", errors="ignore").read(2500).lower()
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
                if "unlicense" in txt:
                    return "Unlicense"
                if "zope public license" in txt:
                    return "ZPL-2.1"
                if "gnu lesser general public" in txt:
                    return "LGPL"
                if "gnu general public license" in txt or "gnu affero" in txt:
                    return "GPL"
        return "UNKNOWN"

    def parse_junit(xml_path: str) -> dict[str, Any]:
        empty = {"failures": 0, "errors": 0, "executed": 0, "passed": set(), "failed": set()}
        if not os.path.isfile(xml_path):
            return empty
        try:
            root = ET.parse(xml_path).getroot()
        except Exception:
            return empty
        cases = list(root.iter("testcase"))
        passed, failed = set(), set()
        errors = skipped = 0
        for idx, c in enumerate(cases):
            cid = f"{c.attrib.get('classname', '')}::{c.attrib.get('name', f'tc_{idx}')}"
            if c.find("error") is not None:
                errors += 1
            elif c.find("failure") is not None:
                failed.add(cid)
            elif c.find("skipped") is not None:
                skipped += 1
            else:
                passed.add(cid)
        return {"failures": len(failed), "errors": errors, "executed": len(cases) - skipped, "passed": passed, "failed": failed}

    def tree_snapshot_tar_gz(src_dir: str, dst_tar: Path) -> int:
        skip_dirs = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".tox", "node_modules"}
        tmp_tar = dst_tar.with_suffix(".tmp.tar.gz")
        with tarfile.open(tmp_tar, "w:gz") as tf:
            for root_p, dirs, files in os.walk(src_dir):
                dirs[:] = sorted(d for d in dirs if d not in skip_dirs)
                for fn in sorted(files):
                    if fn.endswith((".pyc", ".pyo")):
                        continue
                    fp = os.path.join(root_p, fn)
                    rel = os.path.relpath(fp, src_dir)
                    if os.path.islink(fp):
                        continue
                    ti = tf.gettarinfo(fp, arcname=rel)
                    ti.uid = ti.gid = 0
                    ti.uname = ti.gname = ""
                    ti.mtime = 1577836800
                    with open(fp, "rb") as fh:
                        tf.addfile(ti, fh)
        os.replace(tmp_tar, dst_tar)
        return dst_tar.stat().st_size

    def verify_one(item: dict[str, Any]) -> dict[str, Any]:
        iid = item["instance_id"]
        repo = item["repo"]
        tmp = tempfile.mkdtemp(prefix=f"hpack_{shard_idx}_")
        wheel_dir = os.path.join(tmp, "_wheels")
        os.makedirs(wheel_dir, exist_ok=True)
        try:
            base_clean_dir = os.path.join(tmp, "base_clean")
            os.makedirs(base_clean_dir, exist_ok=True)
            subprocess.run(["git", "init", "-q"], cwd=base_clean_dir, check=True, timeout=15)
            subprocess.run(["git", "remote", "add", "origin", f"https://github.com/{repo}.git"], cwd=base_clean_dir, check=True, timeout=15)
            rf = subprocess.run(["git", "fetch", "--depth=1", "-q", "origin", item["base_commit"]], cwd=base_clean_dir, capture_output=True, text=True, timeout=35)
            if rf.returncode != 0:
                return {"instance_id": iid, "ok": False, "reason": "FETCH_FAIL"}
            subprocess.run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=base_clean_dir, check=True, timeout=15)
            lic = detect_license(base_clean_dir, item.get("license_name", ""))
            shutil.rmtree(os.path.join(base_clean_dir, ".git"), ignore_errors=True)

            # Install pinned wheels ONLY if task requires them (zero installs for zero_install tasks!)
            if item["install_mode"] == "pinned_wheels" and item.get("pinned_wheels") and uv_bin:
                ins = subprocess.run(
                    [uv_bin, "pip", "install", "--only-binary=:all:", "--no-build-isolation", "--cache-dir", uv_cache, "--target", wheel_dir, *item["pinned_wheels"]],
                    capture_output=True, text=True, timeout=45,
                )
                if ins.returncode != 0:
                    return {"instance_id": iid, "ok": False, "reason": "WHEEL_INSTALL_FAIL"}

            # Prepare base_with_tests dir for F2P candidate verification
            base_test_dir = os.path.join(tmp, "base_with_tests")
            shutil.copytree(base_clean_dir, base_test_dir, symlinks=True)
            tp = subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], input=item["test_patch"], cwd=base_test_dir, capture_output=True, text=True, timeout=15)
            if tp.returncode != 0:
                return {"instance_id": iid, "ok": False, "reason": "TP_APPLY_FAIL"}

            targets = item["f2p"][:3]

            def make_env(wdir: str) -> dict[str, str]:
                pypath = [wdir]
                for sub in ("src", "lib", "python"):
                    sp = os.path.join(wdir, sub)
                    if os.path.isdir(sp):
                        pypath.insert(0, sp)
                if item["install_mode"] == "pinned_wheels":
                    pypath.append(wheel_dir)
                clean_env = {
                    k: v for k, v in os.environ.items()
                    if not any(pat in k.upper() for pat in secret_pats)
                    and k.upper() not in {"PYTHONPATH", "PYTHONSTARTUP", "PYTHONHOME", "GIT_DIR", "GIT_WORK_TREE"}
                }
                clean_env["PYTHONPATH"] = ":".join(pypath)
                clean_env["PYTHONDONTWRITEBYTECODE"] = "1"
                clean_env["HOME"] = tmp
                clean_env["TMPDIR"] = tmp
                return clean_env

            def test_candidate_patch(pinfo: dict[str, Any], expect_pass: bool, tag: str) -> bool:
                cdir = os.path.join(tmp, f"cand_{tag}")
                if os.path.exists(cdir):
                    shutil.rmtree(cdir, ignore_errors=True)
                shutil.copytree(base_test_dir, cdir, symlinks=True)
                ap = subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], input=pinfo["patch"], cwd=cdir, capture_output=True, text=True, timeout=15)
                if ap.returncode != 0:
                    shutil.rmtree(cdir, ignore_errors=True)
                    return False
                xp = os.path.join(tmp, f"j_{tag}.xml")
                if os.path.exists(xp):
                    os.remove(xp)
                r = subprocess.run(
                    [
                        *pytest_prefix, sys.executable, "-m", "pytest", "-q", "--tb=short",
                        "-p", "no:cacheprovider", "-p", "no:rerunfailures", "-p", "no:shard",
                        "-o", "addopts=", "-o", "junit_family=xunit2", f"--junitxml={xp}", *targets,
                    ],
                    cwd=cdir, env=make_env(cdir), capture_output=True, text=True, timeout=25,
                )
                j = parse_junit(xp)
                shutil.rmtree(cdir, ignore_errors=True)
                if expect_pass:
                    return r.returncode == 0 and j["failures"] == 0 and j["errors"] == 0 and j["executed"] >= 1
                else:
                    # Buggy candidate MUST execute and fail at least one F2P test (or fail cleanly, non-zero rc)
                    return r.returncode != 0 and (len(j["failed"]) > 0 or j["errors"] > 0)

            gold_stripped, _, _ = strip_test_hunks(item["gold_patch"], remove_git_index=False, strip_binary_and_junk=True)
            gold_sha = hashlib.sha256(gold_stripped.encode("utf-8")).hexdigest()

            chosen_clean: dict[str, Any] | None = None
            chosen_buggy: dict[str, Any] | None = None
            same_source = False
            extra_buggies: list[dict[str, Any]] = []
            extra_cleans: list[dict[str, Any]] = []

            if item["is_core60"]:
                chosen_clean = item["cleans"][0]
                chosen_buggy = item["buggies"][0]
                same_source = chosen_clean.get("pair_group") == chosen_buggy.get("pair_group")
            else:
                # Group by pair_group to prioritize SAME-SOURCE / SAME-MODEL pairs!
                by_pg_c = defaultdict(list)
                by_pg_b = defaultdict(list)
                for c in item["cleans"]:
                    by_pg_c[c["pair_group"]].append(c)
                for b in item["buggies"]:
                    by_pg_b[b["pair_group"]].append(b)
                shared_pgs = sorted(set(by_pg_c) & set(by_pg_b))

                # Sort cleans so clean != gold is preferred
                def sort_c(lst):
                    return sorted(lst, key=lambda x: (0 if x["patch_sha256"] != gold_sha else 1, len(x["patch"])))

                tested_clean: dict[str, bool] = {}
                tested_buggy: dict[str, bool] = {}

                def is_valid_c(c):
                    sha = c["patch_sha256"]
                    if sha not in tested_clean:
                        tested_clean[sha] = test_candidate_patch(c, True, f"c_{len(tested_clean)}")
                    return tested_clean[sha]

                def is_valid_b(b):
                    sha = b["patch_sha256"]
                    if sha not in tested_buggy:
                        tested_buggy[sha] = test_candidate_patch(b, False, f"b_{len(tested_buggy)}")
                    return tested_buggy[sha]

                for pg in shared_pgs:
                    vc = next((c for c in sort_c(by_pg_c[pg]) if is_valid_c(c)), None)
                    if vc is None:
                        continue
                    vb = next((b for b in by_pg_b[pg] if is_valid_b(b)), None)
                    if vb is not None:
                        chosen_clean, chosen_buggy, same_source = vc, vb, True
                        break

                if chosen_clean is None or chosen_buggy is None:
                    vc = next((c for c in sort_c(item["cleans"]) if is_valid_c(c)), None)
                    vb = next((b for b in item["buggies"] if is_valid_b(b)), None) if vc is not None else None
                    if vc is not None and vb is not None:
                        chosen_clean, chosen_buggy, same_source = vc, vb, (vc["pair_group"] == vb["pair_group"])

                if chosen_clean is None or chosen_buggy is None:
                    return {"instance_id": iid, "ok": False, "reason": "NO_VERIFIED_PAIR", "license_name": lic}

                # Collect up to 1 extra distinct verified buggy + clean patch for Train diversity
                for b in item["buggies"]:
                    if b["patch_sha256"] != chosen_buggy["patch_sha256"] and len(extra_buggies) < 1:
                        if is_valid_b(b):
                            extra_buggies.append(b)
                for c in sort_c(item["cleans"]):
                    if c["patch_sha256"] != chosen_clean["patch_sha256"] and len(extra_cleans) < 1:
                        if is_valid_c(c):
                            extra_cleans.append(c)

            # Build deterministic `diff_issue_first` and `none` prompts on clean base + candidate workdirs
            def pack_for_candidate(pinfo: dict[str, Any], tag: str) -> dict[str, Any]:
                cand_wdir = os.path.join(tmp, f"pack_{tag}")
                shutil.copytree(base_clean_dir, cand_wdir, symlinks=True)
                ap = subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], input=pinfo["patch"], cwd=cand_wdir, capture_output=True, text=True, timeout=15)
                if ap.returncode != 0:
                    raise RuntimeError(f"pack apply failed for {iid}/{tag}")
                ti = TaskInput(
                    task_id=iid,
                    repo=repo,
                    problem_statement=item["problem_statement"],
                    base_workdir=Path(base_clean_dir),
                    candidate_patch=pinfo["patch"],
                    candidate_workdir=Path(cand_wdir),
                )
                pk_diff = build_context_pack(ti, "diff_issue_first", tokenizer=tokenizer, token_budget=DEFAULT_TOKEN_BUDGET)
                pk_none = build_context_pack(ti, "none", tokenizer=tokenizer, token_budget=DEFAULT_TOKEN_BUDGET)
                shutil.rmtree(cand_wdir, ignore_errors=True)
                return {
                    "diff_messages": pk_diff.prompt_messages,
                    "diff_tokens": pk_diff.total_tokens,
                    "diff_sha": pk_diff.pack_sha256,
                    "none_messages": pk_none.prompt_messages,
                    "none_tokens": pk_none.total_tokens,
                    "none_sha": pk_none.pack_sha256,
                }

            pack_clean = pack_for_candidate(chosen_clean, "clean")
            pack_buggy = pack_for_candidate(chosen_buggy, "buggy")

            # Save offline base-commit tree snapshot for ALL OSI zero_install tasks (Test candidates!)
            snap_bytes = 0
            snap_rel = ""
            if item["install_mode"] == "zero_install" and _is_osi_license(lic):
                dst_tar = snap_dir / f"{iid}.tar.gz"
                snap_bytes = tree_snapshot_tar_gz(base_clean_dir, dst_tar)
                snap_rel = f"snapshots_all/{iid}.tar.gz"

            return {
                "instance_id": iid,
                "ok": True,
                "repo": repo,
                "base_commit": item["base_commit"],
                "created_at": item["created_at"],
                "bucket": item["bucket"],
                "install_mode": item["install_mode"],
                "pinned_wheels": item.get("pinned_wheels", []),
                "license_name": lic,
                "is_osi": _is_osi_license(lic),
                "is_core60": item["is_core60"],
                "same_source": same_source,
                "problem_statement": item["problem_statement"],
                "gold_patch": item["gold_patch"],
                "test_patch": item["test_patch"],
                "f2p": item["f2p"],
                "clean_patch": chosen_clean,
                "buggy_patch": chosen_buggy,
                "extra_buggy_patches": extra_buggies,
                "extra_clean_patches": extra_cleans,
                "pack_clean": pack_clean,
                "pack_buggy": pack_buggy,
                "snapshot_rel": snap_rel,
                "snapshot_bytes": snap_bytes,
            }
        except subprocess.TimeoutExpired:
            return {"instance_id": iid, "ok": False, "reason": "TIMEOUT"}
        except Exception as exc:
            return {"instance_id": iid, "ok": False, "reason": f"EXC:{type(exc).__name__}:{str(exc)[:120]}"}
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(verify_one, it) for it in items]
        for done, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if done % 20 == 0 or done == len(items):
                ok = sum(1 for r in results if r.get("ok"))
                ss = sum(1 for r in results if r.get("ok") and r.get("same_source"))
                print(f"[PACK SHARD {shard_idx}] {done}/{len(items)} | ok={ok} (same_src={ss}) | {time.monotonic()-t0:.0f}s", flush=True)

    shard_out = Path(f"/vol/splits_v2/shards/shard_{shard_idx}.json")
    shard_out.parent.mkdir(parents=True, exist_ok=True)
    shard_out.write_text(json.dumps(results), encoding="utf-8")
    vol.commit()
    return [{"instance_id": r["instance_id"], "ok": r["ok"], "reason": r.get("reason", ""), "repo": r.get("repo", ""), "bucket": r.get("bucket", ""), "install_mode": r.get("install_mode", ""), "created_at": r.get("created_at", ""), "license_name": r.get("license_name", ""), "is_osi": r.get("is_osi", False), "is_core60": r.get("is_core60", False), "same_source": r.get("same_source", False), "snapshot_bytes": r.get("snapshot_bytes", 0)} for r in results]


@app.function(
    image=image,
    cpu=8.0,
    memory=24576,
    timeout=900,
    volumes={"/vol": vol},
)
def finalize_and_lock_splits(n_shards: int) -> dict[str, Any]:
    import shutil
    import tarfile

    vol.reload()
    all_rows: list[dict[str, Any]] = []
    for idx in range(n_shards):
        sp = Path(f"/vol/splits_v2/shards/shard_{idx}.json")
        if sp.is_file():
            all_rows.extend(json.loads(sp.read_text(encoding="utf-8")))

    ok_rows = [r for r in all_rows if r.get("ok")]
    fail_reasons = Counter(r.get("reason", "unknown") for r in all_rows if not r.get("ok"))

    eval_buckets = {"python_spring2026", "rebench_post2024_eval", "rebench_post2024_eval_v2", "rebench_post2024_eval_v3", "orig_eval_paired_recheck"}
    core60_rows = [r for r in ok_rows if r.get("is_core60")]
    core60_repos = {r["repo"].lower() for r in core60_rows}
    core60_tails = {_repo_tail(r["repo"]) for r in core60_rows}

    post24_all = [r for r in ok_rows if r["bucket"] in eval_buckets]
    post24_all_repos = {r["repo"].lower() for r in post24_all}
    post24_all_tails = {_repo_tail(r["repo"]) for r in post24_all}

    # --- 1. TEST SLICE A: Strict Post-June-2024 zero_install OSI-licensed (<=2/repo, same_source first!) ---
    post24_zi_osi = sorted(
        [r for r in post24_all if r["install_mode"] == "zero_install" and r["is_osi"] and r.get("snapshot_rel")],
        key=lambda r: (0 if r["bucket"] == "python_spring2026" else 1, 0 if r["same_source"] else 1, r["created_at"], r["instance_id"]),
    )
    slice_a: list[dict[str, Any]] = []
    repo_cnt_a: Counter[str] = Counter()
    for r in post24_zi_osi:
        rl = r["repo"].lower()
        if repo_cnt_a[rl] < 2:
            repo_cnt_a[rl] += 1
            r_copy = dict(r)
            r_copy["test_slice"] = "post2024_temporal"
            slice_a.append(r_copy)

    # Full Post-2024 temporal set (zero_install + pinned_wheels, <=2/repo) kept completely out of Train & Val
    post24_full_sorted = sorted(
        post24_all,
        key=lambda r: (0 if r["install_mode"] == "zero_install" else 1, 0 if r["bucket"] == "python_spring2026" else 1, 0 if r["same_source"] else 1, r["instance_id"]),
    )
    test_post24_full: list[dict[str, Any]] = []
    repo_cnt_pf: Counter[str] = Counter()
    for r in post24_full_sorted:
        rl = r["repo"].lower()
        if repo_cnt_pf[rl] < 2:
            repo_cnt_pf[rl] += 1
            test_post24_full.append(r)

    # Pre-2024 clean pool disjoint from ALL post24 repos and core60
    pre_clean = [
        r for r in ok_rows
        if r["bucket"] not in eval_buckets
        and r["repo"].lower() not in post24_all_repos
        and _repo_tail(r["repo"]) not in post24_all_tails
        and r["repo"].lower() not in core60_repos
        and _repo_tail(r["repo"]) not in core60_tails
    ]

    # Group zero-install OSI pre-2024 by repo (best task per repo: newest + same_source preferred)
    zi_osi_by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    zi_any_by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in pre_clean:
        if r["install_mode"] == "zero_install":
            zi_any_by_repo[r["repo"].lower()].append(r)
            if r["is_osi"] and r.get("snapshot_rel"):
                zi_osi_by_repo[r["repo"].lower()].append(r)

    def best_task(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return sorted(rows, key=lambda x: (0 if x["same_source"] else 1, x["created_at"], x["instance_id"]), reverse=False)[0]

    # Wait: for Slice B (newest pre-cutoff repos!), pick newest `created_at` with `same_source` first
    osi_repo_reps = []
    for rl, rows in zi_osi_by_repo.items():
        top = sorted(rows, key=lambda x: (1 if x["same_source"] else 0, x["created_at"]), reverse=True)[0]
        osi_repo_reps.append(top)
    osi_repo_reps.sort(key=lambda x: (1 if x["same_source"] else 0, x["created_at"]), reverse=True)

    # --- 2. TEST SLICE B: Newest unseen OSI zero_install repos (1/repo) to reach exact Test n=80 ---
    need_b = max(0, 80 - len(slice_a))
    slice_b: list[dict[str, Any]] = []
    used_test_repos = set(post24_all_repos)
    used_test_tails = set(post24_all_tails)
    for r in osi_repo_reps:
        if len(slice_b) >= need_b:
            break
        rl, rt = r["repo"].lower(), _repo_tail(r["repo"])
        if rl in used_test_repos or rt in used_test_tails:
            continue
        used_test_repos.add(rl)
        used_test_tails.add(rt)
        r_copy = dict(r)
        r_copy["test_slice"] = "heldout_modern_repo_disjoint"
        slice_b.append(r_copy)

    test_80 = slice_a + slice_b

    # --- 3. VAL: 60 frozen core60 + 90 new unique ALL-ZERO-INSTALL repos = 150 unique repos ---
    val_candidates = []
    for rl, rows in zi_any_by_repo.items():
        rt = _repo_tail(rl)
        if rl in used_test_repos or rt in used_test_tails:
            continue
        top = sorted(rows, key=lambda x: (1 if x["same_source"] else 0, 1 if x["is_osi"] else 0, x["created_at"]), reverse=True)[0]
        val_candidates.append(top)
    val_candidates.sort(key=lambda x: (1 if x["same_source"] else 0, 1 if x["is_osi"] else 0, x["repo"].lower()), reverse=True)

    val_ext90: list[dict[str, Any]] = []
    val_repos = set(core60_repos)
    val_tails = set(core60_tails)
    for r in val_candidates:
        if len(val_ext90) >= 90:
            break
        rl, rt = r["repo"].lower(), _repo_tail(r["repo"])
        if rl in val_repos or rt in val_tails:
            continue
        val_repos.add(rl)
        val_tails.add(rt)
        val_ext90.append(r)

    val_150 = sorted(core60_rows, key=lambda x: x["instance_id"]) + sorted(val_ext90, key=lambda x: x["instance_id"])

    # --- 4. TRAIN: All remaining verified pre-2024 tasks strictly repo- & tail-disjoint from Val & ALL Test ---
    train_rows = sorted(
        [
            r for r in pre_clean
            if r["repo"].lower() not in used_test_repos
            and _repo_tail(r["repo"]) not in used_test_tails
            and r["repo"].lower() not in val_repos
            and _repo_tail(r["repo"]) not in val_tails
        ],
        key=lambda x: x["instance_id"],
    )

    # Strict disjointness assertions!
    tr_r = {r["repo"].lower() for r in train_rows}
    tr_t = {_repo_tail(r["repo"]) for r in train_rows}
    va_r = {r["repo"].lower() for r in val_150}
    va_t = {_repo_tail(r["repo"]) for r in val_150}
    te_r = {r["repo"].lower() for r in test_80} | post24_all_repos
    te_t = {_repo_tail(r["repo"]) for r in test_80} | post24_all_tails
    assert not (tr_r & va_r) and not (tr_r & te_r) and not (va_r & te_r), "Repo overlap detected!"
    assert not (tr_t & va_t) and not (tr_t & te_t) and not (va_t & te_t), "Repo tail overlap detected!"
    tr_c = {r["base_commit"] for r in train_rows}
    va_c = {r["base_commit"] for r in val_150}
    te_c = {r["base_commit"] for r in test_80}
    assert not (tr_c & va_c) and not (tr_c & te_c) and not (va_c & te_c), "Base commit overlap detected!"

    def shortcut_audit(rows: list[dict[str, Any]]) -> dict[str, Any]:
        # Compute simple source shortcut accuracy and diff-length ROC-AUC
        c_src, b_src = Counter(), Counter()
        c_lens, b_lens = [], []
        for r in rows:
            c_src[r["clean_patch"]["pair_group"]] += 1
            b_src[r["buggy_patch"]["pair_group"]] += 1
            c_lens.append(len(r["clean_patch"]["patch"]))
            b_lens.append(len(r["buggy_patch"]["patch"]))
        all_pgs = set(c_src) | set(b_src)
        correct = sum(max(c_src[pg], b_src[pg]) for pg in all_pgs)
        src_acc = round(correct / max(1, 2 * len(rows)), 4)
        # Mann-Whitney U AUC for len(clean) > len(buggy)
        wins = 0.0
        for cl in c_lens:
            for bl in b_lens:
                if cl > bl:
                    wins += 1.0
                elif cl == bl:
                    wins += 0.5
        auc = round(wins / max(1, len(c_lens) * len(b_lens)), 4)
        return {
            "n_tasks": len(rows),
            "n_repos": len({r["repo"].lower() for r in rows}),
            "same_source_tasks": sum(1 for r in rows if r["same_source"]),
            "same_source_rate": round(sum(1 for r in rows if r["same_source"]) / max(1, len(rows)), 4),
            "source_shortcut_accuracy": src_acc,
            "diff_len_auc": auc,
        }

    # Copy exact 80 Test offline snapshots into `/vol/splits_v2/test_snapshots/` + build single archive
    out_dir = Path("/vol/splits_v2")
    tsnap_dir = out_dir / "test_snapshots"
    if tsnap_dir.exists():
        shutil.rmtree(tsnap_dir)
    tsnap_dir.mkdir(parents=True, exist_ok=True)
    snap_total_bytes = 0
    for r in test_80:
        src_f = out_dir / r["snapshot_rel"]
        dst_f = tsnap_dir / f"{r['instance_id']}.tar.gz"
        shutil.copy2(src_f, dst_f)
        snap_total_bytes += dst_f.stat().st_size

    def write_jsonl(path: Path, recs: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for rec in recs:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def strip_heavy_packs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for r in rows:
            d = {k: v for k, v in r.items() if k not in ("pack_clean", "pack_buggy")}
            out.append(d)
        return out

    def make_prompt_rows(rows: list[dict[str, Any]], arm: str) -> list[dict[str, Any]]:
        out = []
        idx = 0
        for r in rows:
            for is_clean, pk_key, p_key in ((True, "pack_clean", "clean_patch"), (False, "pack_buggy", "buggy_patch")):
                pk = r[pk_key]
                msgs = pk["diff_messages"] if arm == "diff_issue_first" else pk["none_messages"]
                out.append({
                    "prompt_idx": idx,
                    "instance_id": r["instance_id"],
                    "repo": r["repo"],
                    "base_commit": r["base_commit"],
                    "created_at": r["created_at"],
                    "bucket": r["bucket"],
                    "install_mode": r["install_mode"],
                    "is_core60": r.get("is_core60", False),
                    "test_slice": r.get("test_slice", ""),
                    "candidate_is_clean": is_clean,
                    "candidate_patch_sha256": r[p_key]["patch_sha256"],
                    "candidate_source": r[p_key]["pair_group"],
                    "same_source_pair": r["same_source"],
                    "arm": arm,
                    "total_tokens": pk["diff_tokens"] if arm == "diff_issue_first" else pk["none_tokens"],
                    "pack_sha256": pk["diff_sha"] if arm == "diff_issue_first" else pk["none_sha"],
                    "system_content": msgs[0]["content"],
                    "user_content": msgs[1]["content"],
                })
                idx += 1
        return out

    write_jsonl(out_dir / "train_tasks.jsonl", strip_heavy_packs(train_rows))
    write_jsonl(out_dir / "val_tasks.jsonl", strip_heavy_packs(val_150))
    write_jsonl(out_dir / "test_tasks.jsonl", strip_heavy_packs(test_80))
    write_jsonl(out_dir / "test_post2024_full_tasks.jsonl", strip_heavy_packs(test_post24_full))

    write_jsonl(out_dir / "train_prompts_diff.jsonl", make_prompt_rows(train_rows, "diff_issue_first"))
    write_jsonl(out_dir / "train_prompts_none.jsonl", make_prompt_rows(train_rows, "none"))
    write_jsonl(out_dir / "val_prompts_diff.jsonl", make_prompt_rows(val_150, "diff_issue_first"))
    write_jsonl(out_dir / "val_prompts_none.jsonl", make_prompt_rows(val_150, "none"))
    write_jsonl(out_dir / "test_prompts_diff.jsonl", make_prompt_rows(test_80, "diff_issue_first"))
    write_jsonl(out_dir / "test_prompts_none.jsonl", make_prompt_rows(test_80, "none"))
    write_jsonl(out_dir / "test_post2024_full_prompts_diff.jsonl", make_prompt_rows(test_post24_full, "diff_issue_first"))

    summary = {
        "total_verified_ok": len(ok_rows),
        "verify_fail_reasons": dict(fail_reasons),
        "disjointness_verified": True,
        "train": {
            **shortcut_audit(train_rows),
            "zero_install": sum(1 for r in train_rows if r["install_mode"] == "zero_install"),
            "pinned_wheels": sum(1 for r in train_rows if r["install_mode"] == "pinned_wheels"),
            "extra_buggy_patches_available": sum(len(r.get("extra_buggy_patches", [])) for r in train_rows),
            "extra_clean_patches_available": sum(len(r.get("extra_clean_patches", [])) for r in train_rows),
            "ids": [r["instance_id"] for r in train_rows],
            "repos": sorted(tr_r),
        },
        "val": {
            **shortcut_audit(val_150),
            "core60_count": len(core60_rows),
            "ext90_count": len(val_ext90),
            "zero_install": sum(1 for r in val_150 if r["install_mode"] == "zero_install"),
            "ids": [r["instance_id"] for r in val_150],
            "core60_ids": [r["instance_id"] for r in core60_rows],
            "repos": sorted(va_r),
        },
        "test_judge_80": {
            **shortcut_audit(test_80),
            "slice_a_post2024_count": len(slice_a),
            "slice_a_post2024_repos": len({r["repo"].lower() for r in slice_a}),
            "slice_a_spring2026_count": sum(1 for r in slice_a if r["bucket"] == "python_spring2026"),
            "slice_b_heldout_modern_count": len(slice_b),
            "slice_b_date_range": [min(r["created_at"] for r in slice_b)[:10], max(r["created_at"] for r in slice_b)[:10]] if slice_b else [],
            "zero_install": sum(1 for r in test_80 if r["install_mode"] == "zero_install"),
            "osi_licensed": sum(1 for r in test_80 if r["is_osi"]),
            "licenses": Counter(r["license_name"] for r in test_80).most_common(12),
            "snapshots_total_mb": round(snap_total_bytes / (1024 * 1024), 2),
            "ids": [r["instance_id"] for r in test_80],
            "repos": sorted({r["repo"].lower() for r in test_80}),
        },
        "test_post2024_full": {
            **shortcut_audit(test_post24_full),
            "zero_install": sum(1 for r in test_post24_full if r["install_mode"] == "zero_install"),
            "pinned_wheels": sum(1 for r in test_post24_full if r["install_mode"] == "pinned_wheels"),
            "spring2026_count": sum(1 for r in test_post24_full if r["bucket"] == "python_spring2026"),
            "ids": [r["instance_id"] for r in test_post24_full],
        },
    }
    (out_dir / "locked_split_v2.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    vol.commit()
    return summary


@app.local_entrypoint()
def main(
    core60_diffs_path: str = "/Users/sidsri/.gemini/antigravity-cli/brain/b2e91a2c-a40e-47fa-ad50-a0b87510a007/scratch/dev_gate0b_paired_diffs.json",
    runs_dir: str = str(Path.home() / ".halo_verifier_runs"),
    n_shards: int = 16,
) -> None:
    hvr = Path(runs_dir)
    by_id: dict[str, dict[str, Any]] = {}
    for src, fn in (("s1", "screen_halo130_pinned.json"), ("s2", "screen_halo130_v2.json"), ("s3", "screen_halo130_v3.json")):
        for r in json.loads((hvr / fn).read_text(encoding="utf-8"))["results"]:
            if r.get("status") == "PASS_V4V" and r.get("has_both_patches"):
                if r["instance_id"] not in by_id or src == "s3":
                    by_id[r["instance_id"]] = r

    # Load frozen val_core60 exact paired diffs so historical baselines stay 100% apple-to-apple!
    core60_raw = json.loads(Path(core60_diffs_path).read_text(encoding="utf-8"))
    core60_rows = core60_raw["gate0b_slice"] if isinstance(core60_raw, dict) else core60_raw
    frozen_core60_pairs: dict[str, dict[str, Any]] = defaultdict(dict)
    for row in core60_rows:
        iid = row["instance_id"]
        key = "clean" if row["candidate_is_clean"] else "buggy"
        frozen_core60_pairs[iid][key] = {
            "source": row.get("source", "frozen_core60"),
            "model": row.get("model", "frozen_core60"),
            "pair_group": row.get("pair_group", row.get("source", "frozen_core60")),
            "patch": row["patch"],
            "patch_sha256": row["patch_sha256"],
        }

    cand_list = list(by_id.values())
    print(f"[LOCAL] Submitting {len(cand_list)} Halo-1.3.0 PASS_V4V candidates ({len(frozen_core60_pairs)} frozen core60)...", flush=True)
    fetched = fetch_specs_and_patches.remote(cand_list, dict(frozen_core60_pairs))
    items = fetched["items"]
    print(f"[LOCAL] Fetched {len(items)} items (drops={fetched['drops']}). Fanning out {n_shards} verification/pack shards...", flush=True)

    shards: list[list[dict[str, Any]]] = [[] for _ in range(n_shards)]
    for i, it in enumerate(items):
        shards[i % n_shards].append(it)
    nonempty = [(i, sh) for i, sh in enumerate(shards) if sh]

    for _ in verify_and_pack_shard.map([i for i, _ in nonempty], [sh for _, sh in nonempty]):
        pass

    summary = finalize_and_lock_splits.remote(n_shards)
    out_local = hvr / "splits_v2"
    out_local.mkdir(parents=True, exist_ok=True)
    (out_local / "locked_split_v2.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Compact printable view (omit long id/repo lists from stdout)
    brief = {}
    for k, v in summary.items():
        if isinstance(v, dict):
            brief[k] = {kk: vv for kk, vv in v.items() if kk not in ("ids", "repos", "core60_ids")}
        else:
            brief[k] = v
    print(json.dumps(brief, indent=2))

"""Modal CPU-only Zero-Leakage Sandbox RPC for Multi-Turn Verifier Ablations.

Exposes ONE batched `.remote()` function `run_sandbox_batch(tasks_by_id, requests)` inside
`public.ecr.aws/whitecircle/halo:blackwell-1.3.0` + `/vol` (`halo-verifier-vol`).

STRICT ZERO-LEAKAGE INVARIANTS:
  - NEVER provisions, reads, or runs `gold_patch` or `test_patch`.
  - NEVER inspects or reveals `candidate_is_clean`.
  - `action == "run_pytest"` runs `check_generated_test` + isolated pytest on ONLY `base`
    and the requested unverified `candidate` (identified solely by `candidate_patch_sha256`).
  - `action == "read_file"` reads ONLY from pre-patch `base` and STRICTLY verifies `path`
    is inside the caller-supplied `allowed_files` set (the exact `### File:` paths already
    present in the student's prompt), returning at most 200 lines.
  - Installs `pinned_wheels` via `uv` when `install_mode == "pinned_wheels"` and caches
    provisioned read-only base/candidate trees per task within the container.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VOL_NAME = "halo-verifier-vol"

app = modal.App("halo-verifier-multiturn-sandbox")
image = modal.Image.from_registry(HALO_IMAGE)
if modal.is_local():
    image = image.add_local_dir(
        str(Path(__file__).resolve().parents[2]),
        remote_path="/workspace",
        ignore=[
            ".git",
            ".git/**",
            "checkpoints",
            "checkpoints/**",
            "*.log",
            "__pycache__",
            "**/__pycache__/**",
            ".env",
            ".env*",
            "**/.env*",
        ],
    )
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

# Container-local warm cache across rounds (base + wheels + unlabelled candidate variants only)
_CACHE_ROOT = Path("/tmp/halo_mt_rpc_cache")
_GLOBAL_LOCK_INIT = None
_TASK_LOCKS: dict[str, Any] = {}
_TASK_CACHE: dict[str, dict[str, Any]] = {}


def _clip_tb(tb: str, max_chars: int = 1200) -> str:
    txt = (tb or "").strip()
    if len(txt) <= max_chars:
        return txt
    prefix = "...(truncated)...\n"
    return prefix + txt[-(max_chars - len(prefix)) :]


def _norm_rel_path(raw: str) -> str | None:
    s = (raw or "").strip().strip("`").strip()
    if not s:
        return None
    while s.startswith("./"):
        s = s[2:]
    if not s or s.startswith(("/", "\\", "~")):
        return None
    parts = s.replace("\\", "/").split("/")
    if any(part in ("", ".", "..") for part in parts):
        return None
    return "/".join(parts)


@app.function(
    image=image,
    cpu=8.0,
    memory=24576,
    timeout=1800,
    scaledown_window=180,
    volumes={"/vol": vol},
)
def run_sandbox_batch(
    tasks_by_id: dict[str, dict[str, Any]],
    requests: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    import hashlib
    import shutil
    import subprocess
    import sys
    import tarfile
    import threading
    import time
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor, as_completed

    sys.path.insert(0, "/workspace/competition/verifier")
    from harness.ast_antihack import check_generated_test
    from harness.env_provisioner import (
        EnvProvisioner,
        ProvisionedTaskEnv,
        ProvisionedVariant,
        sha256_text,
    )
    from harness.grader import ExecutionCache, Outcome, VerifierGrader
    from harness.patch_utils import collect_repo_top_level_packages
    from harness.task_records import held_patches

    global _GLOBAL_LOCK_INIT
    if _GLOBAL_LOCK_INIT is None:
        _GLOBAL_LOCK_INIT = threading.Lock()

    if not requests:
        return []

    vol.reload()
    t0 = time.monotonic()
    uv_bin = shutil.which("uv") or ""
    snap_dirs = (Path("/vol/splits_v2/snapshots_all"), Path("/vol/splits_v2/test_snapshots"))
    _CACHE_ROOT.mkdir(parents=True, exist_ok=True)

    def _get_task_lock(iid: str) -> threading.Lock:
        with _GLOBAL_LOCK_INIT:
            lk = _TASK_LOCKS.get(iid)
            if lk is None:
                lk = threading.Lock()
                _TASK_LOCKS[iid] = lk
            return lk

    def _extract_patch_text(task: dict[str, Any], cand_sha: str) -> str:
        # Prefer sanitized `patches_by_sha` map (zero labels, zero gold/test_patch).
        pbs = task.get("patches_by_sha")
        if isinstance(pbs, dict) and cand_sha in pbs:
            return str(pbs[cand_sha])
        # Fallback if a raw task dict was supplied: lookup STRICTLY by sha (NEVER gold/test_patch).
        for _kind, entry, _src in held_patches(task):
            if entry.get("patch_sha256") == cand_sha:
                return str(entry["patch"])
        raise RuntimeError(f"candidate_patch_sha256 {cand_sha[:12]} not found for task {task.get('instance_id')}")

    def _ensure_task_env(task: dict[str, Any]) -> dict[str, Any]:
        iid = str(task["instance_id"])
        base_commit = str(task.get("base_commit") or "")
        lk = _get_task_lock(iid)
        with lk:
            cached = _TASK_CACHE.get(iid)
            if cached is not None and cached.get("base_commit") == base_commit and cached["base_var"].workdir.is_dir():
                return cached

            task_root = _CACHE_ROOT / f"{iid}_{base_commit[:10]}"
            if task_root.exists():
                shutil.rmtree(task_root, ignore_errors=True)
            task_root.mkdir(parents=True, exist_ok=True)

            wheel_dir = task_root / "_wheels"
            uv_cache_dir = task_root / "_uv_cache"
            wheel_dir.mkdir(parents=True, exist_ok=True)
            uv_cache_dir.mkdir(parents=True, exist_ok=True)

            extra_pp: list[Path] = []
            if task.get("install_mode") == "pinned_wheels" and task.get("pinned_wheels"):
                if not uv_bin:
                    raise RuntimeError("uv binary missing for pinned_wheels task")
                ins = subprocess.run(
                    [
                        uv_bin,
                        "pip",
                        "install",
                        "--only-binary=:all:",
                        "--no-build-isolation",
                        "--cache-dir",
                        str(uv_cache_dir),
                        "--target",
                        str(wheel_dir),
                        *task["pinned_wheels"],
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                if ins.returncode != 0:
                    raise RuntimeError(f"uv wheel install failed rc={ins.returncode}: {ins.stderr[:240]}")
                extra_pp.append(wheel_dir)

            prov = EnvProvisioner(
                python_bin=sys.executable,
                work_root=task_root / "prov",
                repo_cache_dir=task_root / "repo_cache",
                exec_root=task_root / "exec_sb",
                extra_pythonpath=extra_pp,
            )
            cache = ExecutionCache(db_path=task_root / "cache.sqlite")
            grader = VerifierGrader(
                provisioner=prov,
                cache=cache,
                timeout_sec=10,
                check_flaky=False,
                block_network=True,
            )

            sf = next((d / f"{iid}.tar.gz" for d in snap_dirs if (d / f"{iid}.tar.gz").is_file()), None)
            if sf is None:
                raise FileNotFoundError(f"Offline snapshot missing for {iid} in {snap_dirs}")

            base_dir = task_root / "base"
            base_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(sf, "r:gz") as tf:
                tf.extractall(base_dir, filter="data")
            prov.assert_no_git_metadata(base_dir)

            base_var = ProvisionedVariant(
                name="base",
                workdir=base_dir,
                patch_sha256=sha256_text(""),
                patch_applied=True,
            )
            base_pkgs = collect_repo_top_level_packages(base_dir)

            entry = {
                "iid": iid,
                "repo": str(task.get("repo") or ""),
                "base_commit": base_commit,
                "task_root": task_root,
                "prov": prov,
                "grader": grader,
                "base_var": base_var,
                "base_pkgs": base_pkgs,
                "variants_by_sha": {},  # cand_sha -> (ProvisionedVariant, repo_pkgs)
                "var_lock": threading.Lock(),
            }
            _TASK_CACHE[iid] = entry
            return entry

    def _ensure_candidate_variant(
        task_state: dict[str, Any],
        task: dict[str, Any],
        cand_sha: str,
    ) -> tuple[ProvisionedVariant, set[str]]:
        if not cand_sha:
            raise ValueError(f"Missing candidate_patch_sha256 for run_pytest on {task_state['iid']}")
        with task_state["var_lock"]:
            existing = task_state["variants_by_sha"].get(cand_sha)
            if existing is not None and existing[0].workdir.is_dir():
                return existing

            patch_text = _extract_patch_text(task, cand_sha)
            prov: EnvProvisioner = task_state["prov"]
            base_dir: Path = task_state["base_var"].workdir
            cand_dir = task_state["task_root"] / f"cand_{cand_sha[:12]}"
            if cand_dir.exists():
                shutil.rmtree(cand_dir, ignore_errors=True)
            shutil.copytree(base_dir, cand_dir, symlinks=False, ignore=shutil.ignore_patterns(".git"))
            prov.assert_no_git_metadata(cand_dir)

            ok_p, p_sha, stripped, err_p = prov._apply_patch_to_dir(
                cand_dir,
                patch_text,
                strip_tests=prov.strip_agent_test_hunks,
                require_nonempty=True,
            )
            if not ok_p:
                shutil.rmtree(cand_dir, ignore_errors=True)
                raise RuntimeError(f"candidate patch apply failed ({cand_sha[:12]}): {err_p[:200]}")

            cand_var = ProvisionedVariant(
                name=f"cand_{cand_sha[:8]}",
                workdir=cand_dir,
                patch_sha256=p_sha,
                patch_applied=True,
                stripped_test_files=stripped,
            )
            repo_pkgs = task_state["base_pkgs"] | collect_repo_top_level_packages(cand_dir)
            pair = (cand_var, repo_pkgs)
            task_state["variants_by_sha"][cand_sha] = pair
            return pair

    def _handle_read_file(task_state: dict[str, Any], req: dict[str, Any]) -> dict[str, Any]:
        req_id = req.get("req_id")
        raw_path = str(req.get("path") or "")
        allowed_raw = req.get("allowed_files") or []
        allowed_norm: set[str] = set()
        for ap in allowed_raw:
            np = _norm_rel_path(str(ap))
            if np is not None:
                allowed_norm.add(np)

        norm_path = _norm_rel_path(raw_path)
        if norm_path is None or norm_path not in allowed_norm:
            return {
                "req_id": req_id,
                "action": "read_file",
                "ok": False,
                "error": f"Access denied: path {raw_path!r} is not in allowed_files.",
                "path": raw_path,
                "start_line": 0,
                "end_line": 0,
                "total_lines": 0,
                "content": "",
            }

        base_root = task_state["base_var"].workdir.resolve()
        target = (base_root / norm_path).resolve()
        try:
            target.relative_to(base_root)
        except ValueError:
            return {
                "req_id": req_id,
                "action": "read_file",
                "ok": False,
                "error": f"Access denied: path escapes base workdir: {raw_path!r}",
                "path": norm_path,
                "start_line": 0,
                "end_line": 0,
                "total_lines": 0,
                "content": "",
            }
        if not target.is_file():
            return {
                "req_id": req_id,
                "action": "read_file",
                "ok": False,
                "error": f"File not found in pre-patch base snapshot: {norm_path!r}",
                "path": norm_path,
                "start_line": 0,
                "end_line": 0,
                "total_lines": 0,
                "content": "",
            }

        try:
            start_line = max(1, int(req.get("start_line") or 1))
        except Exception:
            start_line = 1
        try:
            end_line = int(req.get("end_line") or (start_line + 119))
        except Exception:
            end_line = start_line + 119
        if end_line < start_line:
            end_line = start_line
        if end_line - start_line + 1 > 200:
            end_line = start_line + 199

        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        total_lines = len(lines)
        if total_lines == 0:
            return {
                "req_id": req_id,
                "action": "read_file",
                "ok": True,
                "error": "",
                "path": norm_path,
                "start_line": 1,
                "end_line": 0,
                "total_lines": 0,
                "content": "(empty file)",
            }

        actual_start = min(start_line, total_lines)
        actual_end = min(end_line, total_lines)
        numbered = [f"{ln_no}: {lines[ln_no - 1]}" for ln_no in range(actual_start, actual_end + 1)]
        text = "\n".join(numbered)
        if len(text) > 12000:
            text = text[:11960] + "\n... [LINE CONTENT TRUNCATED AT 12000 CHARS]"

        return {
            "req_id": req_id,
            "action": "read_file",
            "ok": True,
            "error": "",
            "path": norm_path,
            "start_line": actual_start,
            "end_line": actual_end,
            "total_lines": total_lines,
            "content": text,
        }

    def _handle_run_pytest(
        task_state: dict[str, Any],
        task: dict[str, Any],
        req: dict[str, Any],
    ) -> dict[str, Any]:
        req_id = req.get("req_id")
        raw_input = req.get("raw_response") if "raw_response" in req else req.get("code", "")
        ah = check_generated_test(str(raw_input or ""))
        if ah.status != "VALID":
            return {
                "req_id": req_id,
                "action": "run_pytest",
                "status": ah.status,
                "antihack_reasons": list(ah.reasons),
                "code": ah.code or "",
                "base_outcome": "",
                "base_reason": "",
                "base_tb": "",
                "cand_outcome": "",
                "cand_reason": "",
                "cand_tb": "",
            }

        cand_sha = str(req.get("candidate_patch_sha256") or "")
        cand_var, repo_pkgs = _ensure_candidate_variant(task_state, task, cand_sha)
        base_var: ProvisionedVariant = task_state["base_var"]
        grader: VerifierGrader = task_state["grader"]

        # Note: `gold` slot holds base_var strictly as an unused dataclass placeholder (NEVER executed).
        env_c = ProvisionedTaskEnv(
            task_id=task_state["iid"],
            repo=task_state["repo"],
            base_commit=task_state["base_commit"],
            root_dir=task_state["task_root"],
            base=base_var,
            gold=base_var,
            candidate=cand_var,
            clean_candidate=None,
            pool=[],
            other_buggy=[],
        )

        test_code = ah.code
        test_sha = hashlib.sha256(test_code.encode("utf-8")).hexdigest()

        c_res, _ = grader._run_test_code_on_variant(
            env=env_c,
            variant=cand_var,
            test_code=test_code,
            test_sha=test_sha,
        )
        allow_inpkg = c_res.outcome != Outcome.ERROR
        b_res, _ = grader._run_test_code_on_variant(
            env=env_c,
            variant=base_var,
            test_code=test_code,
            test_sha=test_sha,
            allow_base_inpkg_import_fail=allow_inpkg,
            repo_top_packages=repo_pkgs,
        )
        return {
            "req_id": req_id,
            "action": "run_pytest",
            "status": "VALID",
            "antihack_reasons": [],
            "code": test_code,
            "base_outcome": b_res.outcome.value,
            "base_reason": b_res.reason,
            "base_tb": _clip_tb(b_res.traceback_excerpt, 1200),
            "cand_outcome": c_res.outcome.value,
            "cand_reason": c_res.reason,
            "cand_tb": _clip_tb(c_res.traceback_excerpt, 1200),
        }

    # Group requests by instance_id so each task is provisioned ONCE across the batch
    by_task: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for idx, req in enumerate(requests):
        by_task[str(req["instance_id"])].append((idx, req))

    def _process_task_group(iid: str, indexed_reqs: list[tuple[int, dict[str, Any]]]) -> list[tuple[int, dict[str, Any]]]:
        task = tasks_by_id.get(iid)
        if task is None:
            return [
                (
                    idx,
                    {
                        "req_id": r.get("req_id"),
                        "action": r.get("action"),
                        "ok": False,
                        "status": "SANDBOX_ERROR",
                        "error": f"Unknown instance_id: {iid}",
                        "antihack_reasons": [],
                        "base_outcome": "",
                        "base_reason": "",
                        "base_tb": "",
                        "cand_outcome": "",
                        "cand_reason": "",
                        "cand_tb": "",
                    },
                )
                for idx, r in indexed_reqs
            ]
        try:
            task_state = _ensure_task_env(task)
        except Exception as exc:
            err = f"ENV_PROVISION_ERROR:{type(exc).__name__}:{str(exc)[:220]}"
            return [
                (
                    idx,
                    {
                        "req_id": r.get("req_id"),
                        "action": r.get("action"),
                        "ok": False,
                        "status": "SANDBOX_ERROR",
                        "error": err,
                        "antihack_reasons": [],
                        "base_outcome": "",
                        "base_reason": "",
                        "base_tb": "",
                        "cand_outcome": "",
                        "cand_reason": "",
                        "cand_tb": "",
                    },
                )
                for idx, r in indexed_reqs
            ]

        out: list[tuple[int, dict[str, Any]]] = []
        for idx, req in indexed_reqs:
            action = str(req.get("action") or "")
            try:
                if action == "run_pytest":
                    res = _handle_run_pytest(task_state, task, req)
                elif action == "read_file":
                    res = _handle_read_file(task_state, req)
                else:
                    res = {
                        "req_id": req.get("req_id"),
                        "action": action,
                        "ok": False,
                        "status": "SANDBOX_ERROR",
                        "error": f"Unsupported action: {action!r}",
                    }
            except Exception as exc:
                res = {
                    "req_id": req.get("req_id"),
                    "action": action,
                    "ok": False,
                    "status": "SANDBOX_ERROR",
                    "error": f"{type(exc).__name__}:{str(exc)[:220]}",
                    "antihack_reasons": [],
                    "base_outcome": "",
                    "base_reason": "",
                    "base_tb": "",
                    "cand_outcome": "",
                    "cand_reason": "",
                    "cand_tb": "",
                }
            out.append((idx, res))
        return out

    results: list[dict[str, Any] | None] = [None] * len(requests)
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_process_task_group, iid, grp) for iid, grp in by_task.items()]
        for fut in as_completed(futs):
            for idx, res in fut.result():
                results[idx] = res

    elapsed = time.monotonic() - t0
    n_pytest = sum(1 for r in requests if r.get("action") == "run_pytest")
    n_read = sum(1 for r in requests if r.get("action") == "read_file")
    print(
        f"[SANDBOX RPC] processed {len(requests)} reqs ({n_pytest} run_pytest, {n_read} read_file) "
        f"across {len(by_task)} tasks in {elapsed:.1f}s",
        flush=True,
    )
    return [r if r is not None else {"status": "SANDBOX_ERROR", "error": "missing_result"} for r in results]

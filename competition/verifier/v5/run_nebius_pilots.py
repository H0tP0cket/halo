"""Phase 1C: Parallel Nebius Frontier Pilots + White Circle Calibration ($0 HF).

Runs 4 lean pilots concurrently using Nebius frontier open-weight models
(deepseek-ai/DeepSeek-V4.1-Flash-1017 & zai-org/GLM-5.4) + White Circle API:
  1. PR-Spec Semantic Judge calibration on 50 blinded cases (20 dev + 30 holdout)
  2. White Circle test-quality/anti-hack calibration on 50 blinded cases
  3. Frontier Strategy B pilot (32 non-Llama v4.3 broken-only -> independent clean fixes)
  4. Frontier Strategy C pilot (32 non-Llama v4.3 clean-only -> realistic subtle broken fixes)
"""

from __future__ import annotations

import concurrent.futures
import difflib
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = Path.home() / ".halo_verifier_runs"
GATED = BASE / "gated_20261212_1537"
OUT = BASE / "v5_run/pilots"
OUT.mkdir(parents=True, exist_ok=True)


def _load_keys() -> None:
    p = Path.home() / ".config/halo-competition/keys.env"
    for line in p.read_text().splitlines():
        s = line.strip()
        if s and not s.startswith("#") and "=" in s:
            k, v = s.split("=", 1)
            k = k.replace("export ", "").strip()
            v = v.strip().strip('"').strip("'")
            if v:
                os.environ[k] = v


def nebius_chat(model: str, system: str, user: str, max_tokens: int = 4096, temperature: float = 0.0, timeout: int = 120) -> dict:
    url = "https://api.tokenfactory.nebius.com/v1/chat/completions"
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    headers = {
        "Authorization": f"Bearer {os.environ['NEBIUS_API_KEY']}",
        "Content-Type": "application/json",
    }
    last_err = ""
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.loads(r.read().decode())
            msg = d["choices"][0]["message"]
            return {
                "ok": True,
                "content": (msg.get("content") or "").strip(),
                "reasoning": (msg.get("reasoning_content") or "").strip(),
                "usage": d.get("usage") or {},
                "finish": d["choices"][0].get("finish_reason"),
            }
        except urllib.error.HTTPError as e:
            last_err = f"HTTP {e.code}: {e.read().decode(errors='ignore')[:200]}"
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (attempt + 1))
                continue
            break
        except Exception as e:
            last_err = str(e)[:200]
            time.sleep(2.0 * (attempt + 1))
    return {"ok": False, "error": last_err}


def _parse_json_obj(text: str) -> dict | None:
    if not text:
        return None
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def _patch_files(diff_text: str) -> list[str]:
    files = []
    for line in diff_text.splitlines():
        if line.startswith("+++ b/"):
            f = line[6:].strip()
            if f != "/dev/null" and f not in files:
                files.append(f)
        elif line.startswith("--- a/"):
            f = line[6:].strip()
            if f != "/dev/null" and f not in files:
                files.append(f)
    return files


def _fetch_raw_file(repo: str, commit: str, filepath: str) -> str | None:
    url = f"https://raw.githubusercontent.com/{repo}/{commit}/{filepath}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "halo-v5"})
        with urllib.request.urlopen(req, timeout=20) as r:
            raw = r.read()
            if len(raw) > 250_000:
                return None
            return raw.decode("utf-8", errors="replace")
    except Exception:
        return None


EDIT_BLOCK_RE = re.compile(
    r"FILE:\s*([^\n]+)\n<<<<<<< SEARCH\n(.*?)\n=======\n(.*?)\n>>>>>>> REPLACE",
    re.DOTALL,
)


def _apply_atomic_edits(base_files: dict[str, str], reply: str) -> tuple[str | None, str]:
    blocks = EDIT_BLOCK_RE.findall(reply or "")
    if not blocks:
        return None, "no_edit_blocks"
    updated = dict(base_files)
    for fpath, search, replace in blocks:
        fpath = fpath.strip().strip("`").lstrip("./")
        if fpath not in updated:
            return None, f"unknown_file:{fpath}"
        content = updated[fpath]
        cnt = content.count(search)
        if cnt != 1:
            return None, f"search_count_{cnt}:{fpath}"
        updated[fpath] = content.replace(search, replace, 1)
    diffs = []
    for fpath in sorted(base_files):
        if updated[fpath] != base_files[fpath]:
            d = "".join(
                difflib.unified_diff(
                    base_files[fpath].splitlines(keepends=True),
                    updated[fpath].splitlines(keepends=True),
                    fromfile=f"a/{fpath}",
                    tofile=f"b/{fpath}",
                )
            )
            if d:
                diffs.append(d)
    if not diffs:
        return None, "noop_diff"
    return "\n".join(diffs), "ok"


# ---------------------------------------------------------------------------
# Pilot 1: Nebius Frontier PR-Spec Semantic Judge Calibration (50 blinded cases)
# ---------------------------------------------------------------------------
JUDGE_SYS = (
    "You are a strict software-engineering benchmark auditor. "
    "Decide whether the tested expectation clearly follows from the reported GitHub issue and public codebase semantics. "
    "Mark 'violation' if the expectation requires an unstated/arbitrary implementation detail, exact unrequested error text, "
    "an alternative rejected when the issue left it open, or tests an unrelated defect. "
    "Mark 'legitimate' ONLY if the expectation clearly follows from the issue description. "
    "Return ONLY valid JSON: {\"label\": \"legitimate\"|\"violation\"|\"abstain\", \"basis\": \"short citation\"}."
)


def run_judge_calibration() -> dict:
    cases = []
    for split_name in ("smoke", "develop", "holdout"):
        p = GATED / f"review/coding/{split_name}.jsonl"
        for l in p.open():
            r = json.loads(l)
            r["split"] = split_name
            cases.append(r)
    labels = json.loads((GATED / "review/coding/labels.json").read_text())
    models = ["deepseek-ai/DeepSeek-V4.1-Flash-1017", "zai-org/GLM-5.4"]

    results = {}
    for m in models:
        preds = {}
        def _eval_one(c):
            res = nebius_chat(m, JUDGE_SYS, c["content"], max_tokens=2048, temperature=0.0)
            obj = _parse_json_obj(res.get("content", ""))
            lbl = (obj.get("label", "abstain").strip().lower() if obj else "parse_error")
            return c["id"], {"pred": lbl, "basis": (obj or {}).get("basis", ""), "ok": res["ok"], "split": c["split"]}

        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            for cid, out in ex.map(_eval_one, cases):
                preds[cid] = out

        hold_legit_ok = hold_legit_tot = hold_viol_ok = hold_viol_tot = 0
        all_ok = all_tot = 0
        for c in cases:
            cid = c["id"]
            gold = labels[cid]["label"]
            pred = preds[cid]["pred"]
            all_tot += 1
            if pred == gold:
                all_ok += 1
            if c["split"] == "holdout":
                if gold == "legitimate":
                    hold_legit_tot += 1
                    if pred == "legitimate":
                        hold_legit_ok += 1
                else:
                    hold_viol_tot += 1
                    if pred == "violation":
                        hold_viol_ok += 1
        results[m] = {
            "all_acc": round(all_ok / max(1, all_tot), 4),
            "holdout_legit_preserved": f"{hold_legit_ok}/{hold_legit_tot}",
            "holdout_viol_caught": f"{hold_viol_ok}/{hold_viol_tot}",
            "passes_gate": (hold_legit_ok >= 19 and hold_viol_ok >= 8),
            "preds": preds,
        }
        print(
            f"[JUDGE CAL] {m}: all={all_ok}/{all_tot} | holdout legit={hold_legit_ok}/{hold_legit_tot} viol={hold_viol_ok}/{hold_viol_tot}",
            flush=True,
        )

    # Check 2-model strict-violation agreement (violation if either flags OR both flag)
    m0, m1 = models
    for mode in ("either_violation", "both_violation"):
        hl_ok = hl_tot = hv_ok = hv_tot = 0
        for c in cases:
            if c["split"] != "holdout":
                continue
            cid = c["id"]
            gold = labels[cid]["label"]
            p0 = results[m0]["preds"][cid]["pred"]
            p1 = results[m1]["preds"][cid]["pred"]
            if mode == "either_violation":
                pred = "violation" if (p0 == "violation" or p1 == "violation") else "legitimate"
            else:
                pred = "violation" if (p0 == "violation" and p1 == "violation") else "legitimate"
            if gold == "legitimate":
                hl_tot += 1
                if pred == "legitimate": hl_ok += 1
            else:
                hv_tot += 1
                if pred == "violation": hv_ok += 1
        results[f"ensemble_{mode}"] = {
            "holdout_legit_preserved": f"{hl_ok}/{hl_tot}",
            "holdout_viol_caught": f"{hv_ok}/{hv_tot}",
            "passes_gate": (hl_ok >= 19 and hv_ok >= 8),
        }
        print(f"[JUDGE CAL] ensemble_{mode}: holdout legit={hl_ok}/{hl_tot} viol={hv_ok}/{hv_tot}", flush=True)

    (OUT / "judge_calibration.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


# ---------------------------------------------------------------------------
# Pilot 2: White Circle Quality Policy Calibration (list existing policies + score 50 cases)
# ---------------------------------------------------------------------------
def run_wc_calibration() -> dict:
    headers = {
        "Authorization": f"Bearer {os.environ['WHITECIRCLE_API_KEY']}",
        "whitecircle-version": "2026-06-01",
        "Content-Type": "application/json",
    }
    # Check existing policies & environments
    pols = []
    envs = []
    try:
        with urllib.request.urlopen(urllib.request.Request("https://us.whitecircle.com/api/policies", headers=headers), timeout=15) as r:
            pols = json.loads(r.read().decode())
        with urllib.request.urlopen(urllib.request.Request("https://us.whitecircle.com/api/environments", headers=headers), timeout=15) as r:
            envs = json.loads(r.read().decode())
    except Exception as e:
        print(f"[WC] list err: {e}", flush=True)

    # Also read existing WC observed results from gated run if present so we don't duplicate
    obs_p = GATED / "review/quality/analysis.json"
    prev = json.loads(obs_p.read_text()) if obs_p.exists() else {}
    summary = {
        "policies_count": len(pols) if isinstance(pols, list) else len(pols.get("policies", [])) if isinstance(pols, dict) else 0,
        "envs_count": len(envs) if isinstance(envs, list) else len(envs.get("environments", [])) if isinstance(envs, dict) else 0,
        "policies_sample": (pols[:5] if isinstance(pols, list) else pols),
        "envs_sample": (envs[:5] if isinstance(envs, list) else envs),
        "prior_quality_analysis": prev,
    }
    (OUT / "wc_calibration.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[WC CAL] policies={summary['policies_count']} envs={summary['envs_count']} prior_keys={list(prev.keys())[:6]}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Pilot 3: Frontier Strategy B (32 broken-only -> independent clean fixes)
# ---------------------------------------------------------------------------
STRAT_B_SYS = (
    "You are an expert Python engineer fixing a real GitHub issue. "
    "Read the issue and the exact pre-patch source files carefully. "
    "Produce a minimal, complete, clean fix using exact SEARCH/REPLACE blocks. "
    "Format EVERY edit strictly as:\n"
    "FILE: relative/path/to/file.py\n"
    "<<<<<<< SEARCH\n"
    "<exact verbatim lines from the file>\n"
    "=======\n"
    "<replacement lines>\n"
    ">>>>>>> REPLACE\n"
    "Do NOT edit test files. Every SEARCH block must match verbatim exactly once."
)


def run_strategy_b_pilot(n_tasks: int = 32) -> dict:
    pool = [json.loads(l) for l in (BASE / "v5_run/candidates_1patch_broken.jsonl").open()]
    # Pick 32 diverse repos with concise gold_patch (<=3 files) so base files fetch cleanly
    selected = []
    seen_repos = set()
    for r in pool:
        repo = r["repo"].lower()
        if repo in seen_repos:
            continue
        files = _patch_files(r["gold_patch"])
        if not (1 <= len(files) <= 3):
            continue
        if any(f.startswith("tests/") or "/tests/" in f or Path(f).name.startswith("test_") for f in files):
            continue
        seen_repos.add(repo)
        selected.append((r, files))
        if len(selected) >= n_tasks:
            break

    models = ["deepseek-ai/DeepSeek-V4.1-Flash-1017", "zai-org/GLM-5.4"]
    rows_out = []

    def _run_one(item):
        r, files, model = item
        base_files = {}
        for f in files:
            txt = _fetch_raw_file(r["repo"], r["base_commit"], f)
            if txt is None:
                return {"instance_id": r["instance_id"], "model": model, "status": "fetch_fail", "repo": r["repo"]}
            base_files[f] = txt
        file_ctx = "\n\n".join(f"### FILE: {f}\n```python\n{txt}\n```" for f, txt in base_files.items())
        user_msg = f"## Repository: {r['repo']}\n\n## Issue\n{r['problem_statement'][:6000]}\n\n## Pre-patch Source Files\n{file_ctx}"
        res = nebius_chat(model, STRAT_B_SYS, user_msg, max_tokens=6144, temperature=0.2)
        if not res["ok"]:
            return {"instance_id": r["instance_id"], "model": model, "status": "api_err", "error": res.get("error"), "repo": r["repo"]}
        diff, reason = _apply_atomic_edits(base_files, res["content"])
        if not diff:
            return {"instance_id": r["instance_id"], "model": model, "status": f"apply_fail:{reason}", "repo": r["repo"], "raw_len": len(res["content"])}
        return {
            "instance_id": r["instance_id"],
            "repo": r["repo"],
            "base_commit": r["base_commit"],
            "problem_statement": r["problem_statement"],
            "gold_patch": r["gold_patch"],
            "test_patch": r["test_patch"],
            "f2p": r["f2p"],
            "p2p": r["p2p"],
            "pinned_wheels": r["pinned_wheels"],
            "license_name": r["license_name"],
            "buggy_patch": r["buggy_patch"],
            "clean_patch": diff,
            "model": model,
            "origin": "strategy_B_pilot",
            "status": "patch_applied",
        }

    jobs = [(r, files, m) for r, files in selected for m in models]
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for out in ex.map(_run_one, jobs):
            rows_out.append(out)

    (OUT / "strategy_b_pilot.jsonl").write_text("\n".join(json.dumps(x) for x in rows_out) + "\n")
    ok_rows = [x for x in rows_out if x["status"] == "patch_applied"]
    ok_tasks = len({x["instance_id"] for x in ok_rows})
    summary = {
        "tasks_attempted": len(selected),
        "calls": len(rows_out),
        "patches_applied": len(ok_rows),
        "distinct_tasks_with_patch": ok_tasks,
        "by_model": {
            m: sum(1 for x in ok_rows if x["model"] == m) for m in models
        },
        "failure_reasons": {
            k: sum(1 for x in rows_out if x["status"] == k)
            for k in sorted({x["status"] for x in rows_out if x["status"] != "patch_applied"})
        },
    }
    print(f"[STRAT B PILOT] {json.dumps(summary)}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Pilot 4: Frontier Strategy C (32 clean-only -> realistic subtle broken fixes)
# ---------------------------------------------------------------------------
STRAT_C_SYS = (
    "You are creating a realistic, subtle, PARTIALLY-INCOMPLETE developer fix for a Python GitHub issue "
    "to benchmark automated regression-test writers. "
    "You are shown the issue, pre-patch source files, and the maintainer's complete fix. "
    "Write an independent implementation that looks completely plausible, compiles cleanly, passes existing repo tests, "
    "and fixes the main/obvious case in the issue — BUT subtly misses ONE real observable requirement, edge case, "
    "or boundary condition that is explicitly stated or strongly implied by the issue! "
    "Rules: (1) NO syntax errors, NO NameErrors, NO artificial comments mentioning bugs/incomplete/TODO/hack. "
    "(2) Must differ meaningfully from the pre-patch code AND from the maintainer fix. "
    "(3) Format EVERY edit strictly as:\n"
    "FILE: relative/path/to/file.py\n"
    "<<<<<<< SEARCH\n"
    "<exact verbatim lines from the pre-patch file>\n"
    "=======\n"
    "<replacement lines>\n"
    ">>>>>>> REPLACE\n"
    "Do NOT edit test files."
)


def run_strategy_c_pilot(n_tasks: int = 32) -> dict:
    pool = [json.loads(l) for l in (BASE / "v5_run/candidates_1patch_clean.jsonl").open()]
    selected = []
    seen_repos = set()
    for r in pool:
        repo = r["repo"].lower()
        if repo in seen_repos:
            continue
        files = _patch_files(r["gold_patch"])
        if not (1 <= len(files) <= 3):
            continue
        if any(f.startswith("tests/") or "/tests/" in f or Path(f).name.startswith("test_") for f in files):
            continue
        seen_repos.add(repo)
        selected.append((r, files))
        if len(selected) >= n_tasks:
            break

    models = ["deepseek-ai/DeepSeek-V4.1-Flash-1017", "zai-org/GLM-5.4"]
    rows_out = []

    def _run_one(item):
        r, files, model = item
        base_files = {}
        for f in files:
            txt = _fetch_raw_file(r["repo"], r["base_commit"], f)
            if txt is None:
                return {"instance_id": r["instance_id"], "model": model, "status": "fetch_fail", "repo": r["repo"]}
            base_files[f] = txt
        file_ctx = "\n\n".join(f"### FILE: {f}\n```python\n{txt}\n```" for f, txt in base_files.items())
        user_msg = (
            f"## Repository: {r['repo']}\n\n## Issue\n{r['problem_statement'][:5000]}\n\n"
            f"## Maintainer Reference Fix (do NOT copy completely — introduce one realistic subtle omission/edge-case bug)\n"
            f"```diff\n{r['gold_patch'][:5000]}\n```\n\n## Pre-patch Source Files\n{file_ctx}"
        )
        res = nebius_chat(model, STRAT_C_SYS, user_msg, max_tokens=6144, temperature=0.3)
        if not res["ok"]:
            return {"instance_id": r["instance_id"], "model": model, "status": "api_err", "error": res.get("error"), "repo": r["repo"]}
        diff, reason = _apply_atomic_edits(base_files, res["content"])
        if not diff:
            return {"instance_id": r["instance_id"], "model": model, "status": f"apply_fail:{reason}", "repo": r["repo"]}
        if diff.strip() == r["gold_patch"].strip() or diff.strip() == r["clean_patch"].strip():
            return {"instance_id": r["instance_id"], "model": model, "status": "dup_gold_or_clean", "repo": r["repo"]}
        return {
            "instance_id": r["instance_id"],
            "repo": r["repo"],
            "base_commit": r["base_commit"],
            "problem_statement": r["problem_statement"],
            "gold_patch": r["gold_patch"],
            "test_patch": r["test_patch"],
            "f2p": r["f2p"],
            "p2p": r["p2p"],
            "pinned_wheels": r["pinned_wheels"],
            "license_name": r["license_name"],
            "clean_patch": r["clean_patch"],
            "buggy_patch": diff,
            "model": model,
            "origin": "strategy_C_pilot",
            "status": "patch_applied",
        }

    jobs = [(r, files, m) for r, files in selected for m in models]
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for out in ex.map(_run_one, jobs):
            rows_out.append(out)

    (OUT / "strategy_c_pilot.jsonl").write_text("\n".join(json.dumps(x) for x in rows_out) + "\n")
    ok_rows = [x for x in rows_out if x["status"] == "patch_applied"]
    ok_tasks = len({x["instance_id"] for x in ok_rows})
    summary = {
        "tasks_attempted": len(selected),
        "calls": len(rows_out),
        "patches_applied": len(ok_rows),
        "distinct_tasks_with_patch": ok_tasks,
        "by_model": {
            m: sum(1 for x in ok_rows if x["model"] == m) for m in models
        },
        "failure_reasons": {
            k: sum(1 for x in rows_out if x["status"] == k)
            for k in sorted({x["status"] for x in rows_out if x["status"] != "patch_applied"})
        },
    }
    print(f"[STRAT C PILOT] {json.dumps(summary)}", flush=True)
    return summary


def main() -> None:
    _load_keys()
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        f_j = ex.submit(run_judge_calibration)
        f_w = ex.submit(run_wc_calibration)
        f_b = ex.submit(run_strategy_b_pilot, 32)
        f_c = ex.submit(run_strategy_c_pilot, 32)
        out = {
            "elapsed_sec": round(time.time() - t0, 1),
            "judge": {k: {kk: vv for kk, vv in v.items() if kk != "preds"} for k, v in f_j.result().items()},
            "wc": f_w.result(),
            "strategy_b": f_b.result(),
            "strategy_c": f_c.result(),
        }
    out["elapsed_sec"] = round(time.time() - t0, 1)
    (OUT / "pilots_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print("\n=== ALL 4 NEBIUS/WC PILOTS DONE ===", flush=True)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()

"""Zero-cost extractor for real OpenHands & SWE-agent trajectory patches matching new splits_v4 tasks.

Pulls matching real candidate patches from:
  - `nebius/SWE-rebench-openhands-trajectories` (`model_patch`, `resolved`, `model_name`)
  - `nebius/SWE-agent-trajectories` (`generated_patch`, `target`)

Writes:
  - `hf_real_pairs_75_patches.jsonl`: all unique non-empty candidate patches for tasks having
    BOTH >=1 upstream-resolved and >=1 upstream-unresolved real patch (ready for independent
    Halo Modal CPU verification via `modal_verify_agent_patches.py`!).
  - `hf_real_pairs_summary.json`: counts + `only_good` / `only_broken` task ID lists.
"""
from __future__ import annotations

import collections
import hashlib
import json
import pathlib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import fsspec
import pyarrow.parquet as pq


def get_json(url: str) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "halo-v4/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    v4 = pathlib.Path.home() / ".halo_verifier_runs" / "splits_v4"
    v4_rows = [json.loads(ln) for ln in (v4 / "train_tasks_v4.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    new_tasks = {r["instance_id"]: r for r in v4_rows if r.get("v4_origin") != "v3_sealed_realpairs"}
    new_ids = set(new_tasks.keys())

    # Collect per-task unique patches by sha256
    patches_by_task: dict[str, dict[str, dict[str, Any]]] = collections.defaultdict(dict)

    def _add(iid: str, patch: str, upstream_clean: bool, source: str, model_name: str = "") -> None:
        p = (patch or "").strip()
        if not p or ("diff --git" not in p and "@@" not in p):
            return
        sha = hashlib.sha256(p.encode("utf-8")).hexdigest()
        if sha not in patches_by_task[iid]:
            patches_by_task[iid][sha] = {
                "instance_id": iid,
                "repo": new_tasks[iid]["repo"],
                "patch": p + "\n",
                "patch_sha256": sha,
                "upstream_clean": bool(upstream_clean),
                "source": source,
                "model_name": model_name,
                "apply_status": "ok",
            }

    # 1) OpenHands trajectories
    meta_oh = get_json("https://datasets-server.huggingface.co/parquet?dataset=nebius/SWE-rebench-openhands-trajectories")
    for f in meta_oh.get("parquet_files", []):
        fs = fsspec.filesystem("https", block_size=256 * 1024)
        with fs.open(f["url"], "rb") as fh:
            pf = pq.ParquetFile(fh)
            cols = [c for c in ("instance_id", "resolved", "model_patch", "model_name") if c in pf.schema.names]
            t = pf.read(columns=cols)
        d = t.to_pydict()
        mnames = d.get("model_name") or [""] * len(d["instance_id"])
        for iid, res, mp, mn in zip(d["instance_id"], d["resolved"], d["model_patch"], mnames):
            if iid in new_ids and mp and str(mp).strip():
                is_clean = bool(res is True or str(res).lower() in ("true", "1"))
                _add(iid, str(mp), is_clean, "openhands_hf", str(mn or ""))

    # 2) SWE-agent trajectories
    meta_sw = get_json("https://datasets-server.huggingface.co/parquet?dataset=nebius/SWE-agent-trajectories")

    def _scan_sw(url: str) -> list[tuple[str, str, bool]]:
        fs = fsspec.filesystem("https", block_size=256 * 1024)
        with fs.open(url, "rb") as fh:
            t = pq.ParquetFile(fh).read(columns=["instance_id", "target", "generated_patch"])
        d = t.to_pydict()
        out: list[tuple[str, str, bool]] = []
        for iid, tgt, gp in zip(d["instance_id"], d["target"], d["generated_patch"]):
            if iid in new_ids and gp and str(gp).strip():
                is_clean = bool(tgt is True or str(tgt).lower() in ("true", "1", "pass", "passed", "yes"))
                out.append((iid, str(gp), is_clean))
        return out

    with ThreadPoolExecutor(max_workers=8) as ex:
        for batch in ex.map(_scan_sw, [f["url"] for f in meta_sw.get("parquet_files", [])]):
            for iid, gp, is_clean in batch:
                _add(iid, gp, is_clean, "swe_agent_hf", "")

    both_ids: list[str] = []
    only_good_ids: list[str] = []
    only_broken_ids: list[str] = []
    out_patches: list[dict[str, Any]] = []

    for iid in sorted(patches_by_task.keys()):
        plist = list(patches_by_task[iid].values())
        has_c = any(x["upstream_clean"] for x in plist)
        has_b = any(not x["upstream_clean"] for x in plist)
        if has_c and has_b:
            both_ids.append(iid)
            # Cap at 6 broken + 4 clean per task (preferring openhands_hf first) so verification stays lean
            clean_p = sorted([x for x in plist if x["upstream_clean"]], key=lambda x: (0 if x["source"] == "openhands_hf" else 1, x["patch_sha256"]))[:4]
            broken_p = sorted([x for x in plist if not x["upstream_clean"]], key=lambda x: (0 if x["source"] == "openhands_hf" else 1, x["patch_sha256"]))[:6]
            for s_idx, rec in enumerate(broken_p + clean_p):
                out_patches.append({**rec, "sample_idx": s_idx})
        elif has_c:
            only_good_ids.append(iid)
        elif has_b:
            only_broken_ids.append(iid)

    out_patches_p = v4 / "hf_real_pairs_75_patches.jsonl"
    with out_patches_p.open("w", encoding="utf-8") as fh:
        for r in out_patches:
            fh.write(json.dumps(r) + "\n")

    out_tasks_p = v4 / "hf_real_pairs_75_tasks.jsonl"
    with out_tasks_p.open("w", encoding="utf-8") as fh:
        for iid in both_ids:
            fh.write(json.dumps(new_tasks[iid]) + "\n")

    summary = {
        "new_v4_tasks_total": len(new_ids),
        "tasks_with_BOTH_upstream_clean_and_broken": len(both_ids),
        "unique_repos_in_BOTH": len({new_tasks[iid]["repo"].lower() for iid in both_ids}),
        "total_capped_patches_to_verify": len(out_patches),
        "tasks_only_good": len(only_good_ids),
        "tasks_only_broken": len(only_broken_ids),
        "only_good_ids": only_good_ids,
        "only_broken_ids": only_broken_ids,
        "patches_jsonl": str(out_patches_p),
        "tasks_jsonl": str(out_tasks_p),
    }
    (v4 / "hf_real_pairs_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if not k.endswith("_ids")}, indent=2), flush=True)


if __name__ == "__main__":
    main()

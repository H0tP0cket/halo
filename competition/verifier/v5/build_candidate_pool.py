"""Build unified clean non-Llama candidate pools for v5 data expansion.

Strictly excludes Val150, Dev48, sealed Test80, and temporal exclusions (while reclaiming
Codex's redundant 32-repo split_fresh holdout). Outputs:
  - candidates_2patch.jsonl       (all deduplicated non-Llama 2-patch candidates)
  - candidates_1patch_broken.jsonl (non-Llama v4.3 broken-only tasks for Strategy B)
  - candidates_1patch_clean.jsonl  (non-Llama v4.3 clean-only tasks for Strategy C)
  - pool_summary.json
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path("/Users/sidsri/projects/halo-private")
sys.path.insert(0, str(REPO / "competition/verifier"))
from harness.patch_utils import strip_test_hunks as strip_test_files  # noqa: E402

BASE = Path.home() / ".halo_verifier_runs"
GATED = BASE / "gated_20261212_1537"
OUT_DIR = BASE / "v5_run"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _norm_repo(repo: str) -> str:
    return (repo or "").strip().lower()


def _load_protected_repos() -> set[str]:
    """Val150 + Dev48 + sealed Test80 + temporal exclusions ONLY (NOT redundant split_fresh)."""
    prot = set(json.loads((GATED / "split/protected_repos.json").read_text()))
    prot = {_norm_repo(r) for r in prot}
    # Reclaim the 32 redundant split_fresh repos ONLY if they are not in Val/Dev/Test/temporal
    val_repos = {_norm_repo(json.loads(l)["repo"]) for l in (BASE / "splits_v3/val_tasks.jsonl").open()}
    dev_repos = set()
    for p in sorted((BASE / "splits_v4").glob("*dev*.jsonl")):
        for l in p.open():
            r = json.loads(l)
            if r.get("repo"):
                dev_repos.add(_norm_repo(r["repo"]))
    # Read sealed Test80 + temporal repo names ONLY from public split metadata (never opening sealed files!)
    fresh_repos = {_norm_repo(x["repo"]) for x in json.loads((GATED / "split/fresh_roster.json").read_text())}
    # Check if split/protected_repos.json even included fresh_repos!
    overlap_fresh = prot & fresh_repos
    # Only keep Val + Dev + protected_repos minus fresh_repos (fresh_repos were strictly disjoint from Val/Dev/Test/temporal by construction in split/SUMMARY.txt!)
    real_protected = (prot - fresh_repos) | val_repos | dev_repos
    print(f"[PROTECTED] raw={len(prot)} fresh_in_raw={len(overlap_fresh)} val={len(val_repos)} dev={len(dev_repos)} -> final_protected={len(real_protected)}")
    return real_protected


def _is_llama_or_bad_license(rec: dict) -> bool:
    blob = json.dumps({
        "bp": rec.get("buggy_patch") if isinstance(rec.get("buggy_patch"), dict) else "",
        "cp": rec.get("clean_patch") if isinstance(rec.get("clean_patch"), dict) else "",
        "pm": rec.get("pair_metadata", ""),
        "prov": rec.get("provenance", ""),
        "nv": rec.get("nvidia_path", ""),
    }).lower()
    if "llama" in blob:
        return True
    lic = str(rec.get("license_name") or "").lower()
    if any(bad in lic for bad in ("agpl", "gpl-3", "gpl-2", "gplv", "lgpl", "proprietary", "non-commercial", "cc-by-nc")):
        return True
    return False


def _extract_patch_str(v) -> str:
    if isinstance(v, dict):
        return (v.get("patch") or "").strip()
    if isinstance(v, str):
        return v.strip()
    return ""


def _effective_impl(patch_str: str) -> str:
    if not patch_str:
        return ""
    try:
        eff = strip_test_files(patch_str)
        return (eff or "").strip()
    except Exception:
        return patch_str.strip()


def _source_tag(rec: dict, default_src: str) -> tuple[str, str, bool]:
    pm = rec.get("pair_metadata")
    if isinstance(pm, list) and len(pm) >= 2:
        s0 = f"{pm[0].get('split','')}:{pm[0].get('model','') or pm[0].get('shard','')}"
        s1 = f"{pm[1].get('split','')}:{pm[1].get('model','') or pm[1].get('shard','')}"
        return s0[:80], s1[:80], bool(rec.get("same_agent_changes") or s0 == s1)
    bp = rec.get("buggy_patch")
    cp = rec.get("clean_patch")
    if isinstance(bp, dict) and isinstance(cp, dict):
        bs = f"{bp.get('source','')}:{bp.get('model','')}"
        cs = f"{cp.get('source','')}:{cp.get('model','')}"
        return bs[:80], cs[:80], bool(rec.get("same_source") or bs == cs)
    return default_src, default_src, bool(rec.get("same_agent_changes") or rec.get("teacher_settings_equal"))


def main() -> None:
    protected = _load_protected_repos()

    # Load already strictly verified 88 V1 pairs (for fast-path tagging)
    already_verified_iids = set()
    v1_path = GATED / "primary/verified.jsonl"
    if v1_path.exists():
        for l in v1_path.open():
            already_verified_iids.add(json.loads(l)["instance_id"])

    # Load existing semantic rationale rejections so we don't re-verify already-rejected bogus tasks
    known_sem_reject = set()
    known_sem_support = set()
    key_to_iid = {}
    led_p = GATED / "primary/ledger.jsonl"
    if led_p.exists():
        for l in led_p.open():
            r = json.loads(l)
            key_to_iid[r.get("key", "")] = r.get("instance_id", "")
    rat_p = GATED / "review/rationale.psv"
    if rat_p.exists():
        for l in rat_p.open():
            parts = l.strip().split("|", 2)
            if len(parts) >= 2:
                iid = key_to_iid.get(parts[0].strip(), "")
                dec = parts[1].strip().lower()
                if iid:
                    if dec == "reject":
                        known_sem_reject.add(iid)
                    elif dec == "supported":
                        known_sem_support.add(iid)

    seen_2p: dict[str, dict] = {}
    stats = Counter()

    def try_add_2patch(rec: dict, pool_name: str, priority: int) -> None:
        iid = rec.get("instance_id") or ""
        repo = _norm_repo(rec.get("repo") or "")
        if not iid or not repo:
            stats["drop_missing_id"] += 1
            return
        if repo in protected:
            stats["drop_protected_repo"] += 1
            return
        if _is_llama_or_bad_license(rec):
            stats["drop_llama_or_license"] += 1
            return
        if iid in known_sem_reject:
            stats["drop_known_sem_reject"] += 1
            return
        bp = _effective_impl(_extract_patch_str(rec.get("buggy_patch")))
        cp = _effective_impl(_extract_patch_str(rec.get("clean_patch")))
        gp = _extract_patch_str(rec.get("gold_patch"))
        tp = _extract_patch_str(rec.get("test_patch"))
        f2p = rec.get("f2p") or []
        p2p = rec.get("p2p") or []
        if not (bp and cp and gp and tp and f2p):
            stats["drop_missing_field_or_empty_impl"] += 1
            return
        if bp == cp or bp == gp:
            stats["drop_duplicate_patch"] += 1
            return
        bsrc, csrc, same_src = _source_tag(rec, pool_name)
        item = {
            "instance_id": iid,
            "repo": rec["repo"],
            "base_commit": rec["base_commit"],
            "problem_statement": rec.get("problem_statement", ""),
            "gold_patch": gp,
            "test_patch": tp,
            "buggy_patch": bp,
            "clean_patch": cp,
            "f2p": list(f2p),
            "p2p": list(p2p),
            "install_config": rec.get("install_config") or {},
            "pinned_wheels": rec.get("pinned_wheels") or [],
            "license_name": rec.get("license_name") or "",
            "pool": pool_name,
            "buggy_source": bsrc,
            "clean_source": csrc,
            "same_source": same_src,
            "already_v1_verified": iid in already_verified_iids,
            "known_sem_supported": iid in known_sem_support,
            "priority": priority,
        }
        prev = seen_2p.get(iid)
        # Prefer higher-priority / same_source / has p2p
        if prev is None or (item["same_source"], bool(item["p2p"]), -priority) > (prev["same_source"], bool(prev["p2p"]), -prev["priority"]):
            seen_2p[iid] = item

    # Order: 1) expand_wc (cleanest + install_config + p2p), 2) expand_original, 3) expand_scale, 4) v4.3
    for pool_name, path, prio in [
        ("expand_wc", BASE / "signal12/expand_wc/inputs.jsonl", 1),
        ("expand_original", BASE / "signal12/expand_original/inputs.jsonl", 2),
        ("expand_scale", BASE / "signal12/expand_scale/inputs.jsonl", 3),
        ("v43_paired", BASE / "splits_v4/train_tasks_v4_3.jsonl", 4),
    ]:
        if not path.exists():
            continue
        for l in path.open():
            if not l.strip():
                continue
            try_add_2patch(json.loads(l), pool_name, prio)

    # Also collect 1-patch non-Llama pools from v4.3 (not already in 2-patch!)
    one_broken = []
    one_clean = []
    v43_p = BASE / "splits_v4/train_tasks_v4_3.jsonl"
    for l in v43_p.open():
        r = json.loads(l)
        iid = r["instance_id"]
        repo = _norm_repo(r["repo"])
        if repo in protected or iid in seen_2p or _is_llama_or_bad_license(r):
            continue
        bp = _effective_impl(_extract_patch_str(r.get("buggy_patch")))
        cp = _effective_impl(_extract_patch_str(r.get("clean_patch")))
        gp = _extract_patch_str(r.get("gold_patch"))
        tp = _extract_patch_str(r.get("test_patch"))
        f2p = r.get("f2p") or []
        if not (gp and tp and f2p):
            continue
        rec = {
            "instance_id": iid,
            "repo": r["repo"],
            "base_commit": r["base_commit"],
            "problem_statement": r.get("problem_statement", ""),
            "gold_patch": gp,
            "test_patch": tp,
            "f2p": list(f2p),
            "p2p": list(r.get("p2p") or []),
            "pinned_wheels": r.get("pinned_wheels") or [],
            "license_name": r.get("license_name") or "",
            "snapshot_rel": r.get("snapshot_rel") or "",
        }
        if bp and not cp:
            rec["buggy_patch"] = bp
            rec["buggy_source"] = str((r.get("buggy_patch") or {}).get("source", "v43") if isinstance(r.get("buggy_patch"), dict) else "v43")
            one_broken.append(rec)
        elif cp and not bp:
            rec["clean_patch"] = cp
            rec["clean_source"] = str((r.get("clean_patch") or {}).get("source", "v43") if isinstance(r.get("clean_patch"), dict) else "v43")
            one_clean.append(rec)

    rows_2p = sorted(seen_2p.values(), key=lambda x: (not x["already_v1_verified"], not x["same_source"], x["priority"], x["instance_id"]))
    (OUT_DIR / "candidates_2patch.jsonl").write_text("\n".join(json.dumps(x) for x in rows_2p) + "\n")
    (OUT_DIR / "candidates_1patch_broken.jsonl").write_text("\n".join(json.dumps(x) for x in one_broken) + "\n")
    (OUT_DIR / "candidates_1patch_clean.jsonl").write_text("\n".join(json.dumps(x) for x in one_clean) + "\n")

    summary = {
        "total_2patch": len(rows_2p),
        "repos_2patch": len({_norm_repo(x["repo"]) for x in rows_2p}),
        "by_pool_2patch": dict(Counter(x["pool"] for x in rows_2p)),
        "same_source_2patch": sum(1 for x in rows_2p if x["same_source"]),
        "has_p2p_2patch": sum(1 for x in rows_2p if x["p2p"]),
        "already_v1_verified": sum(1 for x in rows_2p if x["already_v1_verified"]),
        "known_sem_supported": sum(1 for x in rows_2p if x["known_sem_supported"]),
        "total_1patch_broken": len(one_broken),
        "total_1patch_clean": len(one_clean),
        "drops": dict(stats),
    }
    (OUT_DIR / "pool_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

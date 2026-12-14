"""Build clean v5.1 master dataset & Gate 4b verdict-free behavioral-hint SDPG dataset.

1. `primary_certified_v5_1.jsonl`:
   - Merges `primary_certified_v5.jsonl` + `recovery_v5_1/recovered_admitted_pairs_v5_1.jsonl`.
   - Applies strict protected-repo exclusions from `proposed_protected.txt` ∪ `v5_stage1_split.json["protected_repos"]`
     (NEVER touches sealed Test80 files!).
   - Quarantines the 4 real `clean_regression_rc1` flaws caught by `missing_controls_rechecked.jsonl`
     plus `sensein/cmixf` (pending rights clearance).
   - Attaches the 154 newly verified gold-anchored P2P controls from `missing_controls_rechecked.jsonl`.
   - Backfills missing upstream license metadata from local verified inventories.
2. `wave2_gates/arm_sdpg_behav_clean.jsonl`:
   - Identical 206 train + 24 eval demos and unhinted `messages` as `arm_c_sft_native.jsonl`.
   - Strips explicit clean/buggy candidate verdict labels (Astra Discovery 5) so the privileged
     teacher sees ONLY pure behavioral requirements & gold-fix behavior cues.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fixed_split


ROOT = Path.home() / ".halo_verifier_runs/v5_run"
PROTECTED_TXT = Path.home() / ".halo_verifier_runs/gates_dec11/proposed_protected.txt"
SPLIT_JSON = ROOT / "stage1_arms/v5_stage1_split.json"
QUARANTINE_IIDS = {
    "aio-libs__multidict-628",
    "facelessuser__wcmatch-219",
    "NTNU-IHB__PythonFMU-24",
    "python-cmd2__cmd2-987",
}
QUARANTINE_REPOS = {"sensein/cmixf"}

# Explicit OSI-approved SPDX / GitHub license strings verified in local metadata.
# Empty/unknown/ambiguous entries stay `is_osi = False` until independently verified.
OSI_LICENSE_ALLOWLIST = {
    "mit",
    "mit license",
    "apache-2.0",
    "apache license 2.0",
    "apache license 2.0 or mit license",
    "bsd-2-clause",
    "bsd-2 license",
    "bsd 2-clause license",
    'bsd 2-clause "simplified" license',
    "bsd-3-clause",
    'bsd 3-clause "new" or "revised" license',
    "bsd license",
    "isc",
    "isc license",
    "mpl-2.0",
    "mozilla public license 2.0",
    "gpl-2.0",
    "gpl-3.0",
    "lgpl-2.1",
    "lgpl-3.0",
    "psf-2.0",
    "python software foundation license",
    "zpl-2.1",
    "zope public license 2.1",
    "zlib",
    "zlib license",
    "epl-1.0",
    "epl-2.0",
    "artistic-2.0",
    "unlicense",
    "0bsd",
    "bsl-1.0",
    "bsd-3-clause-clear",
    "gpl-2.0-only",
    "gpl-3.0-only",
    "gpl-2.0-or-later",
    "gpl-3.0-or-later",
    "lgpl-2.1-only",
    "lgpl-3.0-only",
    "lgpl-2.1-or-later",
    "lgpl-3.0-or-later",
    "agpl-3.0",
    "agpl-3.0-only",
    "agpl-3.0-or-later",
}


def _is_osi_license(name: str) -> bool:
    s = str(name or "").strip().casefold()
    return bool(s) and s in OSI_LICENSE_ALLOWLIST


def _load_protected_repos() -> set[str]:
    prot = set()
    if PROTECTED_TXT.is_file():
        for ln in PROTECTED_TXT.read_text(encoding="utf-8").splitlines():
            s = ln.strip().lower()
            if s and not s.startswith("#"):
                prot.add(s)
    sp = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    for r in sp.get("protected_repos") or []:
        prot.add(str(r).strip().lower())
    return prot


def _behavioral_hint_no_verdict(pair: dict) -> str:
    """Verdict-free pure behavioral specification cue for SDPG teacher branch (never reveals clean/buggy!)."""
    f2p = [str(x).split("::")[-1] for x in (pair.get("f2p") or [])[:3]]
    f2p_str = ", ".join(f2p) if f2p else "core regression behavior"
    gp = str(pair.get("gold_patch") or "").strip()
    files = re.findall(r"^\+\+\+ b/(.+)$", gp, flags=re.M)
    diffs = []
    for ln in gp.splitlines():
        if ln.startswith(("+++", "---", "@@")):
            continue
        if ln.startswith(("+", "-")) and ln[1:].strip():
            diffs.append(ln[:110])
        if len(diffs) >= 8:
            break
    diff_snip = " | ".join(diffs)[:400]
    return (
        f"Target PR behavioral requirement ({f2p_str}) in {', '.join(files[:2]) or 'the module'}: "
        f"test the exact edge-case contract fixed by this reference behavior without asserting "
        f"private internals or patch-specific helper names: {diff_snip}"
    )


def main() -> None:
    prot_repos = _load_protected_repos()
    sp = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    eval_repos = {r.lower() for r in sp["eval_repos"]}

    # Load missing-controls P2P upgrades (missing_controls_rechecked.jsonl stores them under `p2p_gold_anchored`)
    recheck_p2p: dict[str, list[str]] = {}
    rc_p = ROOT / "recovery_v5_1/missing_controls_rechecked.jsonl"
    if rc_p.is_file():
        for ln in rc_p.open():
            if not ln.strip():
                continue
            r = json.loads(ln)
            p2p_vals = r.get("p2p_gold_anchored") or r.get("p2p") or []
            if r.get("status") == "VERIFIED_MECH_2X" and p2p_vals:
                recheck_p2p[r["instance_id"]] = list(p2p_vals)

    # Load cached verified GitHub repo licenses (from gh api + pinned commit LICENSE/setup.py checks)
    lic_map: dict[str, str] = {}
    gh_lic_p = ROOT / "recovery_v5_1/github_repo_licenses.json"
    if gh_lic_p.is_file():
        for repo_k, info in json.loads(gh_lic_p.read_text(encoding="utf-8")).items():
            spdx = str(info.get("spdx_id") or "").strip()
            name = str(info.get("name") or "").strip()
            val = spdx if spdx and spdx.casefold() not in ("noassertion", "none") else (
                name if name and name.casefold() not in ("other", "none", "noassertion") else ""
            )
            if val:
                lic_map[repo_k.lower()] = val

    # Load upstream license lookup from candidate inventory files if present
    for cand_f in (
        ROOT / "candidates_2patch_all.jsonl",
        Path.home() / ".halo_verifier_runs/splits_v4/train_tasks_v4_3.jsonl",
        Path.home() / ".halo_verifier_runs/splits_v4/train_tasks_v4_2.jsonl",
    ):
        if not cand_f.is_file():
            continue
        for ln in cand_f.open():
            if not ln.strip():
                continue
            try:
                d = json.loads(ln)
            except Exception:
                continue
            lic = d.get("license_name") or d.get("license") or d.get("repo_license")
            if lic and str(lic).strip().lower() not in ("", "none", "unknown"):
                if d.get("instance_id"):
                    lic_map.setdefault(d["instance_id"], str(lic).strip())
                if d.get("repo"):
                    lic_map.setdefault(str(d["repo"]).lower(), str(lic).strip())

    # Merge base v5 + v5.1 recovered pairs
    merged: list[dict] = []
    seen_iids: set[str] = set()
    stats = Counter()
    for src_tag, path in [
        ("v5_base", ROOT / "primary_certified_v5.jsonl"),
        ("v5_1_recovered", ROOT / "recovery_v5_1/recovered_admitted_pairs_v5_1.jsonl"),
    ]:
        for ln in path.open():
            if not ln.strip():
                continue
            r = json.loads(ln)
            iid = r["instance_id"]
            rk = str(r["repo"]).strip().lower()
            if iid in seen_iids:
                stats["dup_skipped"] += 1
                continue
            if rk in prot_repos:
                stats["protected_excluded"] += 1
                continue
            if iid in QUARANTINE_IIDS or rk in QUARANTINE_REPOS:
                stats["quarantined"] += 1
                continue
            r2 = dict(r)
            if not r2.get("p2p") and iid in recheck_p2p:
                r2["p2p"] = recheck_p2p[iid]
                stats["p2p_upgraded"] += 1
            lic = str(r2.get("license_name") or "").strip()
            if not lic or lic.lower() in ("none", "unknown"):
                back = lic_map.get(iid) or lic_map.get(rk) or ""
                if back:
                    r2["license_name"] = back
                    lic = back
                    stats["license_backfilled"] += 1
            r2["is_osi"] = _is_osi_license(lic)
            if r2["is_osi"]:
                stats["is_osi_true"] += 1
            r2["v5_1_origin"] = src_tag
            r2["v5_1_split"] = "eval" if rk in eval_repos else "train"
            merged.append(r2)
            seen_iids.add(iid)
            stats[f"admitted_{r2['v5_1_split']}"] += 1
            if "openhands" in str(r2.get("buggy_source") or "").lower():
                stats[f"oh_{r2['v5_1_split']}"] += 1

    out_master = ROOT / "primary_certified_v5_1.jsonl"
    with out_master.open("w", encoding="utf-8") as f:
        for r in merged:
            f.write(json.dumps(r, ensure_ascii=True) + "\n")

    # Build valid fixed_split.py manifest (preserving exact eval_repos + protected_repos!)
    new_tr_repos = sorted({r["repo"].lower() for r in merged if r["v5_1_split"] == "train"})
    new_ev_repos = sorted({r["repo"].lower() for r in merged if r["v5_1_split"] == "eval"})
    assert new_ev_repos == sorted(eval_repos), f"eval_repos mismatch: {len(new_ev_repos)} vs {len(eval_repos)}"
    issue_repos = {r["instance_id"].strip().lower(): r["repo"].strip().lower() for r in merged}
    ancestor_fit_repos = sorted({str(x).strip().lower() for x in (sp.get("ancestor_fit_repos") or []) if str(x).strip()})
    v5_1_split = {
        "version": 1,
        "seed": int(sp.get("seed", 42)),
        "eval_frac": float(sp.get("eval_frac", 0.08)),
        "train_repos": new_tr_repos,
        "eval_repos": new_ev_repos,
        "protected_repos": sorted(prot_repos),
        "ancestor_fit_repos": ancestor_fit_repos,
        "issue_repos": issue_repos,
        "quarantined_iids": sorted(QUARANTINE_IIDS),
        "quarantined_repos": sorted(QUARANTINE_REPOS),
    }
    v5_1_split["sha256"] = fixed_split._digest(v5_1_split)
    fixed_split._validate(v5_1_split)
    split_out = ROOT / "wave2_gates/v5_1_split.json"
    split_out.write_text(json.dumps(v5_1_split, indent=2) + "\n", encoding="utf-8")

    # Build Gate 4b verdict-free behavioral-hint SDPG dataset strictly from admitted non-quarantined pairs!
    pair_by_iid = {r["instance_id"]: r for r in merged}
    arm_c = [json.loads(l) for l in (ROOT / "stage1_arms/arm_c_sft_native.jsonl").open() if l.strip()]
    sdpg_out_rows = []
    sdpg_quarantined_dropped = 0
    for r in arm_c:
        iid = r["instance_id"]
        if iid not in pair_by_iid:
            sdpg_quarantined_dropped += 1
            continue
        p = pair_by_iid[iid]
        r2 = dict(r)
        r2["hint"] = _behavioral_hint_no_verdict(p)
        assert "Candidate patch is" not in r2["hint"]
        assert "[Behavioral Hint]" not in str(r2["messages"])
        sdpg_out_rows.append(r2)

    sdpg_p = ROOT / "wave2_gates/arm_sdpg_behav_clean.jsonl"
    with sdpg_p.open("w", encoding="utf-8") as f:
        for r in sdpg_out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    sha = hashlib.sha256(sdpg_p.read_bytes()).hexdigest()
    (ROOT / "wave2_gates/arm_sdpg_behav_clean_admission.json").write_text(
        json.dumps(
            {
                "admission": "verified",
                "dataset_sha256": sha,
                "rows": len(sdpg_out_rows),
                "quarantined_dropped": sdpg_quarantined_dropped,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Deduplicate rendered prompts in v5_1_train_prompts_all.jsonl if present (keeping original prompt_idx!)
    prompts_p = ROOT / "v5_1_train_prompts_all.jsonl"
    prompts_dedup_dropped: list[dict] = []
    prompts_distinct_count = 0
    if prompts_p.is_file():
        admitted_train_iids = {r["instance_id"] for r in merged if r["v5_1_split"] == "train"}
        raw_prs = [json.loads(l) for l in prompts_p.open() if l.strip()]
        seen_rendered: dict[tuple[str, str], int] = {}
        dedup_prs: list[dict] = []
        for pr in raw_prs:
            if pr["instance_id"] not in admitted_train_iids:
                prompts_dedup_dropped.append({"prompt_idx": pr["prompt_idx"], "instance_id": pr["instance_id"], "reason": "not_admitted_train"})
                continue
            rkey = (pr.get("system_content") or "", pr.get("user_content") or "")
            if rkey in seen_rendered:
                prompts_dedup_dropped.append(
                    {
                        "prompt_idx": pr["prompt_idx"],
                        "instance_id": pr["instance_id"],
                        "candidate_is_clean": bool(pr.get("candidate_is_clean")),
                        "duplicate_of_prompt_idx": seen_rendered[rkey],
                        "reason": "duplicate_rendered_input",
                    }
                )
                continue
            seen_rendered[rkey] = int(pr["prompt_idx"])
            dedup_prs.append(pr)
        with prompts_p.open("w", encoding="utf-8") as f:
            for pr in dedup_prs:
                f.write(json.dumps(pr, ensure_ascii=False) + "\n")
        prompts_distinct_count = len(dedup_prs)

    missing_p2p_train = sum(1 for r in merged if r["v5_1_split"] == "train" and not r.get("p2p"))
    summary = {
        "master_v5_1_path": str(out_master),
        "total_admitted": len(merged),
        "train_pairs": stats["admitted_train"],
        "train_repos": len(new_tr_repos),
        "eval_pairs": stats["admitted_eval"],
        "eval_repos": len(new_ev_repos),
        "oh_train_pairs": stats["oh_train"],
        "p2p_upgraded": stats["p2p_upgraded"],
        "missing_p2p_train": missing_p2p_train,
        "license_backfilled": stats["license_backfilled"],
        "is_osi_true": stats["is_osi_true"],
        "quarantined": stats["quarantined"],
        "protected_excluded": stats["protected_excluded"],
        "split_manifest_sha256": v5_1_split["sha256"],
        "gate4b_sdpg_rows": len(sdpg_out_rows),
        "gate4b_sdpg_quarantined_dropped": sdpg_quarantined_dropped,
        "gate4b_avg_hint_chars": round(sum(len(r["hint"]) for r in sdpg_out_rows) / max(1, len(sdpg_out_rows)), 1),
        "v5_1_train_prompts_distinct": prompts_distinct_count,
        "v5_1_train_prompts_dropped": prompts_dedup_dropped,
    }
    (ROOT / "wave2_gates/v5_1_build_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Master Finalizer: Unify All 619 Certified Pairs + All Base & Contrast-Boost Exact-Token Rollouts,
Score White Circle v2, Freeze RL + Pure-Contrast + Clean-Calibration + Full-Trace Teaching GOD SET,
and Run Automated Contamination/Shortcut/Token-Fidelity Audit.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

V5_SCRIPTS = Path(__file__).resolve().parent
ROOT = Path.home() / ".halo_verifier_runs/v5_run"


def _load(p: Path) -> list[dict]:
    if not p.is_file():
        return []
    return [json.loads(l) for l in p.open() if l.strip()]


def _dump(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    prim_rows = _load(ROOT / "primary_certified_v5.jsonl")
    prim_ids = {r["instance_id"] for r in prim_rows}
    print(f"[ASSEMBLE] Primary certified 2x pairs: {len(prim_rows)}", flush=True)

    # 1. Build ONE canonical unified prompt index across Wave 1 + Wave 2a + Wave 2b for all 619 primary pairs
    canon_prompts: list[dict] = []
    key_to_pidx: dict[tuple[str, bool], int] = {}

    wave_prompt_files = [
        ("w1", ROOT / "prompts_wave1/v5_prompts_all.jsonl"),
        ("w2a_brk", ROOT / "prompts_wave2a/w2a_h200.jsonl"),
        ("w2a_cln", ROOT / "prompts_wave2a/w2a_g4.jsonl"),
        ("w2b", ROOT / "prompts_wave2b/v5_prompts_all.jsonl"),
    ]
    old_to_canon: dict[tuple[str, int], int] = {}

    for wtag, pf in wave_prompt_files:
        for pr in _load(pf):
            iid = pr["instance_id"]
            if iid not in prim_ids:
                continue
            k = (iid, bool(pr["candidate_is_clean"]))
            if k not in key_to_pidx:
                cidx = len(canon_prompts)
                key_to_pidx[k] = cidx
                rec = dict(pr)
                rec["prompt_idx"] = cidx
                canon_prompts.append(rec)
            old_to_canon[(wtag, int(pr["prompt_idx"]))] = key_to_pidx[k]

    # Map contrast_boost prompts onto the EXACT SAME canonical prompt_idx!
    for pr in _load(ROOT / "prompts_contrast_boost.jsonl"):
        k = (pr["instance_id"], False)
        if k in key_to_pidx:
            old_to_canon[("boost", int(pr["prompt_idx"]))] = key_to_pidx[k]

    print(f"[ASSEMBLE] Canonical locked-P0 prompts: {len(canon_prompts)} (broken={sum(1 for p in canon_prompts if not p['candidate_is_clean'])}, clean={sum(1 for p in canon_prompts if p['candidate_is_clean'])})", flush=True)

    # 2. Merge ALL Base + Contrast-Boost rollouts & graded rows under canonical prompt_idx & contiguous sample_idx!
    wave_sources = [
        ("w1", ROOT / "rollouts_base_wave1_FULL.jsonl", ROOT / "graded_base_wave1.jsonl", 0),
        ("w2a_brk", ROOT / "rollouts_base_wave2a_h200.jsonl", ROOT / "graded_base_w2a_brk.jsonl", 0),
        ("w2a_cln", ROOT / "rollouts_base_wave2a_g4.jsonl", ROOT / "graded_base_w2a_cln.jsonl", 0),
        ("w2b", ROOT / "rollouts_base_wave2b_h200.jsonl", ROOT / "graded_base_w2b.jsonl", 0),
        ("boost", ROOT / "rollouts_contrast_boost_k8.jsonl", ROOT / "graded_contrast_boost_k8.jsonl", 100),
    ]

    all_rollouts: dict[tuple[int, int], dict] = {}
    all_graded: dict[tuple[int, int], dict] = {}
    wave_counts = Counter()

    for wtag, rf, gf, s_offset in wave_sources:
        if not rf.is_file() or not gf.is_file():
            print(f"[WARN] Skipping missing wave {wtag}: rf={rf.is_file()} gf={gf.is_file()}", flush=True)
            continue
        for ro in _load(rf):
            cidx = old_to_canon.get((wtag, int(ro["prompt_idx"])))
            if cidx is None:
                continue
            sidx = int(ro["sample_idx"]) + s_offset
            r2 = dict(ro)
            r2["prompt_idx"] = cidx
            r2["sample_idx"] = sidx
            r2["wave_source"] = wtag
            all_rollouts[(cidx, sidx)] = r2
            wave_counts[f"rollout:{wtag}"] += 1
        for gr in _load(gf):
            cidx = old_to_canon.get((wtag, int(gr["prompt_idx"])))
            if cidx is None:
                continue
            sidx = int(gr["sample_idx"]) + s_offset
            g2 = dict(gr)
            g2["prompt_idx"] = cidx
            g2["sample_idx"] = sidx
            g2["wave_source"] = wtag
            all_graded[(cidx, sidx)] = g2
            wave_counts[f"graded:{wtag}"] += 1

    master_prompts_p = ROOT / "v5_master_prompts_all.jsonl"
    master_rollouts_p = ROOT / "v5_master_rollouts_base.jsonl"
    master_graded_p = ROOT / "v5_master_graded_base.jsonl"
    _dump(master_prompts_p, canon_prompts)
    _dump(master_rollouts_p, [all_rollouts[k] for k in sorted(all_rollouts)])
    _dump(master_graded_p, [all_graded[k] for k in sorted(all_graded)])
    print(f"[ASSEMBLE] Merged master rollouts={len(all_rollouts)} graded={len(all_graded)} | {dict(wave_counts)}", flush=True)

    # 3. Run certified White Circle v2 scoring + Master RL Dataset Builder!
    rl_dir = ROOT / "rl_dataset"
    subprocess.run([
        sys.executable, "-u", str(V5_SCRIPTS / "score_wc_and_build_rl.py"),
        "--tasks-jsonl", str(ROOT / "primary_certified_v5.jsonl"),
        "--prompts-jsonl", str(master_prompts_p),
        "--rollouts-jsonl", str(master_rollouts_p),
        "--graded-jsonl", str(master_graded_p),
        "--out-dir", str(rl_dir),
    ], check=True)

    # Also write dedicated clean_calibration_groups_exact.jsonl for convenience
    rl_groups = _load(rl_dir / "v5_rl_groups_exact.jsonl")
    cln_cal = [g for g in rl_groups if g.get("candidate_is_clean")]
    _dump(rl_dir / "v5_clean_calibration_groups_exact.jsonl", cln_cal)

    # 4. Merge Phase-4B Hinted + 3-Way Control + DS-V4.1 Upgrade rollouts & grades, run leak/WC check & freeze Teaching Dataset!
    td = ROOT / "teaching_dataset"
    h_prompts_all = _load(td / "v5_hinted_prompts.jsonl") + _load(td / "v5_ds_upgrade_prompts.jsonl")
    h_rollouts = _load(td / "rollouts_hinted_h200.jsonl") + _load(td / "rollouts_hinted_g4.jsonl") + _load(td / "rollouts_ds_upgrade_h200.jsonl")
    h_graded = _load(td / "graded_hinted_h200.jsonl") + _load(td / "graded_hinted_g4.jsonl") + _load(td / "graded_ds_upgrade_h200.jsonl")
    h_pr_p = td / "v5_hinted_prompts_ALL.jsonl"
    h_roll_p = td / "rollouts_hinted_FULL.jsonl"
    h_grad_p = td / "graded_hinted_FULL.jsonl"
    _dump(h_pr_p, h_prompts_all)
    _dump(h_roll_p, h_rollouts)
    _dump(h_grad_p, h_graded)
    print(f"[ASSEMBLE] Merged Phase-4B Hinted+Control+DS-Upgrade: prompts={len(h_prompts_all)} rollouts={len(h_rollouts)} graded={len(h_graded)}", flush=True)

    subprocess.run([
        sys.executable, "-u", str(V5_SCRIPTS / "finalize_teaching_dataset.py"),
        "--tasks-jsonl", str(ROOT / "primary_certified_v5.jsonl"),
        "--base-prompts-jsonl", str(td / "base_broken_prompts_trainfit.jsonl"),
        "--hinted-prompts-jsonl", str(h_pr_p),
        "--hinted-rollouts-jsonl", str(h_roll_p),
        "--hinted-graded-jsonl", str(h_grad_p),
        "--native-wins-jsonl", str(rl_dir / "v5_native_wins_fulltrace.jsonl"),
        "--clean-witnesses-jsonl", str(rl_dir / "v5_clean_view_witnesses.jsonl"),
        "--out-dir", str(td),
    ], check=True)

    # 5. Compute independent unhinted reconstruction yield on the 22 hint-unlocked tasks from the K=8 boost pass!
    boost_pmap = {int(r["prompt_idx"]): r for r in _load(ROOT / "prompts_contrast_boost.jsonl")}
    boost_by_p = defaultdict(list)
    for g in _load(ROOT / "graded_contrast_boost_k8.jsonl"):
        boost_by_p[int(g["prompt_idx"])].append(g)
    recon_stats = {}
    for reason in ("valid_miss_contrast_boost", "hint_unlocked_recon", "both"):
        pids = [p for p, pr in boost_pmap.items() if pr.get("boost_reason") == reason]
        solved = sum(1 for p in pids if any(g["outcome"] == "VALID_CATCH" for g in boost_by_p.get(p, [])))
        catches = sum(1 for p in pids for g in boost_by_p.get(p, []) if g["outcome"] == "VALID_CATCH")
        recon_stats[reason] = {"n_tasks": len(pids), "solved_pass_at_8": solved, "total_catches": catches}
    (td / "unhinted_recon_stats.json").write_text(json.dumps(recon_stats, indent=2) + "\n")
    print(f"[ASSEMBLE] K=8 Targeted Boost & Independent Unhinted Reconstruction:\n{json.dumps(recon_stats, indent=2)}", flush=True)

    # 6. Run final automated contamination / shortcut / token-fidelity audit!
    subprocess.run([sys.executable, "-u", str(V5_SCRIPTS / "audit_final_godset.py"), "--v5-dir", str(ROOT)], check=True)


if __name__ == "__main__":
    main()

"""Build L4-1 (Binary {+1,-1}) and L4-2 (Shaped Sibling-Kill) Offline GRPO datasets + $0 Advantage Diff Audit.

Implements all external-audit invariants on locked v4.2 Train-Core P0 rollouts:
  1. Strict Train-Core repo disjointness (asserts 0 task/repo overlap with Train-Dev, Val, and sealed Test).
  2. Identical certified-clean sibling veto (`all_clean_siblings_pass == True`) applied to BOTH arms:
     - Winners failing any verified clean sibling are downgraded to `-1.0` (`BRITTLE_CLEAN_SIBLING_FAIL`),
       not silently dropped.
     - Regrade sandbox errors, `ENV_BROKEN`, `RESOLVED_AGENT_DISAGREEMENT`, `gold_leak_flagged`, and API
       errors are omitted from the gradient and counted against the assigned ITT denominator.
  3. Identical eligible groups and completion rows for L4-1 Binary and L4-2 Shaped:
     - L4-1 Binary: `+1.0` for sibling-vetted exact target win (`CATCH` on broken, `REPRO` on clean);
       `-1.0` for EVERY model-caused failure (incl. broken-`REPRO`, `Q10`, `FA`, `VACUOUS`, `ABSTAIN`,
       `MALFORMED`, `TRUNCATED`, `BROKEN_TEST`, `ANTIHACK_FAIL`, `BRITTLE_CLEAN_SIBLING_FAIL`).
     - L4-2 Shaped: `0.75 + 0.25 * sibling_kill_rate` for vetted exact target wins (shown candidate excluded
       from sibling denominator; `1.0` when a task has 0 verified broken siblings); `-1.0` for all model failures.
  4. $0 Advantage-Vector Comparison on Disk before spending GPU compute on L4-2:
     - Computes exact Halo `z_norm` (and diagnostic centered/unnormalized) advantage vectors for every completion
       in L4-1 vs L4-2, reporting % groups changed, cosine similarity, Pearson r, mean/max |diff|, and how many
       groups have >=2 winners with differing sibling kill rates.
  5. Exports `hard_0_of_8_broken_tasks.json` (all clean-exec 0/8 Train-Core broken tasks + deterministic
     repo-diverse 80-task pilot roster for the L4-4 Hint + L4-6 120B challenger pilot).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from training_admission import add_admission_option, check_prompt, index_replays, locked_exclusions, replay_status  # noqa: E402
from harness import OMIT_FROM_RL_TIERS  # noqa: E402
from harness.preflight import audit_offline_grpo_rows, compute_halo_advantages  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _format_final_content(row: dict[str, Any]) -> str:
    code = str(row.get("extracted_code") or "").strip()
    if code == "PASS":
        return "PASS"
    if code:
        return f"```python\n{code}\n```"
    return str(row.get("content") or "").strip()


def _vec_stats(a: list[float], b: list[float]) -> dict[str, Any]:
    if not a:
        return {"n": 0}
    n = len(a)
    diffs = [abs(x - y) for x, y in zip(a, b)]
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    cos = dot / (na * nb) if na > 0 and nb > 0 else 1.0
    ma = sum(a) / n
    mb = sum(b) / n
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    pear = cov / math.sqrt(va * vb) if va > 0 and vb > 0 else 1.0
    return {
        "n": n,
        "cosine_sim": round(cos, 6),
        "pearson_r": round(pear, 6),
        "mean_abs_diff": round(sum(diffs) / n, 6),
        "max_abs_diff": round(max(diffs), 6),
        "pct_diff_gt_1e6": round(100.0 * sum(1 for d in diffs if d > 1e-6) / n, 2),
        "pct_diff_gt_0_05": round(100.0 * sum(1 for d in diffs if d > 0.05) / n, 2),
        "pct_diff_gt_0_15": round(100.0 * sum(1 for d in diffs if d > 0.15) / n, 2),
    }


def _centered_adv(rewards: list[float]) -> list[float]:
    m = sum(rewards) / len(rewards)
    return [r - m for r in rewards]


def main() -> None:
    ap = argparse.ArgumentParser(description="Build L4-1 Binary & L4-2 Shaped Offline GRPO datasets + $0 diff audit.")
    ap.add_argument("--prompts-jsonl", type=Path, required=True)
    ap.add_argument("--graded-jsonl", type=Path, required=True)
    ap.add_argument("--regrade-jsonl", type=Path, required=True)
    ap.add_argument("--train-dev-split", type=Path, required=True)
    ap.add_argument("--val-tasks-jsonl", type=Path, default=Path.home() / ".halo_verifier_runs/splits_v3/val_tasks.jsonl")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--pilot-n", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    add_admission_option(ap)
    args = ap.parse_args()

    prompts_list = _load_jsonl(args.prompts_jsonl)
    prompts_by_idx = {int(r["prompt_idx"]): r for r in prompts_list}

    split_info = json.loads(args.train_dev_split.read_text(encoding="utf-8"))
    dev_repos = {r.lower() for r in split_info["dev_repo_list"]}

    val_tasks = _load_jsonl(args.val_tasks_jsonl)
    test_ids, test_repos = locked_exclusions(args)
    forbid_ids = {t["instance_id"] for t in val_tasks} | test_ids
    forbid_repos = (
        dev_repos
        | {t["repo"].lower() for t in val_tasks}
        | test_repos
    )

    graded = _load_jsonl(args.graded_jsonl)
    regrade_by_key = index_replays(_load_jsonl(args.regrade_jsonl), args.graded_jsonl)

    by_prompt: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in graded:
        by_prompt[int(r["prompt_idx"])].append(r)

    itt_counts: Counter[str] = Counter()
    drop_stats: Counter[str] = Counter()
    tier_counts_kept: Counter[str] = Counter()
    l4_1_rows: list[dict[str, Any]] = []
    l4_2_rows: list[dict[str, Any]] = []

    all_adv_bin_z: list[float] = []
    all_adv_shp_z: list[float] = []
    brk_adv_bin_z: list[float] = []
    brk_adv_shp_z: list[float] = []
    all_adv_bin_c: list[float] = []
    all_adv_shp_c: list[float] = []

    groups_changed_z = 0
    brk_groups_changed_z = 0
    groups_multi_win = 0
    groups_multi_win_diff_kill = 0
    sibling_coverage = Counter()

    hard_0_of_8: list[dict[str, Any]] = []

    for pidx in sorted(prompts_by_idx):
        pr = prompts_by_idx[pidx]
        iid = pr["instance_id"]
        repo_l = pr["repo"].lower()
        assert iid not in forbid_ids and repo_l not in forbid_repos, f"Split leak: {iid} / {repo_l}"

        is_clean = bool(pr["candidate_is_clean"])
        rlist = sorted(by_prompt.get(pidx, []), key=lambda x: int(x.get("sample_idx", 0)))
        itt_counts["assigned_prompts"] += 1
        itt_counts["assigned_rollouts"] += len(rlist)

        kept_comp: list[list[dict[str, str]]] = []
        kept_refs = []
        kept_bin_rew: list[float] = []
        kept_shp_rew: list[float] = []
        kept_eff_tiers: list[str] = []
        kept_kill_rates: list[float | None] = []

        raw_catches = 0
        vetted_wins = 0
        n_clean_exec = 0

        for r in rlist:
            check_prompt(r, pr)
            sidx = int(r.get("sample_idx", 0))
            tier = str(r.get("tier") or "")
            if not r.get("ok", True):
                itt_counts["omit_api_err"] += 1
                drop_stats["omit_api_err"] += 1
                continue
            if tier in OMIT_FROM_RL_TIERS or r.get("reward") is None:
                itt_counts[f"omit_{tier}"] += 1
                drop_stats[f"omit_{tier}"] += 1
                continue
            if r.get("gold_leak_flagged") or (not args.legacy_admission and r.get("test_patch_leak_hits")):
                itt_counts["omit_gold_leak"] += 1
                drop_stats["omit_gold_leak"] += 1
                continue

            is_raw_win = (tier == "REPRO") if is_clean else (tier == "CATCH")
            if not is_clean and tier == "CATCH":
                raw_catches += 1

            eff_tier = tier
            bin_rew = -1.0
            shp_rew = -1.0
            kill_rate: float | None = None

            if is_raw_win or (not args.legacy_admission and tier == "REPRO"):
                rr = regrade_by_key.get((pidx, sidx))
                status = replay_status(r, rr, legacy=args.legacy_admission)
                if status.startswith("omit_"):
                    itt_counts[status] += 1
                    drop_stats[status] += 1
                    continue
                if status == "brittle":
                    # Certified-clean sibling veto: genuine brittle test -> failure (-1.0) in BOTH arms!
                    oc = rr.get("outcomes", {})
                    if oc.get("clean") == "FAIL":
                        itt_counts["veto_primary_clean_fail"] += 1
                    else:
                        itt_counts["veto_extra_clean_fail"] += 1
                    eff_tier = "BRITTLE_CLEAN_SIBLING_FAIL"
                    bin_rew = -1.0
                    shp_rew = -1.0
                elif is_raw_win:
                    vetted_wins += 1
                    bin_rew = 1.0
                    oc = rr.get("outcomes", {})
                    ob_list = [o for o in (rr.get("other_buggy_outcomes") or []) if o in ("PASS", "FAIL")]
                    if is_clean:
                        # Clean prompt: shown candidate is clean, so primary buggy + all extra_buggy are unseen broken siblings
                        brk_pool = ([oc["buggy"]] if oc.get("buggy") in ("PASS", "FAIL") else []) + ob_list
                    else:
                        # Broken prompt: shown candidate is primary buggy, so exclude it -> other_buggy_outcomes only
                        brk_pool = ob_list
                    if brk_pool:
                        kill_rate = sum(1 for o in brk_pool if o == "FAIL") / len(brk_pool)
                        shp_rew = 0.75 + 0.25 * kill_rate
                        sibling_coverage["wins_with_broken_siblings"] += 1
                    else:
                        kill_rate = None
                        shp_rew = 1.0
                        sibling_coverage["wins_without_broken_siblings"] += 1

            n_clean_exec += 1
            thinking = str(r.get("reasoning_content") or "").strip()
            final_txt = _format_final_content(r)
            kept_comp.append([{"role": "assistant", "thinking": thinking, "content": final_txt}])
            kept_refs.append((int(r["sample_idx"]), r.get("capture_sha256")))
            kept_bin_rew.append(bin_rew)
            kept_shp_rew.append(shp_rew)
            kept_eff_tiers.append(eff_tier)
            kept_kill_rates.append(kill_rate)
            tier_counts_kept[eff_tier] += 1

        # Track clean-exec 0/8 broken prompts for L4-4 + L4-6 challenger pilot
        if not is_clean and n_clean_exec >= 8 and raw_catches == 0 and vetted_wins == 0:
            hard_0_of_8.append({
                "prompt_idx": pidx,
                "instance_id": iid,
                "repo": pr["repo"],
                "source_tag": pr.get("source_tag", ""),
                "buggy_source": pr.get("buggy_source", ""),
                "n_clean_exec": n_clean_exec,
                "tiers": kept_eff_tiers,
            })

        if len(kept_bin_rew) < 2:
            drop_stats["group_lt2"] += 1
            continue
        if len(set(kept_bin_rew)) <= 1:
            drop_stats["group_all_win" if kept_bin_rew[0] > 0 else "group_all_fail"] += 1
            continue

        adv_b_z = compute_halo_advantages(kept_bin_rew, "z_norm")
        adv_s_z = compute_halo_advantages(kept_shp_rew, "z_norm")
        adv_b_c = _centered_adv(kept_bin_rew)
        adv_s_c = _centered_adv(kept_shp_rew)

        all_adv_bin_z.extend(adv_b_z)
        all_adv_shp_z.extend(adv_s_z)
        all_adv_bin_c.extend(adv_b_c)
        all_adv_shp_c.extend(adv_s_c)
        if not is_clean:
            brk_adv_bin_z.extend(adv_b_z)
            brk_adv_shp_z.extend(adv_s_z)

        changed = any(abs(x - y) > 1e-6 for x, y in zip(adv_b_z, adv_s_z))
        if changed:
            groups_changed_z += 1
            if not is_clean:
                brk_groups_changed_z += 1

        win_krs = [kr for rew, kr in zip(kept_bin_rew, kept_kill_rates) if rew > 0]
        if len(win_krs) >= 2:
            groups_multi_win += 1
            non_null = [round(k, 6) for k in win_krs if k is not None]
            if len(set(non_null)) > 1:
                groups_multi_win_diff_kill += 1

        base_row = {
            "task_id": iid,
            "repo": pr["repo"],
            "prompt_idx": pidx,
            "candidate_is_clean": is_clean,
            "prompt": [
                {"role": "system", "content": pr["system_content"]},
                {"role": "user", "content": pr["user_content"]},
            ],
            "completions": kept_comp,
            **({} if args.legacy_admission else {"rollout_refs": kept_refs, "pack_sha256": pr["pack_sha256"]}),
            "tiers": kept_eff_tiers,
        }
        l4_1_rows.append({**base_row, "rewards": kept_bin_rew})
        l4_2_rows.append({**base_row, "rewards": kept_shp_rew})

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "l4_1_binary_grpo.jsonl", l4_1_rows)
    _write_jsonl(out_dir / "l4_2_shaped_grpo.jsonl", l4_2_rows)

    rep_1 = audit_offline_grpo_rows(
        l4_1_rows,
        forbidden_task_ids=forbid_ids,
        forbidden_repos=forbid_repos,
        max_prompt_length=24576,
        max_completion_length=4096,
    )
    rep_2 = audit_offline_grpo_rows(
        l4_2_rows,
        forbidden_task_ids=forbid_ids,
        forbidden_repos=forbid_repos,
        max_prompt_length=24576,
        max_completion_length=4096,
    )

    # Deterministically select repo-diverse 80-task hard 0/8 pilot roster
    rng = random.Random(args.seed)
    by_repo_hard: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for h in hard_0_of_8:
        by_repo_hard[h["repo"].lower()].append(h)
    repos_shuf = sorted(by_repo_hard)
    rng.shuffle(repos_shuf)
    for rk in repos_shuf:
        rng.shuffle(by_repo_hard[rk])
    pilot_80: list[dict[str, Any]] = []
    round_idx = 0
    while len(pilot_80) < min(args.pilot_n, len(hard_0_of_8)):
        added = False
        for rk in repos_shuf:
            if round_idx < len(by_repo_hard[rk]):
                pilot_80.append(by_repo_hard[rk][round_idx])
                added = True
                if len(pilot_80) >= args.pilot_n:
                    break
        if not added:
            break
        round_idx += 1

    hard_payload = {
        "total_hard_0_of_8_broken": len(hard_0_of_8),
        "unique_repos_hard": len(by_repo_hard),
        "pilot_n": len(pilot_80),
        "pilot_unique_repos": len({x["repo"].lower() for x in pilot_80}),
        "pilot_tasks": pilot_80,
        "all_hard_tasks": hard_0_of_8,
    }
    (out_dir / "hard_0_of_8_broken_tasks.json").write_text(json.dumps(hard_payload, indent=2), encoding="utf-8")

    n_grp = len(l4_1_rows)
    n_brk_grp = sum(1 for r in l4_1_rows if not r["candidate_is_clean"])
    n_cln_grp = sum(1 for r in l4_1_rows if r["candidate_is_clean"])
    summary = {
        "admission": "legacy" if args.legacy_admission else "verified",
        "itt_counts": dict(itt_counts),
        "drop_stats": dict(drop_stats),
        "tier_counts_all_clean_exec": dict(tier_counts_kept),
        "grpo_groups": {
            "total": n_grp,
            "broken": n_brk_grp,
            "clean": n_cln_grp,
            "unique_repos": len({r["repo"].lower() for r in l4_1_rows}),
            "total_completions": sum(len(r["completions"]) for r in l4_1_rows),
            "broken_completions": sum(len(r["completions"]) for r in l4_1_rows if not r["candidate_is_clean"]),
            "clean_completions": sum(len(r["completions"]) for r in l4_1_rows if r["candidate_is_clean"]),
            "truncated_in_kept_groups": sum(
                sum(1 for t in r["tiers"] if t == "TRUNCATED") for r in l4_1_rows
            ),
            "brittle_vetoed_in_kept_groups": sum(
                sum(1 for t in r["tiers"] if t == "BRITTLE_CLEAN_SIBLING_FAIL") for r in l4_1_rows
            ),
        },
        "l4_2_advantage_diff_audit": {
            "sibling_coverage_wins": dict(sibling_coverage),
            "groups_with_ge2_wins": groups_multi_win,
            "groups_with_ge2_wins_and_diff_kill_rate": groups_multi_win_diff_kill,
            "groups_changed_z_norm": groups_changed_z,
            "pct_groups_changed_z_norm": round(100.0 * groups_changed_z / max(1, n_grp), 2),
            "broken_groups_changed_z_norm": brk_groups_changed_z,
            "pct_broken_groups_changed_z_norm": round(100.0 * brk_groups_changed_z / max(1, n_brk_grp), 2),
            "z_norm_all": _vec_stats(all_adv_bin_z, all_adv_shp_z),
            "z_norm_broken_only": _vec_stats(brk_adv_bin_z, brk_adv_shp_z),
            "centered_unnorm_all": _vec_stats(all_adv_bin_c, all_adv_shp_c),
        },
        "hard_0_of_8_summary": {
            "total": len(hard_0_of_8),
            "unique_repos": len(by_repo_hard),
            "pilot_n": len(pilot_80),
            "pilot_unique_repos": len({x["repo"].lower() for x in pilot_80}),
        },
        "preflight_l4_1": {"passed": rep_1.passed, "stops": rep_1.stop_reasons, "alerts": rep_1.alerts},
        "preflight_l4_2": {"passed": rep_2.passed, "stops": rep_2.stop_reasons, "alerts": rep_2.alerts},
    }
    (out_dir / "l4_grpo_build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

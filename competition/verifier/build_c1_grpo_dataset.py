"""Build C1 Merged (v4.2 + v4.3) 3:1 Broken-Heavy Binary {+1,-1} Offline GRPO Dataset.

Combines immutable `v4.2` Base Train-Core rollouts (`l4_1`) with newly rolled-out `v4.3` Base
Train-Core rollouts (`c1_v43`), applies identical certified-clean sibling vetoes & zero-leak
checks, enforces an exact `--target-brk-cln-ratio` (default 3.0: keep 100% of surviving broken
groups and subsample clean groups maximizing repo diversity), and exports `v43_hard_0_of_k.json`
for Track 2 (`C2`) hinted self-solve filtering.
"""

from __future__ import annotations

import argparse
import json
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
from harness.preflight import audit_offline_grpo_rows  # noqa: E402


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


def _select_clean_groups(
    clean_groups: list[dict[str, Any]],
    broken_iids: set[str],
    target_n: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Select `target_n` clean groups prioritizing unique repos and paired tasks with surviving broken groups."""
    if len(clean_groups) <= target_n:
        return list(clean_groups)
    rng = random.Random(seed)
    # Tier 1: clean groups paired on the same task as a surviving broken group (prevents reject bias!)
    # Tier 2: remaining clean groups from unique repos not yet seen, then round-robin across repos
    paired = [g for g in clean_groups if g["task_id"] in broken_iids]
    other = [g for g in clean_groups if g["task_id"] not in broken_iids]

    def _round_robin_repos(items: list[dict[str, Any]], limit: int, s_off: int) -> list[dict[str, Any]]:
        r = random.Random(seed + s_off)
        by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_repo[it["repo"].lower()].append(it)
        repos = sorted(by_repo)
        r.shuffle(repos)
        for rk in repos:
            by_repo[rk].sort(key=lambda x: x["task_id"])
            r.shuffle(by_repo[rk])
        out: list[dict[str, Any]] = []
        ri = 0
        while len(out) < min(limit, len(items)):
            added = False
            for rk in repos:
                if ri < len(by_repo[rk]):
                    out.append(by_repo[rk][ri])
                    added = True
                    if len(out) >= limit:
                        break
            if not added:
                break
            ri += 1
        return out

    picked = _round_robin_repos(paired, target_n, 1)
    if len(picked) < target_n:
        seen_repos = {g["repo"].lower() for g in picked}
        unseen_repo_other = [g for g in other if g["repo"].lower() not in seen_repos]
        seen_repo_other = [g for g in other if g["repo"].lower() in seen_repos]
        picked.extend(_round_robin_repos(unseen_repo_other, target_n - len(picked), 2))
        if len(picked) < target_n:
            picked.extend(_round_robin_repos(seen_repo_other, target_n - len(picked), 3))
    return picked[:target_n]


def main() -> None:
    ap = argparse.ArgumentParser(description="Build C1 merged v4.2+v4.3 3:1 broken-heavy Binary GRPO dataset.")
    ap.add_argument("--sources", required=True, help="Comma-separated tag:prompts:graded:regrade specs")
    ap.add_argument("--train-dev-split", type=Path, required=True)
    ap.add_argument("--val-tasks-jsonl", type=Path, default=Path.home() / ".halo_verifier_runs/splits_v3/val_tasks.jsonl")
    ap.add_argument("--target-brk-cln-ratio", type=float, default=3.0, help="Target broken:clean surviving group ratio (<=0 disables subsampling)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    add_admission_option(ap)
    args = ap.parse_args()

    split_info = json.loads(args.train_dev_split.read_text(encoding="utf-8"))
    dev_repos = {r.lower() for r in split_info["dev_repo_list"]}
    val_tasks = _load_jsonl(args.val_tasks_jsonl)
    test_ids, test_repos = locked_exclusions(args)
    forbid_ids = {t["instance_id"] for t in val_tasks} | test_ids
    forbid_repos = dev_repos | {t["repo"].lower() for t in val_tasks} | test_repos

    itt_counts: Counter[str] = Counter()
    drop_stats: Counter[str] = Counter()
    tier_counts_kept: Counter[str] = Counter()
    per_source_groups: Counter[str] = Counter()
    all_broken_groups: list[dict[str, Any]] = []
    all_clean_groups: list[dict[str, Any]] = []
    hard_0_of_k_by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_prompt_keys: set[tuple[str, bool, str]] = set()

    for spec in args.sources.split(","):
        spec = spec.strip()
        if not spec:
            continue
        tag, pr_p, gr_p, rg_p = spec.split(":", 3)
        prompts_by_idx = {int(r["prompt_idx"]): r for r in _load_jsonl(Path(pr_p).expanduser())}
        graded = _load_jsonl(Path(gr_p).expanduser())
        regrade_by_key = index_replays(_load_jsonl(Path(rg_p).expanduser()), Path(gr_p))

        by_prompt: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in graded:
            by_prompt[int(r["prompt_idx"])].append(r)

        for pidx in sorted(prompts_by_idx):
            pr = prompts_by_idx[pidx]
            iid = pr["instance_id"]
            repo_l = pr["repo"].lower()
            assert iid not in forbid_ids and repo_l not in forbid_repos, f"Split leak: {iid} / {repo_l}"

            is_clean = bool(pr["candidate_is_clean"])
            pkey = (iid, is_clean, str(pr.get("candidate_patch_sha256") or ""))
            if pkey in seen_prompt_keys:
                drop_stats["dup_prompt_key"] += 1
                continue
            seen_prompt_keys.add(pkey)

            rlist = sorted(by_prompt.get(pidx, []), key=lambda x: int(x.get("sample_idx", 0)))
            itt_counts[f"{tag}_assigned_prompts"] += 1
            itt_counts[f"{tag}_assigned_rollouts"] += len(rlist)

            kept_comp: list[list[dict[str, str]]] = []
            kept_refs = []
            kept_rew: list[float] = []
            kept_tiers: list[str] = []
            raw_catches = 0
            vetted_wins = 0
            n_clean_exec = 0

            for r in rlist:
                check_prompt(r, pr)
                sidx = int(r.get("sample_idx", 0))
                tier = str(r.get("tier") or "")
                if not r.get("ok", True):
                    itt_counts["omit_api_err"] += 1
                    continue
                if tier in OMIT_FROM_RL_TIERS or r.get("reward") is None:
                    itt_counts[f"omit_{tier}"] += 1
                    continue
                if r.get("gold_leak_flagged") or (not args.legacy_admission and r.get("test_patch_leak_hits")):
                    itt_counts["omit_gold_leak"] += 1
                    continue

                is_raw_win = (tier == "REPRO") if is_clean else (tier == "CATCH")
                if not is_clean and tier == "CATCH":
                    raw_catches += 1

                eff_tier = tier
                bin_rew = -1.0
                if is_raw_win or (not args.legacy_admission and tier == "REPRO"):
                    rr = regrade_by_key.get((pidx, sidx))
                    status = replay_status(r, rr, legacy=args.legacy_admission)
                    if status.startswith("omit_"):
                        itt_counts[status] += 1
                        continue
                    if status == "brittle":
                        itt_counts["veto_clean_sibling_fail"] += 1
                        eff_tier = "BRITTLE_CLEAN_SIBLING_FAIL"
                        bin_rew = -1.0
                    elif is_raw_win:
                        vetted_wins += 1
                        bin_rew = 1.0

                n_clean_exec += 1
                thinking = str(r.get("reasoning_content") or "").strip()
                final_txt = _format_final_content(r)
                kept_comp.append([{"role": "assistant", "thinking": thinking, "content": final_txt}])
                kept_refs.append((int(r["sample_idx"]), r.get("capture_sha256")))
                kept_rew.append(bin_rew)
                kept_tiers.append(eff_tier)
                tier_counts_kept[eff_tier] += 1

            if not is_clean and n_clean_exec >= 4 and raw_catches == 0 and vetted_wins == 0:
                hard_0_of_k_by_source[tag].append({
                    "prompt_idx": pidx,
                    "instance_id": iid,
                    "repo": pr["repo"],
                    "source_tag": tag,
                    "v43_tier": pr.get("v43_tier", ""),
                    "gold_visibility": pr.get("gold_visibility", ""),
                    "n_clean_exec": n_clean_exec,
                    "tiers": kept_tiers,
                })

            if len(kept_rew) < 2:
                drop_stats["group_lt2"] += 1
                continue
            if len(set(kept_rew)) <= 1:
                drop_stats["group_all_win" if kept_rew[0] > 0 else "group_all_fail"] += 1
                continue

            row = {
                "task_id": iid,
                "repo": pr["repo"],
                "prompt_idx": pidx,
                "source_tag": tag,
                "candidate_is_clean": is_clean,
                "prompt": [
                    {"role": "system", "content": pr["system_content"]},
                    {"role": "user", "content": pr["user_content"]},
                ],
                "completions": kept_comp,
                **({} if args.legacy_admission else {"rollout_refs": kept_refs, "pack_sha256": pr["pack_sha256"]}),
                "rewards": kept_rew,
                "tiers": kept_tiers,
            }
            if is_clean:
                all_clean_groups.append(row)
                per_source_groups[f"{tag}_clean_all"] += 1
            else:
                all_broken_groups.append(row)
                per_source_groups[f"{tag}_broken_all"] += 1

    # Enforce exact target broken:clean surviving ratio
    broken_iids = {g["task_id"] for g in all_broken_groups}
    if args.target_brk_cln_ratio > 0:
        target_clean = max(1, int(round(len(all_broken_groups) / args.target_brk_cln_ratio)))
        kept_clean_groups = _select_clean_groups(all_clean_groups, broken_iids, target_clean, seed=args.seed)
    else:
        kept_clean_groups = list(all_clean_groups)

    final_rows = all_broken_groups + kept_clean_groups
    rng = random.Random(args.seed)
    rng.shuffle(final_rows)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "c1_v43_brk3to1_binary_grpo.jsonl"
    _write_jsonl(out_jsonl, final_rows)

    rep = audit_offline_grpo_rows(
        final_rows,
        forbidden_task_ids=forbid_ids,
        forbidden_repos=forbid_repos,
        max_prompt_length=24576,
        max_completion_length=4096,
    )

    for tag, hlist in hard_0_of_k_by_source.items():
        (out_dir / f"{tag}_hard_0_of_k_broken_tasks.json").write_text(
            json.dumps(
                {
                    "source_tag": tag,
                    "total_hard_0_of_k": len(hlist),
                    "unique_repos": len({x["repo"].lower() for x in hlist}),
                    "visibility_counts": dict(Counter(x.get("gold_visibility", "") for x in hlist)),
                    "all_hard_tasks": hlist,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    n_brk = len(all_broken_groups)
    n_cln = len(kept_clean_groups)
    summary = {
        "admission": "legacy" if args.legacy_admission else "verified",
        "saved_to": str(out_jsonl),
        "target_brk_cln_ratio": args.target_brk_cln_ratio,
        "actual_brk_cln_ratio": round(n_brk / max(1, n_cln), 3),
        "total_groups": len(final_rows),
        "broken_groups": n_brk,
        "clean_groups_kept": n_cln,
        "clean_groups_available": len(all_clean_groups),
        "same_task_clean_pairs_kept": len(broken_iids & {g["task_id"] for g in kept_clean_groups}),
        "unique_repos_total": len({g["repo"].lower() for g in final_rows}),
        "unique_repos_broken": len({g["repo"].lower() for g in all_broken_groups}),
        "unique_repos_clean": len({g["repo"].lower() for g in kept_clean_groups}),
        "total_completions": sum(len(g["completions"]) for g in final_rows),
        "broken_completions": sum(len(g["completions"]) for g in all_broken_groups),
        "clean_completions": sum(len(g["completions"]) for g in kept_clean_groups),
        "per_source_available": dict(per_source_groups),
        "per_source_kept": dict(Counter(f"{g['source_tag']}_{'clean' if g['candidate_is_clean'] else 'broken'}" for g in final_rows)),
        "hard_0_of_k_counts": {k: len(v) for k, v in hard_0_of_k_by_source.items()},
        "itt_counts": dict(itt_counts),
        "drop_stats": dict(drop_stats),
        "tier_counts_clean_exec": dict(tier_counts_kept),
        "preflight": {"passed": rep.passed, "stops": rep.stop_reasons, "alerts": rep.alerts},
    }
    (out_dir / "c1_grpo_build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    if not rep.passed:
        raise RuntimeError(f"Preflight failed: {rep.stop_reasons}")


if __name__ == "__main__":
    main()

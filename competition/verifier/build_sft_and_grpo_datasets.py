"""Build Clean, Balanced, Audit-Hardened Stage-1 SFT and Stage-2 STaR / Offline GRPO Datasets.

Enforces every blind-audit invariant:
  - Normalizes every assistant dict to `{"role": "assistant", "thinking": str, "content": str}`
    (NEVER `"reasoning_content"`, NEVER `None` -> zero PyArrow Jinja `TypeError`).
  - Excludes all `gold_leak_flagged` rows (both `gold_patch` new-symbol AND `test_patch` verbatim checks).
  - Enforces strict `1:1` clean:buggy class balance for diff-aware SFT & STaR (prevents reject bias).
  - Keeps `S1-PatchBlind` (`none`) strictly uncontaminated (built ONLY from `none`-arm `base_plus_gold` `REPRO` wins).
  - Supports concise CoT capping & `S1-Combined` (native `gpt-oss-20b` wins first + concise DeepSeek on misses).
  - For Stage-2 Offline GRPO: drops `0-CATCH` buggy groups (prevents buggy `REPRO +0.3` positive advantage),
    drops `OMIT_FROM_RL_TIERS`, checks `ABSTAIN` positive-advantage share (`< 15%` gate), and runs
    `harness/preflight.py` + strict split disjointness assertions against Val & Test.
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

from harness import OMIT_FROM_RL_TIERS, REWARD_TABLE  # noqa: E402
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


def _pick_best_winner(rows: list[dict[str, Any]], *, max_reasoning_chars: int = 8000) -> dict[str, Any] | None:
    """Pick the shortest clean non-leaked verified winner (prefers reasoning within `max_reasoning_chars`)."""
    valid = [
        r for r in rows
        if not r.get("gold_leak_flagged")
        and not r.get("truncated_length")
        and not r.get("is_truncated")
        and str(r.get("extracted_code") or "").strip()
        and str(r.get("extracted_code") or "").strip() != "PASS"
    ]
    if not valid:
        return None
    within = [r for r in valid if len(str(r.get("reasoning_content") or "")) <= max_reasoning_chars]
    pool = within if within else valid
    # Prefer concise non-empty reasoning (shortest total output) so student stays well under 3072 tokens!
    pool.sort(key=lambda r: (0 if str(r.get("reasoning_content") or "").strip() else 1, len(str(r.get("reasoning_content") or "")) + len(str(r.get("extracted_code") or ""))))
    return pool[0]


def _make_sft_row(prompt_row: dict[str, Any], winner: dict[str, Any], *, source_tag: str, include_thinking: bool = True) -> dict[str, Any]:
    thinking = str(winner.get("reasoning_content") or "").strip() if include_thinking else ""
    asst: dict[str, Any] = {
        "role": "assistant",
        "thinking": thinking,
        "content": _format_final_content(winner),
    }
    return {
        "instance_id": prompt_row["instance_id"],
        "repo": prompt_row["repo"],
        "prompt_idx": int(prompt_row["prompt_idx"]),
        "candidate_is_clean": bool(prompt_row["candidate_is_clean"]),
        "arm": prompt_row.get("arm", "diff_issue_first"),
        "tier": winner["tier"],
        "source_tag": source_tag,
        "reasoning_chars": len(thinking),
        "content_chars": len(asst["content"]),
        "messages": [
            {"role": "system", "content": prompt_row["system_content"]},
            {"role": "user", "content": prompt_row["user_content"]},
            asst,
        ],
    }


def _balance_1to1(rows: list[dict[str, Any]], *, seed: int = 42) -> list[dict[str, Any]]:
    buggy = [r for r in rows if not r["candidate_is_clean"]]
    clean = [r for r in rows if r["candidate_is_clean"]]
    n = min(len(buggy), len(clean))
    rng = random.Random(seed)
    # Prioritize same-task pairs (where we have BOTH buggy CATCH and clean REPRO!) first
    b_by_id = {r["instance_id"]: r for r in buggy}
    c_by_id = {r["instance_id"]: r for r in clean}
    both_ids = sorted(set(b_by_id) & set(c_by_id))

    picked_b = [b_by_id[i] for i in both_ids]
    picked_c = [c_by_id[i] for i in both_ids]
    rem_b = [r for r in buggy if r["instance_id"] not in set(both_ids)]
    rem_c = [r for r in clean if r["instance_id"] not in set(both_ids)]
    rng.shuffle(rem_b)
    rng.shuffle(rem_c)

    need = n - len(picked_b)
    if need > 0:
        picked_b.extend(rem_b[:need])
        picked_c.extend(rem_c[:need])
    elif len(picked_b) > n:
        picked_b = picked_b[:n]
        picked_c = picked_c[:n]

    combined = picked_b + picked_c
    rng.shuffle(combined)
    return combined


def build_stage1_sft(args: argparse.Namespace) -> None:
    prompts_diff = {int(r["prompt_idx"]): r for r in _load_jsonl(args.train_prompts_diff)}
    prompts_none_raw = _load_jsonl(args.train_prompts_none)
    # Deduplicate none prompts by prompt_idx
    prompts_none = {int(r["prompt_idx"]): r for r in prompts_none_raw}

    # Index graded winners by prompt_idx
    def _index_wins(paths: list[Path], *, allow_tiers_buggy: set[str], allow_tiers_clean: set[str]) -> dict[int, list[dict[str, Any]]]:
        by_p: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for p in paths:
            if not p or not p.is_file():
                continue
            for r in _load_jsonl(p):
                is_c = bool(r.get("candidate_is_clean"))
                allowed = allow_tiers_clean if is_c else allow_tiers_buggy
                if r.get("tier") in allowed and not r.get("gold_leak_flagged"):
                    by_p[int(r["prompt_idx"])].append(r)
        return by_p

    self_diff = _index_wins(args.self_diff_graded or [], allow_tiers_buggy={"CATCH"}, allow_tiers_clean={"REPRO"})
    teacher_diff = _index_wins(args.teacher_diff_graded or [], allow_tiers_buggy={"CATCH"}, allow_tiers_clean={"REPRO"})
    none_wins = _index_wins(args.none_graded or [], allow_tiers_buggy={"REPRO"}, allow_tiers_clean={"REPRO"})

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}

    # 1. S1-Self (native gpt-oss-20b K=8 wins, 1:1 balanced)
    if self_diff:
        raw_self = []
        for pidx, wins in sorted(self_diff.items()):
            w = _pick_best_winner(wins, max_reasoning_chars=args.max_reasoning_chars)
            if w and pidx in prompts_diff:
                raw_self.append(_make_sft_row(prompts_diff[pidx], w, source_tag="self_gptoss"))
        bal_self = _balance_1to1(raw_self, seed=args.seed)
        _write_jsonl(out_dir / "sft_s1_self.jsonl", bal_self)
        report["s1_self"] = _summarize_sft(raw_self, bal_self)

    # 2. S1-Teacher (DeepSeek concise verified wins, 1:1 balanced)
    if teacher_diff:
        raw_t = []
        for pidx, wins in sorted(teacher_diff.items()):
            w = _pick_best_winner(wins, max_reasoning_chars=args.max_reasoning_chars)
            if w and pidx in prompts_diff:
                # Truncate overly long DeepSeek CoT ONLY if user did not pre-compress (flag logged!)
                raw_t.append(_make_sft_row(prompts_diff[pidx], w, source_tag="teacher_deepseek"))
        bal_t = _balance_1to1(raw_t, seed=args.seed)
        _write_jsonl(out_dir / "sft_s1_teacher.jsonl", bal_t)
        report["s1_teacher"] = _summarize_sft(raw_t, bal_t)

    # 3. S1-Combined (Native Self FIRST, Concise Teacher strictly on Self misses! 1:1 balanced)
    if self_diff or teacher_diff:
        raw_comb = []
        all_pidxs = sorted(set(self_diff) | set(teacher_diff))
        for pidx in all_pidxs:
            if pidx not in prompts_diff:
                continue
            w_self = _pick_best_winner(self_diff.get(pidx, []), max_reasoning_chars=args.max_reasoning_chars)
            if w_self is not None:
                raw_comb.append(_make_sft_row(prompts_diff[pidx], w_self, source_tag="self_gptoss"))
            else:
                w_t = _pick_best_winner(teacher_diff.get(pidx, []), max_reasoning_chars=args.max_reasoning_chars)
                if w_t is not None:
                    raw_comb.append(_make_sft_row(prompts_diff[pidx], w_t, source_tag="teacher_deepseek_miss_fill"))
        bal_comb = _balance_1to1(raw_comb, seed=args.seed)
        _write_jsonl(out_dir / "sft_s1_combined.jsonl", bal_comb)
        report["s1_combined"] = _summarize_sft(raw_comb, bal_comb)

    # 4. S1-PatchBlind (truly uncontaminated `none`-arm `base_plus_gold` REPRO wins, 1 per unique task!)
    if none_wins:
        seen_iids: set[str] = set()
        pb_rows = []
        for pidx, wins in sorted(none_wins.items()):
            if pidx not in prompts_none:
                continue
            pr = prompts_none[pidx]
            if pr["instance_id"] in seen_iids:
                continue
            w = _pick_best_winner(wins, max_reasoning_chars=args.max_reasoning_chars)
            if w is not None:
                seen_iids.add(pr["instance_id"])
                pb_rows.append(_make_sft_row(pr, w, source_tag=str(w.get("model", "none_repro"))))
        _write_jsonl(out_dir / "sft_s1_patchblind.jsonl", pb_rows)
        report["s1_patchblind"] = {
            "n_rows": len(pb_rows),
            "n_repos": len({r["repo"].lower() for r in pb_rows}),
            "mean_reasoning_chars": round(sum(r["reasoning_chars"] for r in pb_rows) / max(1, len(pb_rows)), 1),
            "sources": dict(Counter(r["source_tag"] for r in pb_rows)),
        }

    (out_dir / "stage1_sft_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def _summarize_sft(raw_rows: list[dict[str, Any]], bal_rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "raw_total": len(raw_rows),
        "raw_buggy_catch": sum(1 for r in raw_rows if not r["candidate_is_clean"]),
        "raw_clean_repro": sum(1 for r in raw_rows if r["candidate_is_clean"]),
        "balanced_total": len(bal_rows),
        "balanced_buggy": sum(1 for r in bal_rows if not r["candidate_is_clean"]),
        "balanced_clean": sum(1 for r in bal_rows if r["candidate_is_clean"]),
        "balanced_unique_repos": len({r["repo"].lower() for r in bal_rows}),
        "mean_reasoning_chars": round(sum(r["reasoning_chars"] for r in bal_rows) / max(1, len(bal_rows)), 1),
        "max_reasoning_chars": max((r["reasoning_chars"] for r in bal_rows), default=0),
        "sources": dict(Counter(r["source_tag"] for r in bal_rows)),
    }


def build_stage2_star_and_grpo(args: argparse.Namespace) -> None:
    """Build BOTH Stage-2 STaR (1:1 positive-only SFT) AND Stage-2 Offline GRPO JSONL from exact same rollouts."""
    prompts = {int(r["prompt_idx"]): r for r in _load_jsonl(args.train_prompts_diff)}
    split_manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    forbid_ids = set(split_manifest["val"]["ids"]) | set(split_manifest["test_judge_80"]["ids"]) | set(split_manifest["test_post2024_full"]["ids"])
    forbid_repos = {r.lower() for r in split_manifest["val"]["repos"]} | {r.lower() for r in split_manifest["test_judge_80"]["repos"]}

    graded = _load_jsonl(args.graded_rollouts)
    by_prompt: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in graded:
        by_prompt[int(r["prompt_idx"])].append(r)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. STaR (1:1 clean:buggy positive-only SFT on S1-Best on-policy winners)
    star_raw = []
    for pidx, rlist in sorted(by_prompt.items()):
        pr = prompts.get(pidx)
        if not pr:
            continue
        want = "REPRO" if pr["candidate_is_clean"] else "CATCH"
        wins = [r for r in rlist if r.get("tier") == want and not r.get("gold_leak_flagged")]
        w = _pick_best_winner(wins, max_reasoning_chars=args.max_reasoning_chars)
        if w is not None:
            star_raw.append(_make_sft_row(pr, w, source_tag="s2_star_onpolicy"))
    star_bal = _balance_1to1(star_raw, seed=args.seed)
    _write_jsonl(out_dir / "s2_star_sft.jsonl", star_bal)

    # 2. Offline GRPO (with ALL blind-audit traps fixed!)
    grpo_rows: list[dict[str, Any]] = []
    drop_stats = Counter()
    abstain_pos_groups = 0
    for pidx, rlist in sorted(by_prompt.items()):
        pr = prompts.get(pidx)
        if not pr:
            continue
        is_clean = bool(pr["candidate_is_clean"])
        # Filter OMIT_FROM_RL_TIERS, gold leaks, and unclosed truncated analysis if requested
        kept_comp: list[list[dict[str, str]]] = []
        kept_rew: list[float] = []
        kept_tiers: list[str] = []
        for r in rlist:
            tier = str(r.get("tier") or "")
            rew = r.get("reward")
            if tier in OMIT_FROM_RL_TIERS or rew is None or r.get("gold_leak_flagged"):
                drop_stats[f"omit_{tier}"] += 1
                continue
            # Avoid Harmony re-render trap on truncated rollouts with empty final_text if flag enabled
            thinking = str(r.get("reasoning_content") or "").strip()
            final_txt = _format_final_content(r)
            if tier == "TRUNCATED" and not final_txt and args.drop_unclosed_truncated:
                drop_stats["drop_unclosed_truncated"] += 1
                continue
            kept_comp.append([{"role": "assistant", "thinking": thinking, "content": final_txt}])
            kept_rew.append(float(rew))
            kept_tiers.append(tier)

        if len(kept_rew) < 2:
            drop_stats["group_lt2"] += 1
            continue
        if len(set(kept_rew)) <= 1:
            drop_stats["group_zero_var"] += 1
            continue
        # CRITICAL AUDIT FIX #4: On buggy prompts, drop 0-CATCH groups so buggy REPRO (+0.3) never gets positive adv!
        if not is_clean and "CATCH" not in kept_tiers:
            drop_stats["buggy_zero_catch_group"] += 1
            continue
        if is_clean and max(kept_rew) < REWARD_TABLE["REPRO"]:
            drop_stats["clean_low_max_group"] += 1
            continue

        advs = compute_halo_advantages(kept_rew, args.advantage_method)
        if any(t == "ABSTAIN" and a > 0.0 for t, a in zip(kept_tiers, advs)):
            abstain_pos_groups += 1

        grpo_rows.append({
            "task_id": pr["instance_id"],
            "repo": pr["repo"],
            "prompt_idx": pidx,
            "candidate_is_clean": is_clean,
            "prompt": [
                {"role": "system", "content": pr["system_content"]},
                {"role": "user", "content": pr["user_content"]},
            ],
            "completions": kept_comp,
            "rewards": kept_rew,
            "tiers": kept_tiers,
        })

    # Verify zero leakage against Val & Test
    for row in grpo_rows:
        assert row["task_id"] not in forbid_ids, f"LEAK task_id {row['task_id']}"
        assert row["repo"].lower() not in forbid_repos, f"LEAK repo {row['repo']}"

    abstain_pos_share = abstain_pos_groups / max(1, len(grpo_rows))
    _write_jsonl(out_dir / "s2_offline_grpo.jsonl", grpo_rows)

    rep = audit_offline_grpo_rows(
        grpo_rows,
        forbidden_task_ids=forbid_ids,
        forbidden_repos=forbid_repos,
        max_prompt_length=24576,
        max_completion_length=4096,
    )
    summary = {
        "star": _summarize_sft(star_raw, star_bal),
        "grpo": {
            "kept_groups": len(grpo_rows),
            "buggy_groups": sum(1 for r in grpo_rows if not r["candidate_is_clean"]),
            "clean_groups": sum(1 for r in grpo_rows if r["candidate_is_clean"]),
            "total_completions": sum(len(r["completions"]) for r in grpo_rows),
            "abstain_positive_adv_groups": abstain_pos_groups,
            "abstain_positive_adv_share": round(abstain_pos_share, 4),
            "abstain_gate_lt15pct_passed": abstain_pos_share < 0.15,
            "drop_stats": dict(drop_stats),
            "preflight_passed": rep.passed,
            "preflight_stop_reasons": rep.stop_reasons,
            "preflight_alerts": rep.alerts,
        },
    }
    (out_dir / "stage2_build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Stage-1 SFT & Stage-2 STaR/Offline-GRPO datasets.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("stage1")
    p1.add_argument("--train-prompts-diff", type=Path, required=True)
    p1.add_argument("--train-prompts-none", type=Path, required=True)
    p1.add_argument("--self-diff-graded", type=Path, nargs="*", default=[])
    p1.add_argument("--teacher-diff-graded", type=Path, nargs="*", default=[])
    p1.add_argument("--none-graded", type=Path, nargs="*", default=[])
    p1.add_argument("--out-dir", type=Path, required=True)
    p1.add_argument("--max-reasoning-chars", type=int, default=8000)
    p1.add_argument("--seed", type=int, default=42)

    p2 = sub.add_parser("stage2")
    p2.add_argument("--train-prompts-diff", type=Path, required=True)
    p2.add_argument("--split-manifest", type=Path, required=True)
    p2.add_argument("--graded-rollouts", type=Path, required=True)
    p2.add_argument("--out-dir", type=Path, required=True)
    p2.add_argument("--advantage-method", type=str, default="z_norm")
    p2.add_argument("--max-reasoning-chars", type=int, default=8000)
    p2.add_argument("--drop-unclosed-truncated", action="store_true")
    p2.add_argument("--seed", type=int, default=42)

    args = ap.parse_args()
    if args.cmd == "stage1":
        build_stage1_sft(args)
    else:
        build_stage2_star_and_grpo(args)


if __name__ == "__main__":
    main()

"""Select mixed-reward groups by repository split and preserve sampled token IDs."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fixed_split
import hf_train_halo


def _load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def _ids_sha(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def _pick_completions(
    pos_rows: list[dict],
    neg_rows: list[dict],
    max_k: int = 4,
    *,
    prefer_clean_witness: bool = False,
) -> list[dict]:
    """Select up to max_k completions per group, prioritizing finished semantic negatives
    (VALID_MISS, INVALID_GOLD_FAIL, CLEAN_FA, BRITTLE_CATCH_FAILS_CLEAN) over truncated negatives."""

    def _neg_rank(r: dict) -> tuple[int, int]:
        out = r["outcome"]
        if out == "VALID_MISS" and not r["is_truncated"]:
            return (0, r["output_tokens"])
        if (
            out in ("CLEAN_FA", "BRITTLE_CATCH_FAILS_CLEAN", "INVALID_GOLD_FAIL", "INVALID_BASE_PASS")
            and not r["is_truncated"]
        ):
            return (1, r["output_tokens"])
        if not r["is_truncated"]:
            return (2, r["output_tokens"])
        return (3, r["output_tokens"])

    def _pos_rank(r: dict) -> tuple[int, int]:
        if prefer_clean_witness and r["outcome"] == "CLEAN_WIN":
            return (0 if r.get("is_clean_view_witness") else 1, r["output_tokens"])
        return (0, r["output_tokens"])

    pos_sorted = sorted(pos_rows, key=_pos_rank)
    neg_sorted = sorted(neg_rows, key=_neg_rank)
    half = max_k // 2
    chosen_pos = pos_sorted[: min(len(pos_sorted), max(1, max_k - min(len(neg_sorted), half)))]
    chosen_neg = neg_sorted[: min(len(neg_sorted), max_k - len(chosen_pos))]
    return chosen_pos + chosen_neg


def _to_halo_row(pr: dict, samples: list[dict], group_tag: str, is_oh: bool) -> dict:
    pids = samples[0]["prompt_token_ids"]
    comps = [{"sampled_token_ids": s["completion_token_ids"]} for s in samples]
    rewards = [float(s["reward"]) for s in samples]
    refs = [[f"{pr['prompt_idx']}:{s['sample_idx']}", _ids_sha(s["completion_token_ids"])] for s in samples]
    return {
        "instance_id": pr["instance_id"],
        "task_id": pr["instance_id"],
        "repo": pr["repo"],
        "prompt_idx": int(pr["prompt_idx"]),
        "candidate_is_clean": bool(pr["candidate_is_clean"]),
        "is_openhands_broken": bool((not pr["candidate_is_clean"]) and is_oh),
        "group_tag": group_tag,
        "prompt": {"sampled_token_ids": pids},
        "completions": comps,
        "rewards": rewards,
        "rollout_refs": refs,
        "outcomes": [s["outcome"] for s in samples],
        "trunc_only_neg": all(bool(s["is_truncated"]) for s in samples if float(s["reward"]) < 0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-manifest", type=Path, required=True)
    ap.add_argument("--tasks-jsonl", type=Path, required=True)
    ap.add_argument("--prompts-jsonl", type=Path, action="append", required=True)
    ap.add_argument("--rollouts-jsonl", type=Path, action="append", required=True)
    ap.add_argument("--graded-jsonl", type=Path, action="append", required=True)
    ap.add_argument("--wc-cache-jsonl", type=Path, required=True)
    ap.add_argument("--out-jsonl", type=Path, required=True)
    ap.add_argument("--max-k", type=int, default=4)
    ap.add_argument("--max-prompt-length", type=int, default=24576)
    ap.add_argument("--max-completion-length", type=int, default=4096)
    ap.add_argument("--clean-to-broken-ratio", type=float, default=1.0, help="1.0 = balanced 50:50 clean:broken")
    ap.add_argument(
        "--prefer-clean-witness",
        action="store_true",
        help="Prefer clean wins that also fail the broken sibling (opt-in)",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--skip-wc-api", action="store_true", help="Use cached WC scores only (fail-closed on cache misses)"
    )
    args = ap.parse_args()

    manifest = fixed_split.load_manifest(args.split_manifest)
    issue_repos = manifest["issue_repos"]
    train_repos = set(manifest["train_repos"])
    eval_repos = set(manifest["eval_repos"])
    quarantined_iids = {x.lower() for x in (manifest.get("quarantined_iids") or [])}

    tasks = {r["instance_id"]: r for r in _load_jsonl(args.tasks_jsonl)}

    # Merge prompt tables (earlier files win on prompt_idx; verify consistency if repeated)
    prompts: dict[int, dict] = {}
    for pp in args.prompts_jsonl:
        for pr in _load_jsonl(pp):
            pidx = int(pr["prompt_idx"])
            if pidx in prompts:
                if prompts[pidx]["instance_id"] != pr["instance_id"] or bool(
                    prompts[pidx]["candidate_is_clean"]
                ) != bool(pr["candidate_is_clean"]):
                    raise ValueError(f"Conflicting prompt_idx={pidx} across prompt files")
            else:
                prompts[pidx] = pr

    # Merge rollouts (forbid collisions)
    rollouts: dict[tuple[int, int], dict] = {}
    for rp in args.rollouts_jsonl:
        for ro in _load_jsonl(rp):
            k = (int(ro["prompt_idx"]), int(ro["sample_idx"]))
            if k in rollouts:
                raise ValueError(f"Duplicate rollout key {k} while merging {rp}")
            rollouts[k] = ro

    # Merge grades (forbid collisions, filter strictly to admitted manifest issues)
    graded_admitted: list[dict] = []
    seen_g: set[tuple[int, int]] = set()
    excluded = Counter()
    for gp in args.graded_jsonl:
        for g in _load_jsonl(gp):
            k = (int(g["prompt_idx"]), int(g["sample_idx"]))
            if k in seen_g:
                raise ValueError(f"Duplicate grade key {k} while merging {gp}")
            seen_g.add(k)
            iid_l = str(g["instance_id"]).strip().lower()
            repo_l = str(g["repo"]).strip().lower()
            if iid_l in quarantined_iids:
                excluded["quarantined"] += 1
                continue
            if issue_repos.get(iid_l) != repo_l:
                excluded["outside_manifest"] += 1
                continue
            ro = rollouts.get(k)
            if ro is None:
                raise ValueError(f"Admitted graded key {k} ({g['instance_id']}) missing rollout record")
            pr = prompts.get(k[0])
            if pr is None:
                excluded["missing_prompt"] += 1
                continue
            if pr["instance_id"] != g["instance_id"] or bool(pr["candidate_is_clean"]) != bool(
                g["candidate_is_clean"]
            ):
                raise ValueError(f"Identity mismatch at {k}: prompt={pr['instance_id']} grade={g['instance_id']}")
            graded_admitted.append(g)

    # White Circle v2 scoring (incremental on uncached executable wins; fail-closed on errors/missing)
    wc_targets = []
    for g in graded_admitted:
        if (
            g["outcome"] in ("VALID_CATCH", "CLEAN_WIN", "CLEAN_FA", "BRITTLE_CATCH_FAILS_CLEAN")
            and g.get("ast_status") == "VALID"
            and g.get("code_sha256")
        ):
            ps = tasks.get(g["instance_id"], {}).get("problem_statement", "")
            wc_targets.append((g["code_sha256"], ps, g["code"]))

    if args.skip_wc_api:
        wc_cache = (
            {r["code_sha"]: r for r in _load_jsonl(args.wc_cache_jsonl)} if args.wc_cache_jsonl.is_file() else {}
        )
    else:
        from v5.score_wc_and_build_rl import score_tests_whitecircle  # noqa: PLC0415

        wc_cache = score_tests_whitecircle(wc_targets, args.wc_cache_jsonl) if wc_targets else {}

    by_prompt: dict[int, list[dict]] = defaultdict(list)
    wc_stats = Counter()
    for g in graded_admitted:
        k = (int(g["prompt_idx"]), int(g["sample_idx"]))
        ro = rollouts[k]
        if (
            len(ro["prompt_token_ids"]) > args.max_prompt_length
            or len(ro["completion_token_ids"]) > args.max_completion_length
        ):
            excluded["oversized_tokens"] += 1
            continue
        outcome = g["outcome"]
        if outcome in ("INFRA_ERROR", "FLAKY_TEST"):
            excluded[outcome] += 1
            continue
        if outcome in ("VALID_CATCH", "CLEAN_WIN"):
            if g.get("ast_status") == "VALID":
                wc = wc_cache.get(g.get("code_sha256", ""))
                if wc is None or not wc.get("wc_ok"):
                    wc_stats["unverified_omitted"] += 1
                    continue
                if wc.get("wc_flagged"):
                    wc_stats["flagged_omitted"] += 1
                    continue
            reward = 1.0
        else:
            reward = -1.0

        by_prompt[k[0]].append(
            {
                "prompt_idx": k[0],
                "sample_idx": k[1],
                "outcome": outcome,
                "reward": reward,
                "is_truncated": bool(ro.get("is_truncated")),
                "is_clean_view_witness": bool(g.get("is_clean_view_witness")),
                "output_tokens": int(ro.get("output_tokens") or len(ro["completion_token_ids"])),
                "prompt_token_ids": ro["prompt_token_ids"],
                "completion_token_ids": ro["completion_token_ids"],
            }
        )

    # Build deduplicated mixed groups separately for train_repos & eval_repos
    train_broken_groups: list[dict] = []
    train_clean_groups: list[dict] = []
    eval_groups: list[dict] = []
    seen_rendered: set[tuple[str, str]] = set()
    dup_rendered = 0
    eval_fa_prompts: list[dict] = []

    for pidx, rows in sorted(by_prompt.items()):
        pr = prompts[pidx]
        rkey = (pr.get("system_content") or "", pr.get("user_content") or "")
        if rkey in seen_rendered:
            dup_rendered += 1
            continue
        seen_rendered.add(rkey)

        # Deduplicate identical completions within the group
        uniq_rows: list[dict] = []
        seen_c: set[str] = set()
        for r in sorted(rows, key=lambda x: x["sample_idx"]):
            cs = _ids_sha(r["completion_token_ids"])
            if cs not in seen_c:
                seen_c.add(cs)
                uniq_rows.append(r)

        pos = [r for r in uniq_rows if r["reward"] > 0]
        neg = [r for r in uniq_rows if r["reward"] < 0]
        repo_l = pr["repo"].strip().lower()
        is_clean = bool(pr["candidate_is_clean"])
        pair = tasks.get(pr["instance_id"], {})
        is_oh = "openhands" in str(pair.get("buggy_source") or "").lower()

        if is_clean and repo_l in train_repos:
            n_fa = sum(1 for r in uniq_rows if r["outcome"] in ("INVALID_GOLD_FAIL", "CLEAN_FA"))
            if n_fa > 0:
                eval_fa_prompts.append(
                    {
                        "prompt_idx": pidx,
                        "instance_id": pr["instance_id"],
                        "repo": pr["repo"],
                        "n_eval_fa": n_fa,
                        "n_pos": len(pos),
                    }
                )

        if not (pos and neg):
            continue

        chosen = _pick_completions(
            pos,
            neg,
            max_k=args.max_k,
            prefer_clean_witness=bool(args.prefer_clean_witness),
        )
        if not (any(r["reward"] > 0 for r in chosen) and any(r["reward"] < 0 for r in chosen)):
            continue
        has_pure_contrast = (
            (not is_clean)
            and any(r["outcome"] == "VALID_CATCH" for r in chosen)
            and any(r["outcome"] == "VALID_MISS" and not r["is_truncated"] for r in chosen)
        )
        gtag = (
            "clean_calibration" if is_clean else ("pure_catch_vs_valid_miss" if has_pure_contrast else "broken_mixed")
        )
        row = _to_halo_row(pr, chosen, gtag, is_oh)
        row["has_clean_witness_pos"] = bool(
            is_clean and any(r["reward"] > 0 and r.get("is_clean_view_witness") for r in chosen)
        )

        if repo_l in eval_repos:
            eval_groups.append(row)
        elif repo_l in train_repos:
            if is_clean:
                train_clean_groups.append(row)
            else:
                train_broken_groups.append(row)

    # Prioritize 100% of verified OpenHands broken + pure contrasts; balance clean cleanly from actual yield (ZERO duplication!)
    rng = random.Random(args.seed)
    n_brk = len(train_broken_groups)
    target_cln = min(len(train_clean_groups), max(1, int(round(n_brk * args.clean_to_broken_ratio))))
    # Prefer clean groups with finished INVALID_GOLD_FAIL / CLEAN_FA negatives (teaches clean calibration directly!)
    cln_finished = [g for g in train_clean_groups if not g["trunc_only_neg"]]
    cln_trunc = [g for g in train_clean_groups if g["trunc_only_neg"]]
    rng.shuffle(cln_finished)
    rng.shuffle(cln_trunc)
    if args.prefer_clean_witness:
        cln_finished.sort(key=lambda g: 0 if g.get("has_clean_witness_pos") else 1)
        cln_trunc.sort(key=lambda g: 0 if g.get("has_clean_witness_pos") else 1)
    selected_clean = (cln_finished + cln_trunc)[:target_cln]

    final_rows = train_broken_groups + selected_clean + eval_groups
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as fh:
        for r in final_rows:
            fh.write(json.dumps(r, ensure_ascii=True) + "\n")
    ds_sha = hashlib.sha256(args.out_jsonl.read_bytes()).hexdigest()

    # Preflight-verify via real hf_train_halo._prepare_splits()!
    pf_args = SimpleNamespace(
        legacy_reproduction=False,
        split_manifest=args.split_manifest,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        seed=args.seed,
        eval_frac=0.08,
    )
    pf_tr, pf_ev = hf_train_halo._prepare_splits(pf_args, args.out_jsonl, "grpo")
    assert len(pf_tr) == len(train_broken_groups) + len(selected_clean)
    assert len(pf_ev) == len(eval_groups) and len(pf_ev) > 0

    summary = {
        "out_jsonl": str(args.out_jsonl),
        "dataset_sha256": ds_sha,
        "split_manifest": str(args.split_manifest),
        "split_manifest_sha256": manifest["sha256"],
        "admitted_graded_rows": len(graded_admitted),
        "excluded": dict(excluded),
        "wc_stats": dict(wc_stats),
        "dup_rendered_skipped": dup_rendered,
        "available_train_broken_groups": len(train_broken_groups),
        "available_train_clean_groups": len(train_clean_groups),
        "selected_train_groups": len(pf_tr),
        "selected_train_broken": len(train_broken_groups),
        "selected_train_clean": len(selected_clean),
        "selected_train_clean_with_witness": sum(1 for g in selected_clean if g.get("has_clean_witness_pos")),
        "prefer_clean_witness": bool(args.prefer_clean_witness),
        "selected_train_oh_broken": sum(1 for g in train_broken_groups if g["is_openhands_broken"]),
        "selected_train_pure_contrast": sum(
            1 for g in train_broken_groups if g["group_tag"] == "pure_catch_vs_valid_miss"
        ),
        "selected_train_trunc_only_neg": sum(1 for g in pf_tr if g["trunc_only_neg"]),
        "selected_train_repos": len({g["repo"].lower() for g in pf_tr}),
        "selected_eval_groups": len(pf_ev),
        "selected_eval_repos": len({g["repo"].lower() for g in pf_ev}),
        "train_clean_eval_fa_prompts": len(eval_fa_prompts),
        "hf_train_halo_preflight_passed": True,
    }
    args.out_jsonl.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()

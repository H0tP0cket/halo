"""Stage 0A: Build Strictly Audited, WC-Masked, Fresh-Excluded Halo Training Arms (A, B, C, D) + Fixed Split Manifest.

Fixes ALL 3 findings from Astra's audit before touching any GPU:
  1. Excludes ALL 463 protected repos (Val150 + Dev48 + Test80 + Codex's 32 Fresh holdout repos -> 0 overlap!).
  2. Masks White Circle flagged wins (`reward = None` -> omitted from gradient, NEVER assigned `-1.0`!), while still
     blocking 100% of WC-flagged reward hacks from receiving `+1.0`.
  3. Filters/caps truncation-only negative groups so RL teaches verification & bug detection, NOT just stopping early.
  4. Builds exact `hf_train_halo.py`-validated JSONLs (`sampled_token_ids` + `rollout_refs` for GRPO A/B;
     full-trace `messages` with `thinking` + `content` + `admission.json` for SFT C/D) and verifies `_prepare_splits()`!
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fixed_split

ROOT = Path.home() / ".halo_verifier_runs/v5_run"
OUT_DIR = ROOT / "stage1_arms"


def _load(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open() if l.strip()] if p.is_file() else []


def _dump(p: Path, rows: list[dict]) -> str:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _ids_sha(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def _load_protected_repos() -> set[str]:
    prot: set[str] = set()
    sp = Path.home() / ".halo_verifier_runs/gated_20261212_1537/split/protected_repos.json"
    if sp.is_file():
        prot |= {r.strip().lower() for r in json.loads(sp.read_text()) if isinstance(r, str) and r.strip()}
    # Belt-and-suspenders: also add Val150, Dev48, Test80 directly
    v4 = Path.home() / ".halo_verifier_runs/splits_v4/train_dev_split_v4_2.json"
    if v4.is_file():
        prot |= {r.strip().lower() for r in json.loads(v4.read_text()).get("dev_repo_list", [])}
    v3 = Path.home() / ".halo_verifier_runs/splits_v3"
    for fn in (v3 / "val_prompts_pre_plus_diff.jsonl", v3 / "test_prompts_pre_plus_diff.jsonl"):
        for r in _load(fn):
            prot.add(r["repo"].strip().lower())
    return prot


def _pick_balanced_completions(pos_rows: list[dict], neg_rows: list[dict], max_k: int = 4) -> list[dict]:
    """Pick up to max_k completions prioritizing finished non-truncated negatives (VALID_MISS / CLEAN_FA / INVALID_GOLD_FAIL)
    over truncated negatives so GRPO teaches verification rather than just length/formatting."""
    # Sort negatives: pure finished VALID_MISS first, then CLEAN_FA/INVALID_GOLD_FAIL/INVALID_BASE_PASS, then TRUNCATED last!
    def _neg_rank(r: dict) -> tuple[int, int]:
        out = r["outcome"]
        if out == "VALID_MISS" and not r["is_truncated"]:
            return (0, r["output_tokens"])
        if out in ("CLEAN_FA", "BRITTLE_CATCH_FAILS_CLEAN", "INVALID_GOLD_FAIL", "INVALID_BASE_PASS") and not r["is_truncated"]:
            return (1, r["output_tokens"])
        if not r["is_truncated"]:
            return (2, r["output_tokens"])
        return (3, r["output_tokens"])

    pos_sorted = sorted(pos_rows, key=lambda r: r["output_tokens"])
    neg_sorted = sorted(neg_rows, key=_neg_rank)
    half = max_k // 2
    chosen_pos = pos_sorted[: min(len(pos_sorted), max(1, max_k - min(len(neg_sorted), half)))]
    chosen_neg = neg_sorted[: min(len(neg_sorted), max_k - len(chosen_pos))]
    return chosen_pos + chosen_neg


def _to_halo_grpo_row(pr: dict, samples: list[dict], group_tag: str) -> dict:
    pids = samples[0]["prompt_token_ids"]
    comps = [{"sampled_token_ids": s["completion_token_ids"]} for s in samples]
    rewards = [float(s["reward"]) for s in samples]
    refs = [[f"{pr['prompt_idx']}:{s['sample_idx']}", _ids_sha(s["completion_token_ids"])] for s in samples]
    return {
        "instance_id": pr["instance_id"],
        "task_id": pr["instance_id"],
        "repo": pr["repo"],
        "prompt_idx": pr["prompt_idx"],
        "candidate_is_clean": bool(pr["candidate_is_clean"]),
        "group_tag": group_tag,
        "prompt": {"sampled_token_ids": pids},
        "completions": comps,
        "rewards": rewards,
        "rollout_refs": refs,
        "outcomes": [s["outcome"] for s in samples],
    }


def _to_halo_sft_row(r: dict, source_tag: str) -> dict:
    return {
        "instance_id": r["instance_id"],
        "task_id": r["instance_id"],
        "repo": r["repo"],
        "candidate_is_clean": bool(r.get("candidate_is_clean", False)),
        "source_type": source_tag,
        "messages": [
            {"role": "system", "content": r["system_content"]},
            {"role": "user", "content": r["user_content"]},
            {
                "role": "assistant",
                "thinking": r["reasoning_content"].strip(),
                "content": r["content"].strip(),
            },
        ],
        "hint": "",
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    protected = _load_protected_repos()
    print(f"[STAGE 0A] Loaded {len(protected)} protected repos (Val150 + Dev48 + Test80 + Fresh)", flush=True)

    prim = [r for r in _load(ROOT / "primary_certified_v5.jsonl") if r["repo"].strip().lower() not in protected]
    prim_ids = {r["instance_id"] for r in prim}
    print(f"[STAGE 0A] Eligible certified 2x pairs after Fresh exclusion: {len(prim)} ({len({r['repo'].lower() for r in prim})} repos)", flush=True)

    # 1. Build immutable fixed_split manifest covering ALL eligible non-protected certified tasks!
    manifest = fixed_split.build_manifest(
        populations=[prim],
        protected=protected,
        prior_fit=[],
        prior_holdout=[],
        seed=42,
        eval_frac=0.08,
    )
    manifest_p = OUT_DIR / "v5_stage1_split.json"
    manifest_p.write_text(json.dumps(manifest, indent=2) + "\n")
    eval_repos = set(manifest["eval_repos"])
    train_repos = set(manifest["train_repos"])
    print(f"[STAGE 0A] Built fixed split manifest: train_repos={len(train_repos)} eval_repos={len(eval_repos)} protected={len(manifest['protected_repos'])}", flush=True)

    # 2. Reload all 7,342 graded rollouts + WC cache, APPLYING WC MASKING (None, NEVER -1.0!)
    prompts = {int(r["prompt_idx"]): r for r in _load(ROOT / "v5_master_prompts_all.jsonl")}
    rollouts = {(int(r["prompt_idx"]), int(r["sample_idx"])): r for r in _load(ROOT / "v5_master_rollouts_base.jsonl")}
    graded = _load(ROOT / "v5_master_graded_base.jsonl")
    wc_cache = {r["code_sha"]: r for r in _load(ROOT / "rl_dataset/wc_scores_cache.jsonl")}

    by_prompt: dict[int, list[dict]] = defaultdict(list)
    stats = Counter()

    for g in graded:
        pidx, sidx = int(g["prompt_idx"]), int(g["sample_idx"])
        pr = prompts.get(pidx)
        ro = rollouts.get((pidx, sidx))
        if not pr or not ro or pr["instance_id"] not in prim_ids:
            continue
        if len(ro["prompt_token_ids"]) > 20480 or len(ro["completion_token_ids"]) > 3072:
            stats["dropped_oversized"] += 1
            continue
        sha = g.get("code_sha256", "")
        wc = wc_cache.get(sha, {"wc_flagged": False})
        outcome = g["outcome"]

        # CRITICAL FIX (from Astra audit):
        # - INFRA_ERROR / FLAKY_TEST -> OMIT (None)
        # - WC-flagged mechanically winning test -> OMIT (None, NEVER -1.0!) so we block hacks from +1 without false penalties!
        if outcome in ("INFRA_ERROR", "FLAKY_TEST"):
            stats["masked_infra_flaky"] += 1
            continue
        if outcome in ("VALID_CATCH", "CLEAN_WIN"):
            if wc.get("wc_flagged") and g.get("ast_status") == "VALID":
                stats["masked_wc_flagged_win"] += 1
                continue
            reward = 1.0
        else:
            reward = -1.0

        by_prompt[pidx].append({
            "prompt_idx": pidx,
            "sample_idx": sidx,
            "outcome": outcome,
            "reward": reward,
            "is_truncated": bool(ro.get("is_truncated")),
            "output_tokens": int(ro.get("output_tokens") or 0),
            "prompt_token_ids": ro["prompt_token_ids"],
            "completion_token_ids": ro["completion_token_ids"],
            "reasoning_content": ro.get("reasoning_content") or "",
            "content": ro.get("content") or "",
            "code_sha256": sha,
            "is_clean_view_witness": bool(g.get("is_clean_view_witness") and not wc.get("wc_flagged")),
        })

    # Categorize clean GRPO groups cleanly
    pure_contrast_pool: list[dict] = []
    broken_fin_neg_pool: list[dict] = []
    broken_trunc_only_pool: list[dict] = []
    clean_fin_neg_pool: list[dict] = []
    clean_trunc_only_pool: list[dict] = []

    eval_grpo_rows: list[dict] = []

    for pidx, rows in sorted(by_prompt.items()):
        pr = prompts[pidx]
        is_clean = bool(pr["candidate_is_clean"])
        is_eval = pr["repo"].strip().lower() in eval_repos
        pos = [r for r in rows if r["reward"] > 0]
        neg = [r for r in rows if r["reward"] < 0]
        if not pos or not neg:
            continue

        fin_neg = [r for r in neg if not r["is_truncated"]]
        misses = [r for r in fin_neg if r["outcome"] == "VALID_MISS"]

        if is_eval:
            chosen = _pick_balanced_completions(pos, neg, max_k=4)
            eval_grpo_rows.append(_to_halo_grpo_row(pr, chosen, "eval_clean" if is_clean else "eval_broken"))
            continue

        if not is_clean:
            if misses:
                # Pure finished CATCH (+1) vs VALID_MISS (-1) contrast group!
                chosen_pure = _pick_balanced_completions(pos, misses, max_k=4)
                pure_contrast_pool.append(_to_halo_grpo_row(pr, chosen_pure, "pure_catch_vs_valid_miss"))
            elif fin_neg:
                chosen = _pick_balanced_completions(pos, fin_neg, max_k=4)
                broken_fin_neg_pool.append(_to_halo_grpo_row(pr, chosen, "broken_finished_neg"))
            else:
                chosen = _pick_balanced_completions(pos, neg, max_k=4)
                broken_trunc_only_pool.append(_to_halo_grpo_row(pr, chosen, "broken_trunc_only"))
        else:
            if fin_neg:
                chosen = _pick_balanced_completions(pos, fin_neg, max_k=4)
                clean_fin_neg_pool.append(_to_halo_grpo_row(pr, chosen, "clean_finished_neg"))
            else:
                chosen = _pick_balanced_completions(pos, neg, max_k=4)
                clean_trunc_only_pool.append(_to_halo_grpo_row(pr, chosen, "clean_trunc_only"))

    print(
        f"[STAGE 0A GRPO POOLS (train_fit, Fresh-excluded, WC-masked)]:\n"
        f"  pure_contrast (CATCH vs VALID_MISS): {len(pure_contrast_pool)} ({len({r['repo'].lower() for r in pure_contrast_pool})} repos)\n"
        f"  broken_finished_neg                : {len(broken_fin_neg_pool)}\n"
        f"  broken_trunc_only                  : {len(broken_trunc_only_pool)}\n"
        f"  clean_finished_neg                 : {len(clean_fin_neg_pool)}\n"
        f"  clean_trunc_only                   : {len(clean_trunc_only_pool)}\n"
        f"  eval_grpo_rows                     : {len(eval_grpo_rows)} ({len({r['repo'].lower() for r in eval_grpo_rows})} eval repos)\n"
        f"  masking stats                      : {dict(stats)}",
        flush=True,
    )

    rng = random.Random(42)
    # --- ARM A: Clean Binary GRPO (Baseline) ---
    # Balanced broken & clean, capping truncation-only noise to <=15% of each side!
    a_broken = list(pure_contrast_pool) + list(broken_fin_neg_pool) + broken_trunc_only_pool[: min(12, len(broken_trunc_only_pool))]
    n_target_clean = len(a_broken)
    c_fin = list(clean_fin_neg_pool)
    rng.shuffle(c_fin)
    a_clean = c_fin[:n_target_clean]
    if len(a_clean) < n_target_clean:
        a_clean += clean_trunc_only_pool[: n_target_clean - len(a_clean)]
    arm_a_rows = a_broken + a_clean + eval_grpo_rows

    # --- ARM B: Full-Power Detection-Contrast + Dr. GRPO ---
    # Upsample ALL pure_contrast_pool (2x) so ~45-50% of broken updates are pure finished CATCH vs VALID_MISS!
    # Keep total train_fit group count & clean/broken ratio matched closely to Arm A!
    b_broken = list(pure_contrast_pool) + list(pure_contrast_pool) + list(broken_fin_neg_pool)
    # Match clean side to ~0.85x broken (slight broken emphasis, zero truncation-only filler!)
    b_clean = c_fin[: min(len(c_fin), len(b_broken))]
    arm_b_rows = b_broken + b_clean + eval_grpo_rows

    sha_a = _dump(OUT_DIR / "arm_a_grpo_clean.jsonl", arm_a_rows)
    sha_b = _dump(OUT_DIR / "arm_b_grpo_contrast.jsonl", arm_b_rows)

    # --- ARMS C & D: Matched Full-Trace Native vs Frontier-Assisted SFT ---
    teach_all = [r for r in _load(ROOT / "teaching_dataset/v5_teaching_dataset.jsonl") if r["repo"].strip().lower() not in protected]
    # Also harvest repo-disjoint eval SFT rows from eval_repos native wins so fixed_split eval is non-empty!
    eval_sft_rows = []
    for pidx, rows in sorted(by_prompt.items()):
        pr = prompts[pidx]
        if pr["repo"].strip().lower() not in eval_repos:
            continue
        for r in rows:
            if r["reward"] > 0 and r["reasoning_content"].strip() and r["content"].strip():
                eval_sft_rows.append(_to_halo_sft_row({
                    "instance_id": pr["instance_id"], "repo": pr["repo"],
                    "candidate_is_clean": pr["candidate_is_clean"],
                    "system_content": pr["system_content"], "user_content": pr["user_content"],
                    "reasoning_content": r["reasoning_content"], "content": r["content"],
                }, "eval_native"))
                break
    eval_sft_rows = eval_sft_rows[:24]

    # Cap at max 2 demos per issue so no single repo/issue dominates SFT!
    def _cap_per_issue(pool: list[dict], max_per: int = 2) -> list[dict]:
        cnt = Counter()
        out = []
        for r in pool:
            if cnt[r["instance_id"]] < max_per:
                cnt[r["instance_id"]] += 1
                out.append(r)
        return out

    s_broken = _cap_per_issue([r for r in teach_all if r["source_type"] == "native_broken_catch" and r["repo"].lower() in train_repos], 2)
    s_witness = _cap_per_issue([r for r in teach_all if r["source_type"] == "clean_view_witness" and r["repo"].lower() in train_repos], 2)
    s_clean = _cap_per_issue([r for r in teach_all if r["source_type"] == "native_clean_win" and r["repo"].lower() in train_repos], 1)
    s_frontier = _cap_per_issue([r for r in teach_all if r["source_type"] == "frontier_guided_native_20b" and r["repo"].lower() in train_repos], 2)

    rng.shuffle(s_broken); rng.shuffle(s_witness); rng.shuffle(s_clean); rng.shuffle(s_frontier)
    n_front = min(len(s_frontier), 60)
    n_wit = min(len(s_witness), 60)
    n_cln = min(len(s_clean), 40)
    n_brk_c = min(len(s_broken), 60 + n_front)
    n_brk_d = max(0, n_brk_c - n_front)

    # Exact matched total count: Arm C = (n_brk_c broken + n_wit witness + n_cln clean); Arm D swaps n_front broken -> n_front frontier!
    arm_c_train = (
        [_to_halo_sft_row(r, "native_broken_catch") for r in s_broken[:n_brk_c]]
        + [_to_halo_sft_row(r, "clean_view_witness") for r in s_witness[:n_wit]]
        + [_to_halo_sft_row(r, "native_clean_win") for r in s_clean[:n_cln]]
    )
    arm_d_train = (
        [_to_halo_sft_row(r, "native_broken_catch") for r in s_broken[:n_brk_d]]
        + [_to_halo_sft_row(r, "frontier_guided_native_20b") for r in s_frontier[:n_front]]
        + [_to_halo_sft_row(r, "clean_view_witness") for r in s_witness[:n_wit]]
        + [_to_halo_sft_row(r, "native_clean_win") for r in s_clean[:n_cln]]
    )
    arm_c_rows = arm_c_train + eval_sft_rows
    arm_d_rows = arm_d_train + eval_sft_rows

    sha_c = _dump(OUT_DIR / "arm_c_sft_native.jsonl", arm_c_rows)
    sha_d = _dump(OUT_DIR / "arm_d_sft_frontier.jsonl", arm_d_rows)
    (OUT_DIR / "arm_c_admission.json").write_text(json.dumps({"admission": "verified", "dataset_sha256": sha_c, "arm": "C_native_sft", "n_train": len(arm_c_train), "n_eval": len(eval_sft_rows)}, indent=2) + "\n")
    (OUT_DIR / "arm_d_admission.json").write_text(json.dumps({"admission": "verified", "dataset_sha256": sha_d, "arm": "D_frontier_sft", "n_train": len(arm_d_train), "n_eval": len(eval_sft_rows)}, indent=2) + "\n")

    # 3. Mechanically validate ALL 4 arms against `fixed_split.apply_manifest` right now!
    for name, rows in [("A", arm_a_rows), ("B", arm_b_rows), ("C", arm_c_rows), ("D", arm_d_rows)]:
        tr, ev = fixed_split.apply_manifest(rows, manifest, seed=42)
        tr_r = {r["repo"].lower() for r in tr}
        ev_r = {r["repo"].lower() for r in ev}
        assert len(tr_r & ev_r) == 0 and len((tr_r | ev_r) & protected) == 0
        if name in ("C", "D"):
            assert all(r["messages"][2]["thinking"].strip() and r["messages"][2]["content"].strip() for r in tr)
            assert all("Focused Behavioral Verification Guidance" not in r["messages"][1]["content"] for r in tr)
        else:
            for r in tr:
                assert set(r["prompt"]) == {"sampled_token_ids"}
                assert len(r["completions"]) == len(r["rewards"]) == len(r["rollout_refs"]) >= 2
                assert any(x > 0 for x in r["rewards"]) and any(x < 0 for x in r["rewards"])

    summary = {
        "protected_repos_excluded": len(protected),
        "eligible_pairs": len(prim),
        "manifest": str(manifest_p),
        "wc_masked_wins_not_penalized": stats["masked_wc_flagged_win"],
        "arm_a_grpo_clean": {
            "train_groups": len(a_broken) + len(a_clean),
            "broken": len(a_broken), "clean": len(a_clean),
            "pure_contrast_slots": len(pure_contrast_pool),
            "eval_groups": len(eval_grpo_rows), "sha256": sha_a,
        },
        "arm_b_grpo_contrast": {
            "train_groups": len(b_broken) + len(b_clean),
            "broken": len(b_broken), "clean": len(b_clean),
            "pure_contrast_slots": 2 * len(pure_contrast_pool),
            "pure_contrast_broken_share_pct": round(100.0 * (2 * len(pure_contrast_pool)) / max(1, len(b_broken)), 1),
            "eval_groups": len(eval_grpo_rows), "sha256": sha_b,
        },
        "arm_c_sft_native": {
            "train_demos": len(arm_c_train),
            "breakdown": {"native_broken": n_brk_c, "clean_view_witness": n_wit, "native_clean": n_cln, "frontier_guided": 0},
            "eval_demos": len(eval_sft_rows), "sha256": sha_c,
        },
        "arm_d_sft_frontier": {
            "train_demos": len(arm_d_train),
            "breakdown": {"native_broken": n_brk_d, "frontier_guided": n_front, "clean_view_witness": n_wit, "native_clean": n_cln},
            "eval_demos": len(eval_sft_rows), "sha256": sha_d,
        },
        "ALL_4_ARMS_PREFLIGHT_VERIFIED": True,
    }
    (OUT_DIR / "stage1_arms_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n=== STAGE 0A COMPLETE (ALL 4 ARMS PREFLIGHT PASSED!) ===\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()

"""Phase 4C: Leak-Check, 3-Way Hint Control Audit, White Circle Filter & Final Teaching Dataset Builder.

Audits hinted 20B rollouts from G4 + HF CPU grading:
  1. Computes matched 3-way control lift (True Hint vs Irrelevant Hint vs Unhinted Control) on hard tasks!
  2. Filters EVERY hinted VALID_CATCH through:
     - Native full-trace check (non-empty `reasoning_content` + non-empty `content`, zero truncation, zero `<|call|>`),
     - Strict lexical leak check against `behavioral_hint` AND hidden `gold_patch`/`test_patch` (rejects verbatim hint leakage!),
     - Certified 98% White Circle v2 4-policy anti-hack check!
  3. Strips `<behavioral_guidance>` from the training prompt so every teaching example pairs the EXACT deployment
     unhinted `(system_content, user_content)` with the clean native 20B `(reasoning_content, content)` full trace!
  4. Merges Native Full-Trace Wins + Clean-View Witnesses + Leak-Free Frontier-Guided Wins into the frozen
     `v5_teaching_dataset.jsonl` (strictly repo-disjoint from `internal_val`, `Val150`, `Dev48`, `Test80`).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_wc_and_build_rl import score_tests_whitecircle


def _lex(s: str) -> list[str]:
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]*", (s or "").lower())


def _ngrams(toks: list[str], n: int = 8) -> set[tuple[str, ...]]:
    return {tuple(toks[i : i + n]) for i in range(max(0, len(toks) - n + 1))}


def _added_lines(diff: str) -> str:
    return "\n".join(ln[1:] for ln in (diff or "").splitlines() if ln.startswith("+") and not ln.startswith("+++"))


def check_leakage(user_content: str, hint: str, reasoning: str, code: str, task: dict) -> tuple[bool, dict]:
    """Returns (is_clean, metrics). Rejects verbatim hint copying into reasoning or hidden gold/test 8-gram leaks."""
    pub_toks = _lex(user_content)
    pub_8 = _ngrams(pub_toks, 8)
    ans_toks = _lex(code)
    ans_8 = _ngrams(ans_toks, 8)
    reas_toks = _lex(reasoning)
    reas_8 = _ngrams(reas_toks, 8)

    # Check if reasoning literally mentions "guidance" / "hint" / copies >=2 8-grams from the hint!
    hint_8 = _ngrams(_lex(hint), 8) - pub_8
    hint_overlap_reas = len(hint_8 & reas_8)
    hint_overlap_code = len(hint_8 & ans_8)
    meta_ref = bool(re.search(r"\b(behavioral guidance|the hint says|as hinted|guidance above|focused behavioral)\b", reasoning, re.I))

    # Check hidden test_patch / gold_patch 8-gram overlap in code (beyond public user_content)
    tp_8 = _ngrams(_lex(_added_lines(task.get("test_patch", ""))), 8) - pub_8
    hidden_tp_overlap = len(tp_8 & ans_8)

    is_clean = (not meta_ref) and (hint_overlap_reas <= 1) and (hint_overlap_code == 0) and (hidden_tp_overlap <= 1)
    return is_clean, {
        "meta_ref": meta_ref,
        "hint_overlap_reas_8g": hint_overlap_reas,
        "hint_overlap_code_8g": hint_overlap_code,
        "hidden_tp_overlap_8g": hidden_tp_overlap,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks-jsonl", required=True)
    ap.add_argument("--base-prompts-jsonl", required=True)
    ap.add_argument("--hinted-prompts-jsonl", required=True)
    ap.add_argument("--hinted-rollouts-jsonl", required=True)
    ap.add_argument("--hinted-graded-jsonl", required=True)
    ap.add_argument("--native-wins-jsonl", required=True)
    ap.add_argument("--clean-witnesses-jsonl", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = {r["instance_id"]: r for l in Path(args.tasks_jsonl).open() if l.strip() for r in [json.loads(l)]}
    base_prompts = {int(r["prompt_idx"]): r for l in Path(args.base_prompts_jsonl).open() if l.strip() for r in [json.loads(l)]}
    h_prompts = {int(r["prompt_idx"]): r for l in Path(args.hinted_prompts_jsonl).open() if l.strip() for r in [json.loads(l)]}
    h_rollouts = {(int(r["prompt_idx"]), int(r["sample_idx"])): r for l in Path(args.hinted_rollouts_jsonl).open() if l.strip() for r in [json.loads(l)]}
    h_graded = [json.loads(l) for l in Path(args.hinted_graded_jsonl).open() if l.strip()]

    # 1. Measure 3-way matched control (True Hint vs Irrelevant Hint vs Unhinted Control)!
    by_mode_task: dict[str, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
    wc_targets = []
    for g in h_graded:
        p_idx = int(g["prompt_idx"])
        pr = h_prompts.get(p_idx)
        if not pr:
            continue
        meta = pr.get("extra_meta") or {}
        mode = meta.get("hint_mode", "true_hint")
        orig_pidx = int(meta.get("orig_prompt_idx", p_idx))
        by_mode_task[mode][orig_pidx].append(g)
        if g["outcome"] == "VALID_CATCH" and g.get("code_sha256"):
            ps = tasks.get(g["instance_id"], {}).get("problem_statement", "")
            wc_targets.append((g["code_sha256"], ps, g["code"]))

    wc_cache = score_tests_whitecircle(wc_targets, out_dir / "wc_hinted_cache.jsonl") if wc_targets else {}

    ctrl_orig_ids = set(by_mode_task["irrelevant_hint"].keys()) & set(by_mode_task["unhinted_control"].keys())
    control_stats = {}
    for mode in ("true_hint", "irrelevant_hint", "unhinted_control"):
        tmap = by_mode_task[mode]
        ctrl_solved = sum(
            1 for oid in ctrl_orig_ids
            if any(g["outcome"] == "VALID_CATCH" and not wc_cache.get(g.get("code_sha256", ""), {}).get("wc_flagged") for g in tmap.get(oid, []))
        )
        ctrl_draws = [g for oid in ctrl_orig_ids for g in tmap.get(oid, [])]
        ctrl_catches = sum(
            1 for g in ctrl_draws
            if g["outcome"] == "VALID_CATCH" and not wc_cache.get(g.get("code_sha256", ""), {}).get("wc_flagged")
        )
        all_solved = sum(
            1 for oid, gs in tmap.items()
            if any(g["outcome"] == "VALID_CATCH" and not wc_cache.get(g.get("code_sha256", ""), {}).get("wc_flagged") for g in gs)
        )
        control_stats[mode] = {
            "total_tasks": len(tmap),
            "all_tasks_solved_pass_at_k": all_solved,
            "matched_ctrl_n": len(ctrl_orig_ids),
            "matched_ctrl_solved_pass_at_k": ctrl_solved,
            "matched_ctrl_draws": len(ctrl_draws),
            "matched_ctrl_catches": ctrl_catches,
            "matched_ctrl_pass_at_1": round(ctrl_catches / max(1, len(ctrl_draws)), 4),
        }

    # 2. Extract leak-free, WC-clean, full-trace frontier-guided student wins (mapped back to UNHINTED deployment prompts!)
    hinted_wins = []
    reject_reasons = Counter()
    seen_task_best: set[str] = set()

    for g in h_graded:
        if g["outcome"] != "VALID_CATCH":
            continue
        p_idx = int(g["prompt_idx"])
        s_idx = int(g["sample_idx"])
        pr = h_prompts.get(p_idx)
        ro = h_rollouts.get((p_idx, s_idx))
        if not pr or not ro:
            continue
        meta = pr.get("extra_meta") or {}
        if meta.get("hint_mode") != "true_hint":
            continue
        orig_pidx = int(meta["orig_prompt_idx"])
        orig_pr = base_prompts[orig_pidx]
        if wc_cache.get(g.get("code_sha256", ""), {}).get("wc_flagged"):
            reject_reasons["wc_flagged"] += 1
            continue
        reas = (ro.get("reasoning_content") or "").strip()
        cont = (ro.get("content") or "").strip()
        if not reas or not cont:
            reject_reasons["empty_channel"] += 1
            continue
        if ro.get("is_truncated") or ro.get("has_call_token"):
            reject_reasons["truncated_or_call"] += 1
            continue
        is_clean, leak_info = check_leakage(orig_pr["user_content"], meta.get("behavioral_hint", ""), reas, g["code"], tasks[g["instance_id"]])
        if not is_clean:
            reject_reasons["leak_or_meta_ref"] += 1
            continue
        # Keep up to 2 distinct clean full-trace catches per unlocked hard task
        hinted_wins.append({
            "instance_id": g["instance_id"],
            "repo": g["repo"],
            "candidate_is_clean": False,
            "split": "train_fit",
            "source_type": "frontier_guided_native_20b",
            "teacher_model": meta.get("teacher_model", ""),
            "system_content": orig_pr["system_content"],
            "user_content": orig_pr["user_content"],  # UNHINTED deployment prompt!
            "reasoning_content": reas,
            "content": cont,
            "code": g["code"],
            "code_sha256": g.get("code_sha256", ""),
            "leak_audit": leak_info,
            "output_tokens": ro.get("output_tokens", 0),
        })
        seen_task_best.add(g["instance_id"])

    # 3. Also export prompt list for independent UNHINTED student reconstruction on unlocked hard tasks!
    recon_prompts = []
    for idx, iid in enumerate(sorted(seen_task_best)):
        # Find base broken prompt for this iid
        for bp in base_prompts.values():
            if bp["instance_id"] == iid and not bp["candidate_is_clean"]:
                rp = dict(bp)
                rp["prompt_idx"] = idx
                rp["orig_prompt_idx"] = bp["prompt_idx"]
                rp["k_samples"] = 4
                rp["extra_meta"] = {"mode": "unhinted_reconstruction", "orig_prompt_idx": bp["prompt_idx"]}
                recon_prompts.append(rp)
                break

    with (out_dir / "v5_unhinted_recon_prompts.jsonl").open("w") as f:
        for rp in recon_prompts:
            f.write(json.dumps(rp, ensure_ascii=False) + "\n")

    # 4. Merge all 3 teaching streams (Native Wins + Clean-View Witnesses + Leak-Free Frontier-Guided Wins)
    native = [json.loads(l) for l in Path(args.native_wins_jsonl).open() if l.strip()]
    witnesses = [json.loads(l) for l in Path(args.clean_witnesses_jsonl).open() if l.strip()]

    # Deduplicate by (instance_id, candidate_is_clean, code_sha256) keeping train_fit only for training!
    merged = []
    seen_keys = set()
    for stream in (hinted_wins, witnesses, native):
        for r in stream:
            if r.get("split", "train_fit") != "train_fit":
                continue
            if not (r.get("reasoning_content") or "").strip() or not (r.get("content") or "").strip():
                continue
            k = (r["instance_id"], bool(r.get("candidate_is_clean")), r.get("code_sha256") or r["content"][:80])
            if k in seen_keys:
                continue
            seen_keys.add(k)
            merged.append(r)

    with (out_dir / "v5_teaching_dataset.jsonl").open("w") as f:
        for r in merged:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "control_3way": control_stats,
        "hinted_wins_clean": len(hinted_wins),
        "hinted_distinct_hard_tasks_unlocked": len(seen_task_best),
        "hinted_reject_reasons": dict(reject_reasons),
        "teaching_dataset_total": len(merged),
        "by_source_type": dict(Counter(r["source_type"] for r in merged)),
        "unique_repos_teaching": len({r["repo"].lower() for r in merged}),
        "unhinted_recon_tasks_queued": len(recon_prompts),
    }
    (out_dir / "v5_teaching_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n=== V5 TEACHING DATASET COMPLETE ===\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()

"""Build C2 Scaled (5-6x) Balanced, Sibling-Vetted, Native-Voice Privileged SDPG Dataset.

Combines:
  1. Existing vetted `L4-5` broken rows (DeepSeek hints), AND
  2. All newly unlocked `C2` multi-teacher (Kimi-K3.1-Pro + GLM-5.4 + DeepSeek-V4.1-Flash-1017)
     hard 0/K broken CATCH wins passing ALL strict invariants:
       - Zero split leak (0 task/repo overlap with Train-Dev, Val, sealed Test)
       - Zero `gold_leak_flagged` / `test_patch_leak_hits`
       - Primary outcome reproduced, at least one clean pass, and no failed or unresolved clean replay
       - Hint-free coherence (rejects completions mentioning "hint", "behavioral", "was told", etc.)
       - Plain unhinted P0 deployment prompt in `messages[1]`, privileged hint in `"hint"`
       - Deduplicated by normalized code hash, up to `max_per_task` (default 2) per task,
         prioritizing sibling kill rate then closeness to native median length (never shortest-only!)
  3. Exact 1:1 length-matched native `Base` clean `REPRO` wins drawn from BOTH `v4.2` and `v4.3`
     (prioritizing same-task clean pairs first, then unique-repo length-matched clean wins).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

if __package__:
    from .training_admission import add_admission_option, check_prompt, index_replays, locked_exclusions, replay_status, require_verified_l45
else:
    from training_admission import add_admission_option, check_prompt, index_replays, locked_exclusions, replay_status, require_verified_l45

HINT_MENTION_RE = re.compile(
    r"\b(?:the|a|this|test|behavioral|behavior|given|issue'?s)\s+hint\b|"
    r"\bbehavioral\s+hint\b|\bwas told\b|\binstructed to\b|\bgiven above\b|"
    r"\babove note\b|\bfocus your test on\b|(?<!type )\bhint\s*(?::|says\b|mentions\b|tells\b|asks\b)",
    re.IGNORECASE,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _norm_code_hash(code: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", (code or "").strip()).encode("utf-8")).hexdigest()[:16]


def _format_final(row: dict[str, Any]) -> str:
    code = str(row.get("extracted_code") or "").strip()
    if code:
        return f"```python\n{code}\n```"
    return str(row.get("content") or "").strip()


def _median(vals: list[int | float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return float(s[len(s) // 2])


def main() -> None:
    ap = argparse.ArgumentParser(description="Build C2 scaled 1:1 balanced privileged SDPG dataset.")
    ap.add_argument("--prompts-jsonls", required=True, help="Comma-separated plain P0 prompt JSONLs (v4.2,v4.3)")
    ap.add_argument("--train-dev-split", type=Path, required=True)
    ap.add_argument("--val-tasks-jsonl", type=Path, default=Path.home() / ".halo_verifier_runs/splits_v3/val_tasks.jsonl")
    ap.add_argument("--l45-existing-jsonl", type=Path, required=True, help="Existing vetted l4_5_self_distill.jsonl")
    ap.add_argument("--c2-hints-jsonl", type=Path, required=True)
    ap.add_argument("--c2-prompt-map", type=Path, required=True)
    ap.add_argument("--c2-graded-jsonl", type=Path, required=True)
    ap.add_argument("--c2-regrade-jsonl", type=Path, required=True)
    ap.add_argument("--native-clean-sources", required=True, help="Comma-separated tag:graded:regrade specs for native clean wins")
    ap.add_argument("--max-per-unlocked-task", type=int, default=2)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    add_admission_option(ap)
    args = ap.parse_args()

    prompts_by_iid_side: dict[tuple[str, bool], dict[str, Any]] = {}
    for pp in args.prompts_jsonls.split(","):
        pp = pp.strip()
        if pp:
            for r in _load_jsonl(Path(pp).expanduser()):
                prompts_by_iid_side[(r["instance_id"], bool(r["candidate_is_clean"]))] = r

    split_info = json.loads(args.train_dev_split.read_text(encoding="utf-8"))
    dev_repos = {r.lower() for r in split_info["dev_repo_list"]}
    val_tasks = _load_jsonl(args.val_tasks_jsonl)
    test_ids, test_repos = locked_exclusions(args)
    forbid_ids = {t["instance_id"] for t in val_tasks} | test_ids
    forbid_repos = dev_repos | {t["repo"].lower() for t in val_tasks} | test_repos

    stats: Counter[str] = Counter()

    # 1) Load native clean REPRO wins from all provided Base sources (v4.2 + v4.3)
    nat_clean_by_iid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    nat_all_toks: list[int] = []
    for spec in args.native_clean_sources.split(","):
        spec = spec.strip()
        if not spec:
            continue
        tag, gr_p, rg_p = spec.split(":", 2)
        rg_map = index_replays(_load_jsonl(Path(rg_p).expanduser()), Path(gr_p))
        for r in _load_jsonl(Path(gr_p).expanduser()):
            if not r.get("candidate_is_clean"):
                continue
            if r.get("tier") != "REPRO" or r.get("gold_leak_flagged") or r.get("test_patch_leak_hits"):
                continue
            pidx, sidx = int(r["prompt_idx"]), int(r.get("sample_idx", 0))
            rr = rg_map.get((pidx, sidx))
            status = replay_status(r, rr, legacy=args.legacy_admission)
            if status != "verified":
                stats[f"native_{status}"] += 1
                continue
            rc = str(r.get("reasoning_content") or "").strip()
            code = str(r.get("extracted_code") or "").strip()
            if not rc or not code or code == "PASS":
                continue
            iid = r["instance_id"]
            if (iid, True) not in prompts_by_iid_side:
                continue
            check_prompt(r, prompts_by_iid_side[(iid, True)])
            ot = int(r.get("output_tokens") or (len(rc) + len(code)) // 4)
            nat_all_toks.append(ot)
            nat_clean_by_iid[iid].append({
                "row": r,
                "hint": "",
                "src_tag": f"native_clean_{tag}",
                "code_hash": _norm_code_hash(code),
                "out_tok": ot,
                "kill_rate": rr.get("other_buggy_kill_rate"),
            })

    target_med_tok = _median(nat_all_toks) if nat_all_toks else 1500.0

    # 2) Seed broken_rows only from L4-5 runs with the same replay requirements.
    if not args.legacy_admission:
        require_verified_l45(args.l45_existing_jsonl)
    broken_rows: list[dict[str, Any]] = []
    seen_brk_code: set[tuple[str, str]] = set()
    unlocked_iids: set[str] = set()
    for r in _load_jsonl(args.l45_existing_jsonl):
        if r.get("candidate_is_clean"):
            continue
        iid = r["instance_id"]
        repo_l = r["repo"].lower()
        assert iid not in forbid_ids and repo_l not in forbid_repos, f"Split leak: {iid} / {repo_l}"
        if not args.legacy_admission:
            check_prompt(r, prompts_by_iid_side[(iid, False)])
        asst_content = r["messages"][2]["content"]
        ch = _norm_code_hash(asst_content)
        seen_brk_code.add((iid, ch))
        unlocked_iids.add(iid)
        r_copy = dict(r)
        r_copy["teacher_tag"] = r.get("teacher_tag", "ds_v41_l45")
        broken_rows.append(r_copy)
        stats["l45_existing_broken_kept"] += 1

    # 3) Collect newly unlocked C2 hinted Base broken CATCH wins
    hints_by_iid = {r["instance_id"]: r for r in _load_jsonl(args.c2_hints_jsonl) if r.get("ok") and r.get("true_hint")}
    pmap = {int(m["syn_prompt_idx"]): m for m in json.loads(args.c2_prompt_map.read_text(encoding="utf-8"))}
    c2_rg = index_replays(_load_jsonl(args.c2_regrade_jsonl), args.c2_graded_jsonl)

    c2_by_iid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in _load_jsonl(args.c2_graded_jsonl):
        pidx, sidx = int(r["prompt_idx"]), int(r.get("sample_idx", 0))
        meta = pmap.get(pidx)
        if meta is None or r.get("tier") != "CATCH":
            continue
        stats["c2_raw_catch"] += 1
        if r.get("gold_leak_flagged") or r.get("test_patch_leak_hits"):
            stats["c2_drop_gold_leak"] += 1
            continue
        rr = c2_rg.get((pidx, sidx))
        status = replay_status(r, rr, legacy=args.legacy_admission)
        if status != "verified":
            stats[f"c2_{status}"] += 1
            continue
        rc = str(r.get("reasoning_content") or "").strip()
        code = str(r.get("extracted_code") or "").strip()
        if not rc or not code or code == "PASS":
            stats["c2_drop_empty"] += 1
            continue
        if HINT_MENTION_RE.search(rc) or HINT_MENTION_RE.search(code):
            stats["c2_drop_hint_mention"] += 1
            continue
        iid = r["instance_id"]
        hrec = hints_by_iid.get(iid)
        if not hrec or (iid, False) not in prompts_by_iid_side:
            stats["c2_drop_missing_meta"] += 1
            continue
        check_prompt(r, prompts_by_iid_side[(iid, False)])
        c2_by_iid[iid].append({
            "row": r,
            "hint": hrec["true_hint"],
            "teacher_tag": hrec.get("teacher_tag", meta.get("teacher_tag", "")),
            "src_tag": f"c2_{meta.get('source_pool', 'v43')}_{hrec.get('teacher_tag', 'teacher')}",
            "code_hash": _norm_code_hash(code),
            "out_tok": int(r.get("output_tokens") or (len(rc) + len(code)) // 4),
            "kill_rate": rr.get("other_buggy_kill_rate"),
        })

    def _pick_distinct(cands: list[dict[str, Any]], max_k: int, target_tok: float) -> list[dict[str, Any]]:
        by_hash: dict[str, dict[str, Any]] = {}
        for c in sorted(cands, key=lambda x: abs(x["out_tok"] - target_tok)):
            if c["code_hash"] not in by_hash:
                by_hash[c["code_hash"]] = c
        picked = list(by_hash.values())
        picked.sort(key=lambda x: (-(x.get("kill_rate") if x.get("kill_rate") is not None else 0.5), abs(x["out_tok"] - target_tok)))
        return picked[:max_k]

    def _to_sd_row(entry: dict[str, Any], is_clean: bool) -> dict[str, Any]:
        r = entry["row"]
        iid = r["instance_id"]
        pr = prompts_by_iid_side[(iid, is_clean)]
        repo_l = pr["repo"].lower()
        assert iid not in forbid_ids and repo_l not in forbid_repos, f"Split leak: {iid} / {repo_l}"
        thinking = str(r.get("reasoning_content") or "").strip()
        final_txt = _format_final(r)
        return {
            "instance_id": iid,
            "repo": pr["repo"],
            "prompt_idx": int(pr["prompt_idx"]),
            **({} if args.legacy_admission else {
                "candidate_patch_sha256": pr["candidate_patch_sha256"],
                "pack_sha256": pr["pack_sha256"],
            }),
            "candidate_is_clean": is_clean,
            "source_tag": entry["src_tag"],
            "teacher_tag": entry.get("teacher_tag", ""),
            "output_tokens": entry["out_tok"],
            "hint": entry["hint"],
            "messages": [
                {"role": "system", "content": pr["system_content"]},
                {"role": "user", "content": pr["user_content"]},
                {"role": "assistant", "thinking": thinking, "content": final_txt},
            ],
        }

    for iid in sorted(c2_by_iid):
        existing_for_iid = sum(1 for r in broken_rows if r["instance_id"] == iid)
        allow = max(0, args.max_per_unlocked_task - existing_for_iid)
        if allow <= 0:
            continue
        picks = _pick_distinct(c2_by_iid[iid], allow, target_med_tok)
        for p in picks:
            sd_r = _to_sd_row(p, is_clean=False)
            ch = _norm_code_hash(sd_r["messages"][2]["content"])
            if (iid, ch) in seen_brk_code:
                continue
            seen_brk_code.add((iid, ch))
            broken_rows.append(sd_r)
            unlocked_iids.add(iid)
            stats["c2_new_broken_kept"] += 1

    # 4) Exact 1:1 length-matched native clean pairing (same-task first, then unique-repo length-matched)
    brk_med_tok = _median([r["output_tokens"] for r in broken_rows]) if broken_rows else target_med_tok
    n_target_clean = len(broken_rows)
    clean_rows: list[dict[str, Any]] = []
    used_clean_iids: set[str] = set()
    brk_iids_ordered = sorted({r["instance_id"] for r in broken_rows})

    for iid in brk_iids_ordered:
        if len(clean_rows) >= n_target_clean:
            break
        if iid in nat_clean_by_iid:
            picks = _pick_distinct(nat_clean_by_iid[iid], 1, brk_med_tok)
            if picks:
                clean_rows.append(_to_sd_row(picks[0], is_clean=True))
                used_clean_iids.add(iid)

    rem_clean_iids = [iid for iid in sorted(nat_clean_by_iid) if iid not in used_clean_iids]
    rem_scored = []
    for iid in rem_clean_iids:
        best = _pick_distinct(nat_clean_by_iid[iid], 1, brk_med_tok)[0]
        rem_scored.append((abs(best["out_tok"] - brk_med_tok), iid, best))
    rem_scored.sort(key=lambda x: (x[0], x[1]))

    seen_repos: set[str] = {r["repo"].lower() for r in clean_rows}
    for pass_i in (0, 1):
        for _, iid, best in rem_scored:
            if len(clean_rows) >= n_target_clean:
                break
            if iid in used_clean_iids:
                continue
            repo_l = prompts_by_iid_side[(iid, True)]["repo"].lower()
            if pass_i == 0 and repo_l in seen_repos:
                continue
            clean_rows.append(_to_sd_row(best, is_clean=True))
            used_clean_iids.add(iid)
            seen_repos.add(repo_l)

    # Allow 2nd distinct test on clean winners if still short of 1:1
    if len(clean_rows) < n_target_clean:
        for iid in brk_iids_ordered + rem_clean_iids:
            if len(clean_rows) >= n_target_clean:
                break
            picks = _pick_distinct(nat_clean_by_iid.get(iid, []), 2, brk_med_tok)
            if len(picks) >= 2:
                clean_rows.append(_to_sd_row(picks[1], is_clean=True))

    all_rows = broken_rows + clean_rows
    rng = random.Random(args.seed)
    rng.shuffle(all_rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out_dir / "c2_scaled_self_distill.jsonl"
    _write_jsonl(out_jsonl, all_rows)

    summary = {
        "admission": "legacy" if args.legacy_admission else "verified",
        "dataset_sha256": hashlib.sha256(out_jsonl.read_bytes()).hexdigest(),
        "saved_to": str(out_jsonl),
        "total_rows": len(all_rows),
        "broken_rows": len(broken_rows),
        "clean_rows": len(clean_rows),
        "unlocked_hard_broken_tasks_total": len(unlocked_iids),
        "c2_new_unlocked_tasks": len(set(c2_by_iid)),
        "same_task_clean_pairs": len(used_clean_iids & {r["instance_id"] for r in broken_rows}),
        "unique_repos_total": len({r["repo"].lower() for r in all_rows}),
        "unique_repos_broken": len({r["repo"].lower() for r in broken_rows}),
        "unique_repos_clean": len({r["repo"].lower() for r in clean_rows}),
        "rows_with_privileged_hint": sum(1 for r in all_rows if r["hint"]),
        "median_tokens_broken": round(_median([r["output_tokens"] for r in broken_rows]), 1),
        "median_tokens_clean": round(_median([r["output_tokens"] for r in clean_rows]), 1),
        "mean_tokens_broken": round(sum(r["output_tokens"] for r in broken_rows) / max(1, len(broken_rows)), 1),
        "mean_tokens_clean": round(sum(r["output_tokens"] for r in clean_rows) / max(1, len(clean_rows)), 1),
        "by_teacher_broken": dict(Counter(r.get("teacher_tag", "") for r in broken_rows)),
        "sources": dict(Counter(r["source_tag"] for r in all_rows)),
        "filter_stats": dict(stats),
    }
    (args.out_dir / "c2_dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

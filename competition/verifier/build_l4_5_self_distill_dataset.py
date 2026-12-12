"""Build the Balanced, Sibling-Vetted, Hint-Free Native-Voice Dataset for the L4-5 Self-Distillation Ablation.

Combines:
  - All hint-unlocked hard `0/8` Train-Core broken CATCH wins (from 80-task pilot + rem182 scaled harvest)
    that pass ALL strict filters:
      1. Zero split leak (Train-Core only; asserts 0 task/repo overlap with Train-Dev, Val, sealed Test).
      2. Zero `gold_leak_flagged` / `test_patch_leak_hits`.
      3. Primary outcome reproduced, at least one clean pass, and no failed or unresolved clean replay.
      4. Hint-free coherence: rejects any completion whose reasoning or code mentions `"hint"`, `"behavioral"`,
         `"was told"`, `"instructed to"`, etc.
      5. Plain unhinted deployment `P0` prompt ONLY in `messages[1]` (privileged `hint` stored separately in `"hint"`).
      6. Up to `max_per_task` (default 2) structurally distinct tests per unlocked hard broken task, picking
         completions closest to the native median length (avoiding shortest-winner bias).
  - Exact 1:1 class-balanced sibling-vetted native `20B` Train-Core clean `REPRO` wins:
      - Prioritizes the SAME tasks/issues as the unlocked hard broken wins first (prevents reject bias).
      - Fills remaining clean slots from repo-diverse native Train-Core clean wins length-matched to broken wins.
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
    from .training_admission import add_admission_option, check_prompt, index_replays, locked_exclusions, replay_status
else:
    from training_admission import add_admission_option, check_prompt, index_replays, locked_exclusions, replay_status

HINT_MENTION_RE = re.compile(
    r"\bhint\b|\bbehavioral\b|\bwas told\b|\binstructed to\b|\bgiven above\b|\babove note\b|\bfocus your test on\b",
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
    norm = re.sub(r"\s+", " ", (code or "").strip())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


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
    ap = argparse.ArgumentParser(description="Build L4-5 self-distillation dataset (1:1 balanced, sibling-vetted, native-voice).")
    ap.add_argument("--train-core-prompts", type=Path, required=True)
    ap.add_argument("--train-dev-split", type=Path, required=True)
    ap.add_argument("--val-tasks-jsonl", type=Path, default=Path.home() / ".halo_verifier_runs/splits_v3/val_tasks.jsonl")
    # Pilot harvest
    ap.add_argument("--pilot-hints", type=Path, required=True)
    ap.add_argument("--pilot-prompt-map", type=Path, required=True)
    ap.add_argument("--pilot-graded", type=Path, required=True)
    ap.add_argument("--pilot-regrade", type=Path, required=True)
    # Scaled rem182 harvest
    ap.add_argument("--rem-hints", type=Path, required=True)
    ap.add_argument("--rem-prompt-map", type=Path, required=True)
    ap.add_argument("--rem-graded", type=Path, required=True)
    ap.add_argument("--rem-regrade", type=Path, required=True)
    # Native L4-1 Train-Core rollouts (for 1:1 clean pairing & optional native broken anchor)
    ap.add_argument("--native-graded", type=Path, required=True)
    ap.add_argument("--native-regrade", type=Path, required=True)
    ap.add_argument("--max-per-unlocked-task", type=int, default=2)
    ap.add_argument("--native-broken-anchor", type=int, default=0, help="Optional extra native broken tasks (0 = 100% hinted broken)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    add_admission_option(ap)
    args = ap.parse_args()

    prompts_by_idx = {int(r["prompt_idx"]): r for r in _load_jsonl(args.train_core_prompts)}
    prompts_by_iid_side = {
        (r["instance_id"], bool(r["candidate_is_clean"])): r for r in prompts_by_idx.values()
    }

    split_info = json.loads(args.train_dev_split.read_text(encoding="utf-8"))
    dev_repos = {r.lower() for r in split_info["dev_repo_list"]}
    val_tasks = _load_jsonl(args.val_tasks_jsonl)
    test_ids, test_repos = locked_exclusions(args)
    forbid_ids = {t["instance_id"] for t in val_tasks} | test_ids
    forbid_repos = dev_repos | {t["repo"].lower() for t in val_tasks} | test_repos

    stats: Counter[str] = Counter()

    def _collect_hinted_source(
        hints_p: Path, pmap_p: Path, graded_p: Path, regrade_p: Path, src_tag: str, filter_arm: str | None
    ) -> dict[str, list[dict[str, Any]]]:
        hints_by_iid = {r["instance_id"]: str(r.get("true_hint") or "").strip() for r in _load_jsonl(hints_p) if r.get("ok")}
        pmap = {int(m["syn_prompt_idx"]): m for m in json.loads(pmap_p.read_text(encoding="utf-8"))}
        regrade_map = index_replays(_load_jsonl(regrade_p), graded_p)

        by_iid: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in _load_jsonl(graded_p):
            pidx = int(r["prompt_idx"])
            sidx = int(r.get("sample_idx", 0))
            meta = pmap.get(pidx)
            if meta is None:
                continue
            if filter_arm and meta.get("pilot_arm") != filter_arm:
                continue
            if r.get("tier") != "CATCH":
                continue
            stats[f"{src_tag}_raw_catch"] += 1
            if r.get("gold_leak_flagged") or r.get("test_patch_leak_hits"):
                stats[f"{src_tag}_drop_gold_leak"] += 1
                continue
            rr = regrade_map.get((pidx, sidx))
            check_prompt(r, prompts_by_iid_side[(r["instance_id"], False)])
            status = replay_status(r, rr, legacy=args.legacy_admission)
            if status != "verified":
                stats[f"{src_tag}_{status}"] += 1
                continue
            rc = str(r.get("reasoning_content") or "").strip()
            code = str(r.get("extracted_code") or "").strip()
            if not rc or not code or code == "PASS":
                stats[f"{src_tag}_drop_empty"] += 1
                continue
            if HINT_MENTION_RE.search(rc) or HINT_MENTION_RE.search(code):
                stats[f"{src_tag}_drop_hint_mention"] += 1
                continue
            iid = r["instance_id"]
            hint_txt = hints_by_iid.get(iid, "")
            if not hint_txt:
                stats[f"{src_tag}_drop_no_hint"] += 1
                continue
            by_iid[iid].append({
                "row": r,
                "hint": hint_txt,
                "src_tag": src_tag,
                "code_hash": _norm_code_hash(code),
                "out_tok": int(r.get("output_tokens") or (len(rc) + len(code)) // 4),
                "kill_rate": rr.get("other_buggy_kill_rate"),
            })
        return by_iid

    hinted_by_iid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for src_map in (
        _collect_hinted_source(args.pilot_hints, args.pilot_prompt_map, args.pilot_graded, args.pilot_regrade, "pilot", "true_hint"),
        _collect_hinted_source(args.rem_hints, args.rem_prompt_map, args.rem_graded, args.rem_regrade, "rem182", "true_hint"),
    ):
        for iid, lst in src_map.items():
            hinted_by_iid[iid].extend(lst)

    # Collect sibling-vetted native L4-1 Train-Core wins (both clean REPRO and broken CATCH)
    nat_regrade = index_replays(_load_jsonl(args.native_regrade), args.native_graded)
    nat_clean_by_iid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    nat_broken_by_iid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    nat_all_toks: list[int] = []
    for r in _load_jsonl(args.native_graded):
        pidx = int(r["prompt_idx"])
        sidx = int(r.get("sample_idx", 0))
        is_c = bool(r["candidate_is_clean"])
        want = "REPRO" if is_c else "CATCH"
        if r.get("tier") != want or r.get("gold_leak_flagged") or r.get("test_patch_leak_hits"):
            continue
        rr = nat_regrade.get((pidx, sidx))
        check_prompt(r, prompts_by_iid_side[(r["instance_id"], is_c)])
        status = replay_status(r, rr, legacy=args.legacy_admission)
        if status != "verified":
            stats[f"native_{status}"] += 1
            continue
        rc = str(r.get("reasoning_content") or "").strip()
        code = str(r.get("extracted_code") or "").strip()
        if not rc or not code or code == "PASS":
            continue
        ot = int(r.get("output_tokens") or (len(rc) + len(code)) // 4)
        nat_all_toks.append(ot)
        entry = {"row": r, "hint": "", "src_tag": "native_l4_1", "code_hash": _norm_code_hash(code), "out_tok": ot}
        if is_c:
            nat_clean_by_iid[r["instance_id"]].append(entry)
        else:
            nat_broken_by_iid[r["instance_id"]].append(entry)

    target_med_tok = _median(nat_all_toks) if nat_all_toks else 1500.0

    def _pick_distinct(cands: list[dict[str, Any]], max_k: int, target_tok: float) -> list[dict[str, Any]]:
        # Deduplicate by normalized code hash, preferring closeness to target_tok (NOT shortest-only!)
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
            "output_tokens": entry["out_tok"],
            "hint": entry["hint"],
            "messages": [
                {"role": "system", "content": pr["system_content"]},
                {"role": "user", "content": pr["user_content"]},
                {"role": "assistant", "thinking": thinking, "content": final_txt},
            ],
        }

    broken_rows: list[dict[str, Any]] = []
    unlocked_iids: set[str] = set()
    for iid in sorted(hinted_by_iid):
        picks = _pick_distinct(hinted_by_iid[iid], args.max_per_unlocked_task, target_med_tok)
        for p in picks:
            broken_rows.append(_to_sd_row(p, is_clean=False))
            unlocked_iids.add(iid)

    rng = random.Random(args.seed)
    if args.native_broken_anchor > 0:
        avail_nb = [iid for iid in sorted(nat_broken_by_iid) if iid not in unlocked_iids]
        rng.shuffle(avail_nb)
        for iid in avail_nb[: args.native_broken_anchor]:
            picks = _pick_distinct(nat_broken_by_iid[iid], 1, target_med_tok)
            if picks:
                broken_rows.append(_to_sd_row(picks[0], is_clean=False))

    brk_med_tok = _median([r["output_tokens"] for r in broken_rows]) if broken_rows else target_med_tok
    n_target_clean = len(broken_rows)

    # Clean side (exact 1:1 balance): prioritize SAME tasks as broken_rows first, then repo-diverse length-matched!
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
    # Sort remaining clean tasks by how closely their best candidate matches broken median length
    rem_scored = []
    for iid in rem_clean_iids:
        best = _pick_distinct(nat_clean_by_iid[iid], 1, brk_med_tok)[0]
        rem_scored.append((abs(best["out_tok"] - brk_med_tok), iid, best))
    rem_scored.sort(key=lambda x: (x[0], x[1]))
    seen_repos: set[str] = {r["repo"].lower() for r in clean_rows}
    # First pass: unique repos; second pass: any remaining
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

    # If still short of 1:1, allow a 2nd distinct test on same-task clean winners
    if len(clean_rows) < n_target_clean:
        for iid in brk_iids_ordered + rem_clean_iids:
            if len(clean_rows) >= n_target_clean:
                break
            picks = _pick_distinct(nat_clean_by_iid.get(iid, []), 2, brk_med_tok)
            if len(picks) >= 2:
                clean_rows.append(_to_sd_row(picks[1], is_clean=True))

    all_rows = broken_rows + clean_rows
    rng.shuffle(all_rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out_dir / "l4_5_self_distill.jsonl"
    _write_jsonl(out_jsonl, all_rows)

    summary = {
        "admission": "legacy" if args.legacy_admission else "verified",
        "dataset_sha256": hashlib.sha256(out_jsonl.read_bytes()).hexdigest(),
        "saved_to": str(out_jsonl),
        "total_rows": len(all_rows),
        "broken_rows": len(broken_rows),
        "clean_rows": len(clean_rows),
        "unlocked_hard_broken_tasks": len(unlocked_iids),
        "same_task_clean_pairs": len(used_clean_iids & {r["instance_id"] for r in broken_rows}),
        "unique_repos_total": len({r["repo"].lower() for r in all_rows}),
        "unique_repos_broken": len({r["repo"].lower() for r in broken_rows}),
        "rows_with_privileged_hint": sum(1 for r in all_rows if r["hint"]),
        "median_tokens_broken": round(_median([r["output_tokens"] for r in broken_rows]), 1),
        "median_tokens_clean": round(_median([r["output_tokens"] for r in clean_rows]), 1),
        "mean_tokens_broken": round(sum(r["output_tokens"] for r in broken_rows) / max(1, len(broken_rows)), 1),
        "mean_tokens_clean": round(sum(r["output_tokens"] for r in clean_rows) / max(1, len(clean_rows)), 1),
        "sources": dict(Counter(r["source_tag"] for r in all_rows)),
        "filter_stats": dict(stats),
    }
    (args.out_dir / "l4_5_dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

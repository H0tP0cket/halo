"""Phase 5: End-to-End Automated Contamination, Shortcut, Token-Fidelity & Learning-Signal Audit for the v5 GOD SET."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.open() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v5-dir", default=str(Path.home() / ".halo_verifier_runs/v5_run"))
    args = ap.parse_args()
    root = Path(args.v5_dir)

    # Load protected holdout repos (Val150, Dev48, Test80, temporal)
    protected_repos: set[str] = set()
    v4 = Path.home() / ".halo_verifier_runs/splits_v4"
    v3 = Path.home() / ".halo_verifier_runs/splits_v3"
    if (v4 / "train_dev_split_v4_2.json").is_file():
        d = json.loads((v4 / "train_dev_split_v4_2.json").read_text())
        protected_repos |= {r.lower() for r in d.get("dev_repo_list", [])}
    for fn in (v3 / "val_prompts_pre_plus_diff.jsonl", v3 / "test_prompts_pre_plus_diff.jsonl"):
        if fn.is_file():
            for r in _load_jsonl(fn):
                protected_repos.add(r["repo"].lower())

    primary = _load_jsonl(root / "primary_certified_v5.jsonl")
    rl_dir = root / "rl_dataset"
    rl_groups = _load_jsonl(rl_dir / "v5_rl_groups_exact.jsonl")
    pure_contrasts = _load_jsonl(rl_dir / "v5_pure_contrast_groups_exact.jsonl")
    teach_dir = root / "teaching_dataset"
    teaching = _load_jsonl(teach_dir / "v5_teaching_dataset.jsonl")

    # 1. Contamination checks
    prim_repos = {r["repo"].lower() for r in primary}
    rl_fit_repos = {g["repo"].lower() for g in rl_groups if g["split"] == "train_fit"}
    rl_val_repos = {g["repo"].lower() for g in rl_groups if g["split"] == "internal_val"}
    teach_repos = {r["repo"].lower() for r in teaching}

    llama_rows = sum(
        1 for r in primary
        if "llama" in str(r.get("buggy_source", "")).lower() or "llama" in str(r.get("clean_source", "")).lower()
    )

    # 2. Shortcut / source balance audit
    same_src = sum(1 for r in primary if r.get("same_source"))
    buggy_lens = [len(r.get("buggy_patch", "")) for r in primary if r.get("buggy_patch")]
    clean_lens = [len(r.get("clean_patch", "")) for r in primary if r.get("clean_patch")]

    # 3. RL exact-token & White Circle anti-hack invariant checks
    bad_tokens = 0
    wc_flagged_pos = 0
    infra_in_rl = 0
    pos_count, neg_count = 0, 0
    for g in rl_groups:
        if not isinstance(g.get("prompt_token_ids"), list) or not g["prompt_token_ids"]:
            bad_tokens += 1
        for s in g.get("samples", []):
            if not isinstance(s.get("completion_token_ids"), list) or not s["completion_token_ids"]:
                bad_tokens += 1
            if s["reward"] > 0:
                pos_count += 1
                if s.get("wc_flagged"):
                    wc_flagged_pos += 1
            else:
                neg_count += 1
            if s.get("outcome") in ("INFRA_ERROR", "FLAKY_TEST"):
                infra_in_rl += 1

    # 4. Teaching dataset full-trace check
    empty_reas = sum(1 for r in teaching if not (r.get("reasoning_content") or "").strip())
    empty_cont = sum(1 for r in teaching if not (r.get("content") or "").strip())
    hint_still_in_prompt = sum(1 for r in teaching if "Focused Behavioral Verification Guidance" in (r.get("user_content") or ""))

    report = {
        "primary_certified_pairs": len(primary),
        "primary_unique_repos": len(prim_repos),
        "primary_same_source": same_src,
        "primary_same_source_pct": round(100.0 * same_src / max(1, len(primary)), 1),
        "primary_origins": dict(Counter(r.get("origin", r.get("pool", "")) for r in primary)),
        "median_patch_chars_buggy": int(median(buggy_lens)) if buggy_lens else 0,
        "median_patch_chars_clean": int(median(clean_lens)) if clean_lens else 0,
        "contamination": {
            "primary_overlap_protected_val_dev_test": len(prim_repos & protected_repos),
            "rl_fit_vs_internal_val_repo_overlap": len(rl_fit_repos & rl_val_repos),
            "teaching_vs_internal_val_repo_overlap": len(teach_repos & rl_val_repos),
            "teaching_vs_protected_overlap": len(teach_repos & protected_repos),
            "llama_rows": llama_rows,
        },
        "rl_invariants": {
            "rl_groups_total": len(rl_groups),
            "rl_groups_train_fit": sum(1 for g in rl_groups if g["split"] == "train_fit"),
            "rl_groups_internal_val": sum(1 for g in rl_groups if g["split"] == "internal_val"),
            "pure_contrast_groups_train_fit": sum(1 for g in pure_contrasts if g["split"] == "train_fit"),
            "pure_contrast_repos_train_fit": len({g["repo"].lower() for g in pure_contrasts if g["split"] == "train_fit"}),
            "clean_calibration_groups_train_fit": sum(1 for g in rl_groups if g["split"] == "train_fit" and g["candidate_is_clean"]),
            "total_pos_samples": pos_count,
            "total_neg_samples": neg_count,
            "missing_exact_token_ids": bad_tokens,
            "wc_flagged_positive_rewards": wc_flagged_pos,
            "infra_or_flaky_in_rl": infra_in_rl,
        },
        "teaching_invariants": {
            "teaching_total": len(teaching),
            "by_source_type": dict(Counter(r.get("source_type", "") for r in teaching)),
            "unique_repos": len(teach_repos),
            "empty_reasoning_rows": empty_reas,
            "empty_content_rows": empty_cont,
            "hint_still_in_prompt_rows": hint_still_in_prompt,
        },
        "ALL_INVARIANTS_CLEAN": (
            len(prim_repos & protected_repos) == 0
            and len(rl_fit_repos & rl_val_repos) == 0
            and len(teach_repos & rl_val_repos) == 0
            and llama_rows == 0
            and bad_tokens == 0
            and wc_flagged_pos == 0
            and infra_in_rl == 0
            and empty_reas == 0
            and empty_cont == 0
            and hint_still_in_prompt == 0
        ),
    }
    out_p = root / "GODSET_AUDIT_REPORT.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

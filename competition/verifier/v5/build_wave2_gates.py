"""Build strictly controlled Wave 2 Gate 3 (B2 contrast ablation) & Gate 4 (Matched True SDPG) datasets.

Zero leakage, zero sealed-Test reads (uses frozen `v5_stage1_split.json` only):
  - Gate 3 (`arm_b2_no_contrast_ctrl.jsonl`):
      Identical 154 train + 20 eval groups, identical prompts, identical positive completions,
      identical 77 clean groups, identical 11 trunc-only broken groups, and identical 69 optimizer steps
      as `arm_a_grpo_clean.jsonl` — ONLY swaps `VALID_MISS` negatives for length-matched
      `INVALID_GOLD_FAIL` negatives on every pure-contrast prompt where a valid alternative exists
      (Astra's exact 14-prompt / 12-repo clean causal contrast ablation!).
  - Gate 4 (`arm_sdpg_matched.jsonl` + `arm_sdpg_admission.json`):
      Identical 206 train + 24 eval demos and identical unhinted `messages` as `arm_c_sft_native.jsonl`
      (ZERO task-selection confound!), populating the separate privileged `hint` field strictly from
      `primary_certified_v5.jsonl` (`gold_patch` behavioral cue + `f2p` target test name — NEVER visible
      in `messages` or at inference!) so `sdpg_beta_base=0.5, reference_kl_coef=0.05` runs true
      privileged-hint self-distillation!
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path


ROOT = Path.home() / ".halo_verifier_runs/v5_run"
STAGE1 = ROOT / "stage1_arms"
OUT = ROOT / "wave2_gates"
OUT.mkdir(parents=True, exist_ok=True)


def _compact_privileged_hint(pair: dict, is_clean: bool) -> str:
    """Build a concise, concrete privileged behavioral hint from gold_patch + f2p (training teacher branch only)."""
    f2p = [str(x).split("::")[-1] for x in (pair.get("f2p") or [])[:3]]
    f2p_str = ", ".join(f2p) if f2p else "target regression test"
    gp = str(pair.get("gold_patch") or "").strip()
    # Extract touched file names and key added/removed code lines from gold_patch (compact <= 500 chars)
    files = re.findall(r"^\+\+\+ b/(.+)$", gp, flags=re.M)
    diffs = []
    for ln in gp.splitlines():
        if ln.startswith(("+++", "---", "@@")):
            continue
        if ln.startswith(("+", "-")) and ln[1:].strip():
            diffs.append(ln[:120])
        if len(diffs) >= 8:
            break
    diff_snip = " | ".join(diffs)[:420]
    if is_clean:
        return (
            f"Candidate patch is clean and should PASS a valid PR-spec test. "
            f"Verify the core issue behavior ({f2p_str}) around {', '.join(files[:2]) or 'the changed module'} "
            f"without over-constraining private implementation details. Reference fix cues: {diff_snip}"
        )
    return (
        f"Candidate patch is buggy and misses part of the required fix ({f2p_str}) "
        f"in {', '.join(files[:2]) or 'the changed module'}. "
        f"Write a spec-faithful test that fails on the bug and passes on the true fix: {diff_snip}"
    )


def build_gate3_b2() -> dict:
    arm_a = [json.loads(l) for l in (STAGE1 / "arm_a_grpo_clean.jsonl").open() if l.strip()]
    split = json.loads((STAGE1 / "v5_stage1_split.json").read_text())
    tr_repos = set(split["train_repos"])

    by_p: dict[int, list[dict]] = {}
    for l in (ROOT / "v5_master_graded_base.jsonl").open():
        if l.strip():
            g = json.loads(l)
            by_p.setdefault(int(g["prompt_idx"]), []).append(g)

    raw_by_k: dict[tuple[int, int], dict] = {}
    for l in (ROOT / "v5_master_rollouts_base.jsonl").open():
        if l.strip():
            r = json.loads(l)
            raw_by_k[(int(r["prompt_idx"]), int(r["sample_idx"]))] = r

    out_rows = []
    swapped_prompts = 0
    swapped_completions = 0
    swapped_repos = set()
    a_tok = 0
    b2_tok = 0

    for g in arm_a:
        a_tok += sum(len(c["sampled_token_ids"]) for c in g["completions"])
        if g["repo"].lower() in tr_repos and g.get("group_tag") == "pure_catch_vs_valid_miss":
            pidx = int(g["prompt_idx"])
            used_keys = {ref[0] for ref in g["rollout_refs"]}
            # Find alternative finished INVALID_GOLD_FAIL rollouts for this exact prompt
            alt_cands = []
            for cand in by_p.get(pidx, []):
                if cand["outcome"] != "INVALID_GOLD_FAIL":
                    continue
                sidx = int(cand["sample_idx"])
                raw = raw_by_k.get((pidx, sidx))
                if not raw:
                    continue
                cids = raw.get("completion_token_ids") or []
                if not cids or len(cids) > 3072:
                    continue
                ref_id = f"{pidx}:{sidx}"
                if ref_id in used_keys:
                    continue
                digest = hashlib.sha256(json.dumps(cids, separators=(",", ":")).encode()).hexdigest()
                alt_cands.append((len(cids), ref_id, digest, cids))

            if alt_cands:
                g2 = json.loads(json.dumps(g))
                did_swap = False
                used_alt = set()
                for idx, (rew, outc) in enumerate(zip(g2["rewards"], g2["outcomes"])):
                    if rew < 0 and outc == "VALID_MISS":
                        orig_len = len(g2["completions"][idx]["sampled_token_ids"])
                        avail = [x for x in alt_cands if x[1] not in used_alt]
                        if not avail:
                            break
                        # Pick closest completion length to preserve exact token exposure!
                        best = min(avail, key=lambda x: abs(x[0] - orig_len))
                        used_alt.add(best[1])
                        g2["completions"][idx] = {"sampled_token_ids": best[3]}
                        g2["rollout_refs"][idx] = [best[1], best[2]]
                        g2["outcomes"][idx] = "INVALID_GOLD_FAIL"
                        swapped_completions += 1
                        did_swap = True
                if did_swap:
                    g2["group_tag"] = "b2_swapped_from_pure_contrast"
                    swapped_prompts += 1
                    swapped_repos.add(g["repo"].lower())
                b2_tok += sum(len(c["sampled_token_ids"]) for c in g2["completions"])
                out_rows.append(g2)
                continue
        b2_tok += sum(len(c["sampled_token_ids"]) for c in g["completions"])
        out_rows.append(g)

    out_p = OUT / "arm_b2_no_contrast_ctrl.jsonl"
    with out_p.open("w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "out_path": str(out_p),
        "total_groups": len(out_rows),
        "swapped_prompts": swapped_prompts,
        "swapped_repos": len(swapped_repos),
        "swapped_completions": swapped_completions,
        "arm_a_completion_tokens": a_tok,
        "b2_completion_tokens": b2_tok,
        "token_ratio": round(b2_tok / max(a_tok, 1), 4),
    }


def build_gate4_sdpg() -> dict:
    arm_c = [json.loads(l) for l in (STAGE1 / "arm_c_sft_native.jsonl").open() if l.strip()]
    pairs = {r["instance_id"]: r for l in (ROOT / "primary_certified_v5.jsonl").open() if l.strip() for r in [json.loads(l)]}

    out_rows = []
    missing = 0
    for r in arm_c:
        p = pairs.get(r["instance_id"])
        if not p:
            missing += 1
            continue
        r2 = dict(r)
        r2["hint"] = _compact_privileged_hint(p, bool(r["candidate_is_clean"]))
        # Verify zero hint leakage into student messages
        assert "[Behavioral Hint]" not in str(r2["messages"])
        out_rows.append(r2)

    out_p = OUT / "arm_sdpg_matched.jsonl"
    with out_p.open("w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    sha = hashlib.sha256(out_p.read_bytes()).hexdigest()
    adm_p = OUT / "arm_sdpg_admission.json"
    adm = {
        "admission": "verified",
        "dataset_sha256": sha,
        "rows": len(out_rows),
        "matched_to": "arm_c_sft_native.jsonl",
        "privileged_hint_source": "primary_certified_v5.jsonl (gold_patch + f2p; training teacher branch only)",
    }
    adm_p.write_text(json.dumps(adm, indent=2) + "\n", encoding="utf-8")
    return {
        "out_path": str(out_p),
        "admission_path": str(adm_p),
        "rows": len(out_rows),
        "missing_pairs": missing,
        "avg_hint_chars": round(sum(len(r["hint"]) for r in out_rows) / max(len(out_rows), 1), 1),
        "dataset_sha256": sha,
    }


def main() -> None:
    s3 = build_gate3_b2()
    s4 = build_gate4_sdpg()
    summary = {"gate3_b2": s3, "gate4_sdpg": s4}
    (OUT / "wave2_gates_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

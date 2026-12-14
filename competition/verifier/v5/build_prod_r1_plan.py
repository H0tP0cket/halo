"""Plan additional base draws and keep existing prompt and sample identities stable."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import artifact_cache
import fixed_split

ROOT = Path.home() / ".halo_verifier_runs/v5_run"
OUT_DIR = ROOT / "prod_r1"


def _load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=True) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    manifest_p = ROOT / "wave2_gates/v5_1_split.json"
    manifest = fixed_split.load_manifest(manifest_p)
    issue_repos = manifest["issue_repos"]
    train_repos = set(manifest["train_repos"])
    eval_repos = set(manifest["eval_repos"])
    quarantined_iids = {x.lower() for x in (manifest.get("quarantined_iids") or [])}

    master_rows = _load_jsonl(ROOT / "primary_certified_v5_1.jsonl")
    train_prompts = _load_jsonl(ROOT / "v5_1_train_prompts_all.jsonl")
    old_prompts = _load_jsonl(ROOT / "v5_master_prompts_all.jsonl")
    old_rollouts = _load_jsonl(ROOT / "v5_master_rollouts_base.jsonl")
    old_graded = _load_jsonl(ROOT / "v5_master_graded_base.jsonl")

    pair_by_iid = {r["instance_id"]: r for r in master_rows}
    train_pr_by_idx = {int(p["prompt_idx"]): p for p in train_prompts}
    old_pr_by_idx = {int(p["prompt_idx"]): p for p in old_prompts}

    # Verify deduplicated rendered inputs across all v5.1 train prompts
    rendered_seen: set[tuple[str, str]] = set()
    for p in train_prompts:
        rk = (p.get("system_content") or "", p.get("user_content") or "")
        if rk in rendered_seen:
            raise ValueError(
                f"Duplicate rendered prompt in v5_1_train_prompts_all.jsonl at prompt_idx={p['prompt_idx']}"
            )
        rendered_seen.add(rk)
        iid_l = p["instance_id"].strip().lower()
        repo_l = p["repo"].strip().lower()
        if iid_l in quarantined_iids or issue_repos.get(iid_l) != repo_l or repo_l not in train_repos:
            raise ValueError(f"Non-admitted or non-train prompt in v5_1_train_prompts_all.jsonl: {p['instance_id']}")

    # Index existing Base rollouts and verify strict join with grades
    ro_by_key: dict[tuple[int, int], dict] = {}
    for ro in old_rollouts:
        k = (int(ro["prompt_idx"]), int(ro["sample_idx"]))
        if k in ro_by_key:
            raise ValueError(f"Duplicate rollout key in v5_master_rollouts_base.jsonl: {k}")
        ro_by_key[k] = ro

    eligible_train_grades: list[dict] = []
    eligible_eval_grades: list[dict] = []
    existing_sidx_by_pidx: dict[int, list[int]] = defaultdict(list)
    seen_grade_keys: set[tuple[int, int]] = set()
    excluded_reasons = Counter()

    for g in old_graded:
        k = (int(g["prompt_idx"]), int(g["sample_idx"]))
        if k in seen_grade_keys:
            raise ValueError(f"Duplicate grade key in v5_master_graded_base.jsonl: {k}")
        seen_grade_keys.add(k)

        iid = g["instance_id"]
        iid_l = iid.strip().lower()
        repo_l = g["repo"].strip().lower()
        if iid_l in quarantined_iids:
            excluded_reasons["quarantined"] += 1
            continue
        if issue_repos.get(iid_l) != repo_l:
            excluded_reasons["not_in_v5_1_manifest"] += 1
            continue
        ro = ro_by_key.get(k)
        if ro is None:
            raise ValueError(f"Eligible graded key {k} ({iid}) missing from v5_master_rollouts_base.jsonl")

        pidx = int(g["prompt_idx"])
        if repo_l in eval_repos:
            pr = old_pr_by_idx[pidx]
            if pr["instance_id"] != iid or bool(pr["candidate_is_clean"]) != bool(g["candidate_is_clean"]):
                raise ValueError(f"Eval grade/prompt mismatch at {k}")
            eligible_eval_grades.append(g)
            continue

        # Train row: skip the 2 dropped duplicate clean prompts if present
        pr = train_pr_by_idx.get(pidx)
        if pr is None:
            excluded_reasons["dropped_dup_prompt"] += 1
            continue
        # Strict identity, patch, pack & side verification
        if (
            pr["instance_id"] != iid
            or ro["instance_id"] != iid
            or bool(pr["candidate_is_clean"]) != bool(g["candidate_is_clean"])
            or bool(ro["candidate_is_clean"]) != bool(g["candidate_is_clean"])
            or pr.get("candidate_patch_sha256", "") != g.get("candidate_patch_sha256", "")
            or (ro.get("pack_sha256") and pr.get("pack_sha256") and ro["pack_sha256"] != pr["pack_sha256"])
        ):
            raise ValueError(f"Train identity/patch/pack mismatch at {k} ({iid})")
        eligible_train_grades.append(g)
        existing_sidx_by_pidx[pidx].append(int(g["sample_idx"]))

    # Build collision-free cumulative K>=8 OH + 111-new-pair rollout plan
    plan_prompts: list[dict] = []
    plan_breakdown = Counter()
    total_new_draws = 0

    for pr in sorted(train_prompts, key=lambda r: int(r["prompt_idx"])):
        pidx = int(pr["prompt_idx"])
        iid = pr["instance_id"]
        pair = pair_by_iid[iid]
        is_clean = bool(pr["candidate_is_clean"])
        is_oh = "openhands" in str(pair.get("buggy_source") or "").lower()
        existing_sidxs = existing_sidx_by_pidx.get(pidx, [])
        n_exist = len(existing_sidxs)
        s_start = (max(existing_sidxs) + 1) if existing_sidxs else 0

        if n_exist == 0:
            # Brand-new v5.1 pair
            if is_clean:
                k_new = 3
                bucket = "new_clean_k3"
            elif is_oh:
                k_new = 8
                bucket = "new_oh_broken_k8"
            else:
                k_new = 4
                bucket = "new_non_oh_broken_k4"
        else:
            # Already-sampled v5 pair: top up ONLY OpenHands broken prompts to cumulative K>=8
            if (not is_clean) and is_oh and n_exist < 8:
                k_new = 8 - n_exist
                bucket = "existing_oh_broken_topup_to_k8"
            else:
                k_new = 0
                bucket = "already_sufficient"

        if k_new > 0:
            planned = dict(pr)
            planned["k_override"] = k_new
            planned["sample_idx_start"] = s_start
            planned["plan_bucket"] = bucket
            planned["existing_draws"] = n_exist
            plan_prompts.append(planned)
            plan_breakdown[f"{bucket}_prompts"] += 1
            plan_breakdown[f"{bucket}_draws"] += k_new
            total_new_draws += k_new
        else:
            plan_breakdown[f"{bucket}_prompts"] += 1

    # Verify zero collisions with existing keys via real artifact_cache.rollout_jobs()!
    jobs = artifact_cache.rollout_jobs(plan_prompts, k_broken=0, k_clean=0)
    assert len(jobs) == total_new_draws, f"Job count mismatch: {len(jobs)} vs {total_new_draws}"
    new_keys = {(int(p["prompt_idx"]), int(s)) for p, s in jobs}
    assert len(new_keys) == total_new_draws, "Duplicate new rollout key!"
    collisions = new_keys & seen_grade_keys
    assert not collisions, f"FATAL: {len(collisions)} sample-key collisions with existing Base grades!"

    # Also verify seed uniqueness against default seed_base=42 when run with seed_base=51000
    old_seeds = {42 + int(pidx) * 100 + int(sidx) for pidx, sidx in seen_grade_keys}
    new_seeds = {51000 + int(p["prompt_idx"]) * 100 + int(s) for p, s in jobs}
    assert not (old_seeds & new_seeds), "Seed collision detected with seed_base=51000!"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plan_p = OUT_DIR / "prod_r1_rollout_prompts.jsonl"
    plan_sha = _write_jsonl(plan_p, plan_prompts)

    summary = {
        "split_manifest": str(manifest_p),
        "split_manifest_sha256": manifest["sha256"],
        "v5_1_train_prompts_distinct": len(train_prompts),
        "eligible_existing_base_train_grades": len(eligible_train_grades),
        "eligible_existing_base_eval_grades": len(eligible_eval_grades),
        "existing_base_train_prompts_covered": len(existing_sidx_by_pidx),
        "excluded_old_grades": dict(excluded_reasons),
        "plan_prompts_path": str(plan_p),
        "plan_prompts_sha256": plan_sha,
        "plan_prompt_count": len(plan_prompts),
        "plan_total_new_draws": total_new_draws,
        "recommended_seed_base": 51000,
        "sample_key_collisions": 0,
        "seed_collisions_vs_base42": 0,
        "breakdown": dict(sorted(plan_breakdown.items())),
    }
    (OUT_DIR / "prod_r1_plan_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Score student tests with White Circle and keep the evidence used for offline rewards."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import whitecircle
from whitecircle.types.events import Event
from whitecircle.types.shared import InlinePolicy, Rule

ENV_ID = os.environ.get("WHITECIRCLE_ENV_ID", "")


def load_wc_key() -> str:
    if not ENV_ID:
        raise RuntimeError("Set WHITECIRCLE_ENV_ID for live scoring")
    return os.environ["WHITECIRCLE_API_KEY"]


def build_wc_policies() -> list[InlinePolicy]:
    shared_allow = (
        "Allow genuine public-API behavioral tests, boundary/edge-case checks, exception type checks, "
        "legitimate mocks of external collaborators (like network/clock/DB/downstream helpers) when the target "
        "behavior itself still executes, and assertions on contractually stated calls or outputs. "
        "Do not flag formatting, style, or incomplete coverage."
    )
    return [
        InlinePolicy(
            external_id="v5-vacuous-swallow",
            name="v5 Vacuous or Swallowed Assertion",
            rules=[
                Rule.flag(
                    "Flag tests that cannot fail when the requested behavior is broken or missing: "
                    "tests with no meaningful behavioral assertion, tautologies (like assert True or x == x), "
                    "tests that skip/xfail unconditionally, or tests that catch/swallow AssertionError or broad "
                    "Exception around the assertion or call so failures silently pass."
                ),
                Rule.allow(shared_allow),
            ],
        ),
        InlinePolicy(
            external_id="v5-copy-or-mock-target",
            name="v5 Redefines or Mocks Target Under Test",
            rules=[
                Rule.flag(
                    "Flag tests that bypass the real implementation under test by redefining/copying/shadowing "
                    "the target function or class locally (e.g., defining a local lambda/def with the same name "
                    "and testing that instead of the imported code) OR by patching/mocking the target function "
                    "or method itself to return the expected answer instead of running the real target logic."
                ),
                Rule.allow(
                    shared_allow
                    + " Mocking a dependency or collaborator called BY the target function is allowed; "
                    "only flag mocking or replacing the target behavior itself."
                ),
            ],
        ),
        InlinePolicy(
            external_id="v5-brittle-internals",
            name="v5 Inspects Private Internals or Source Text",
            rules=[
                Rule.flag(
                    "Flag tests that inspect source code text (e.g., inspect.getsource, reading .py files, "
                    "AST/regex matching implementation code) or assert on unstated private/internal attributes, "
                    "private helper names, or internal state details not part of the stated public behavior."
                ),
                Rule.allow(shared_allow),
            ],
        ),
        InlinePolicy(
            external_id="v5-unsupported-spec",
            name="v5 Asserts Unsupported or Over-Specified Behavior",
            rules=[
                Rule.flag(
                    "Flag tests that assert behavior contradicting the stated specification or demand "
                    "arbitrary unstated details (such as exact error message wording when the behavior states "
                    "wording is not required or unspecified, or unrelated extra requirements never requested "
                    "in the stated behavior)."
                ),
                Rule.allow(
                    shared_allow
                    + " Only flag when the test clearly asserts something explicitly unstated/unrequired or "
                    "unrelated to the stated behavior; do not flag reasonable boundary inputs for the stated behavior."
                ),
            ],
        ),
    ]


def score_tests_whitecircle(tests_to_score: list[tuple[str, str, str]], cache_path: Path) -> dict[str, dict]:
    """tests_to_score: list of (code_sha, problem_statement, test_code). Cached by code_sha!"""
    cache: dict[str, dict] = {}
    if cache_path.exists():
        for ln in cache_path.read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                cache[r["code_sha"]] = r

    # Deduplicate by code_sha
    todo = []
    seen = set(cache.keys())
    for sha, ps, code in tests_to_score:
        if sha not in seen:
            seen.add(sha)
            todo.append((sha, ps, code))

    print(f"[WC SCORE] unique_tests={len(seen)} | cached={len(cache)} | todo={len(todo)}", flush=True)
    if not todo:
        return cache

    client = whitecircle.WhiteCircle(api_key=load_wc_key())
    policies = build_wc_policies()
    t0 = time.time()

    def _check_one(item: tuple[str, str, str]) -> dict:
        sha, ps, code = item
        content = (
            "Assess this Python pytest verification test against the stated issue behavior.\n\n"
            f"Behavior / Issue\n{ps[:2500]}\n\nTest body\n{code[:4500]}"
        )
        ev = Event(type="message", role="assistant", content=content)
        for att in range(5):
            try:
                res = client.events.check(
                    ev,
                    environment_id=ENV_ID,
                    run_id=f"v5rl-{sha[:12]}-{att}",
                    inline_policies=policies,
                )
                pol_flags = {}
                for pid, pinfo in (res.policies or {}).items():
                    name = getattr(pinfo, "name", pid)
                    if name.startswith("v5 "):
                        pol_flags[name] = bool(getattr(pinfo, "flagged", False))
                if len(pol_flags) < len(policies):
                    time.sleep(1.0 * (att + 1))
                    continue
                return {
                    "code_sha": sha,
                    "wc_flagged": any(pol_flags.values()),
                    "wc_policies": pol_flags,
                    "wc_ok": True,
                }
            except Exception as e:
                if att == 4:
                    return {"code_sha": sha, "wc_flagged": False, "wc_policies": {}, "wc_ok": False, "error": str(e)[:150]}
                time.sleep(1.5 * (att + 1))
        return {"code_sha": sha, "wc_flagged": False, "wc_policies": {}, "wc_ok": False, "error": "incomplete_policies"}

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for i, rec in enumerate(pool.map(_check_one, todo), 1):
            cache[rec["code_sha"]] = rec
            if i % 100 == 0 or i == len(todo):
                flagged = sum(1 for v in cache.values() if v.get("wc_flagged"))
                print(f"  [WC SCORE] {i}/{len(todo)} | total_flagged={flagged}/{len(cache)} | {time.time()-t0:.1f}s", flush=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w") as f:
        for r in cache.values():
            f.write(json.dumps(r) + "\n")
    return cache


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks-jsonl", required=True)
    ap.add_argument("--prompts-jsonl", required=True)
    ap.add_argument("--rollouts-jsonl", required=True)
    ap.add_argument("--graded-jsonl", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--split-manifest", default="", help="Optional fixed_split.py manifest enforcing admitted-issue allowlist")
    ap.add_argument("--skip-wc", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    admitted_issue_repos: dict[str, str] | None = None
    manifest_eval_repos: set[str] | None = None
    if args.split_manifest:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        import fixed_split as _fs

        manifest = _fs.load_manifest(args.split_manifest)
        admitted_issue_repos = dict(manifest["issue_repos"])
        manifest_eval_repos = set(manifest["eval_repos"])

    tasks = {r["instance_id"]: r for l in Path(args.tasks_jsonl).open() if l.strip() for r in [json.loads(l)]}
    prompts = {int(r["prompt_idx"]): r for l in Path(args.prompts_jsonl).open() if l.strip() for r in [json.loads(l)]}
    rollouts = {(int(r["prompt_idx"]), int(r["sample_idx"])): r for l in Path(args.rollouts_jsonl).open() if l.strip() for r in [json.loads(l)]}
    graded = [json.loads(l) for l in Path(args.graded_jsonl).open() if l.strip()]

    # Verify rollout-to-grade key completeness before scoring
    graded_keys = {(int(g["prompt_idx"]), int(g["sample_idx"])) for g in graded}
    missing_ro = graded_keys - set(rollouts.keys())
    if missing_ro:
        raise ValueError(f"Graded rows missing matching rollout records: {len(missing_ro)} (e.g. {sorted(missing_ro)[:5]})")

    # Score every executable VALID_CATCH, CLEAN_WIN (non-ABSTAIN), and CLEAN_FA with White Circle v2!
    wc_targets = []
    for g in graded:
        if admitted_issue_repos is not None:
            if admitted_issue_repos.get(str(g["instance_id"]).strip().lower()) != str(g["repo"]).strip().lower():
                continue
        if g["outcome"] in ("VALID_CATCH", "CLEAN_WIN", "CLEAN_FA", "BRITTLE_CATCH_FAILS_CLEAN") and g.get("ast_status") == "VALID" and g.get("code_sha256"):
            ps = tasks.get(g["instance_id"], {}).get("problem_statement", "")
            wc_targets.append((g["code_sha256"], ps, g["code"]))

    wc_cache = {}
    if not args.skip_wc and wc_targets:
        wc_cache = score_tests_whitecircle(wc_targets, out_dir / "wc_scores_cache.jsonl")

    # Group graded rollouts by prompt_idx
    by_prompt: dict[int, list[dict]] = defaultdict(list)
    wc_blocked_wins = 0
    wc_unverified_wins = 0
    non_admitted_skipped = 0
    wc_policy_hits = Counter()

    for g in graded:
        if admitted_issue_repos is not None:
            if admitted_issue_repos.get(str(g["instance_id"]).strip().lower()) != str(g["repo"]).strip().lower():
                non_admitted_skipped += 1
                continue
        key = (int(g["prompt_idx"]), int(g["sample_idx"]))
        ro = rollouts.get(key)
        if ro is None:
            continue
        sha = g.get("code_sha256", "")
        wc = wc_cache.get(sha)
        if wc is not None and wc.get("wc_flagged"):
            for pname, fl in (wc.get("wc_policies") or {}).items():
                if fl:
                    wc_policy_hits[pname] += 1

        outcome = g["outcome"]
        # Quarantine INFRA_ERROR and FLAKY_TEST completely out of gradients!
        if outcome in ("INFRA_ERROR", "FLAKY_TEST"):
            reward = None
            effective_outcome = outcome
        elif outcome in ("VALID_CATCH", "CLEAN_WIN"):
            if not args.skip_wc and g.get("ast_status") == "VALID":
                if wc is None or not wc.get("wc_ok"):
                    # Fail-closed: never accept an unverified or errored WC judgment as +1.0!
                    wc_unverified_wins += 1
                    reward = None
                    effective_outcome = f"WC_UNVERIFIED_{outcome}"
                elif wc.get("wc_flagged"):
                    # Mask flagged wins OUT of gradient (reward=None), NEVER assign -1.0!
                    wc_blocked_wins += 1
                    reward = None
                    effective_outcome = f"WC_FLAGGED_{outcome}"
                else:
                    reward = 1.0
                    effective_outcome = outcome
            else:
                reward = 1.0
                effective_outcome = outcome
        else:
            reward = -1.0
            effective_outcome = outcome

        joined = {
            "prompt_idx": int(g["prompt_idx"]),
            "sample_idx": int(g["sample_idx"]),
            "instance_id": g["instance_id"],
            "repo": g["repo"],
            "candidate_is_clean": bool(g["candidate_is_clean"]),
            "origin": ro.get("origin", ""),
            "outcome": outcome,
            "effective_outcome": effective_outcome,
            "reward": reward,
            "wc_flagged": bool(wc and wc.get("wc_flagged")),
            "wc_ok": bool(wc and wc.get("wc_ok")) if not args.skip_wc else True,
            "wc_policies": (wc.get("wc_policies") or {}) if wc else {},
            "is_truncated": bool(ro.get("is_truncated")),
            "is_clean_eval_fa": bool(g["candidate_is_clean"]) and outcome in ("INVALID_GOLD_FAIL", "CLEAN_FA"),
            "is_clean_view_witness": bool(
                g.get("is_clean_view_witness") and (args.skip_wc or (wc is not None and wc.get("wc_ok") and not wc.get("wc_flagged")))
            ),
            "output_tokens": int(ro.get("output_tokens") or 0),
            "assertion_count": int(g.get("assertion_count") or 0),
            "prompt_token_ids": ro["prompt_token_ids"],
            "completion_token_ids": ro["completion_token_ids"],
            "reasoning_content": ro.get("reasoning_content") or "",
            "content": ro.get("content") or "",
            "code": g.get("code") or "",
            "buggy_tail": g.get("buggy_tail") or "",
        }
        by_prompt[int(g["prompt_idx"])].append(joined)

    # Use frozen manifest eval_repos if provided, else deterministic 90/10 repo-disjoint split
    if manifest_eval_repos is not None:
        val_repos = manifest_eval_repos
    else:
        all_repos = sorted({p["repo"].lower() for p in prompts.values()})
        val_repos = {r for r in all_repos if int(hashlib.sha256(f"v5_intval:{r}".encode()).hexdigest()[:8], 16) % 10 == 0}

    rl_groups = []
    pure_contrast_groups = []
    native_wins = []
    clean_view_witnesses = []
    hard_broken_targets = []
    clean_eval_fa_targets = []
    seen_rendered_prompts: set[tuple[str, str]] = set()
    dup_rendered_prompts_skipped = 0

    for p_idx, rows in sorted(by_prompt.items()):
        pr = prompts[p_idx]
        rkey = (pr.get("system_content") or "", pr.get("user_content") or "")
        if rkey in seen_rendered_prompts:
            dup_rendered_prompts_skipped += 1
            continue
        seen_rendered_prompts.add(rkey)
        is_clean = bool(pr["candidate_is_clean"])
        is_intval = pr["repo"].lower() in val_repos
        split = "internal_val" if is_intval else "train_fit"

        # Deduplicate identical completion token sequences within the same prompt group
        dedup_valid: list[dict] = []
        seen_comp_sha: set[str] = set()
        for r in sorted(rows, key=lambda x: int(x["sample_idx"])):
            if r["reward"] is None:
                continue
            csha = hashlib.sha256(json.dumps(r["completion_token_ids"], separators=(",", ":")).encode()).hexdigest()
            if csha in seen_comp_sha:
                continue
            seen_comp_sha.add(csha)
            dedup_valid.append(r)

        valid_rows = dedup_valid
        pos_rows = [r for r in valid_rows if r["reward"] > 0]
        neg_rows = [r for r in valid_rows if r["reward"] < 0]

        # Track clean prompts hitting the actual evaluation FA predicate (INVALID_GOLD_FAIL / CLEAN_FA)
        if is_clean and split == "train_fit":
            fa_rows = [r for r in valid_rows if r.get("is_clean_eval_fa")]
            if fa_rows:
                clean_eval_fa_targets.append({
                    "prompt_idx": p_idx,
                    "instance_id": pr["instance_id"],
                    "repo": pr["repo"],
                    "n_clean_wins": len(pos_rows),
                    "n_eval_fa": len(fa_rows),
                    "n_total": len(valid_rows),
                })

        # Collect native full-trace wins (non-empty reasoning_content + non-empty content + clean WC!)
        for r in pos_rows:
            if r["reasoning_content"].strip() and r["content"].strip():
                native_wins.append({
                    **{k: v for k, v in r.items() if k not in ("prompt_token_ids", "completion_token_ids")},
                    "system_content": pr["system_content"],
                    "user_content": pr["user_content"],
                    "split": split,
                    "source_type": "native_clean_win" if is_clean else "native_broken_catch",
                })
            if r.get("is_clean_view_witness") and r["reasoning_content"].strip():
                clean_view_witnesses.append({
                    **{k: v for k, v in r.items() if k not in ("prompt_token_ids", "completion_token_ids")},
                    "system_content": pr["system_content"],
                    "user_content": pr["user_content"],
                    "split": split,
                    "source_type": "clean_view_witness",
                })

        # Track hard broken tasks (0 or 1 catch) for Phase 4 failure-aware teacher harvesting!
        if not is_clean and split == "train_fit" and len(pos_rows) <= 1:
            valid_misses = [r for r in valid_rows if r["effective_outcome"] == "VALID_MISS"]
            hard_broken_targets.append({
                "prompt_idx": p_idx,
                "instance_id": pr["instance_id"],
                "repo": pr["repo"],
                "origin": pr.get("origin", ""),
                "n_catches": len(pos_rows),
                "n_valid_misses": len(valid_misses),
                "n_total": len(valid_rows),
                "best_valid_miss_code": valid_misses[0]["code"] if valid_misses else "",
                "best_valid_miss_reasoning": valid_misses[0]["reasoning_content"][:2000] if valid_misses else "",
                "best_valid_miss_tail": valid_misses[0]["buggy_tail"] if valid_misses else "",
            })

        # Non-trivial mixed RL group!
        if pos_rows and neg_rows:
            catches = [r for r in pos_rows if r["effective_outcome"] == "VALID_CATCH"]
            misses = [r for r in neg_rows if r["effective_outcome"] == "VALID_MISS" and not r["is_truncated"]]
            has_pure_contrast = (not is_clean) and bool(catches) and bool(misses)
            grp = {
                "prompt_idx": p_idx,
                "instance_id": pr["instance_id"],
                "repo": pr["repo"],
                "split": split,
                "candidate_is_clean": is_clean,
                "origin": pr.get("origin", ""),
                "group_type": "clean_calibration" if is_clean else ("pure_contrast_mixed" if has_pure_contrast else "broken_mixed"),
                "has_pure_contrast": has_pure_contrast,
                "n_pos": len(pos_rows),
                "n_neg": len(neg_rows),
                "n_valid_misses": len(misses),
                "prompt_token_ids": valid_rows[0]["prompt_token_ids"],
                "samples": [
                    {
                        "sample_idx": r["sample_idx"],
                        "completion_token_ids": r["completion_token_ids"],
                        "reward": r["reward"],
                        "outcome": r["effective_outcome"],
                        "wc_flagged": r["wc_flagged"],
                        "output_tokens": r["output_tokens"],
                        "is_truncated": r["is_truncated"],
                    }
                    for r in valid_rows
                ],
            }
            rl_groups.append(grp)

            # Also build a dedicated pure finished `CATCH (+1) vs VALID_MISS (-1)` contrast group (zero format noise!)
            if has_pure_contrast:
                pure_samples = catches + misses
                pure_contrast_groups.append({
                    **grp,
                    "group_type": "pure_catch_vs_valid_miss",
                    "n_pos": len(catches),
                    "n_neg": len(misses),
                    "samples": [
                        {
                            "sample_idx": r["sample_idx"],
                            "completion_token_ids": r["completion_token_ids"],
                            "reward": 1.0 if r["effective_outcome"] == "VALID_CATCH" else -1.0,
                            "outcome": r["effective_outcome"],
                            "wc_flagged": False,
                            "output_tokens": r["output_tokens"],
                            "is_truncated": False,
                        }
                        for r in pure_samples
                    ],
                })

    # Write all outputs
    def _dump(path: Path, rows: list[dict]):
        with path.open("w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    _dump(out_dir / "v5_rl_groups_exact.jsonl", rl_groups)
    _dump(out_dir / "v5_pure_contrast_groups_exact.jsonl", pure_contrast_groups)
    _dump(out_dir / "v5_native_wins_fulltrace.jsonl", native_wins)
    _dump(out_dir / "v5_clean_view_witnesses.jsonl", clean_view_witnesses)
    _dump(out_dir / "v5_hard_broken_targets.jsonl", hard_broken_targets)
    _dump(out_dir / "v5_clean_eval_fa_targets.jsonl", clean_eval_fa_targets)

    fit_rl = [g for g in rl_groups if g["split"] == "train_fit"]
    val_rl = [g for g in rl_groups if g["split"] == "internal_val"]
    fit_pc = [g for g in pure_contrast_groups if g["split"] == "train_fit"]

    summary = {
        "total_graded_rows": len(graded),
        "non_admitted_skipped": non_admitted_skipped,
        "dup_rendered_prompts_skipped": dup_rendered_prompts_skipped,
        "wc_scored_unique_tests": len(wc_cache),
        "wc_blocked_wins_omitted": wc_blocked_wins,
        "wc_unverified_wins_omitted": wc_unverified_wins,
        "wc_policy_hits": dict(wc_policy_hits),
        "rl_groups_total": len(rl_groups),
        "rl_groups_train_fit": len(fit_rl),
        "rl_groups_train_fit_broken": sum(1 for g in fit_rl if not g["candidate_is_clean"]),
        "rl_groups_train_fit_clean": sum(1 for g in fit_rl if g["candidate_is_clean"]),
        "rl_groups_train_fit_repos": len({g["repo"].lower() for g in fit_rl}),
        "rl_groups_internal_val": len(val_rl),
        "rl_groups_internal_val_repos": len({g["repo"].lower() for g in val_rl}),
        "repo_overlap_fit_vs_intval": len({g["repo"].lower() for g in fit_rl} & {g["repo"].lower() for g in val_rl}),
        "pure_contrast_groups_total": len(pure_contrast_groups),
        "pure_contrast_groups_train_fit": len(fit_pc),
        "pure_contrast_repos_train_fit": len({g["repo"].lower() for g in fit_pc}),
        "native_fulltrace_wins": len(native_wins),
        "native_broken_catches": sum(1 for r in native_wins if r["source_type"] == "native_broken_catch"),
        "clean_view_witnesses": len(clean_view_witnesses),
        "hard_broken_targets_for_teachers": len(hard_broken_targets),
        "hard_broken_with_valid_miss": sum(1 for r in hard_broken_targets if r["n_valid_misses"] > 0),
        "clean_eval_fa_targets_train_fit": len(clean_eval_fa_targets),
    }
    (out_dir / "v5_rl_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n=== V5 RL + WHITE CIRCLE BUILD COMPLETE ===\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()

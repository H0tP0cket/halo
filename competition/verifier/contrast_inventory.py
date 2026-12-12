"""Inventory archived Train contrasts without changing labels or selecting training examples.

Run with --root <splits_v4> --out-dir <new directory>. Each issue records same-policy,
same-prompt pairs by sample index, and cross-patch witnesses separately. Length matches
require the longer output to have at most 1.5 times the shorter output's token count.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def _rows(root, name, hashes):
    digest = hashlib.sha256()
    with (root / name).open("rb") as source:
        for line in source:
            digest.update(line)
            if line.strip():
                yield json.loads(line)
    hashes[name] = digest.hexdigest()


def _index(rows, key, name):
    result = {}
    for row in rows:
        k = key(row)
        if k in result:
            raise ValueError(f"Duplicate {name} key {k}")
        result[k] = row
    return result


def _prompts(root, version, prompts_file, hashes):
    tasks = _index(_rows(root, f"train_tasks_{version}.jsonl", hashes), lambda t: t["instance_id"], "task")
    prompts = _index(_rows(root, prompts_file, hashes), lambda p: p["prompt_idx"], "prompt")
    seen = set()
    for prompt in prompts.values():
        iid = prompt["instance_id"]
        clean = prompt["candidate_is_clean"]
        if prompt["split_partition"] != "train_core" or (iid, clean) in seen:
            raise ValueError(f"Out-of-split or repeated Train prompt for {iid}")
        seen.add((iid, clean))
        task = tasks[iid]
        candidate = task["clean_patch" if clean else "buggy_patch"]
        patch_hash = hashlib.sha256(candidate["patch"].encode()).hexdigest()
        text = "\n".join(prompt[k] for k in ("arm", "system_content", "user_content"))
        if (
            task["repo"] != prompt["repo"]
            or task["base_commit"] != prompt["base_commit"]
            or patch_hash != candidate["patch_sha256"]
            or patch_hash != prompt["candidate_patch_sha256"]
            or hashlib.sha256(text.encode()).hexdigest() != prompt["pack_sha256"]
        ):
            raise ValueError(f"Task, patch or pack mismatch for {iid}")
        del prompt["system_content"], prompt["user_content"]
    return prompts


def _sample_key(row):
    return row["prompt_idx"], row["sample_idx"]


def _groups(root, prefix, prompts, broken_draws, hashes):
    checks = _index(_rows(root, prefix + "regrade.jsonl", hashes), _sample_key, "replay")
    expected = {(idx, s) for idx, p in prompts.items() for s in range(4 if p["candidate_is_clean"] else broken_draws)}
    groups = defaultdict(list)
    model = None
    for row in _rows(root, prefix + "graded.jsonl", hashes):
        key = _sample_key(row)
        if key not in expected:
            raise ValueError(f"Duplicate or unexpected grade in {prefix} at {key}")
        expected.remove(key)
        model = model or row["model"]
        prompt = prompts[key[0]]
        identity = ("instance_id", "arm", "candidate_is_clean")
        fields = (*identity, "repo", "pack_sha256", "candidate_patch_sha256", "candidate_source")
        if row["model"] != model or any(row[k] != prompt[k] for k in fields):
            raise ValueError(f"Grade identity mismatch in {prefix} at {key}")
        replay = checks.pop(key, None)
        if row["tier"] in ("CATCH", "REPRO"):
            if (
                replay
                and replay.get("code_sha256")
                and replay["code_sha256"] != hashlib.sha256(row["extracted_code"].encode()).hexdigest()
            ):
                raise ValueError(f"Replayed code mismatch in {prefix} at {key}")
            if not replay or any(row[k] != replay[k] for k in (*identity, "tier", "cand_outcome")):
                raise ValueError(f"Missing or inconsistent replay in {prefix} at {key}")
        elif replay:
            raise ValueError(f"Unexpected replay in {prefix} at {key}")
        fields = (
            "model",
            "prompt_idx",
            "sample_idx",
            "seed",
            "tier",
            "reward",
            "output_tokens",
            "ok",
            "candidate_is_clean",
            "antihack_passed",
            "gold_leak_flagged",
            "test_patch_leak_hits",
            "base_outcome",
            "gold_outcome",
            "cand_outcome",
        )
        groups[key[0]].append(({field: row[field] for field in fields if field in row}, replay))
    if expected or checks:
        raise ValueError(f"Incomplete {prefix} with {len(expected)} missing grades and {len(checks)} orphan replays")
    return groups


def _contrast(samples):
    """Keep evidence for each alternative, including unpaired outcomes and untested clean panels."""
    alternatives = []
    for row, replay in samples:
        if not row["ok"] or row["reward"] is None or row["gold_leak_flagged"] or row.get("test_patch_leak_hits"):
            continue
        clean = row["candidate_is_clean"]
        sample = {k: row[k] for k in ("sample_idx", "tier", "reward", "output_tokens")}
        if "seed" in row:
            sample["seed"] = row["seed"]
        if (
            clean
            and row["tier"] == "FALSE_ALARM"
            and all(row[k] == "FAIL" for k in ("base_outcome", "gold_outcome", "cand_outcome"))
        ):
            sample["role"] = "triple_failure"
        elif replay and not replay.get("regrade_error") and replay["all_clean_siblings_pass"]:
            outcomes = replay["outcomes"]
            if not row["antihack_passed"] or row["base_outcome"] != "FAIL" or row["gold_outcome"] != "PASS":
                raise ValueError(f"Invalid reproduction in grade {_sample_key(row)}")
            sample.update(
                role="clean_win" if clean else ("catch" if row["tier"] == "CATCH" else "valid_miss"),
                replay_clean=outcomes["clean"] or None,
                replay_buggy=outcomes["buggy"] or None,
                extra_clean=replay["n_extra_clean"],
                extra_broken_killed=replay["n_other_buggy_killed"],
            )
        else:
            continue
        alternatives.append(sample)
    alternatives.sort(key=lambda x: x["sample_idx"])
    matches = []
    for win in alternatives:
        if win["role"] in ("catch", "clean_win"):
            for loss in alternatives:
                if loss["role"] in ("valid_miss", "triple_failure"):
                    low, high = sorted((win["output_tokens"], loss["output_tokens"]))
                    if low > 0 and high <= 1.5 * low:
                        matches.append([win["sample_idx"], loss["sample_idx"]])
    return {"samples": alternatives, "length_matched_pairs": matches}


def build_inventory(root: Path) -> tuple[list[dict], dict]:
    """Read the fixed v4.2/v4.3 Train archive, validating joins within each rollout policy."""
    hashes = {}
    hard_file = "l4_1/datasets/hard_0_of_8_broken_tasks.json"
    raw = (root / hard_file).read_bytes()
    hashes[hard_file] = hashlib.sha256(raw).hexdigest()
    hard = _index(json.loads(raw)["all_hard_tasks"], lambda r: r["instance_id"], "hard roster")
    issues = {}
    streams = {}
    for version, prompt_file, draws, prefixes in (
        (
            "v4_2",
            "prompts_v4_2/train_core_paired_p0.jsonl",
            8,
            ("l4_1/train_core_", "l4_7/arm_a_rl2/", "l4_7/arm_b_sdpg_rl/"),
        ),
        ("v4_3", "prompts_v4_3/v43_step1_rollout_prompts.jsonl", 6, ("c1_v43/v43_base_",)),
    ):
        prompts = _prompts(root, version, prompt_file, hashes)
        for prefix in prefixes:
            groups = _groups(root, prefix, prompts, draws, hashes)
            streams[prefix] = {"prompts": len(prompts), "grades": sum(map(len, groups.values()))}
            for idx, prompt in sorted(prompts.items()):
                iid = prompt["instance_id"]
                clean = prompt["candidate_is_clean"]
                item = issues.setdefault(
                    iid,
                    {
                        "instance_id": iid,
                        "repo": prompt["repo"],
                        "version": version,
                        "hard_0_of_8": iid in hard,
                        "broken_witness": False,
                        "clean_view_witness": False,
                        "groups": [],
                    },
                )
                if item["version"] != version or item["repo"] != prompt["repo"]:
                    raise ValueError(f"Conflicting issue {iid} between Train archives")
                if (
                    iid in hard
                    and not clean
                    and prefix == "l4_1/train_core_"
                    and (idx != hard[iid]["prompt_idx"] or any(r["tier"] == "CATCH" for r, _ in groups[idx]))
                ):
                    raise ValueError(f"Invalid Base 0/8 roster entry for {iid}")
                group = _contrast(groups[idx])
                group.update(
                    {
                        k: prompt[k]
                        for k in (
                            "prompt_idx",
                            "candidate_is_clean",
                            "candidate_source",
                            "candidate_patch_sha256",
                            "pack_sha256",
                        )
                    }
                )
                group.update(prefix=prefix, model=groups[idx][0][0]["model"])
                item["groups"].append(group)
                if any(
                    s.get("replay_clean") == "PASS"
                    and s.get("replay_buggy") == "FAIL"
                    and s["role"] in ("catch", "clean_win")
                    for s in group["samples"]
                ):
                    item["clean_view_witness" if clean else "broken_witness"] = True

    if set(hard) - {
        iid
        for iid, issue in issues.items()
        if issue["version"] == "v4_2" and any(not g["candidate_is_clean"] for g in issue["groups"])
    }:
        raise ValueError("Missing hard roster issues")
    counts = Counter()
    for item in issues.values():
        groups = item["groups"]
        item["hard_clean_only"] = item["hard_0_of_8"] and item["clean_view_witness"] and not item["broken_witness"]
        for field in ("hard_0_of_8", "hard_clean_only", "broken_witness", "clean_view_witness"):
            counts[field] += item[field]
        for clean, name in ((False, "catch_vs_valid_miss"), (True, "clean_vs_triple")):
            counts[name] += any(g["candidate_is_clean"] == clean and g["length_matched_pairs"] for g in groups)
        if item["hard_clean_only"]:
            counts["hard_clean_only_openhands"] += any(
                not g["candidate_is_clean"] and "openhands" in g["candidate_source"].lower() for g in groups
            )
            counts["hard_clean_only_with_valid_miss"] += any(
                s["role"] == "valid_miss" and s["replay_buggy"] == "PASS" and s["replay_clean"] == "PASS"
                for g in groups
                for s in g["samples"]
            )
    counts["hard_clean_only_repos"] = len({x["repo"] for x in issues.values() if x["hard_clean_only"]})
    return [issues[i] for i in sorted(issues)], {
        "issues": len(issues),
        "distinct_issue_counts": counts,
        "streams": streams,
        "input_sha256": hashes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Archive directory containing splits_v4 inputs")
    parser.add_argument("--out-dir", required=True, type=Path, help="New directory for the inventory and summary")
    args = parser.parse_args()
    inventory, summary = build_inventory(args.root)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    with (args.out_dir / "contrast_inventory.jsonl").open("x", encoding="utf-8") as out:
        for issue in inventory:
            out.write(json.dumps(issue, separators=(",", ":")) + "\n")
    (args.out_dir / "contrast_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(summary["distinct_issue_counts"], indent=2) + "\n")


if __name__ == "__main__":
    main()

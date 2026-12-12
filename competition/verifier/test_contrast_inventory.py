"""Regression tests for the read-only Train inventory."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from competition.verifier.contrast_inventory import build_inventory


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _fixture(root, version, prefixes, prompt_file):
    iid = f"repo-{version}"
    task = {"instance_id": iid, "repo": "org/package", "base_commit": "rev"}
    prompts = []
    for idx, side in enumerate(("buggy_patch", "clean_patch")):
        patch_hash = hashlib.sha256(side.encode()).hexdigest()
        task[side] = {"patch": side, "patch_sha256": patch_hash}
        prompts.append(
            {
                "instance_id": iid,
                "repo": "org/package",
                "base_commit": "rev",
                "candidate_source": "openhands",
                "prompt_idx": idx,
                "candidate_is_clean": bool(idx),
                "candidate_patch_sha256": patch_hash,
                "system_content": "S",
                "user_content": side,
                "arm": "P0",
                "split_partition": "train_core",
                "pack_sha256": hashlib.sha256(f"P0\nS\n{side}".encode()).hexdigest(),
            }
        )
    _write(root / f"train_tasks_{version}.jsonl", [task])
    _write(root / prompt_file, prompts)
    for prefix in prefixes:
        grades, checks = [], []
        for idx, p in enumerate(prompts):
            clean = bool(idx)
            for s in range(4 if clean else 8 if version == "v4_2" else 6):
                catch = version == "v4_3" and not clean and s == 0
                tier = "CATCH" if catch else "REPRO" if s < 2 and not (clean and s) else "FALSE_ALARM"
                row = dict(
                    p,
                    sample_idx=s,
                    model=prefix,
                    ok=True,
                    reward=0.3,
                    gold_leak_flagged=False,
                    tier=tier,
                    base_outcome="FAIL",
                    cand_outcome="PASS" if tier == "REPRO" else "FAIL",
                    gold_outcome="FAIL" if tier == "FALSE_ALARM" else "PASS",
                    output_tokens=100 if s == 0 else 150,
                    antihack_passed=True,
                )
                grades.append(row)
                if tier != "FALSE_ALARM":
                    checks.append(
                        dict(
                            row,
                            outcomes={"clean": "PASS", "buggy": "FAIL" if clean or catch else "PASS"},
                            all_clean_siblings_pass=True,
                            n_extra_clean=1,
                            n_other_buggy_killed=0,
                        )
                    )
        _write(root / (prefix + "graded.jsonl"), grades)
        _write(root / (prefix + "regrade.jsonl"), checks)


class TestContrastInventory(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        _fixture(
            self.root,
            "v4_2",
            ("l4_1/train_core_", "l4_7/arm_a_rl2/", "l4_7/arm_b_sdpg_rl/"),
            "prompts_v4_2/train_core_paired_p0.jsonl",
        )
        _fixture(self.root, "v4_3", ("c1_v43/v43_base_",), "prompts_v4_3/v43_step1_rollout_prompts.jsonl")
        _write(
            self.root / "l4_1/datasets/hard_0_of_8_broken_tasks.json",
            [{"all_hard_tasks": [{"instance_id": "repo-v4_2", "prompt_idx": 0}]}],
        )

    def test_repeated_sample_keys_across_streams_preserve_policy_and_patch(self):
        (old, new), summary = build_inventory(self.root)
        self.assertTrue(old["hard_clean_only"])
        self.assertFalse(new["hard_clean_only"])
        self.assertEqual(len(old["groups"]), 6)
        self.assertEqual(summary["distinct_issue_counts"]["clean_vs_triple"], 2)
        self.assertEqual(summary["distinct_issue_counts"]["catch_vs_valid_miss"], 1)
        self.assertEqual(new["groups"][0]["length_matched_pairs"], [[0, 1]])
        self.assertEqual(new["groups"][0]["samples"][1]["role"], "valid_miss")
        self.assertEqual(len(summary["input_sha256"]), 13)

    def test_leak_flag_and_output_length(self):
        path = self.root / "c1_v43/v43_base_graded.jsonl"
        grades = [json.loads(line) for line in path.read_text().splitlines()]
        grades[1]["output_tokens"] = 151
        grades[6]["gold_leak_flagged"] = True
        _write(path, grades)
        (_, new), summary = build_inventory(self.root)
        self.assertEqual(summary["distinct_issue_counts"]["catch_vs_valid_miss"], 0)
        self.assertFalse(new["clean_view_witness"])

    def test_bad_joins_raise(self):
        for name, change, reason in (
            ("l4_1/train_core_graded.jsonl", "duplicate", "Duplicate or unexpected"),
            ("l4_1/train_core_regrade.jsonl", "duplicate", "Duplicate replay"),
            ("l4_1/train_core_graded.jsonl", "candidate_patch_sha256", "Grade identity mismatch"),
            ("l4_1/train_core_regrade.jsonl", "instance_id", "inconsistent replay"),
            ("prompts_v4_2/train_core_paired_p0.jsonl", "user_content", "pack mismatch"),
            ("prompts_v4_2/train_core_paired_p0.jsonl", "split_partition", "Out-of-split"),
        ):
            with self.subTest(name=name, change=change):
                path = self.root / name
                original = path.read_text()
                rows = [json.loads(line) for line in original.splitlines()]
                if change == "duplicate":
                    rows.append(rows[0])
                else:
                    rows[0][change] = "changed"
                _write(path, rows)
                with self.assertRaisesRegex(ValueError, reason):
                    build_inventory(self.root)
                path.write_text(original)


if __name__ == "__main__":
    unittest.main()

"""Regression tests for the binary GRPO signal report."""

import json
import math
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .training_signal_report import build_report
else:
    from training_signal_report import build_report


class SignalReportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.groups = []
        self.grades = []
        self.replays = []
        for idx, tiers in enumerate((["CATCH", "REPRO"], ["REPRO", "FALSE_ALARM"])):
            clean = bool(idx)
            ident = {"prompt_idx": idx, "candidate_is_clean": clean, "repo": f"repo{idx}"}
            messages = [{"thinking": str(i), "content": tier} for i, tier in enumerate(tiers)]
            self.groups.append(
                {
                    **ident,
                    "task_id": str(idx),
                    "completions": [[m] for m in messages],
                    "rewards": [1, -1],
                    "tiers": tiers,
                }
            )
            for i, tier in enumerate(tiers):
                sample = {**ident, "instance_id": str(idx), "sample_idx": i, "tier": tier}
                self.grades.append(
                    {
                        **sample,
                        "candidate_source": "swe_agent_hf" if clean else "openhands_rebench",
                        "model": "parent",
                        "candidate_patch_sha256": str(idx),
                        "pack_sha256": str(idx),
                        "reasoning_content": str(i),
                        "content": tier,
                        "output_tokens": 10 + i,
                        "base_outcome": "FAIL",
                        "gold_outcome": "FAIL" if tier == "FALSE_ALARM" else "PASS",
                        "cand_outcome": "PASS" if tier == "REPRO" else "FAIL",
                    }
                )
                if i == 0:
                    self.replays.append({**sample, "outcomes": {"buggy": "FAIL", "clean": "PASS"}})

    def write_rows(self, name, rows):
        dest = self.directory / name
        dest.write_text("".join(json.dumps(r) + "\n" for r in reversed(rows)))
        return dest

    def report(self):
        groups = self.write_rows("dataset", self.groups)
        grades = self.write_rows("grades", self.grades)
        replay = self.write_rows("replay", self.replays)
        return build_report(groups, [(grades, replay)])

    def test_archived_groups(self):
        self.grades.append({**self.grades[0], "prompt_idx": 9, "tier": "ENV_BROKEN"})
        report = self.report()
        self.assertEqual(report["archive"]["excluded_by_original_tier"], {"ENV_BROKEN": 1})
        saved = report["saved"]
        self.assertEqual(saved["by_source"]["OH"]["catch_vs_valid_miss"], 1)
        self.assertEqual(saved["by_source"]["SWE"]["clean_win_vs_triple_fail"], 1)
        self.assertEqual(saved["negative_share_pct"], {"broken/REPRO": 50, "clean/FALSE_ALARM": 50})
        self.assertAlmostEqual(saved["negative_coefficient"], 1 / (math.sqrt(2) + 1e-4))
        self.assertEqual(saved["winner_replay"]["independent_clean_untested"], 1)
        self.assertEqual(saved["winner_replay"]["independent_clean_pass"], 1)
        self.assertEqual(saved["generated_token_proxy"], {"positive": 20, "negative": 22})
        self.assertEqual(report["train"]["repos"], 1)
        self.assertEqual(report["internal_eval"]["repos"], 1)
        self.assertEqual(set(report["train"]["by_source"]), {"OH"})

    def test_duplicate_grade(self):
        self.grades.append(self.grades[0])
        with self.assertRaisesRegex(ValueError, "Duplicate grade"):
            self.report()

    def test_ambiguous_telemetry(self):
        self.grades.append({**self.grades[0], "sample_idx": 10})
        with self.assertRaisesRegex(ValueError, "Expected one matching"):
            self.report()

    def test_mismatched_replay(self):
        self.replays[0]["instance_id"] = "other"
        with self.assertRaisesRegex(ValueError, "Replay identity mismatch"):
            self.report()

    def test_missing_telemetry(self):
        del self.grades[0]["output_tokens"]
        self.replays.clear()
        saved = self.report()["saved"]
        self.assertEqual(saved["generated_token_proxy"]["missing_rows"], 1)
        self.assertEqual(saved["winner_replay"]["independent_clean_unknown"], 2)


if __name__ == "__main__":
    unittest.main()

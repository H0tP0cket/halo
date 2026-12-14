"""CPU checks for the release recipe and the columns added before Halo tokenization."""

import math
import unittest
from pathlib import Path

from competition.verifier.release import train


class ReplayTests(unittest.TestCase):
    def test_offsets_scope_and_shared_scaling(self):
        catch = {
            "prompt": {"sampled_token_ids": [9]},
            "completions": [{"sampled_token_ids": [1]}, {"sampled_token_ids": [2]}],
            "outcomes": ["VALID_CATCH", "VALID_MISS"],
            "rewards": [1.0, -1.0],
            "candidate_is_clean": False,
            "group_tag": "pure_catch_vs_valid_miss",
        }
        clean = {
            **catch,
            "candidate_is_clean": True,
            "group_tag": "clean_calibration",
            "outcomes": ["CLEAN_WIN", "INVALID_GOLD_FAIL"],
        }
        rows, stats = train.prepare_rows([catch, clean], [catch])
        positive, negative = rows["train"][0]["advantage_offsets"]
        self.assertAlmostEqual(positive, 0.5 / (math.sqrt(2) + 1e-4))
        self.assertEqual(positive, -negative)
        self.assertEqual(stats["detection_bonus_groups"], 1)
        self.assertEqual([r["final_weight"] for r in rows["train"]], [3.0, 1.0])
        for row in rows["train"]:
            self.assertAlmostEqual(row["advantage_scale"], 0.8)
        self.assertEqual(rows["train"][1]["advantage_offsets"], [0.0, 0.0])
        held = rows["test"][0]
        self.assertEqual(held["final_weight"], 3.0)
        self.assertEqual(held["advantage_offsets"], [0.0, 0.0])
        self.assertEqual(held["advantage_scale"], 1.0)
        self.assertEqual(held["completions"], catch["completions"])

    def test_wrong_file_rejected_before_parsing(self):
        with self.assertRaisesRegex(ValueError, "dataset SHA-256 mismatch"):
            train.load_groups(train.RECIPE)

    def test_relocated_recipe(self):
        recipe = train.render_recipe(Path("/data/run 1"))
        self.assertIn('  - "/data/run 1/groups"', recipe)
        self.assertIn('output_dir: "/data/run 1/checkpoints"', recipe)
        self.assertIn(f'model_revision: "{train.REVISION}"', recipe)
        self.assertIn("group_paired: true", recipe)
        self.assertIn("final_channel_weight: 3.0", recipe)
        self.assertNotIn("/vol/jobs/", recipe)


if __name__ == "__main__":
    unittest.main()

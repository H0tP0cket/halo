"""Scorecard tests for strict pairing, provenance and explicit seed subsets."""

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from competition.verifier import score_val_3seed_table as score


def _grades(seeds=(0, 42)):
    return [
        {
            "instance_id": "owner/repo-123",
            "repo": "owner/repo",
            "prompt_idx": prompt,
            "candidate_is_clean": bool(prompt),
            "candidate_patch_sha256": str(prompt) * 64,
            "candidate_source": "openhands",
            "arm": "pre_plus_diff",
            "pack_sha256": str(prompt + 2) * 64,
            "grader_mode": "gold_and_candidate",
            "seed": seed,
            "sample_idx": 99,
            "model": "model",
            "model_tag": "tag",
            "tier": "REPRO" if prompt else "CATCH",
            "antihack_passed": True,
            "base_outcome": "FAIL",
            "gold_outcome": "PASS",
        }
        for seed in seeds
        for prompt in (0, 1)
    ]


class ScorecardTests(unittest.TestCase):
    def run_cli(self, rows, flags=(), repeat_file=False):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "graded.jsonl"
            payload = "".join(json.dumps(row) + "\n" for row in rows).encode()
            path.write_bytes(payload)
            spec = f"A={path}" + (f"+{path}" if repeat_file else "")
            with (
                patch.object(sys, "argv", ["score", "--specs", spec, *flags]),
                contextlib.redirect_stdout(io.StringIO()) as out,
            ):
                score.main()
            report = json.loads(out.getvalue())
            self.assertEqual(report["inputs"]["A"]["files"][0]["sha256"], hashlib.sha256(payload).hexdigest())
            return report

    def test_happy_path_scores_and_seed_zero(self):
        report = self.run_cli(_grades(), ("--expected-prompts", "2"))
        self.assertEqual(report["models"]["A"]["all_exact"], 100)
        self.assertEqual(report["models"]["A"]["n"], 4)
        self.assertEqual(report["inputs"]["A"]["model_by_seed"], {"0": "model", "42": "model"})

    def test_reject_duplicate_file(self):
        with self.assertRaisesRegex(ValueError, "Duplicate scorecard key"):
            self.run_cli(_grades(), repeat_file=True)

    def test_reject_incomplete_grade_table(self):
        with self.assertRaisesRegex(ValueError, "Missing scorecard key"):
            self.run_cli(_grades()[:-1])
        with self.assertRaisesRegex(ValueError, "Missing paired candidate"):
            self.run_cli(_grades()[:1])
        with self.assertRaisesRegex(ValueError, "expected 4 prompts"):
            self.run_cli(_grades(), ("--expected-prompts", "4"))
        with self.assertRaisesRegex(ValueError, "expected seeds"):
            self.run_cli(_grades(), ("--expected-seeds", "0", "42", "43"))

    def test_reject_served_prompt_or_rng_mismatches(self):
        for field in ("prompt_token_ids_sha256", "sampling_seed"):
            with self.subTest(field=field):
                a = [dict(row, **{field: 0}) for row in _grades((42,))]
                b = [dict(row, **{field: 1}) for row in _grades((42,))]
                with self.assertRaisesRegex(ValueError, field):
                    score.paired_ci(score._precompute(a), score._precompute(b))

    def test_reject_model_or_prompt_swaps(self):
        for field in ("pack_sha256", "candidate_patch_sha256", "repo", "grader_mode", "candidate_source"):
            with self.subTest(field=field):
                a = _grades((42,))
                b = [dict(row, **{field: "changed"}) for row in a]
                with self.assertRaisesRegex(ValueError, field):
                    score.paired_ci(score._precompute(a), score._precompute(b))
        grades = _grades()
        grades[0]["model"] = "another"
        with self.assertRaisesRegex(ValueError, "conflicting model IDs"):
            self.run_cli(grades)

    def test_compare_only_planned_seed_subset_with_full_keys(self):
        a = score._precompute(_grades())
        b = score._precompute(_grades((0,)))
        with self.assertRaisesRegex(ValueError, "Different seed sets"):
            score.paired_ci(a, b)
        with self.assertWarnsRegex(UserWarning, "restricted to seeds"):
            result = score.paired_ci(a, b, n_boot=10, allow_seed_subset=True)
        self.assertEqual(result["n_paired"], 2)
        self.assertEqual(result["paired_seeds"], [0])
        self.assertEqual(result["diffs_b_minus_a"]["all_exact"], [0, 0, 0])
        for row in b:
            row["key"] = (row["key"][0] + 2, 0)
        with self.assertRaisesRegex(ValueError, "Mismatched paired keys"):
            score.paired_ci(score._precompute(_grades((0,))), b, allow_seed_subset=True)


if __name__ == "__main__":
    unittest.main()

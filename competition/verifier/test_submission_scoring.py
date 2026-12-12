"""Exercise the submission CLI and real offline grading on one synthetic clean/broken pair."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import eval_submission as evaluator
    from .test_p0_packaging import _fixture, _SmallTokenizer, package
else:
    import eval_submission as evaluator
    from test_p0_packaging import _fixture, _SmallTokenizer, package


class SubmissionScoreTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.task = _fixture(root)
        self.prompts = package._pack_prompts([self.task], root, _SmallTokenizer())["pre_plus_diff"]
        self.iid = self.task["instance_id"]
        self.snapshots = {self.iid: (root / f"{self.iid}.tar.gz").read_bytes()}
        self.output = root / "results.json"
        self.gens = []
        for p, idx in zip(self.prompts, (19, 7), strict=True):
            p["prompt_idx"] = idx
            for seed in (42, 43, 44):
                self.gens.append(
                    {
                        "seed": seed,
                        "prompt_idx": idx,
                        "sample_idx": seed - 42,
                        "content": "PASS"
                        if seed == 43
                        else (
                            "```python\nfrom strings import is_empty\ndef test_spaces():\n    assert is_empty('   ')\n```"
                        ),
                        "output_tokens": 512,
                        "finish_reason": "length" if seed == 44 else "stop",
                    }
                )

    def run_cli(self, rows):
        with (
            patch.object(sys, "argv", ["score", "--model", "fixture", "--dataset", "demo", "--out", str(self.output)]),
            patch.object(
                evaluator, "load_eval_bundle", return_value=([self.task], self.prompts, self.snapshots)
            ) as load,
            patch("submission_generation.generate_vllm", return_value=rows) as generate,
            patch.object(evaluator.EnvProvisioner, "provision", side_effect=AssertionError("Unexpected fetch")),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            evaluator.main()
        self.assertEqual(load.call_args.kwargs["arm"], "pre_plus_diff")
        self.assertEqual(generate.call_args.kwargs["seeds"], [42, 43, 44])
        return json.loads(self.output.read_text())["result"]

    def test_three_seeds_share_real_hf_grader_and_val_scorecard(self):
        self.gens[0].update(prompt_token_ids=[3, 4], completion_token_ids=[5, 6], raw_completion_text="fixture")
        result = self.run_cli(self.gens)
        self.assertEqual(result["engine"], "vllm")
        metrics = result["overall"]
        self.assertEqual(metrics["tier_counts_all"], {"REPRO": 1, "CATCH": 1, "TRUNCATED": 2, "ABSTAIN": 2})
        self.assertEqual(metrics["scorecard_denominators"]["broken_valid"], 1)
        self.assertEqual(metrics["scorecard_denominators"]["clean_finished"], 2)
        self.assertEqual(metrics["scorecard_by_seed_pct"]["42"]["all_exact"], 100)
        self.assertEqual(metrics["scorecard_by_seed_pct"]["44"]["finish"], 0)
        for name in ("brk_catch", "cln_win", "all_exact", "loop"):
            self.assertEqual(metrics["scorecard_pct"][name], 33.33)
        self.assertEqual(metrics["scorecard_pct"]["cat_given_val"], 100)
        self.assertEqual(metrics["scorecard_pct"]["val_given_fin"], 50)
        for row in result["records"]:
            self.assertEqual(row["candidate_is_clean"], row["prompt_idx"] == 19)
            self.assertEqual(row["grader_mode"], "gold_and_candidate")
            if row["candidate_is_clean"] and row["seed"] == 42:
                self.assertEqual(row["capture_sha256"], evaluator.fingerprint([3, 4], [5, 6], "fixture"))

    def test_reject_incomplete_or_duplicate_seed_keys_and_wrong_patch(self):
        for rows in (self.gens[:-1], self.gens[:-1] + self.gens[:1]):
            with self.assertRaisesRegex(ValueError, "one generation per prompt"):
                self.run_cli(rows)
        self.gens[-1]["candidate_patch_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "candidate_patch_sha256"):
            self.run_cli(self.gens)

    def test_transformers_is_an_explicit_alternative(self):
        rows = [
            {"seed": 1, "prompt_idx": p["prompt_idx"], "output_tokens": 1, "final_text": "PASS"} for p in self.prompts
        ]
        args = [
            "score",
            "--model",
            "fixture",
            "--dataset",
            "demo",
            "--out",
            str(self.output),
            "--engine",
            "transformers",
            "--seeds",
            "1",
            "--thinking-token-budget",
            "256",
        ]
        with (
            patch.object(sys, "argv", args),
            patch.object(evaluator, "load_eval_bundle", return_value=([self.task], self.prompts, self.snapshots)),
            patch.object(evaluator, "_generate_transformers", return_value=(rows, 0, 0)) as generate,
            patch("submission_generation.generate_vllm", side_effect=AssertionError("Unexpected engine")),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            evaluator.main()
        self.assertEqual(generate.call_args.kwargs["thinking_token_budget"], 256)
        result = json.loads(self.output.read_text())["result"]
        self.assertEqual(result["engine"], "transformers")
        self.assertEqual(result["overall"]["tier_counts_all"], {"ABSTAIN": 2})

    def test_fail_before_generation_for_bad_bundle(self):
        for changes, message in (
            ({"candidate_source": "wrong"}, "source"),
            ({"user_content": "wrong"}, "pack hash"),
            ({"candidate_patch_sha256": "wrong"}, "patch mismatch"),
        ):
            with patch.dict(self.prompts[0], changes), self.assertRaisesRegex(ValueError, message):
                self.run_cli(self.gens)
        with patch.dict(self.task, pinned_wheels=["pkg"]), self.assertRaisesRegex(ValueError, "zero-install"):
            self.run_cli(self.gens)
        self.snapshots.clear()
        with self.assertRaisesRegex(FileNotFoundError, "offline snapshot"):
            self.run_cli(self.gens)

    def test_clean_gold_fail_denominators_and_paired_validation(self):
        rows = [
            dict(p, grader_mode="gold_and_candidate", seed=seed, output_tokens=10, tier="ABSTAIN")
            for p in self.prompts
            for seed in (42, 43, 44)
        ]
        changed = [r.copy() for r in rows]
        changed[0].update(gold_outcome="FAIL", tier="FALSE_ALARM")
        changed[1].update(gold_outcome="FAIL", tier="ENV_BROKEN")
        changed[2].update(gold_outcome="FAIL", finish_reason="length")
        seeds = [42, 43, 44]
        metrics = evaluator.compute_metrics_for_records(changed, seeds=seeds, n_boot=0)
        self.assertEqual(metrics["scorecard_pct"]["cln_fa"], 33.33)
        self.assertEqual(metrics["scorecard_pct"]["fa_given_fin"], 100)
        paired = evaluator.compute_paired_delta(rows, changed, seeds=seeds, n_boot=0)
        self.assertEqual(paired["scorecard_pp"]["diffs_b_minus_a"]["cln_fa"], [33.33, None, None])
        self.assertEqual(paired["scorecard_pp"]["diffs_b_minus_a"]["fa_given_fin"], [100, None, None])
        with self.assertRaisesRegex(ValueError, "Missing scorecard key"):
            evaluator.compute_paired_delta(rows, changed[:-1], seeds=seeds)

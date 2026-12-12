"""Verify exact capture joins and local HF preflight without a job."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

if __package__:
    from .fixed_split import build_manifest
    from .grading_cache import load_rollouts
    from .hf_train_halo import _prepare_splits
    from .sampled_groups import prepare_groups
else:
    from fixed_split import build_manifest
    from grading_cache import load_rollouts
    from hf_train_halo import _prepare_splits
    from sampled_groups import prepare_groups


class CaptureJoinTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.archive = root / "raw"
        self.rows = []
        for i, ids in enumerate(([5, 99], [6])):
            self.rows.append(
                {
                    "instance_id": "x",
                    "repo": "a",
                    "prompt_idx": 12,
                    "sample_idx": i,
                    "candidate_is_clean": False,
                    "pack_sha256": "pack",
                    "prompt_token_ids": [1, 2],
                    "completion_token_ids": ids,
                    "raw_completion_text": "text",
                    "input_tokens": 2,
                    "output_tokens": len(ids),
                    "ok": True,
                    "finish_reason": "length" if i else "stop",
                }
            )
        self.write_capture()
        refs = [[r["sample_idx"], r["capture_sha256"]] for r in load_rollouts(self.archive)]
        self.group = {
            "task_id": "x",
            "repo": "a",
            "prompt_idx": 12,
            "candidate_is_clean": False,
            "pack_sha256": "pack",
            "rollout_refs": refs[::-1],
            "rewards": [-1, 1],
            "completions": ["first", "second"],
        }
        self.data = root / "dataset"
        self.args = SimpleNamespace(
            legacy_reproduction=False,
            split_manifest=root / "split",
            seed=42,
            max_prompt_length=2,
            max_completion_length=2,
        )

    def write_capture(self):
        self.archive.write_text("".join(json.dumps(row) + "\n" for row in self.rows))

    def test_preserve_reward_order_and_check_before_upload(self):
        (group,) = prepare_groups([self.group], [self.archive])
        self.assertEqual(group["completions"], [{"sampled_token_ids": [6]}, {"sampled_token_ids": [5, 99]}])
        groups = [group, dict(group, task_id="y", repo="b")]
        manifest = build_manifest([groups], ["c"], set(), {("b", "y")})
        self.args.split_manifest.write_text(json.dumps(manifest))
        self.data.write_text("".join(json.dumps(row) + "\n" for row in groups))
        self.assertEqual(_prepare_splits(self.args, self.data, "grpo"), ([group], groups[1:]))
        self.args.max_completion_length = 1
        with self.assertRaisesRegex(ValueError, "oversized"):
            _prepare_splits(self.args, self.data, "grpo")
        self.args.legacy_reproduction = True
        with self.assertRaisesRegex(ValueError, "historical"):
            _prepare_splits(self.args, self.data, "grpo")

    def test_self_distillation_summary_must_match(self):
        groups = [self.group, dict(self.group, task_id="y", repo="b")]
        manifest = build_manifest([groups], ["c"], set(), {("b", "y")})
        self.args.split_manifest.write_text(json.dumps(manifest))
        self.data.write_text("".join(json.dumps(row) + "\n" for row in groups))
        self.args.admission_summary = self.data.with_name("summary")
        self.args.admission_summary.write_text(
            json.dumps(
                {
                    "admission": "verified",
                    "dataset_sha256": hashlib.sha256(self.data.read_bytes()).hexdigest(),
                }
            )
        )
        _prepare_splits(self.args, self.data, "self-distill")
        self.data.write_text(self.data.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "verify"):
            _prepare_splits(self.args, self.data, "self-distill")

    def test_no_silent_substitution(self):
        self.rows[1]["completion_token_ids"] = [7]
        self.write_capture()
        with self.assertRaisesRegex(ValueError, "Capture mismatch"):
            prepare_groups([self.group], [self.archive])
        with self.assertRaisesRegex(ValueError, "unsigned"):
            prepare_groups([dict(self.group, rollout_refs=[(0, None), (1, None)])], [self.archive])

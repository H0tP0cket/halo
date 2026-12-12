"""Verify grading cache inputs and one-to-one shard results without launching jobs."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

if __package__:
    from . import hf_grade_and_regrade as worker
    from .artifact_cache import publish_cache
    from .grading_cache import cached_grades, grading_digest, load_rollouts, load_tasks, validate_grades
else:
    import hf_grade_and_regrade as worker
    from artifact_cache import publish_cache
    from grading_cache import cached_grades, grading_digest, load_rollouts, load_tasks, validate_grades


class GradingCacheTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.row = {"instance_id": "demo", "prompt_idx": 4, "sample_idx": 0, "seed": 42, "candidate_is_clean": True}

    def test_equal_size_different_grade_inputs(self):
        h = self.root / "harness"
        h.mkdir()
        files = (self.root / "demo.tar.gz", self.root / "worker.py", self.root / "prompts", h / "grader.py")
        for f in files:
            f.write_text("1")
        groups = [{"task": {"instance_id": "demo"}, "rollouts": [self.row]}]
        options = {
            "worker": files[1],
            "harness": h,
            "snapshot_dirs": (self.root,),
            "image": "img",
            "prompts": files[2],
        }
        digest = grading_digest(groups, **options)
        for f in files:
            f.write_text("2")
            self.assertNotEqual(digest, grading_digest(groups, **options))
            f.write_text("1")
        self.assertNotEqual(digest, grading_digest(groups, **options, check_gold_leak=True))
        self.row["content"] = "changed"
        self.assertNotEqual(digest, grading_digest(groups, **options))

    def test_reject_duplicate_task_and_sample_before_dispatch(self):
        path = self.root / "rollouts"
        path.write_text(json.dumps(self.row) + "\n" + json.dumps(dict(self.row, prompt_idx="4", ok=False)))
        for load in (load_rollouts, load_tasks):
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load(path)

    def test_cache_validates_keys_and_regrade_source(self):
        out = self.root / "grades"
        out.write_text(json.dumps(self.row))
        publish_cache(out, "abc")
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            cached_grades(out, "abc", [dict(self.row, seed=43)])
        a, b = [dict(self.row, src=s) for s in ("a", "b")]
        validate_grades([a, b], [b, a], regrade=True)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_grades([a, a], [a, b], regrade=True)

    def test_partial_grade_error_only_marks_unfinished_samples(self):
        task = {"instance_id": "demo", "base_commit": "abc", "gold_patch": "", "repo": "demo"}
        samples = [dict(self.row, ok=False), dict(self.row, sample_idx=1, candidate_patch_sha256="unknown")]
        spec = {"task_groups": [{"task": task, "rollouts": samples}]}
        (self.root / "in_shard_0.json").write_text(json.dumps(spec))
        args = SimpleNamespace(
            job_dir=str(self.root), shard_idx=0, check_gold_leak=False, grader_mode="gold_and_candidate"
        )
        variant = SimpleNamespace(workdir=self.root)
        env = SimpleNamespace(
            task_id="demo",
            repo="demo",
            base_commit="abc",
            root_dir=self.root,
            base=variant,
            gold=variant,
            candidate=None,
            clean_candidate=None,
        )
        with (
            patch.object(sys, "path", [str(Path(__file__).parent), *sys.path]),
            patch("harness.env_provisioner.EnvProvisioner.provision", return_value=env) as provision,
            patch("harness.grader.ExecutionCache"),
            patch.object(worker, "_build_halo_excludes_file"),
        ):
            worker._worker_grade(args)
            worker._worker_grade(args)
            provision.assert_called_once()
            rows = worker._load_jsonl(self.root / "out_shard_0.jsonl")
            self.assertEqual([(r["sample_idx"], r["tier"]) for r in rows], [(0, "API_ERROR"), (1, "ENV_BROKEN")])

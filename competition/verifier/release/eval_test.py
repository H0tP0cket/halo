"""Exercise the release command with local synthetic snapshots and no model downloads."""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from competition.verifier.release import eval as release
from competition.verifier.test_p0_packaging import _fixture, _SmallTokenizer, package


class ReleaseEvalTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.dataset = self.root / "bundle"
        for name in ("prompts", "tasks"):
            (self.dataset / name).mkdir(parents=True)
        self.task = _fixture(self.root)
        self.prompts = package._pack_prompts([self.task], self.root, _SmallTokenizer())["pre_plus_diff"]
        self.task["snapshot_tar_gz"] = (self.root / f"{self.task['instance_id']}.tar.gz").read_bytes()
        for key in package.JSON_TASK_FIELDS:
            self.task[key] = json.dumps(self.task[key])
        self.args = ["--dataset", str(self.dataset)]
        self.output = self.root / "result.json"

    def _write_bundle(self, n):
        tasks, prompts = [], []
        for i in range(n):
            fields = {"instance_id": f"strings-{i}", "repo": f"fixture/strings-{i}"}
            tasks.append({**self.task, **fields})
            prompts.extend({**p, **fields, "prompt_idx": 2 * i + j} for j, p in enumerate(self.prompts))
        for name, rows in (("tasks", tasks), ("prompts", prompts)):
            pq.write_table(pa.Table.from_pylist(rows), self.dataset / name / "test-00000-of-00001.parquet")

    def test_direct_offline_preflight_from_another_directory(self):
        self._write_bundle(80)
        run = subprocess.run(
            [sys.executable, "-B", release.__file__, "--preflight", *self.args],
            cwd=self.root,
            env={**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONPATH": ""},
            capture_output=True,
            text=True,
            check=True,
        )
        report = json.loads(run.stdout)
        self.assertEqual((report["n_tasks"], report["n_prompts"], report["seeds"]), (80, 160, [42, 43, 44]))
        self.assertEqual(len(report["dataset_sha256"]), 2)

    def test_preflight_rejects_remote_incomplete_reordered_or_corrupt_data(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            release.main(["--preflight", "--dataset", "org/unavailable"])
        self._write_bundle(79)
        with self.assertRaisesRegex(ValueError, "complete"):
            release.main(["--preflight", *self.args])
        self.prompts.reverse()
        self._write_bundle(80)
        with self.assertRaisesRegex(ValueError, "order"):
            release.main(["--preflight", *self.args])
        self.prompts[0]["user_content"] += "!"
        self._write_bundle(80)
        with self.assertRaisesRegex(ValueError, "pack hash"):
            release.main(["--preflight", *self.args])
        (self.dataset / "tasks/test-00000-of-00001.parquet").rename(self.dataset / "tasks/test-00000-of-00002.parquet")
        with self.assertRaisesRegex(ValueError, "shards"):
            release.main(["--preflight", *self.args])

    def test_paired_scoring_from_parquet_uses_all_attempts(self):
        self._write_bundle(1)
        base, trained = self.root / "base", self.root / "trained"
        base.mkdir()
        trained.mkdir()
        (trained / "adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": release._BASE, "revision": release.REVISION})
        )
        (trained / "parent_adapter_chain.json").write_text("[]")
        python = self.root / "python"
        python.touch()
        python.with_name("vllm").touch()

        def generate(**kwargs):
            self.assertEqual(kwargs["base_snapshot"], base)
            success = kwargs["model_id"] == str(trained.resolve())
            code = "```python\nfrom strings import is_empty\ndef test_spaces():\n    assert is_empty('   ')\n```"
            return [
                {
                    "prompt_idx": p["prompt_idx"],
                    "seed": seed,
                    "content": code if success else "PASS",
                    "output_tokens": 30,
                }
                for p in kwargs["prompts"]
                for seed in kwargs["seeds"]
            ]

        with (
            patch.object(release, "_TASKS", 1),
            patch("huggingface_hub.snapshot_download", return_value=str(base)) as download,
            patch.object(release.evaluator.submission_generation, "generate_vllm", side_effect=generate),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            release.main(
                [
                    "--base-model",
                    release._BASE,
                    "--trained-model",
                    str(trained),
                    "--vllm-python",
                    str(python),
                    "--out",
                    str(self.output),
                    *self.args,
                ]
            )
        payload = json.loads(self.output.read_text())
        download.assert_called_once_with(
            release._BASE, repo_type="model", token=False, allow_patterns=None, revision=release.REVISION
        )
        self.assertEqual(payload["base_revision"], release.REVISION)
        self.assertEqual(payload["base"]["overall"]["tier_counts_all"], {"ABSTAIN": 6})
        self.assertEqual(payload["trained"]["overall"]["tier_counts_all"], {"CATCH": 3, "REPRO": 3})
        self.assertEqual(payload["paired_comparison"]["scorecard_pp"]["diffs_b_minus_a"]["all_exact"][0], 100)

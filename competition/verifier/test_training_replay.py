"""Offline checks for sibling replays used in training, independent of official evaluation."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

if __package__:
    from .harness import grader
    from .harness.replay import clean_evidence, replay_winner
else:
    from harness import grader
    from harness.replay import clean_evidence, replay_winner


class TrainingReplayTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        folder = Path(directory.name)
        self.env = SimpleNamespace(
            task_id="example",
            base_commit="abc",
            candidate=None,
            clean_candidate=SimpleNamespace(name="clean", patch_sha256="xyz", patch_applied=True, workdir=folder),
            pool=[],
            other_buggy=[],
        )
        self.worker = grader.VerifierGrader(
            provisioner=SimpleNamespace(python_bin="python", extra_pythonpath=[], exec_root=folder),
            cache=grader.ExecutionCache(folder / "cache.db"),
            check_flaky=False,
            block_network=False,
        )
        self.winner = {"candidate_is_clean": True, "extracted_code": "example"}
        self.task = {"clean_patch": {"patch": "patch"}}
        self.error = grader.RunResult(grader.Outcome.ERROR, "unresolved", 1, 0, 0, 1, 0, 1)
        self.ok = grader.RunResult(grader.Outcome.PASS, "pass", 0, 1, 0, 0, 0, 1)
        self.fail = grader.RunResult(grader.Outcome.FAIL, "assertion", 1, 1, 1, 0, 0, 1)
        self.folder = folder

    def run_replay(self, responses):
        with (
            patch.object(grader, "create_isolated_execution_copy", return_value=(self.folder,) * 3),
            patch.object(grader, "cleanup_execution_copy"),
            patch.object(grader, "run_pytest_on_workdir", side_effect=responses) as execute,
        ):
            row = replay_winner(self.worker, self.env, self.task, self.winner)
            self.assertEqual(execute.call_count, len(responses))
            return row

    def test_retry_bypasses_cached_error_and_records_both_attempts(self):
        row = self.run_replay([self.error, self.ok])
        self.assertEqual(row["clean_evidence"], "PASS")
        self.assertTrue(row["all_clean_siblings_pass"])
        self.assertNotIn("regrade_error", row)
        self.assertEqual([r["outcome"] for r in row["replay_error_attempts"]["clean"]], ["ERROR", "PASS"])

    def test_unresolved_replay_quarantined(self):
        row = self.run_replay([self.error, self.error])
        self.assertEqual(row["clean_evidence"], "ERROR")
        self.assertIn("regrade_error", row)
        self.assertFalse(row["all_clean_siblings_pass"])

    def test_sandbox_error_gets_one_retry(self):
        row = self.run_replay([OSError("sandbox failed"), self.ok])
        self.assertEqual(row["clean_evidence"], "PASS")
        self.assertIn("OSError", row["replay_error_attempts"]["clean"][0]["reason"])

    def test_extra_clean_failure_distinct_from_infrastructure(self):
        self.env.pool = [SimpleNamespace(name="extra", patch_applied=True, patch_sha256="xyz", workdir=self.folder)]
        row = self.run_replay([self.ok, self.fail])
        self.assertEqual(row["pool_outcomes"], ["FAIL"])
        self.assertEqual(row["outcomes"]["extra_clean"], "FAIL")
        self.assertEqual(row["clean_evidence"], "FAIL")
        self.assertNotIn("regrade_error", row)

    def test_no_retry_for_confirmed_flaky_result(self):
        row = self.run_replay([grader.RunResult(grader.Outcome.ERROR, "flaky:PASS->FAIL", 1, 1, 0, 1, 0, 1)])
        self.assertIn("regrade_error", row)

    def test_empty_clean_panel_is_missing(self):
        self.winner["candidate_is_clean"] = False
        self.env.candidate, self.env.clean_candidate = self.env.clean_candidate, None
        row = self.run_replay([self.fail])
        self.assertEqual(row["clean_evidence"], "MISSING")
        self.assertFalse(row["all_clean_siblings_pass"])
        self.assertEqual(clean_evidence({}, ["PASS"]), "PASS")
        self.assertEqual(clean_evidence({"clean": "PASS"}, ["ERROR"]), "ERROR")

    def test_candidate_identity_mismatch_quarantined_before_execution(self):
        self.winner["candidate_patch_sha256"] = hashlib.sha256(b"other").hexdigest()
        row = self.run_replay([])
        self.assertIn("regrade_error", row)

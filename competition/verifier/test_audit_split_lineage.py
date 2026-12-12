"""Tests for the internal holdout lineage audit."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

if __package__:
    from .audit_split_lineage import main
else:
    from audit_split_lineage import main


class SplitLineageTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        # The trainer holds out b for seed 42 and a for seed 0.
        self.current = self.dataset(
            "current",
            {"repo": "a", "task_id": "a-1"},
            {"repo": "b", "task_id": "b-1"},
            {"repo": "b", "task_id": "b-2"},
        )

    def dataset(self, name, *rows):
        path = self.directory / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return str(path)

    def report(self, *args):
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(io.StringIO()):
            status = main(["--current", self.current, *args])
        return status, json.loads(output.getvalue())

    def test_ancestor_holdout_is_excluded(self):
        status, report = self.report("--ancestor", self.current)
        self.assertEqual(status, 0)
        self.assertEqual(report["holdout_rows"], 2)
        self.assertEqual(report["overlap_rows"], 0)

    def test_count_each_current_row_once_across_ancestors(self):
        demos = self.dataset("demos", {"repo": " B ", "instance_id": "b-1"})
        groups = self.dataset("groups", {"repo": "b", "task_id": "b-3"})
        status, report = self.report("--ancestor", demos, "--ancestor", groups)
        self.assertEqual(status, 1)
        self.assertEqual(report["overlap_rows"], 2)
        self.assertEqual(report["repo_overlap_rows"], 2)
        self.assertEqual(report["issue_overlap_rows"], 1)
        self.assertEqual(report["overlap_repos"], ["b"])
        self.assertEqual(report["overlap_issues"], ["b-1"])

    def test_issue_overlap_even_when_repo_changes(self):
        prior = self.dataset("prior", {"repo": "alias", "instance_id": "a-1"})
        status, report = self.report("--ancestor", prior, "--seed", "0")
        self.assertEqual(status, 1)
        self.assertEqual(report["overlap_rows"], 1)
        self.assertEqual(report["overlap_repos"], [])
        self.assertEqual(report["overlap_issues"], ["a-1"])

    def test_invalid_identity_fails_before_split(self):
        for row in ({"task_id": "b-1"}, {"repo": " ", "instance_id": "b-1"}, {"repo": "b"}):
            with self.subTest(row=row), self.assertRaises(SystemExit) as error:
                self.report("--ancestor", self.dataset("invalid", row))
            self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()

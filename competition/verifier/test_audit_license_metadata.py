"""Offline license metadata checks on synthetic manifests and selected runs."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

if __package__:
    from .audit_license_metadata import audit, main
else:
    from audit_license_metadata import audit, main


class LicenseMetadataTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.task = {
            "instance_id": "a",
            "repo": "Org/Repo",
            "base_commit": "a" * 40,
            "license_name": "MIT",
            "is_osi": True,
        }
        self.unknown = dict(self.task, instance_id="b", license_name="UNKNOWN")
        self.manifest = self.write("tasks", self.task, self.unknown)

    def write(self, name, *rows):
        path = self.root / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def test_lineage_and_exit_codes(self):
        clean = self.write("child", {"task_id": "a", "repo": "org/repo"})
        ancestor = self.write("parent", self.unknown, self.unknown)
        output = io.StringIO()
        args = ["--tasks", str(self.manifest), "--dataset", str(clean)]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(args), 0)
        with redirect_stdout(output):
            self.assertEqual(main([*args, "--dataset", str(ancestor)]), 1)
        result = json.loads(output.getvalue())
        self.assertEqual((result["tasks"], result["rows"]), (2, 3))
        (flag,) = result["flags"]
        self.assertEqual((flag["instance_id"], flag["reason"], flag["rows"]), ("b", "unknown", 2))
        self.assertTrue(flag["source"].endswith(self.task["base_commit"]))

    def test_review_known_but_unapproved_separately(self):
        other = self.write("other", dict(self.task, license_name="CC0", is_osi=False))
        self.assertEqual(audit([other], [])["flags"][0]["reason"], "review_project_filter")

    def test_reject_unverifiable_inputs(self):
        for key, value in (("repo", "bad"), ("repo", "other/repo"), ("base_commit", "b" * 40), ("instance_id", "x")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit([self.manifest], [self.write("bad", dict(self.task, **{key: value}))])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            audit([self.manifest, self.manifest], [])
        with self.assertRaisesRegex(ValueError, "Empty"):
            audit([self.manifest], [self.write("empty")])
        with self.assertRaisesRegex(ValueError, "base_commit"):
            audit([self.write("short", dict(self.task, base_commit="abc"))], [])

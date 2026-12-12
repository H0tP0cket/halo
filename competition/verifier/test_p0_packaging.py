"""Offline P0 must render from the pre-change source and the correct frozen candidate."""

import hashlib
import tarfile
import tempfile
import unittest
from pathlib import Path

if __package__:
    from . import package_hf_eval_dataset as package
else:
    import package_hf_eval_dataset as package


class _SmallTokenizer:
    tokenizer_id = "fixture"
    sha256 = "a" * 64

    @staticmethod
    def count_tokens(text):
        return len(text)


def _fixture(root: Path, number: int = 0) -> dict:
    def candidate(expression):
        diff = (
            "diff --git a/strings.py b/strings.py\n"
            "--- a/strings.py\n+++ b/strings.py\n@@ -1,2 +1,2 @@\n"
            " def is_empty(s):\n-    return False\n"
            f"+    return {expression}\n"
        )
        return {"patch": diff, "patch_sha256": hashlib.sha256(diff.encode()).hexdigest(), "pair_group": "demo"}

    iid = f"example__strings-{number}"
    source = root / "strings.py"
    source.write_text("def is_empty(s):\n    return False\n")
    with tarfile.open(root / f"{iid}.tar.gz", "w:gz") as archive:
        archive.add(source, "strings.py")
    return {
        "instance_id": iid,
        "repo": f"example/strings-{number}",
        "base_commit": "a" * 40,
        "created_at": "2024-04-01",
        "bucket": "fixture",
        "same_source": True,
        "install_mode": "zero_install",
        "pinned_wheels": [],
        "f2p": ["test_strings.py::test_empty"],
        "problem_statement": "An empty or whitespace-only input should count as empty.",
        "clean_patch": candidate("not s.strip()"),
        "buggy_patch": candidate("not s"),
        "extra_clean_patches": [candidate("not len(s.strip())")],
        "extra_buggy_patches": [],
        "gold_patch": candidate("len(s.strip()) == 0")["patch"],
        "test_patch": "hidden maintainer test",
    }


class PackagingTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.task = _fixture(self.root)

    def test_pack_from_snapshots_exposes_only_one_primary_diff_and_pre_change_context(self):
        arms = package._pack_prompts([self.task], self.root, _SmallTokenizer())
        self.assertEqual(set(arms), {"pre_plus_diff", "none"})
        shown, hidden = arms["pre_plus_diff"], arms["none"]
        self.assertEqual([r["prompt_idx"] for r in shown], [0, 1])
        self.assertEqual([r["candidate_is_clean"] for r in shown], [True, False])
        for row, key in zip(shown, ("clean_patch", "buggy_patch"), strict=True):
            self.assertEqual(row["candidate_patch_sha256"], self.task[key]["patch_sha256"])
            self.assertEqual(row["candidate_source"], "demo")
            self.assertIn(self.task[key]["patch"].strip(), row["user_content"])
            source = row["user_content"].split("## Pre-Patch Repository Context\n")[-1]
            self.assertIn("def is_empty(s):\n    return False", source)
            self.assertNotIn("s.strip()", source)
            package.validate_p0_prompt(row)
        self.assertEqual(hidden[0]["user_content"], hidden[1]["user_content"])
        self.assertNotIn("## Candidate Patch", hidden[0]["user_content"])
        for row in shown + hidden:
            self.assertNotIn("len(s.strip())", row["user_content"])
            self.assertNotIn(self.task["test_patch"], row["user_content"])

    def test_reject_missing_snapshot_or_stale_candidate(self):
        with self.assertRaises(FileNotFoundError):
            package._pack_prompts([self.task], self.root / "missing", _SmallTokenizer())
        self.task["clean_patch"]["patch_sha256"] = "old"
        with self.assertRaisesRegex(ValueError, "Stale clean_patch"):
            package._pack_prompts([self.task], self.root, _SmallTokenizer())

    def test_check_frozen_identity_and_order(self):
        rows = [dict(self.task, instance_id=str(i)) for i in range(80)]
        locked = {"ids": [t["instance_id"] for t in rows], "repos": [self.task["repo"]]}
        package._check_locked_tasks(rows, locked)
        for changed in (rows[::-1], rows[:-1] + rows[:1], rows[:-1] + [dict(rows[-1], repo="other/repo")]):
            with self.assertRaisesRegex(ValueError, "locked"):
                package._check_locked_tasks(changed, locked)

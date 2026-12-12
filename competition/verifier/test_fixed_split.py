"""A holdout must survive population changes, row filtering and seed changes."""

import json
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .fixed_split import apply_manifest, build_manifest, load_manifest
else:
    from fixed_split import apply_manifest, build_manifest, load_manifest


def sample(repo, issue=None):
    return {"repo": repo, "task_id": issue or repo.strip().lower()}


class FixedSplitTest(unittest.TestCase):
    def setUp(self):
        self.population = [sample(k) for k in "abcdefg"]
        self.plan = build_manifest(
            [self.population], ["g"], {("a", "a"), ("c", "c")}, {("a", "a"), ("b", "b")}, eval_frac=0.3
        )

    def test_fixed_membership_after_filtering(self):
        self.assertIn("a", self.plan["train_repos"])
        self.assertIn("b", self.plan["eval_repos"])
        self.assertNotIn("g", self.plan["issue_repos"])
        train, held = apply_manifest(self.population[:-1], self.plan, seed=42)
        self.assertTrue({"a", "c"}.issubset({x["repo"] for x in train}))
        self.assertEqual(len(held), 2)
        new = [sample(" A "), {"instance_id": "B", "repo": "b"}]
        t, e = apply_manifest(new, self.plan, seed=71)
        self.assertEqual(t, [new[0]])
        self.assertEqual(e, [new[1]])

    def test_reject_outside_population_identity_and_empty_split(self):
        for row in (sample("g"), sample("a", "b"), sample("z"), sample("d", "unseen"), {"task_id": "d"}):
            with self.subTest(row=row), self.assertRaises(ValueError):
                apply_manifest([*self.population[:-1], row], self.plan)
        with self.assertRaisesRegex(ValueError, "both train"):
            apply_manifest([sample("a")], self.plan)

    def test_reject_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "plan.json"
            file.write_text(json.dumps(self.plan))
            self.assertEqual(load_manifest(file), self.plan)
            file.write_text(json.dumps(dict(self.plan, eval_repos=["c"])))
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_manifest(file)

    def test_moved_issue_cannot_enter_eval(self):
        with self.assertRaisesRegex(ValueError, "Conflicting repository"):
            build_manifest([self.population], ["g"], {("oldrepo", "b")}, set(), eval_frac=0.3)

    def test_protected_repository_already_trained_is_not_unseen(self):
        with self.assertRaisesRegex(ValueError, "Overlapping repository assignments"):
            build_manifest([self.population], ["g"], {("G", "g")}, set(), eval_frac=0.3)

    def test_random_split_cannot_be_reused_when_no_unseen_repos(self):
        with self.assertRaisesRegex(ValueError, "nonempty"):
            build_manifest([self.population], ["g"], {(k, k) for k in "abcdef"}, set(), eval_frac=0.3)

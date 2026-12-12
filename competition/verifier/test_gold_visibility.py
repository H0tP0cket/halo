"""Regression tests for P0 visibility diagnostics with the original sampling policy."""

import json
import tempfile
import unittest
from pathlib import Path

from competition.verifier.hf_pack_v43_p0 import _check_gold_visibility, _legacy_gold_visibility, audit_visibility

_CONTEXT = "## Pre-Patch Repository Context\n\n"
_FILE = "### File: src/main.py\n```python\na = 1\n```\n\n"
_CUT = _FILE.replace("a = 1", "a = 1\n# ... [lines 2-80 omitted]")


class TestGoldVisibility(unittest.TestCase):
    def test_window_omission_keeps_legacy_selection(self):
        packet = _CONTEXT + _CUT
        self.assertEqual(_legacy_gold_visibility(["src/main.py"], packet), "FULL_GOLD_FILE")
        self.assertEqual(_check_gold_visibility(["src/main.py"], packet), "TRUNCATED_GOLD_FILE")

    def test_check_file_sections_not_substrings(self):
        packet = _FILE + _CONTEXT + _FILE.replace("main.py", "main.pyx")
        self.assertEqual(_check_gold_visibility(["src/main.py"], packet), "MISSING_GOLD_FILE")
        packet = _CONTEXT + _FILE + _CUT.replace("main.py", "next.py")
        self.assertEqual(_check_gold_visibility(["src/main.py"], packet), "FULL_GOLD_FILE")
        self.assertEqual(_check_gold_visibility(["src/next.py", "absent.py"], packet), "MISSING_GOLD_FILE")
        self.assertEqual(_check_gold_visibility([], packet), "NO_GOLD_PY")

    def test_file_lists_and_final_render_are_both_required(self):
        packet = _CONTEXT + _FILE
        self.assertEqual(_check_gold_visibility(["src/main.py"], packet, included_files=[]), "MISSING_GOLD_FILE")
        self.assertEqual(
            _check_gold_visibility(["src/main.py"], packet, truncated_files=["src/main.py"]), "TRUNCATED_GOLD_FILE"
        )
        for partial in (packet[:-5], packet.replace("a = 1", "# ... [TRUNCATED]")):
            self.assertEqual(_check_gold_visibility(["src/main.py"], partial), "TRUNCATED_GOLD_FILE")

    def test_recount_without_changing_roster(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, second = root / "prompts_v4_2", root / "prompts_v4_3"
            first.mkdir()
            second.mkdir()
            (first / "train_core_paired_p0.jsonl").write_text("")
            task = {"instance_id": "a", "gold_patch": "+++ b/src/main.py\n", "buggy_patch": {"patch_sha256": "abc"}}
            (root / "train_tasks_v4_3.jsonl").write_text(json.dumps(task))
            item = {"instance_id": "a", "prompt_idx": 10, "gold_visibility": "FULL_GOLD_FILE"}
            roster = json.dumps({"total_tasks": 1, "tasks": [item]})
            path = second / "c2_hint_roster_600.json"
            path.write_text(roster)
            packet = {
                **item,
                "candidate_is_clean": False,
                "candidate_patch_sha256": "abc",
                "user_content": _CONTEXT + _CUT,
            }
            prompts = second / "v43_all_new_p0_prompts.jsonl"
            prompts.write_text(json.dumps(packet))
            result = audit_visibility(root)
            self.assertEqual(result["audit_counts"], {"TRUNCATED_GOLD_FILE": 1})
            self.assertEqual(result["changed"][0]["instance_id"], "a")
            self.assertEqual(path.read_text(), roster)
            prompts.write_text(json.dumps({**packet, "candidate_patch_sha256": "def"}))
            with self.assertRaisesRegex(ValueError, "mismatched"):
                audit_visibility(root)

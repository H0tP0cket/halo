"""Training decisions on confirmed, weak and inconclusive evidence."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .training_admission import check_prompt, index_replays, replay_status, require_verified_l45
else:
    from training_admission import check_prompt, index_replays, replay_status, require_verified_l45


class AdmissionTest(unittest.TestCase):
    def setUp(self):
        common = {
            "instance_id": "issue",
            "prompt_idx": 3,
            "sample_idx": 4,
            "tier": "CATCH",
            "candidate_is_clean": False,
            "cand_outcome": "FAIL",
        }
        self.grade = dict(
            common,
            ok=True,
            antihack_passed=True,
            base_outcome="FAIL",
            gold_outcome="PASS",
            extracted_code="code",
            candidate_patch_sha256="patch",
            pack_sha256="pack",
        )
        self.replay = dict(
            common,
            outcomes={"clean": "PASS", "buggy": "FAIL"},
            n_extra_clean=0,
            pool_outcomes=[],
            all_clean_siblings_pass=True,
        )

    def test_unverified_panel_is_neither_a_pass_nor_a_veto(self):
        for clean, extra, expected in (
            ("PASS", [], "verified"),
            ("", [], "omit_missing_clean"),
            ("", ["PASS"], "verified"),
            ("FAIL", [], "brittle"),
            ("PASS", ["FAIL"], "brittle"),
            ("ERROR", [], "omit_clean_error"),
            ("PASS", ["ERROR"], "omit_clean_error"),
        ):
            with self.subTest(clean=clean, extra=extra):
                rr = dict(
                    self.replay,
                    outcomes={"clean": clean, "buggy": "FAIL"},
                    n_extra_clean=len(extra),
                    pool_outcomes=extra,
                )
                self.assertEqual(replay_status(self.grade, rr, legacy=False), expected)
        duplicate = dict(self.replay, distinct_clean_patches=0)
        self.assertEqual(replay_status(self.grade, duplicate, legacy=False), "omit_missing_clean")
        broken = dict(self.replay, n_extra_clean=1)
        self.assertEqual(replay_status(self.grade, broken, legacy=False), "omit_incomplete_clean_panel")

    def test_primary_must_repeat_for_catch_clean_win_and_valid_miss(self):
        for clean, tier, expected, primary in (
            (False, "CATCH", "FAIL", "buggy"),
            (False, "REPRO", "PASS", "buggy"),
            (True, "REPRO", "PASS", "clean"),
        ):
            common = {"candidate_is_clean": clean, "tier": tier, "cand_outcome": expected}
            grade = dict(self.grade, **common)
            replay = dict(self.replay, **common)
            for actual in ("PASS", "FAIL", "ERROR", ""):
                rr = dict(replay, outcomes={"clean": "PASS", primary: actual})
                result = "verified" if expected == actual else "omit_primary_mismatch"
                self.assertEqual(replay_status(grade, rr, legacy=False), result)
                self.assertEqual(replay_status(grade, rr, legacy=True), "verified")

    def test_historical_error_is_no_longer_negative(self):
        rr = dict(self.replay, outcomes={"clean": "ERROR", "buggy": "FAIL"}, all_clean_siblings_pass=False)
        self.assertEqual(replay_status(self.grade, rr, legacy=False), "omit_clean_error")
        self.assertEqual(replay_status(self.grade, rr, legacy=True), "brittle")
        self.assertEqual(replay_status(self.grade, None, legacy=False), "omit_missing_regrade")
        rr["regrade_error"] = "interrupted"
        self.assertEqual(replay_status(self.grade, rr, legacy=False), "omit_regrade_error")

    def test_stale_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "pack_sha256"):
            check_prompt(self.grade, dict(self.grade, pack_sha256="other"))
        for field in ("instance_id", "code_sha256", "candidate_patch_sha256"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                replay_status(self.grade, dict(self.replay, **{field: "other"}), legacy=False)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            index_replays([self.replay, self.replay], Path("source.jsonl"))

    def test_c2_requires_freshly_verified_inherited_dataset(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "dataset.jsonl"
            p.write_bytes(b"original")
            with self.assertRaisesRegex(ValueError, "Rebuild"):
                require_verified_l45(p)
            meta = {"admission": "verified", "dataset_sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            (p.parent / "l4_5_dataset_summary.json").write_text(json.dumps(meta))
            require_verified_l45(p)
            p.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Rebuild"):
                require_verified_l45(p)

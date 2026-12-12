"""Pin the archived Val instruction for fresh P0 training and validate reused prompt hashes."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from competition.verifier import build_v42_p0_prompts as local
from competition.verifier import hf_pack_v43_p0 as worker
from competition.verifier.harness import context_pack

_VAL_HASH = "d0a149c79e61e2fc90239f5bff531f1f7b7961b44242bf4d424437c474f869aa"


class P0ParityTest(unittest.TestCase):
    def test_agent_and_model_identify_the_source(self):
        key = worker._source_key
        patch = {"source": "swe", "model": "small"}
        self.assertNotEqual(key(patch), key(dict(patch, model="large")))
        self.assertNotEqual(key(patch), key(dict(patch, source="oh")))

    def test_new_core_and_dev_use_val_instruction_and_leave_history_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / ".halo_verifier_runs"
            v3, v4 = root / "splits_v3", root / "splits_v4"
            v3.mkdir(parents=True)
            (v3 / "train_prompts_pre_plus_diff.jsonl").touch()
            archive = v4 / "prompts_v4_2" / "train_core_paired_p0.jsonl"
            archive.parent.mkdir(parents=True)
            archive.write_text("prior")
            (v4 / "train_dev_split_v4_2.json").write_text(json.dumps({"dev_repo_list": ["dev"]}))
            task = {
                "problem_statement": "issue",
                "base_commit": "rev",
                "clean_patch": {"patch_sha256": "a", "patch": "patch"},
                "buggy_patch": {"patch_sha256": "b", "patch": "patch"},
            }
            tasks = [dict(task, repo=name, instance_id=name) for name in ("core", "dev")]
            (v4 / "train_tasks_v4_2.jsonl").write_text("\n".join(map(json.dumps, tasks)))
            with (
                patch.object(Path, "home", return_value=Path(tmp)),
                patch.object(local, "shallow_checkout", return_value=True),
                patch.object(context_pack, "ReferenceTokenizer") as tokenizer,
                patch.object(local, "TREE_CACHE", Path(tmp) / "cache"),
            ):
                tokenizer.return_value.count_tokens.side_effect = len
                tokenizer.return_value.sha256 = "abc"
                tokenizer.return_value.tokenizer_id = "fake"
                local.main()
            self.assertEqual(archive.read_text(), "prior")
            for task in tasks:
                path = v4 / "prompts_v4_2_unverified" / f"train_{task['repo']}_paired_p0.jsonl"
                rows = list(map(json.loads, path.read_text().splitlines()))
                worker._validate_packs([task], rows, [])
                for row in rows:
                    self.assertEqual(hashlib.sha256(row["system_content"].encode()).hexdigest(), _VAL_HASH)
                rows[0]["system_content"] = context_pack.SYSTEM_PROMPT_TEST_VERIFIER
                with self.assertRaisesRegex(ValueError, "instruction"):
                    worker._validate_packs([task], rows, [])
                rows[0]["system_content"] = context_pack.SYSTEM_PROMPT_UNVERIFIED_PATCH
                rows[0]["user_content"] += "!"
                with self.assertRaisesRegex(ValueError, "hash"):
                    worker._validate_packs([task], rows, [])

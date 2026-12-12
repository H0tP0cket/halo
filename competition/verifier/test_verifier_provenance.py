"""Regression tests for training records and locked benchmark metadata."""

import hashlib
import runpy
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import MagicMock, patch

if __package__:
    from .hf_train_halo import _training_inputs
else:
    from hf_train_halo import _training_inputs


class ProvenanceTest(unittest.TestCase):
    def test_training_inputs_record_parent_order_and_changed_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "dataset.jsonl").write_bytes(b"{}\n")
            (root / "gpt-oss-harmony-verifier.jinja").write_bytes(b"template")
            args = Namespace(job_dir=tmp, seed=42, eval_frac=0.05, init_adapter="")
            base = _training_inputs(args, [])
            self.assertEqual(base["parent_adapter_chain"], [])
            self.assertEqual(base["dataset_sha256"], hashlib.sha256(b"{}\n").hexdigest())
            self.assertEqual(base["template_sha256"], hashlib.sha256(b"template").hexdigest())
            parents = [root / "first", root / "second"]
            for parent in parents:
                parent.mkdir()
                (parent / "adapter_config.json").write_bytes(b"{}")
                (parent / "adapter_model.safetensors").write_bytes(parent.name.encode())
            chain = [str(p) for p in parents]
            args.init_adapter = chain[-1]
            record = _training_inputs(args, chain)
            self.assertEqual(record["init_adapter"], chain[-1])
            self.assertEqual([p["path"] for p in record["parent_adapter_chain"]], chain)
            (parents[0] / "adapter_model.safetensors").write_bytes(b"replaced")
            self.assertNotEqual(record, _training_inputs(args, chain))

    def test_dataset_card_counts_same_source_pairs(self):
        with patch.dict(sys.modules, modal=MagicMock()):
            package = runpy.run_path(str(Path(__file__).with_name("package_hf_eval_dataset.py")))
        tasks = [{"same_source": i < 79} for i in range(80)]
        self.assertIn("79 of 80", package["_dataset_readme"](tasks))
        tasks[0]["same_source"] = False
        self.assertIn("78 of 80", package["_dataset_readme"](tasks))

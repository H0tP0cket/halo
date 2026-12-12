"""Exercise the offline LoRA exporter, including relocation and the actual CPU merger."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import peft_merge_fast as merge
    from .package_adapter_chain import export_adapter
else:
    import peft_merge_fast as merge
    from package_adapter_chain import export_adapter


class AdapterExportTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve()
        self.out = self.root / "export"
        self.first, self.second, self.child = [self.root / run / "final" for run in ("rl1", "rl2", "rl3")]
        self.parents = [self.first, self.second]
        self.refs = [f"/vol/adapters/{p.parent.name}/final" for p in self.parents]
        for i, path in enumerate([*self.parents, self.child]):
            path.mkdir(parents=True)
            config = {"peft_type": "LORA", "r": 1, "lora_alpha": i + 1, "base_model_name_or_path": "org/base"}
            (path / "adapter_config.json").write_text(json.dumps(config))
            (path / "adapter_model.safetensors").write_bytes(bytes([i]))
            (path / "tokenizer.json").write_text(str(i))
            (path / "optimizer.pt").touch()
            if i:
                (path / merge.CHAIN_FILE).write_text(json.dumps(self.refs[:i]))

    def test_export_moves_and_only_bundles_required_files(self):
        export_adapter(self.child, self.parents, self.out)
        with self.assertRaises(FileExistsError):
            export_adapter(self.child, self.parents, self.out)
        moved = self.out.rename(self.root / "moved")
        with patch.object(merge, "_resolve_adapter_dir", wraps=merge._resolve_adapter_dir) as resolve:
            chain = merge.resolve_adapter_chain(moved)
            self.assertEqual(resolve.call_count, 2)
        self.assertEqual([p.relative_to(moved).as_posix() for p in chain], ["parents/00", "parents/01", "."])
        self.assertEqual(
            [(p / "adapter_model.safetensors").read_bytes() for p in chain], [bytes([i]) for i in range(3)]
        )
        self.assertEqual((moved / "tokenizer.json").read_text(), "2")
        self.assertEqual(len([p for p in moved.rglob("*") if p.is_file()]), 8)
        self.assertFalse(any(p.is_symlink() for p in moved.rglob("*")))

    def test_rejects_wrong_order_incomplete_and_inconsistent_ancestry(self):
        for parents in (self.parents[::-1], [self.first], [self.first, self.first]):
            with self.subTest(parents=parents), self.assertRaises(ValueError):
                export_adapter(self.child, parents, self.out)
        (self.second / merge.CHAIN_FILE).unlink()
        with self.assertRaises(ValueError):
            export_adapter(self.child, self.parents, self.out)
        self.assertFalse(self.out.exists())

    def test_legacy_and_cached_hub_references(self):
        snapshot = self.root / "models--org--rl1" / "snapshots" / "revision"
        snapshot.parent.mkdir(parents=True)
        self.first.rename(snapshot)
        refs = ["org/rl1", str(self.second)]
        (self.second / merge.CHAIN_FILE).write_text(json.dumps(refs[:1]))
        (self.child / merge.CHAIN_FILE).write_text(json.dumps(refs))
        with patch.object(merge, "_resolve_adapter_dir", side_effect={refs[0]: snapshot, refs[1]: self.second}.get):
            self.assertEqual(merge.resolve_adapter_chain(self.child), [snapshot, self.second, self.child])
        export_adapter(self.child, [snapshot, self.second], self.out)
        self.assertEqual(merge.parent_refs(self.out), ["./parents/00", "./parents/01"])

    def test_bundled_paths_cannot_escape_or_fall_back_to_hub(self):
        (self.child / "parents").mkdir()
        (self.child / "parents/link").symlink_to(self.first, target_is_directory=True)
        with patch.object(merge, "_resolve_adapter_dir") as resolve:
            for ref in ("./parents/../../rl1", "./other", "./parents/link"):
                (self.child / merge.CHAIN_FILE).write_text(json.dumps([ref]))
                with self.subTest(ref=ref), self.assertRaises(ValueError):
                    merge.resolve_adapter_chain(self.child)
            (self.child / merge.CHAIN_FILE).write_text('["./parents/missing"]')
            with self.assertRaises(FileNotFoundError):
                merge.resolve_adapter_chain(self.child)
            resolve.assert_not_called()

    @unittest.skipUnless(
        all(importlib.util.find_spec(m) for m in ("huggingface_hub", "torch", "safetensors")), "Needs CPU merger deps"
    )
    def test_real_merge_after_move(self):
        torch = importlib.import_module("torch")
        tensors = importlib.import_module("safetensors.torch")

        base = self.root / "base"
        base.mkdir()
        tensors.save_file({"layer.weight": torch.ones(2, 2, dtype=torch.bfloat16)}, base / "model.safetensors")
        for path in [*self.parents, self.child]:
            weights = {"layer.lora_A.weight": torch.ones(1, 2), "layer.lora_B.weight": torch.ones(2, 1)}
            tensors.save_file(weights, path / "adapter_model.safetensors")
        export_adapter(self.child, self.parents, self.out)
        moved = self.out.rename(self.root / "relocated")
        with patch("huggingface_hub.snapshot_download", return_value=str(base)) as download:
            merged, did = merge.materialize_model_if_adapter(str(moved), "tiny", work_root=self.root)
            download.assert_called_once_with("org/base", token=unittest.mock.ANY)
        self.assertTrue(did)
        actual = tensors.load_file(Path(merged) / "model.safetensors")["layer.weight"]
        self.assertTrue(torch.equal(actual, torch.full((2, 2), 7, dtype=torch.bfloat16)))

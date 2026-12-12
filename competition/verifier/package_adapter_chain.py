"""Export a local LoRA chain for peft_merge_fast.py without accessing the Hub.

Supply each --parent oldest first. Retain the recorded <run>/<checkpoint>
suffix when copying from /vol/adapters, or pass the corresponding cached Hub
snapshot for a Hub ID. Legacy manifests identify parents by path, not hash.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

if __package__:
    from .peft_merge_fast import CHAIN_FILE, TOKENIZER_FILES, parent_refs
else:
    from peft_merge_fast import CHAIN_FILE, TOKENIZER_FILES, parent_refs


def _matches(parent: Path, ref: str) -> bool:
    suffix = Path(ref).parts[-2:]
    if parent.absolute().parts[-len(suffix) :] == suffix:
        return True
    # A Hugging Face snapshot has a revision hash as its directory name.
    return parent.parent.name == "snapshots" and parent.parent.parent.name == "models--" + ref.replace("/", "--")


def export_adapter(adapter: Path, parents: list[Path], out: Path) -> None:
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    refs = parent_refs(adapter)
    if len(refs) != len(parents):
        raise ValueError(f"Expected {len(refs)} ordered --parent arguments, got {len(parents)}")
    if len({p.resolve() for p in [*parents, adapter]}) != len(parents) + 1:
        raise ValueError("Repeated adapter directory")
    for i, (parent, ref) in enumerate(zip(parents, refs, strict=True)):
        if not _matches(parent, ref) or parent_refs(parent) != refs[:i]:
            raise ValueError(f"Parent {i} does not match {ref} or its recorded ancestors: {parent}")

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        root = Path(scratch) / "export"
        bundled = [f"./parents/{i:02d}" for i in range(len(parents))]
        for src, rel in zip([*parents, adapter], [*bundled, "."], strict=True):
            config = json.loads((src / "adapter_config.json").read_text(encoding="utf-8"))
            if config.get("peft_type") != "LORA" or (src / "config.json").exists():
                raise ValueError(f"Expected a LoRA adapter directory: {src}")
            dest = root / rel
            dest.mkdir(parents=True, exist_ok=True)
            for name in ("adapter_config.json", "adapter_model.safetensors"):
                if not (src / name).stat().st_size:
                    raise ValueError(f"Empty adapter file: {src / name}")
                shutil.copyfile(src / name, dest / name)
        for name in TOKENIZER_FILES:
            if (adapter / name).is_file():
                shutil.copyfile(adapter / name, root / name)
        (root / CHAIN_FILE).write_text(json.dumps(bundled, indent=2) + "\n", encoding="utf-8")
        root.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--parent", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export_adapter(args.adapter, args.parent, args.out)

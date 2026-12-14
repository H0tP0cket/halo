"""Materialize the Arrow splits and run the checkout's Halo entry point inside the Hopper image."""

import json
import runpy
import sys
from pathlib import Path

import torch
import torch._dynamo as dynamo
from datasets import Dataset, DatasetDict


def main() -> None:
    output = Path(sys.argv[1])
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU for this fit")
    rows = json.load(sys.stdin)
    DatasetDict({name: Dataset.from_list(split) for name, split in rows.items()}).save_to_disk(str(output / "groups"))
    dynamo.config.cache_size_limit = 256
    dynamo.config.recompile_limit = 256
    dynamo.config.accumulated_recompile_limit = 1024
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root))
    sys.argv = [str(root / "scripts/training/grpo/offline.py"), str(output / "run.yaml")]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()

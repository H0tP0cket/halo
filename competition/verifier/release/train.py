"""Replay the released single-H200 offline GRPO fit, or check its inputs without a GPU."""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[3]
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))

from competition.verifier import hf_train_halo  # noqa: E402

DATASET_URL = (
    "https://huggingface.co/datasets/sidsri06/halo-patch-replay-train/resolve/main/data/prod_r1_full_grpo.jsonl"
)
DATASET_SHA256 = "d650b78550b0d2060f929c846bda5b8871401a16d59672b65d8b9d8a801f4354"
RECIPE = Path(__file__).with_suffix(".yaml")
TEMPLATE = ROOT / "competition/verifier/harness/gpt-oss-harmony-verifier.jinja"
REVISION = "5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e"
TRAIN_GROUPS = 170
SEED = 42


def verified(data: bytes, expected: str, source: str) -> bytes:
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"{source} SHA-256 mismatch, expected {expected}, got {actual}")
    return data


def render_recipe(output: Path) -> str:
    """Pin the revision recorded by PEFT and relocate the original job paths."""
    digests = Path(__file__).with_name("train_sources.json")
    for source, digest in json.loads(digests.read_text(encoding="utf-8")).items():
        verified((ROOT / source).read_bytes(), digest, source)
    verified(TEMPLATE.read_bytes(), "aa1be7d92f1c860e24f647618c121f41e7c95da669e4bf7e02b2c0737c5e2cb0", "template")
    source = verified(
        RECIPE.read_bytes(), "3c20effa52bb10d033256ce455a7f5f0b043a88f07758808bba61682859809e0", "recipe"
    )
    recipe = source.decode()
    for old, new in (
        ("/tmp/ds_grpo_repo_split", output / "groups"),
        ("/vol/jobs/prod_s1_arm_c_pfw3_det/gpt-oss-harmony-verifier.jinja", TEMPLATE),
        ("/tmp/ckpt_prod_s1_arm_c_pfw3_det", output / "checkpoints"),
    ):
        recipe = recipe.replace(old, json.dumps(str(new)))
    return recipe + f'model_revision: "{REVISION}"\n'


def prepare_rows(train: list[dict], held: list[dict]) -> tuple[dict, dict]:
    """Apply the production detection bonus only to fit rows. Both splits retain the final-channel scope."""
    offsets, scale, matched = hf_train_halo._compute_detection_adv_adjustments(train, 0.5, "z_norm")
    groups = {"train": [], "test": []}
    for name, rows in (("train", train), ("test", held)):
        for i, row in enumerate(rows):
            item = {key: row[key] for key in ("prompt", "completions", "rewards")}
            item["final_weight"] = hf_train_halo._row_final_weight(row, 3.0, "pure_contrast")
            item["advantage_offsets"] = offsets[i] if name == "train" else [0.0] * len(row["rewards"])
            item["advantage_scale"] = scale if name == "train" else 1.0
            groups[name].append(item)
    stats = {
        "dataset_sha256": DATASET_SHA256,
        "model_revision": REVISION,
        "train_groups": len(train),
        "internal_eval_groups": len(held),
        "train_completions": sum(len(r["completions"]) for r in train),
        "train_output_tokens": sum(len(c["sampled_token_ids"]) for r in train for c in r["completions"]),
        "weighted_train_groups": sum(r["final_weight"] > 1 for r in groups["train"]),
        "detection_bonus_groups": matched,
        "detection_adv_scale": scale,
    }
    return groups, stats


def load_groups(path: Path | None) -> tuple[dict, dict]:
    if path is None:
        with urlopen(DATASET_URL, timeout=120) as response:
            data = response.read(24_972_267 + 1)
    else:
        data = path.read_bytes()
    rows = [json.loads(line) for line in verified(data, DATASET_SHA256, "dataset").splitlines()]
    # build_prod_grpo_dataset writes the internal holdout last. The digest fixes this boundary and row order.
    train, held = rows[:TRAIN_GROUPS], rows[TRAIN_GROUPS:]
    if {r["repo"].lower() for r in train} & {r["repo"].lower() for r in held}:
        raise ValueError("Internal holdout overlaps the fit repositories")
    random.Random(SEED).shuffle(train)
    groups, stats = prepare_rows(train, held)
    expected = {
        "train_completions": 665,
        "train_output_tokens": 1_321_270,
        "internal_eval_groups": 20,
        "weighted_train_groups": 23,
        "detection_bonus_groups": 23,
    }
    counts_match = all(stats[key] == value for key, value in expected.items())
    if not counts_match or round(stats["detection_adv_scale"], 6) != 0.935633:
        raise ValueError(f"Prepared groups differ from the fit receipt: {stats}")
    return groups, stats


def verify_checkpoint(checkpoint: Path) -> str:
    """Check the complete per-step token history before reporting the adapter checksum."""
    state = json.loads((checkpoint / "trainer_state.json").read_text(encoding="utf-8"))
    if state["global_step"] != 84 or state["epoch"] != 1.0:
        raise ValueError("Expected the final adapter at step 84, epoch 1")
    counts = [record["num_unmasked_output_tokens_seen"] for record in state["log_history"]]
    history = json.dumps(counts, separators=(",", ":")).encode()
    verified(history, "1ecc05d4f38f01470d439faba4a9a1661fc29afdd527e5802a6c1e187c1eff28", "step token counts")
    with (checkpoint / "adapter_model.safetensors").open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, help="Local prod_r1_full_grpo.jsonl or default to the Hub")
    parser.add_argument("--output", type=Path, help="New directory outside the checkout")
    parser.add_argument("--check-only", action="store_true", help="Check inputs and print fit counts without training")
    args = parser.parse_args()
    if not args.check_only and args.output is None:
        parser.error("--output is required for training")
    output = (args.output or Path("/tmp/halo-arm-c")).resolve()
    if not args.check_only and (output.is_relative_to(ROOT) or output.exists()):
        parser.error("--output must be a new directory outside the checkout")
    recipe = render_recipe(output)
    groups, stats = load_groups(args.dataset)
    receipt = json.dumps(stats, indent=2) + "\n"
    sys.stdout.write(receipt)
    sys.stdout.flush()
    if args.check_only:
        return

    output.mkdir(parents=True)
    (output / "inputs.json").write_text(receipt, encoding="utf-8")
    (output / "run.yaml").write_text(recipe, encoding="utf-8")
    subprocess.run(
        [sys.executable, str(Path(__file__).with_name("train_halo.py")), str(output)],
        input=json.dumps(groups).encode(),
        cwd=ROOT,
        env={
            **os.environ,
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
        },
        check=True,
    )
    checkpoint = output / "checkpoints" / "checkpoint-84"
    sys.stdout.write(f"Adapter {checkpoint} SHA-256 {verify_checkpoint(checkpoint)}\n")


if __name__ == "__main__":
    main()

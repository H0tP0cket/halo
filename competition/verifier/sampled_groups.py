"""Join new GRPO groups to exact engine token IDs. Text-only archives cannot be upgraded."""

import argparse
import json
from pathlib import Path

if __package__:
    from .artifact_cache import fingerprint
else:
    from artifact_cache import fingerprint


def _rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def prepare_groups(groups: list[dict], archives: list[Path]) -> list[dict]:
    """Match by prompt, sample and capture digest. Never reconstruct a token from displayed text."""
    expected = {}
    for group in groups:
        refs = group.get("rollout_refs")
        if not refs or len(refs) != len(group["rewards"]) or len(refs) != len(group["completions"]):
            raise ValueError("Missing or misaligned rollout references. Rebuild from captured rollouts.")
        for sample, digest in refs:
            key = (group["prompt_idx"], sample)
            if key in expected or not digest:
                raise ValueError(f"Duplicate or unsigned sample {key}")
            expected[key] = (group, digest)
    matches = {}
    prompts = {}
    for path in archives:
        for row in _rows(path):
            key = (row["prompt_idx"], row["sample_idx"])
            if key not in expected:
                continue
            group, digest = expected[key]
            if key in matches:
                raise ValueError(f"Duplicate rollout {key}")
            if (
                row["instance_id"] != group["task_id"]
                or row["repo"].lower() != group["repo"].lower()
                or row["candidate_is_clean"] != group["candidate_is_clean"]
                or row["pack_sha256"] != group["pack_sha256"]
            ):
                raise ValueError(f"Wrong task or prompt at {key}")
            prompt = row["prompt_token_ids"]
            ids = row["completion_token_ids"]
            if not prompt or not ids or len(ids) != row["output_tokens"] or len(prompt) != row["input_tokens"]:
                raise ValueError(f"Token count mismatch at {key}")
            if row["finish_reason"] not in ("length", "stop") or not row["ok"]:
                raise ValueError(f"Invalid rollout at {key}")
            if fingerprint(prompt, ids, row["raw_completion_text"]) != digest:
                raise ValueError(f"Capture mismatch at {key}")
            if prompts.setdefault(key[0], prompt) != prompt:
                raise ValueError(f"Different prompt tokens within group {key[0]}")
            matches[key] = {"sampled_token_ids": ids}
    if missing := expected.keys() - matches.keys():
        raise ValueError(f"Missing rollouts including {min(missing)}")
    return [
        {
            **group,
            "prompt": {"sampled_token_ids": prompts[group["prompt_idx"]]},
            "completions": [matches[group["prompt_idx"], i] for i, _ in group["rollout_refs"]],
        }
        for group in groups
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=Path, required=True)
    parser.add_argument("--rollouts", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    groups = prepare_groups(list(_rows(args.groups)), args.rollouts)
    if not groups:
        raise ValueError("No sampled groups")
    with args.output.open("x", encoding="utf-8") as stream:
        for group in groups:
            stream.write(json.dumps(group, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()

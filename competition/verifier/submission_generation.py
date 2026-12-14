"""Run the validation vLLM worker locally, leaving grading in the Halo training image.

Use --vllm-python to select the Python executable in an isolated Halo-patched
vLLM 0.32.0 environment. The evaluator verifies the patches, never installs
packages and never falls back to the training interpreter for generation.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

if __package__:
    from .artifact_cache import validate_prompts, validate_rollouts
    from .harness.harmony_prompt import VERIFIER_HARMONY_TEMPLATE_PATH
else:
    from artifact_cache import validate_prompts, validate_rollouts
    from harness.harmony_prompt import VERIFIER_HARMONY_TEMPLATE_PATH

_HERE = Path(__file__).resolve().parent
_DOCKER = _HERE.parents[1] / "docker"
_PATCHES = _DOCKER / "vllm" / "patches"
_PARSER = _DOCKER / "vllm" / "plugins" / "gpt_oss_reasoning_parser.py"


def _engine_env(python: Path) -> dict[str, str]:
    # Preserve the venv path even when bin/python is a symlink. The worker
    # starts "vllm serve" by name, so both must use the same environment.
    cli = python.with_name("vllm")
    if not all(p.is_file() and os.access(p, os.X_OK) for p in (python, cli)):
        raise FileNotFoundError(f"Expected {python} and {cli}. Set --vllm-python to the vLLM environment's Python.")
    env = os.environ.copy()
    env.pop("PYTHONHOME", None)
    env.pop("VIRTUAL_ENV", None)
    if (python.parent.parent / "pyvenv.cfg").is_file():
        env["VIRTUAL_ENV"] = str(python.parent.parent)
    nccl = python.parent.parent / "lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2"
    if nccl.is_file():
        env["VLLM_NCCL_SO_PATH"] = str(nccl)
        search = env.get("LD_LIBRARY_PATH")
        env["LD_LIBRARY_PATH"] = os.pathsep.join([str(nccl.parent), search] if search else [str(nccl.parent)])
    env.update(
        PATH=str(python.parent) + os.pathsep + env.get("PATH", ""),
        PYTHONPATH=os.pathsep.join((str(_PATCHES), str(_DOCKER))),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        VLLM_USE_V2_MODEL_RUNNER="1",
        VLLM_ENFORCE_STRICT_TOOL_CALLING="0",
        VLLM_NO_USAGE_STATS="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        DO_NOT_TRACK="1",
    )
    return env


def generate_vllm(
    *,
    model_id: str,
    prompts: list[dict[str, Any]],
    seeds: list[int],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    reasoning_effort: str,
    thinking_token_budget: int | None,
    ban_call_token: bool,
    vllm_python: str | None = None,
    base_snapshot: Path | None = None,
) -> list[dict[str, Any]]:
    """Use the same renderer, sampling logic and raw token capture as the HF validation run."""
    validate_prompts(prompts)
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Expected unique, nonempty evaluation seeds")
    if not model_id or "," in model_id:
        raise ValueError("Expected one model ID or checkpoint path without commas")
    if reasoning_effort != "medium" or not ban_call_token:
        raise ValueError("The validation engine requires medium reasoning effort and the call-token ban")
    if thinking_token_budget is not None and thinking_token_budget < 0:
        raise ValueError("Expected a nonnegative thinking budget")
    python = Path(vllm_python or sys.executable).expanduser().absolute()
    env = _engine_env(python)
    subprocess.run([str(python), str(_PATCHES / "patch_vllm_source.py"), "--verify"], env=env, check=True)
    with tempfile.TemporaryDirectory(prefix="halo_eval_") as folder:
        root = Path(folder)
        prompt_file = root / "prompts.jsonl"
        with prompt_file.open("w", encoding="utf-8") as out:
            for prompt in prompts:
                out.write(json.dumps(prompt) + "\n")
        tag = root.name
        command = [
            str(python),
            str(_HERE / "vllm_eval_runner.py"),
            "--submission-parity",
            "--parser-plugin",
            str(_PARSER),
            "--models-spec",
            f"{tag}={model_id}",
            "--prompts-jsonl",
            str(prompt_file),
            "--template-path",
            str(VERIFIER_HARMONY_TEMPLATE_PATH),
            "--out-dir",
            str(root),
            "--seeds",
            ",".join(map(str, seeds)),
            "--concurrency",
            "96",
            "--max-new-tokens",
            str(max_new_tokens),
            "--thinking-token-budget",
            str(thinking_token_budget or 0),
            "--temperature",
            str(temperature),
            "--top-p",
            str(top_p),
        ]
        if base_snapshot is not None:
            command.extend(["--base-snapshot", str(base_snapshot)])
        subprocess.run(command, env=env, check=True)
        with (root / "merged_rollouts.jsonl").open(encoding="utf-8") as source:
            rows = [json.loads(line) for line in source if line.strip()]
        meta = json.loads((root / "telemetry.json").read_text(encoding="utf-8"))
        if meta["seeds"] != seeds or meta["models"][tag]["ban_mode"] != "logit_bias":
            raise ValueError("Validation sampling settings changed during generation")
    expected = ((p, i) for i in range(len(seeds)) for p in prompts)
    validate_rollouts(rows, expected, model_id)
    for row in rows:
        seed = seeds[row["sample_idx"]]
        if not row["ok"] or row["seed"] != seed or row["sampling_seed"] != seed * 100003 + row["prompt_idx"]:
            raise ValueError("Failed generation or incorrect per-prompt sampling seed")
    return rows

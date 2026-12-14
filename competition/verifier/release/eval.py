"""Score one checkpoint or a pair on the complete frozen verifier benchmark."""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import sys
import tarfile
from pathlib import Path

_VERIFIER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_VERIFIER.parents[1]))
sys.path.insert(0, str(_VERIFIER))
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    os.environ.update(
        PYTHONDONTWRITEBYTECODE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1"
    )

import eval_submission as evaluator  # noqa: E402
from artifact_cache import file_hash  # noqa: E402
from harness.harmony_prompt import VERIFIER_HARMONY_TEMPLATE_PATH  # noqa: E402

from competition.verifier.release.train import REVISION  # noqa: E402

_BASE = "unsloth/gpt-oss-20b-BF16"
_ARM = "pre_plus_diff"
_SEEDS = (42, 43, 44)
_TASKS = 80


def _resolve_source(source: str, kind: str) -> Path:
    path = Path(source).expanduser()
    if (kind == "dataset" or source != _BASE) and path.is_dir():
        return path.resolve()
    if source.startswith((".", "/", "~")):
        raise FileNotFoundError(path)
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    patterns = ["tasks/test-*.parquet", "prompts/test-*.parquet"] if kind == "dataset" else None
    revision = REVISION if kind == "model" and source == _BASE else None
    return Path(snapshot_download(source, repo_type=kind, token=False, allow_patterns=patterns, revision=revision))


def _load_benchmark(root: Path):
    tasks, prompts, snapshots = evaluator.load_eval_bundle(local_dir=None, hf_dataset=str(root), arm=_ARM)
    if len(tasks) != _TASKS or len(prompts) != 2 * _TASKS or len(snapshots) != _TASKS:
        raise ValueError(f"Expected the complete {_TASKS}-issue benchmark and both prompts per issue")
    for i, task in enumerate(tasks):
        iid = task["instance_id"]
        if task.get("install_mode") != "zero_install" or not task.get("gold_patch"):
            raise ValueError(f"Expected a zero-install task with reference patch for {iid}")
        if task["clean_patch"]["patch_sha256"] == task["buggy_patch"]["patch_sha256"]:
            raise ValueError(f"Identical clean and broken candidates for {iid}")
        for j in (2 * i, 2 * i + 1):
            prompt = prompts[j]
            if (prompt["prompt_idx"], prompt["instance_id"], prompt["candidate_is_clean"]) != (j, iid, j == 2 * i):
                raise ValueError(f"Frozen candidate order or index mismatch for {iid}")
        with tarfile.open(fileobj=io.BytesIO(snapshots[iid]), mode="r:gz") as tar:
            if not any(member.isfile() for member in tar.getmembers()):
                raise ValueError(f"Empty snapshot for {iid}")
    return tasks, prompts, snapshots


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", help="Public model ID or local checkpoint directory.")
    mode.add_argument("--base-model", help="Public base model ID or directory for paired evaluation.")
    mode.add_argument("--preflight", action="store_true", help="Validate local Parquet only. No model, Hub or GPU.")
    parser.add_argument("--trained-model", help="Trained model ID or directory for paired evaluation.")
    parser.add_argument("--dataset", required=True, help="Public dataset ID or local Parquet bundle.")
    parser.add_argument("--vllm-python", type=Path, default=Path("/tmp/verifier-engine/bin/python"))
    parser.add_argument("--grade-workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("/tmp/verifier-result.json"))
    args = parser.parse_args(argv)
    if not args.dataset or (not args.preflight and not (args.model or args.base_model)):
        parser.error("Empty model or dataset reference")
    if bool(args.base_model) != bool(args.trained_model):
        parser.error("--base-model and --trained-model must be supplied together")
    if args.grade_workers < 1:
        parser.error("--grade-workers must be positive")
    if args.preflight and not Path(args.dataset).expanduser().is_dir():
        parser.error("--preflight requires a local directory")
    if not args.preflight:
        if args.out.resolve().is_relative_to(_VERIFIER.parents[1]):
            parser.error("Choose --out outside the checkout")
        if not shutil.which("git"):
            parser.error("The offline grader requires git apply")
        if not args.vllm_python.is_file() or not args.vllm_python.with_name("vllm").is_file():
            parser.error("Prepare the evaluation engine first or supply --vllm-python")
        args.out.parent.mkdir(parents=True, exist_ok=True)

    root = _resolve_source(args.dataset, "dataset")
    tasks, prompts, snapshots = _load_benchmark(root)
    payload = {
        "eval_source": args.dataset,
        "dataset_sha256": {
            str(p.relative_to(root)): file_hash(p)
            for config in ("tasks", "prompts")
            for p in sorted((root / config).glob("test-*.parquet"))
        },
        "template_sha256": file_hash(VERIFIER_HARMONY_TEMPLATE_PATH),
        "arm": _ARM,
        "n_tasks": len(tasks),
        "n_prompts": len(prompts),
        "seeds": list(_SEEDS),
    }
    sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    if args.preflight:
        return

    models = {"result": args.model} if args.model else {"base": args.base_model, "trained": args.trained_model}
    checkpoints = {name: _resolve_source(ref, "model") for name, ref in models.items()}
    if len(set(checkpoints.values())) != len(models):
        parser.error("The paired checkpoints resolve to the same directory")
    baseline = next((checkpoints[name] for name, ref in models.items() if ref == _BASE), None)
    for checkpoint in checkpoints.values():
        config = checkpoint / "adapter_config.json"
        if config.is_file():
            adapter = json.loads(config.read_text(encoding="utf-8"))
            if (checkpoint / "config.json").exists() or adapter["base_model_name_or_path"] != _BASE:
                parser.error(f"Expected a standalone LoRA adapter for {_BASE}")
            if adapter.get("revision") not in (None, REVISION):
                parser.error(f"Expected adapter base revision {REVISION}")
            if baseline is None:
                baseline = _resolve_source(_BASE, "model")
    if baseline:
        payload["base_revision"] = REVISION
    for name, checkpoint in checkpoints.items():
        result = evaluator.score_single_model(
            model_id=str(checkpoint),
            tasks=tasks,
            prompts=prompts,
            snapshots=snapshots,
            seeds=list(_SEEDS),
            batch_size=48,
            prefill_chunk=4,
            max_new_tokens=3072,
            temperature=0.6,
            top_p=0.95,
            reasoning_effort="medium",
            grade_workers=args.grade_workers,
            vllm_python=str(args.vllm_python),
            base_snapshot=baseline,
        )
        records = result["records"]
        if len(records) != len(prompts) * len(_SEEDS):
            raise ValueError(f"Incomplete grades for {name}")
        errors = [r["grade_error"] for r in records if r.get("grade_error")]
        if errors:
            raise RuntimeError(f"{len(errors)} grading exceptions for {name}. First error: {errors[0]}")
        result["model_source"] = models[name]
        payload[name] = result
        sys.stdout.write(f"{name} {json.dumps(result['overall']['scorecard_pct'])}\n")

    if args.base_model:
        payload["paired_comparison"] = evaluator.compute_paired_delta(
            payload["base"]["records"], payload["trained"]["records"], seeds=list(_SEEDS)
        )
        sys.stdout.write(json.dumps(payload["paired_comparison"]["scorecard_pp"], indent=2) + "\n")
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

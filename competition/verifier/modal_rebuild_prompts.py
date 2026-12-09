"""Rebuild a split's prompts from its locked task file with the current prompt builder.

Reads the task files of a locked split folder and writes the task file plus one prompt file per layout to a new
folder on the volume and on disk. Which tasks a split holds is never changed here. Val and Test keep exactly
their two primary prompts per task, in the old order; train also gets a prompt for every extra patch.
"""

from __future__ import annotations

import json
import logging
import shutil
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import modal

_VERIFIER_DIR = Path(__file__).resolve().parent if modal.is_local() else Path("/workspace/competition/verifier")
if str(_VERIFIER_DIR) not in sys.path:
    sys.path.insert(0, str(_VERIFIER_DIR))

from harness.base_tree import apply_patch, extract_base_tree, fetch_base_tree  # noqa: E402
from harness.context_pack import (  # noqa: E402
    SYSTEM_PROMPT_TEST_VERIFIER,
    SYSTEM_PROMPT_UNVERIFIED_PATCH,
    ReferenceTokenizer,
    TaskInput,
    build_context_pack,
)
from harness.hidden_tests import VERDICT_FAIL, VERDICT_PASS  # noqa: E402
from harness.task_records import held_patches, with_verified_extras  # noqa: E402

logger = logging.getLogger(__name__)

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VOL_NAME = "halo-verifier-vol"
VOL_ROOT = Path("/vol")
SNAPSHOT_DIRS = (VOL_ROOT / "splits_v2" / "test_snapshots", VOL_ROOT / "splits_v2" / "snapshots_all")
HIDDEN_ARM = "none"
SHOWN_ARMS = ("pre_plus_diff", "diff_issue_first")
WORDINGS = {"current": SYSTEM_PROMPT_TEST_VERIFIER, "unverified_patch": SYSTEM_PROMPT_UNVERIFIED_PATCH}
EXPECTED_VERDICT = {"buggy": VERDICT_FAIL, "clean": VERDICT_PASS}

app = modal.App("halo-verifier-rebuild-prompts")
image = modal.Image.from_registry(HALO_IMAGE)
if modal.is_local():
    image = image.add_local_dir(
        str(Path(__file__).resolve().parents[2]),
        remote_path="/workspace",
        ignore=[".git", ".git/**", "checkpoints", "checkpoints/**", "*.log", "__pycache__", "**/__pycache__/**"],
    )
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)


def prompt_file_name(split: str, arm: str) -> str:
    return f"{split}_prompts_{'diff' if arm == 'diff_issue_first' else arm}.jsonl"


def pack_task(
    task: dict[str, Any], *, shown_arm: str, system_prompt: str, tokenizer: ReferenceTokenizer, with_extras: bool
) -> dict[str, Any]:
    """Build the task's prompt rows in the shown layout and with the patch hidden.

    Primary patches get both; with `with_extras` each extra patch adds one shown-layout row.
    """
    iid = task["instance_id"]
    root = Path(tempfile.mkdtemp(prefix="hrp_"))
    try:
        base = root / "base"
        snapshot = next((d / f"{iid}.tar.gz" for d in SNAPSHOT_DIRS if (d / f"{iid}.tar.gz").is_file()), None)
        if snapshot is not None:
            extract_base_tree(snapshot, base)
        elif not fetch_base_tree(task["repo"], task["base_commit"], base):
            return {"instance_id": iid, "error": "FETCH_FAIL"}

        patches = [held for held in held_patches(task) if with_extras or held[2]]
        primary = {kind: entry for kind, entry, is_primary in patches if is_primary}
        rows: dict[str, list[dict[str, Any]]] = {shown_arm: [], HIDDEN_ARM: []}
        for idx, (kind, entry, is_primary) in enumerate(patches):
            patched = root / f"cand_{idx}"
            shutil.copytree(base, patched, symlinks=True)
            if not apply_patch(entry["patch"], patched):
                return {"instance_id": iid, "error": f"PATCH_APPLY_FAIL:{entry['patch_sha256'][:12]}"}
            task_input = TaskInput(
                task_id=iid,
                repo=task["repo"],
                problem_statement=task["problem_statement"],
                base_workdir=base,
                candidate_patch=entry["patch"],
                candidate_workdir=patched,
            )
            other = primary["buggy" if kind == "clean" else "clean"]
            for arm in (shown_arm, HIDDEN_ARM) if is_primary else (shown_arm,):
                pack = build_context_pack(task_input, arm, tokenizer=tokenizer, system_prompt=system_prompt)
                rows[arm].append({
                    "instance_id": iid,
                    "repo": task["repo"],
                    "base_commit": task["base_commit"],
                    "created_at": task["created_at"],
                    "bucket": task["bucket"],
                    "install_mode": task["install_mode"],
                    "is_core60": task.get("is_core60", False),
                    "test_slice": task.get("test_slice", ""),
                    "candidate_is_clean": kind == "clean",
                    "candidate_patch_sha256": entry["patch_sha256"],
                    "candidate_source": entry["pair_group"],
                    "same_source_pair": task["same_source"] if is_primary else entry["pair_group"] == other["pair_group"],
                    "arm": arm,
                    "total_tokens": pack.total_tokens,
                    "pack_sha256": pack.pack_sha256,
                    "system_content": pack.prompt_messages[0]["content"],
                    "user_content": pack.prompt_messages[1]["content"],
                })
            shutil.rmtree(patched, ignore_errors=True)
        return {"instance_id": iid, "rows": rows}
    finally:
        shutil.rmtree(root, ignore_errors=True)


@app.function(image=image, cpu=4.0, memory=8192, timeout=3600, volumes={str(VOL_ROOT): vol})
def pack_shard(out_name: str, split: str, shard_idx: int, tasks: list[dict[str, Any]], shown_arm: str, wording: str) -> dict[str, str]:
    """Pack one shard of tasks, save the rows on the volume and return each task's error, empty when it packed."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    started = time.monotonic()
    tokenizer = ReferenceTokenizer(tokenizer_path=Path("/tmp/qwen25_coder_tokenizer.json"), allow_download=True)

    def pack(task: dict[str, Any]) -> dict[str, Any]:
        return pack_task(
            task, shown_arm=shown_arm, system_prompt=WORDINGS[wording], tokenizer=tokenizer, with_extras=split == "train"
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        packed = list(pool.map(pack, tasks))
    shard_file = VOL_ROOT / out_name / "_shards" / f"{split}_{shard_idx}.json"
    shard_file.parent.mkdir(parents=True, exist_ok=True)
    shard_file.write_text(json.dumps(packed), encoding="utf-8")
    vol.commit()
    logger.info("[REBUILD %s %d] %d tasks in %.0fs", split, shard_idx, len(packed), time.monotonic() - started)
    return {p["instance_id"]: p.get("error", "") for p in packed}


@app.function(image=image, cpu=2.0, memory=8192, timeout=1800, volumes={str(VOL_ROOT): vol})
def write_split(out_name: str, split: str, tasks: list[dict[str, Any]], n_shards: int, shown_arm: str) -> dict[str, Any]:
    """Join a split's packed shards in task order into its task file and prompt files on the volume.

    Raises RuntimeError when a task of the split has no packed rows.
    """
    vol.reload()
    out_dir = VOL_ROOT / out_name
    packed: dict[str, dict[str, Any]] = {}
    for shard_idx in range(n_shards):
        for item in json.loads((out_dir / "_shards" / f"{split}_{shard_idx}.json").read_text(encoding="utf-8")):
            packed[item["instance_id"]] = item
    missing = [t["instance_id"] for t in tasks if "rows" not in packed.get(t["instance_id"], {})]
    if missing:
        raise RuntimeError(f"write_split: {len(missing)} {split} tasks have no prompts ({missing[:5]}); re-run them before writing.")

    with (out_dir / f"{split}_tasks.jsonl").open("w", encoding="utf-8") as handle:
        for task in tasks:
            handle.write(json.dumps(task, ensure_ascii=False) + "\n")
    summary: dict[str, Any] = {"split": split, "tasks": len(tasks)}
    for arm in (shown_arm, HIDDEN_ARM):
        rows = [row for task in tasks for row in packed[task["instance_id"]]["rows"][arm]]
        with (out_dir / prompt_file_name(split, arm)).open("w", encoding="utf-8") as handle:
            for prompt_idx, row in enumerate(rows):
                handle.write(json.dumps({"prompt_idx": prompt_idx, **row}, ensure_ascii=False) + "\n")
        summary[arm] = {
            "prompts": len(rows),
            "broken_patch_prompts": sum(not r["candidate_is_clean"] for r in rows),
            "at_token_cap": sum(r["total_tokens"] >= 19_900 for r in rows),
            "by_source": dict(Counter(r["candidate_source"].rsplit("|", 1)[-1] for r in rows if not r["candidate_is_clean"])),
        }
    vol.commit()
    return summary


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_admitted_tasks(path: Path, splits_dir: Path, train_ids: set[str]) -> list[dict[str, Any]]:
    """Read newly admitted train tasks.

    Raises ValueError when one is already in train or shares a repository with a val or Test task.
    """
    held_out = {t["repo"].lower() for name in ("val", "test") for t in read_jsonl(splits_dir / f"{name}_tasks.jsonl")}
    held_out |= {repo.split("/")[-1] for repo in held_out}
    admitted = read_jsonl(path)
    clashes = [
        t["instance_id"]
        for t in admitted
        if t["instance_id"] in train_ids or {t["repo"].lower(), t["repo"].lower().split("/")[-1]} & held_out
    ]
    if clashes:
        raise ValueError(f"load_admitted_tasks: {len(clashes)} tasks are already in train or share a val/Test repository: {clashes[:5]}")
    return admitted


@app.local_entrypoint()
def main(
    splits_dir: str = "~/.halo_verifier_runs/splits_v2",
    out_name: str = "splits_v3",
    splits: str = "train,val",
    shown_arm: str = "pre_plus_diff",
    wording: str = "unverified_patch",
    extra_patches_json: str = "",
    extra_tasks_jsonl: str = "",
    max_extra_broken: int = 4,
    limit_tasks: int = 0,
    n_shards: int = 16,
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if shown_arm not in SHOWN_ARMS or wording not in WORDINGS:
        raise ValueError(f"shown_arm must be one of {SHOWN_ARMS} and wording one of {tuple(WORDINGS)}")
    src_dir = Path(splits_dir).expanduser()
    local_out = src_dir.parent / out_name
    local_out.mkdir(parents=True, exist_ok=True)
    checked: dict[str, list[dict[str, Any]]] = {}
    if extra_patches_json:
        report = json.loads(Path(extra_patches_json).expanduser().read_text(encoding="utf-8"))
        checked = {r["instance_id"]: r["candidates"] for r in report["tasks"] if r["setup"] == "OK"}

    report_out: dict[str, Any] = {"shown_arm": shown_arm, "wording": wording, "source": str(src_dir), "splits": {}}
    for split in [s.strip() for s in splits.split(",") if s.strip()]:
        tasks = read_jsonl(src_dir / f"{split}_tasks.jsonl")
        if split == "train":
            tasks = [
                with_verified_extras(t, checked.get(t["instance_id"], []), EXPECTED_VERDICT, max_broken=max_extra_broken)
                for t in tasks
            ]
            if extra_tasks_jsonl:
                tasks += load_admitted_tasks(Path(extra_tasks_jsonl).expanduser(), src_dir, {t["instance_id"] for t in tasks})
        if limit_tasks > 0:
            tasks = tasks[:limit_tasks]
        shards = [tasks[i::n_shards] for i in range(min(n_shards, len(tasks)))]
        calls = [(out_name, split, idx, shard, shown_arm, wording) for idx, shard in enumerate(shards)]
        errors = {iid: err for result in pack_shard.starmap(calls) for iid, err in result.items() if err}
        if errors:
            raise RuntimeError(f"{split}: {len(errors)} tasks did not pack: {dict(list(errors.items())[:8])}")
        report_out["splits"][split] = write_split.remote(out_name, split, tasks, len(shards), shown_arm)
        for name in (f"{split}_tasks.jsonl", prompt_file_name(split, shown_arm), prompt_file_name(split, HIDDEN_ARM)):
            with (local_out / name).open("wb") as handle:
                for chunk in vol.read_file(f"{out_name}/{name}"):
                    handle.write(chunk)
    (local_out / "rebuild_report.json").write_text(json.dumps(report_out, indent=2), encoding="utf-8")
    logger.info("%s", json.dumps({**report_out, "saved_to": str(local_out)}, indent=2))

"""Build paired prompts for development and submission from the same task representation."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

from .base_tree import apply_patch, extract_base_tree, fetch_base_tree
from .context_pack import ReferenceTokenizer, TaskInput, build_context_pack
from .task_records import held_patches

HIDDEN_ARM = "none"


def pack_task(
    task: dict[str, Any],
    *,
    snapshot: Path | None,
    shown_arm: str,
    system_prompt: str,
    tokenizer: ReferenceTokenizer,
    with_extras: bool,
) -> dict[str, Any]:
    """Build the task's prompt rows in the shown layout and with the patch hidden.

    Primary patches get both; with `with_extras` each extra patch adds one shown-layout row.
    """
    iid = task["instance_id"]
    root = Path(tempfile.mkdtemp(prefix="hrp_"))
    try:
        base = root / "base"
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
                rows[arm].append(
                    {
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
                        "same_source_pair": task["same_source"]
                        if is_primary
                        else entry["pair_group"] == other["pair_group"],
                        "arm": arm,
                        "total_tokens": pack.total_tokens,
                        "pack_sha256": pack.pack_sha256,
                        "system_content": pack.prompt_messages[0]["content"],
                        "user_content": pack.prompt_messages[1]["content"],
                    }
                )
            shutil.rmtree(patched, ignore_errors=True)
        return {"instance_id": iid, "rows": rows}
    finally:
        shutil.rmtree(root, ignore_errors=True)

"""Build Frozen P0 Prompt Files for All 479 Verified Real-Paired Tasks in train_tasks_v4_2.jsonl.

Reuses exact sealed `splits_v3/train_prompts_pre_plus_diff.jsonl` P0 prompts for the 426 original
tasks, and packs exact `P0` (`build_context_pack`, `arm='pre_plus_diff'`, `token_budget=20000`)
locally for the 53 newly verified deployment-stripped HF paired tasks.

Outputs (strictly separated by repo-disjoint `train_dev_split_v4_2.json`):
  - `splits_v4/prompts_v4_2_unverified/train_core_paired_p0.jsonl` (431 tasks x 2 sides = 862 prompts)
  - `splits_v4/prompts_v4_2_unverified/train_dev_paired_p0.jsonl`  ( 48 tasks x 2 sides =  96 prompts)

Keep historical prompts_v4_2 together with their original generations. Use these outputs for fresh sampling only.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

if __package__:
    from .harness import context_pack
else:
    from harness import context_pack

TREE_CACHE = Path("/tmp/v42_paired_trees")


def shallow_checkout(repo: str, base_commit: str, dest: Path) -> bool:
    if (dest / ".checked_out_ok").is_file():
        return True
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(["git", "init", "-q"], cwd=dest, check=True, timeout=15)
        subprocess.run(["git", "remote", "add", "origin", f"https://github.com/{repo}.git"], cwd=dest, check=True, timeout=15)
        rf = subprocess.run(["git", "fetch", "--depth=1", "-q", "origin", base_commit], cwd=dest, capture_output=True, text=True, timeout=45)
        if rf.returncode != 0:
            return False
        subprocess.run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=dest, check=True, timeout=20)
        shutil.rmtree(dest / ".git", ignore_errors=True)
        (dest / ".checked_out_ok").write_text("ok", encoding="utf-8")
        return True
    except Exception:
        return False


def main() -> None:
    t0 = time.monotonic()
    v4 = Path.home() / ".halo_verifier_runs" / "splits_v4"
    v3 = Path.home() / ".halo_verifier_runs" / "splits_v3"
    out_dir = v4 / "prompts_v4_2_unverified"
    out_dir.mkdir(parents=True, exist_ok=True)

    split = json.loads((v4 / "train_dev_split_v4_2.json").read_text(encoding="utf-8"))
    dev_repos = {repo.lower() for repo in split["dev_repo_list"]}
    tasks = [json.loads(ln) for ln in (v4 / "train_tasks_v4_2.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    paired = [r for r in tasks if r.get("clean_patch") and r.get("buggy_patch")]

    # Index existing exact P0 prompts from splits_v3
    v3_by_key: dict[tuple[str, bool, str], dict[str, Any]] = {}
    for ln in (v3 / "train_prompts_pre_plus_diff.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        pr = json.loads(ln)
        v3_by_key[(pr["instance_id"], bool(pr["candidate_is_clean"]), str(pr.get("candidate_patch_sha256") or ""))] = pr

    need_pack = [
        r for r in paired
        if (r["instance_id"], False, r["buggy_patch"]["patch_sha256"]) not in v3_by_key
        or (r["instance_id"], True, r["clean_patch"]["patch_sha256"]) not in v3_by_key
    ]
    print(f"[PACK P0 v4.2] Paired={len(paired)} | reusing v3={len(paired)-len(need_pack)} | fresh P0 pack={len(need_pack)}", flush=True)

    TREE_CACHE.mkdir(parents=True, exist_ok=True)

    def _co(r: dict[str, Any]) -> tuple[str, Path | None]:
        dest = TREE_CACHE / r["instance_id"].replace("/", "__")
        return r["instance_id"], dest if shallow_checkout(r["repo"], r["base_commit"], dest) else None

    trees: dict[str, Path] = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        for iid, pth in ex.map(_co, need_pack):
            if pth is not None:
                trees[iid] = pth
    print(f"[PACK P0 v4.2] Checked out {len(trees)}/{len(need_pack)} new repos in {time.monotonic()-t0:.1f}s", flush=True)

    tok = context_pack.ReferenceTokenizer()
    core_prompts: list[dict[str, Any]] = []
    dev_prompts: list[dict[str, Any]] = []
    if len(trees) != len(need_pack):
        raise RuntimeError("Incomplete P0 checkouts would shift prompt indices. No prompt files written.")

    for r in sorted(paired, key=lambda x: x["instance_id"]):
        iid = r["instance_id"]
        is_dev = r["repo"].lower() in dev_repos
        target_list = dev_prompts if is_dev else core_prompts

        for is_clean, slot_key in ((False, "buggy_patch"), (True, "clean_patch")):
            pinfo = r[slot_key]
            sha = pinfo["patch_sha256"]
            key = (iid, is_clean, sha)
            if key in v3_by_key:
                base_pr = dict(v3_by_key[key])
                if base_pr["base_commit"] != r["base_commit"]:
                    raise ValueError(f"Stale cached commit for {iid}")
                base_pr["split_partition"] = "train_dev" if is_dev else "train_core"
                base_pr["v4_origin"] = r.get("v4_origin", "v3_sealed_realpairs")
                target_list.append(base_pr)
            else:
                ti = context_pack.TaskInput(
                    task_id=iid,
                    repo=r["repo"],
                    problem_statement=r["problem_statement"],
                    base_workdir=trees[iid],
                    candidate_patch=pinfo["patch"],
                    candidate_workdir=None,
                )
                pack = context_pack.build_context_pack(
                    ti, "pre_plus_diff", tokenizer=tok, system_prompt=context_pack.SYSTEM_PROMPT_UNVERIFIED_PATCH
                )
                target_list.append({
                    "instance_id": iid,
                    "repo": r["repo"],
                    "base_commit": r["base_commit"],
                    "created_at": r.get("created_at", ""),
                    "install_mode": r.get("install_mode", "zero_install"),
                    "candidate_is_clean": is_clean,
                    "candidate_patch_sha256": sha,
                    "candidate_source": pinfo.get("source", ""),
                    "candidate_model": pinfo.get("model", ""),
                    "same_source_pair": bool(r.get("same_source", False)),
                    "arm": "pre_plus_diff",
                    "total_tokens": pack.total_tokens,
                    "pack_sha256": pack.pack_sha256,
                    "included_files": pack.included_files,
                    "truncated_files": pack.truncated_files,
                    "system_content": pack.prompt_messages[0]["content"],
                    "user_content": pack.prompt_messages[1]["content"],
                    "split_partition": "train_dev" if is_dev else "train_core",
                    "v4_origin": r.get("v4_origin", "v4_hf_verified_v2_stripped_p2p"),
                })

    # Assign contiguous deterministic prompt_idx within each partition
    for prompt in core_prompts + dev_prompts:
        context_pack.validate_p0_prompt(prompt)
    for name, plist in (("train_core_paired_p0.jsonl", core_prompts), ("train_dev_paired_p0.jsonl", dev_prompts)):
        out_p = out_dir / name
        with out_p.open("w", encoding="utf-8") as fh:
            for idx, pr in enumerate(plist):
                pr["prompt_idx"] = idx
                fh.write(json.dumps(pr, ensure_ascii=False) + "\n")

    print(json.dumps({
        "train_core_prompts": len(core_prompts),
        "train_core_broken": sum(1 for x in core_prompts if not x["candidate_is_clean"]),
        "train_core_clean": sum(1 for x in core_prompts if x["candidate_is_clean"]),
        "train_dev_prompts": len(dev_prompts),
        "train_dev_broken": sum(1 for x in dev_prompts if not x["candidate_is_clean"]),
        "train_dev_clean": sum(1 for x in dev_prompts if x["candidate_is_clean"]),
        "skipped": 0,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "out_dir": str(out_dir),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()

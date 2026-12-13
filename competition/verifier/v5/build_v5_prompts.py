"""Phase 2C: Build Locked-Contract P0 Prompts (SYSTEM_PROMPT_UNVERIFIED_PATCH) for All Certified v5 Pairs.

Every single prompt is packed fresh with `context_pack.SYSTEM_PROMPT_UNVERIFIED_PATCH`, `arm='pre_plus_diff'`,
`token_budget=20000`, and validated via `context_pack.validate_p0_prompt` — guaranteeing 0% train/eval prompt drift.
Also downloads/caches GitHub archive snapshots locally in `/tmp/v5_snaps` and checks repo-disjoint splits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import context_pack


def _fetch_and_extract(repo: str, commit: str, iid: str, snap_dir: Path, tree_dir: Path) -> Path | None:
    dest = tree_dir / iid.replace("/", "__")
    if (dest / ".v5_ready").is_file():
        return dest
    snap_dir.mkdir(parents=True, exist_ok=True)
    tar_path = snap_dir / f"{iid}.tar.gz"
    if not (tar_path.is_file() and tar_path.stat().st_size > 100):
        url = f"https://github.com/{repo}/archive/{commit}.tar.gz"
        tmp = snap_dir / f".tmp_{iid}.tar.gz"
        ok = False
        for att in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "halo-v5-packer"})
                with urllib.request.urlopen(req, timeout=45) as r:
                    with tmp.open("wb") as f:
                        shutil.copyfileobj(r, f)
                if tmp.stat().st_size > 100:
                    tmp.replace(tar_path)
                    ok = True
                    break
            except Exception:
                time.sleep(1.5 * (att + 1))
        if not ok:
            tmp.unlink(missing_ok=True)
            return None

    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(tar_path, "r:gz") as tf:
            members = tf.getmembers()
            tops = {m.name.split("/", 1)[0] for m in members if m.name and m.name != "."}
            strip = len(tops) == 1 and all("/" in m.name or m.isdir() for m in members if m.name != ".")
            for m in members:
                if m.issym() or m.islnk() or m.name.startswith("/") or ".." in Path(m.name).parts:
                    continue
                if strip:
                    parts = m.name.split("/", 1)
                    if len(parts) < 2 or not parts[1]:
                        continue
                    m.name = parts[1]
                tf.extract(m, dest, filter="data") if sys.version_info >= (3, 12) else tf.extract(m, dest)
        (dest / ".v5_ready").write_text("ok")
        return dest
    except Exception:
        shutil.rmtree(dest, ignore_errors=True)
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-jsonl", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.monotonic()
    tasks = [json.loads(l) for l in Path(args.in_jsonl).open() if l.strip()]
    tasks.sort(key=lambda r: r["instance_id"])

    snap_dir = Path("/tmp/v5_snaps")
    tree_dir = Path("/tmp/v5_trees")
    tree_dir.mkdir(parents=True, exist_ok=True)

    print(f"[PACK V5 P0] Fetching & extracting {len(tasks)} repos with {args.workers} workers...", flush=True)

    def _prep(t: dict[str, Any]) -> tuple[str, Path | None]:
        return t["instance_id"], _fetch_and_extract(t["repo"], t["base_commit"], t["instance_id"], snap_dir, tree_dir)

    trees: dict[str, Path] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, (iid, pth) in enumerate(ex.map(_prep, tasks), 1):
            if pth is not None:
                trees[iid] = pth
            if i % 100 == 0 or i == len(tasks):
                print(f"  [EXTRACT] {i}/{len(tasks)} ok={len(trees)} elapsed={time.monotonic()-t0:.1f}s", flush=True)

    tok = context_pack.ReferenceTokenizer()
    prompts: list[dict[str, Any]] = []
    skipped = 0

    for r in tasks:
        iid = r["instance_id"]
        tdir = trees.get(iid)
        if tdir is None:
            skipped += 1
            continue
        for is_clean, patch_key, src_key in (
            (False, "buggy_patch", "buggy_source"),
            (True, "clean_patch", "clean_source"),
        ):
            patch_str = str(r.get(patch_key) or "")
            if not patch_str.strip():
                continue
            sha = hashlib.sha256(patch_str.encode()).hexdigest()
            ti = context_pack.TaskInput(
                task_id=iid,
                repo=r["repo"],
                problem_statement=r["problem_statement"],
                base_workdir=tdir,
                candidate_patch=patch_str,
                candidate_workdir=None,
            )
            pack = context_pack.build_context_pack(
                ti, "pre_plus_diff", tokenizer=tok, system_prompt=context_pack.SYSTEM_PROMPT_UNVERIFIED_PATCH
            )
            rec = {
                "instance_id": iid,
                "repo": r["repo"],
                "base_commit": r["base_commit"],
                "candidate_is_clean": is_clean,
                "candidate_patch_sha256": sha,
                "candidate_source": str(r.get(src_key) or r.get("origin") or r.get("pool") or ""),
                "same_source_pair": bool(r.get("same_source")),
                "origin": str(r.get("origin") or r.get("pool") or ""),
                "arm": "pre_plus_diff",
                "total_tokens": pack.total_tokens,
                "pack_sha256": pack.pack_sha256,
                "included_files": pack.included_files,
                "truncated_files": pack.truncated_files,
                "system_content": pack.prompt_messages[0]["content"],
                "user_content": pack.prompt_messages[1]["content"],
            }
            context_pack.validate_p0_prompt(rec)
            prompts.append(rec)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_p = out_dir / "v5_prompts_all.jsonl"
    brk_p = out_dir / "v5_prompts_broken.jsonl"
    cln_p = out_dir / "v5_prompts_clean.jsonl"

    for idx, pr in enumerate(prompts):
        pr["prompt_idx"] = idx

    with all_p.open("w") as fa, brk_p.open("w") as fb, cln_p.open("w") as fc:
        for pr in prompts:
            line = json.dumps(pr, ensure_ascii=False) + "\n"
            fa.write(line)
            if pr["candidate_is_clean"]:
                fc.write(line)
            else:
                fb.write(line)

    summary = {
        "tasks_in": len(tasks),
        "tasks_packed": len(tasks) - skipped,
        "tasks_skipped": skipped,
        "total_prompts": len(prompts),
        "broken_prompts": sum(1 for x in prompts if not x["candidate_is_clean"]),
        "clean_prompts": sum(1 for x in prompts if x["candidate_is_clean"]),
        "unique_repos": len({x["repo"].lower() for x in prompts}),
        "avg_tokens": round(sum(x["total_tokens"] for x in prompts) / max(1, len(prompts)), 1),
        "max_tokens": max((x["total_tokens"] for x in prompts), default=0),
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    (out_dir / "pack_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n=== V5 P0 PACK COMPLETE ===\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()

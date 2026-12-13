"""Phase 2D: Fast Frontier Scaler for Passing Strategy B (Broken-Only -> Clean) & Strategy C (Clean-Only -> Subtle Buggy).

Uses high-throughput Nebius models (`deepseek-ai/DeepSeek-V4.1-Flash-1017-fast`, `moonshotai/Kimi-K3.1-Pro`,
`MiniMaxAI/MiniMax-M3`) with strict atomic SEARCH/REPLACE patch application, keeping maintainer tests 100% hidden
for Strategy B and enforcing distinct subtle behavioral omission bugs for Strategy C.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import difflib
import json
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path

NEBIUS_URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"

MODELS = [
    "deepseek-ai/DeepSeek-V4.1-Flash-1017-fast",
    "moonshotai/Kimi-K3.1-Pro",
]

STRAT_B_SYS = (
    "You are an expert Python engineer fixing a real GitHub issue. Produce clean, minimal, production-quality "
    "code edits strictly addressing the issue specification. Do NOT edit or add test files.\n"
    "Output edits ONLY using exact atomic SEARCH/REPLACE blocks in this exact format:\n"
    "<<<FILE: relative/path/to/file.py>>>\n"
    "<<<SEARCH>>>\n"
    "<exact existing contiguous lines from the file>\n"
    "<<<REPLACE>>>\n"
    "<replacement lines>\n"
    "<<<END>>>\n"
    "Every SEARCH block must match verbatim."
)

STRAT_C_SYS = (
    "You are generating realistic, subtle broken candidate patches for a software-verification benchmark.\n"
    "Given a GitHub issue, the maintainer's reference fix, and the pre-patch source files, produce an ALTERNATIVE "
    "plausible fix that looks clean and well-written, solves the main/obvious case (passing all unrelated repo tests), "
    "but contains ONE realistic subtle behavioral bug or missed edge case that violates the GitHub issue specification "
    "(e.g., off-by-one, missed boundary/None/empty/case-sensitivity/nested case, wrong default, or incomplete condition).\n"
    "STRICT RULES:\n"
    "- Must NOT be identical to the base code or the reference fix.\n"
    "- Must NOT introduce syntax errors, NameErrors, ImportErrors, or obvious crashes.\n"
    "- Do NOT touch test files.\n"
    "Output edits ONLY using exact atomic SEARCH/REPLACE blocks:\n"
    "<<<FILE: relative/path/to/file.py>>>\n"
    "<<<SEARCH>>>\n"
    "<exact existing contiguous lines from the file>\n"
    "<<<REPLACE>>>\n"
    "<replacement lines>\n"
    "<<<END>>>"
)

BLOCK_RE = re.compile(
    r"<<<FILE:\s*([^\n>]+?)\s*>>>\s*<<<SEARCH>>>\n(.*?)\n<<<REPLACE>>>\n(.*?)\n<<<END>>>",
    re.S,
)


def load_nebius_key() -> str:
    for line in (Path.home() / ".config/halo-competition/keys.env").read_text().splitlines():
        if line.strip().startswith("NEBIUS_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("NEBIUS_API_KEY missing")


def _patch_files(diff_text: str) -> list[str]:
    files = []
    for m in re.finditer(r"^\+\+\+\s+b/(.+)$", diff_text or "", re.M):
        p = m.group(1).strip()
        if p and p != "/dev/null" and p not in files:
            files.append(p)
    return files


def _fetch_raw(repo: str, commit: str, filepath: str) -> str | None:
    url = f"https://raw.githubusercontent.com/{repo}/{commit}/{filepath}"
    for att in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "halo-v5-scaler"})
            with urllib.request.urlopen(req, timeout=25) as r:
                txt = r.read().decode("utf-8", errors="replace")
            return txt if len(txt) <= 80000 else None
        except Exception:
            time.sleep(1.0 * (att + 1))
    return None


def _apply_atomic(base_files: dict[str, str], llm_out: str) -> tuple[str | None, str]:
    blocks = BLOCK_RE.findall(llm_out or "")
    if not blocks:
        return None, "no_edit_blocks"
    updated = dict(base_files)
    for fpath, search, replace in blocks:
        fpath = fpath.strip()
        if fpath not in updated:
            return None, f"unknown_file:{fpath}"
        src = updated[fpath]
        cnt = src.count(search)
        if cnt == 0:
            return None, f"search_not_found:{fpath}"
        if cnt > 1:
            return None, f"ambiguous_search:{fpath}"
        updated[fpath] = src.replace(search, replace, 1)
    diffs = []
    for fpath, orig in base_files.items():
        new = updated[fpath]
        if new != orig:
            ud = "".join(difflib.unified_diff(
                orig.splitlines(keepends=True), new.splitlines(keepends=True),
                fromfile=f"a/{fpath}", tofile=f"b/{fpath}",
            ))
            if ud:
                diffs.append(f"diff --git a/{fpath} b/{fpath}\n{ud}")
    if not diffs:
        return None, "no_change"
    return "\n".join(diffs), "ok"


def call_nebius(key: str, model: str, sys_p: str, user_p: str) -> tuple[bool, str]:
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
        "temperature": 0.25,
        "max_tokens": 4096,
    }).encode()
    for att in range(4):
        try:
            req = urllib.request.Request(
                NEBIUS_URL, data=payload,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=100) as r:
                data = json.loads(r.read().decode())
            msg = data["choices"][0]["message"]
            txt = (msg.get("content") or "").strip()
            if not txt:
                txt = (msg.get("reasoning_content") or "").strip()
            return True, txt
        except Exception as e:
            if att == 3:
                return False, str(e)[:180]
            time.sleep(2.0 * (att + 1))
    return False, "exhausted"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["b", "c"], required=True)
    ap.add_argument("--in-jsonl", required=True)
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--max-tasks", type=int, default=260)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--exclude-iids-jsonl", default="")
    args = ap.parse_args()

    key = load_nebius_key()
    excl = set()
    if args.exclude_iids_jsonl and Path(args.exclude_iids_jsonl).exists():
        for l in Path(args.exclude_iids_jsonl).open():
            if l.strip():
                r = json.loads(l)
                excl.add(r.get("instance_id_orig") or r["instance_id"].split("___")[0])

    pool = [json.loads(l) for l in Path(args.in_jsonl).open() if l.strip()]
    selected = []
    for r in pool:
        if r["instance_id"] in excl:
            continue
        files = _patch_files(r["gold_patch"])
        if not (1 <= len(files) <= 3):
            continue
        if any(f.startswith("tests/") or "/tests/" in f or Path(f).name.startswith("test_") for f in files):
            continue
        selected.append((r, files))
        if len(selected) >= args.max_tasks:
            break

    print(f"[SCALE STRAT {args.mode.upper()}] Launching on {len(selected)} tasks with {args.workers} workers...", flush=True)
    t0 = time.time()

    def _run_task(idx_item):
        idx, (r, files) = idx_item
        base_files = {}
        for f in files:
            txt = _fetch_raw(r["repo"], r["base_commit"], f)
            if txt is None:
                return None, "fetch_fail"
            base_files[f] = txt
        file_ctx = "\n\n".join(f"### FILE: {f}\n```python\n{txt}\n```" for f, txt in base_files.items())
        if args.mode == "b":
            sys_p = STRAT_B_SYS
            user_p = f"## Repository: {r['repo']}\n\n## GitHub Issue\n{r['problem_statement'][:5000]}\n\n## Source Files\n{file_ctx}"
        else:
            sys_p = STRAT_C_SYS
            user_p = (
                f"## Repository: {r['repo']}\n\n## GitHub Issue\n{r['problem_statement'][:5000]}\n\n"
                f"## Maintainer Reference Fix (introduce ONE realistic subtle bug/omission)\n```diff\n{r['gold_patch'][:5000]}\n```\n\n"
                f"## Pre-patch Source Files\n{file_ctx}"
            )
        # Try fast DS first, fallback to Kimi-K3.1-Pro if apply fails!
        for m in MODELS:
            ok, txt = call_nebius(key, m, sys_p, user_p)
            if not ok:
                continue
            diff, reason = _apply_atomic(base_files, txt)
            if not diff:
                continue
            if diff.strip() == r["gold_patch"].strip():
                continue
            if args.mode == "c" and diff.strip() == (r.get("clean_patch") or "").strip():
                continue
            if args.mode == "b" and diff.strip() == (r.get("buggy_patch") or "").strip():
                continue
            item = dict(r)
            mshort = "ds" if "DeepSeek" in m else "kimi"
            item["origin"] = f"strat_{args.mode}_{mshort}"
            item["pool"] = f"strat_{args.mode}"
            item["same_source"] = False
            if args.mode == "b":
                item["clean_patch"] = diff
                item["clean_source"] = f"nebius_{mshort}"
            else:
                item["buggy_patch"] = diff
                item["buggy_source"] = f"nebius_{mshort}"
            return item, f"ok:{mshort}"
        return None, "no_valid_patch"

    applied = []
    reasons = Counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_task, (i, item)) for i, item in enumerate(selected)]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            rec, st = fut.result()
            reasons[st] += 1
            if rec is not None:
                applied.append(rec)
            if i % 30 == 0 or i == len(selected):
                print(f"  [STRAT {args.mode.upper()}] {i}/{len(selected)} | applied={len(applied)} | {dict(reasons)} | {time.time()-t0:.0f}s", flush=True)

    out_p = Path(args.out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w") as f:
        for r in applied:
            f.write(json.dumps(r) + "\n")
    print(f"\n=== SCALE STRAT {args.mode.upper()} DONE: {len(applied)}/{len(selected)} applied -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()

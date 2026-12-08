"""Compress long verified DeepSeek `<think>` reasoning traces into concise <=1,000-token Harmony `analysis`.

Strictly leak-free and open-weights only:
  - Uses ONLY Nebius `deepseek-ai/DeepSeek-V4.1-Flash-1017` (zero proprietary models).
  - Input sees ONLY the worker-visible issue summary + the teacher's OWN already-verified reasoning &
    verified pytest code — NEVER gold_patch, test_patch, or private labels!
  - Preserves the exact verified `extracted_code` verbatim (ONLY compresses `reasoning_content` for rows
    whose `len(reasoning_content) > threshold_chars`).
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

COMPRESS_SYSTEM = (
    "You are an expert software verification engineer. Condense the provided long reasoning trace "
    "into a crisp, faithful, step-by-step verification analysis (300 to 800 words max) that logically "
    "derives the exact provided pytest test from the issue and candidate patch. "
    "Do NOT invent any details not present in the trace or test. "
    "Do NOT output code fences or repeat the full test; output ONLY the concise plain-text analysis."
)


def _load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = ln.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        k = k.strip().removeprefix("export ").strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _compress_one(api_key: str, base_url: str, model: str, reasoning: str, test_code: str) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    user_msg = (
        "## Original Verification Reasoning Trace\n"
        f"{reasoning[:24000]}\n\n"
        "## Final Verified Pytest Test\n"
        f"```python\n{test_code}\n```\n\n"
        "Condense the reasoning trace into a sharp, concise analysis (<= 800 words) explaining:\n"
        "1. What the issue requires on pre-patch code,\n"
        "2. What the candidate patch changes (and any edge case or bug to check),\n"
        "3. Why this exact behavioral test distinguishes pre-patch, valid fix, and buggy patch."
    )
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": COMPRESS_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
        "max_tokens": 6144,
        "temperature": 0.3,
    }
    payload = json.dumps(body).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "halo-cot-compress/1.0",
    }
    for attempt in range(4):
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            txt = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
            if txt and len(txt) >= 80:
                return txt
        except Exception:
            time.sleep(2.0 * (2 ** attempt))
    return ""


def main() -> None:
    ap = argparse.ArgumentParser(description="Compress long verified teacher CoTs for concise Harmony SFT.")
    ap.add_argument("--in-graded-jsonl", type=Path, required=True)
    ap.add_argument("--out-graded-jsonl", type=Path, required=True)
    ap.add_argument("--threshold-chars", type=int, default=6000)
    ap.add_argument("--base-url", type=str, default="https://api.tokenfactory.nebius.com/v1")
    ap.add_argument("--model", type=str, default="deepseek-ai/DeepSeek-V4.1-Flash-1017")
    ap.add_argument("--api-key-env", type=str, default="NEBIUS_API_KEY")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()

    for ef in (
        Path.home() / ".config" / "halo-competition" / "keys.env",
        Path.home() / ".config" / "trajectory-retention" / "openrouter.env",
    ):
        _load_env_file(ef)

    rows = [json.loads(ln) for ln in args.in_graded_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    need_idx = [
        i for i, r in enumerate(rows)
        if r.get("tier") in ("CATCH", "REPRO")
        and not r.get("gold_leak_flagged")
        and len(str(r.get("reasoning_content") or "")) > args.threshold_chars
        and str(r.get("extracted_code") or "").strip()
    ]
    print(f"[COMPRESS] total={len(rows)}, winners_needing_compression={len(need_idx)} (>{args.threshold_chars} chars)", flush=True)
    if not args.execute:
        return

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(f"Missing {args.api_key_env}")

    out_rows = [dict(r) for r in rows]
    done_cnt = 0
    ok_cnt = 0
    lock = threading.Lock()
    t0 = time.monotonic()

    def _work(idx: int) -> None:
        nonlocal done_cnt, ok_cnt
        r = out_rows[idx]
        comp = _compress_one(api_key, args.base_url, args.model, str(r.get("reasoning_content") or ""), str(r.get("extracted_code") or ""))
        with lock:
            done_cnt += 1
            if comp and len(comp) < len(str(r.get("reasoning_content") or "")):
                r["orig_reasoning_chars"] = len(str(r.get("reasoning_content") or ""))
                r["reasoning_content"] = comp
                r["cot_compressed"] = True
                ok_cnt += 1
            if done_cnt % 25 == 0 or done_cnt == len(need_idx):
                print(f"[COMPRESS] {done_cnt}/{len(need_idx)} | ok={ok_cnt} | {time.monotonic() - t0:.0f}s", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_work, i) for i in need_idx]
        for f in as_completed(futs):
            f.result()

    args.out_graded_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_graded_jsonl.open("w", encoding="utf-8") as fh:
        for r in out_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[COMPRESS] Saved {len(out_rows)} rows ({ok_cnt} compressed) to {args.out_graded_jsonl}", flush=True)


if __name__ == "__main__":
    main()

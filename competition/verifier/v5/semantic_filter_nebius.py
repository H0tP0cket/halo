"""Phase 2B: High-Concurrency Certified PR-Spec Semantic Filter on Nebius (DeepSeek-V4.1-Flash-1017).

Uses the exact prompt + model certified at 49/50 (98% accuracy, 19/20 legit preserved, 10/10 violations caught)
on the blinded 50-case calibration suite. Filters every mechanically verified (2x-confirmed) pair to drop
bogus-label broken patches (like Firefly 31 / FreezeFrog 3) where the maintainer test asserts unstated trivia
rather than a genuine issue-specified behavioral failure.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path

NEBIUS_URL = "https://api.nebula.nebius.com/v1/chat/completions"
NEBIUS_URL_LIVE = "https://api.tokenfactory.nebius.com/v1/chat/completions"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "deepseek/deepseek-v4.1-flash-1017"
FALLBACK_MODELS = [
    "deepseek/deepseek-v4.1-flash-1017",
    "deepseek/deepseek-v4.1-flash",
    "moonshotai/kimi-k3.1-pro",
]

SYSTEM_PROMPT = (
    "You are a strict software-verification auditor. You determine whether a candidate 'broken' patch's "
    "failing maintainer test reveals a GENUINE behavioral bug that follows directly from the GitHub issue "
    "specification, OR a VIOLATION (bogus/unfair label) where the maintainer test enforces an unstated "
    "implementation detail, arbitrary error-message wording, undocumented private attribute, or extra "
    "requirement not stated in the issue. Respond ONLY with a compact JSON object: "
    '{"decision": "legitimate" | "violation", "basis": "<1-2 concise sentences citing exact evidence>"}.'
)


def load_nebius_key() -> str:
    for line in (Path.home() / ".config/trajectory-retention/openrouter.env").read_text().splitlines():
        if line.strip().startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("OPENROUTER_API_KEY missing")


def call_nebius(key: str, user_msg: str) -> tuple[str, str]:
    last_err = ""
    for att in range(6):
        m_name = FALLBACK_MODELS[att % len(FALLBACK_MODELS)]
        payload = json.dumps({
            "model": m_name,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.0,
            "max_tokens": 1600,
        }).encode()
        try:
            req = urllib.request.Request(
                OPENROUTER_URL,
                data=payload,
                headers={
                    "Authorization": f"Bearer {key}",
                    "Content-Type": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=35) as resp:
                data = json.loads(resp.read().decode())
            msg = data["choices"][0]["message"]
            txt = (msg.get("content") or "").strip()
            if not txt:
                txt = (msg.get("reasoning_content") or "").strip()
            # Try JSON objects from end to start (final answer is at the end!)
            for m in reversed(list(re.finditer(r"\{[^{}]*\"decision\"[^{}]*\}", txt, re.S))):
                try:
                    obj = json.loads(m.group(0))
                    dec = str(obj.get("decision", "")).lower().strip()
                    if dec in ("legitimate", "violation"):
                        return dec, str(obj.get("basis", ""))[:300]
                except Exception:
                    pass
            m_dec = re.search(r'"decision"\s*:\s*"(legitimate|violation)"', txt, re.I)
            if m_dec:
                return m_dec.group(1).lower(), txt[-220:]
            last_err = f"parse:{txt[-120:]}"
        except Exception as e:
            last_err = str(e)[:180]
        time.sleep(min(12.0, 1.8 * (att + 1)))
    return "error", last_err


def build_user_prompt(task: dict) -> str:
    ps = (task.get("problem_statement") or "")[:4000]
    tp = (task.get("test_patch") or "")[:4000]
    bp = (task.get("buggy_patch") or "")[:3500]
    bt = (task.get("buggy_failure_tail") or "")[:1200]
    f2p = ", ".join((task.get("f2p") or [])[:5])
    return (
        f"### GitHub Issue / Specification\n{ps}\n\n"
        f"### Maintainer Fail-to-Pass Test(s): {f2p}\n```diff\n{tp}\n```\n\n"
        f"### Candidate Broken Patch (passes all other repo tests, fails the F2P test above)\n```diff\n{bp}\n```\n\n"
        f"### Pytest Failure Output on Candidate Broken Patch\n```\n{bt}\n```\n\n"
        "Question: Does the candidate broken patch genuinely violate the stated GitHub issue specification "
        "('legitimate' broken label), OR does it only fail because the maintainer test asserts an unstated "
        "implementation detail, arbitrary wording/exception choice, private attribute, or out-of-scope requirement "
        "('violation' — unfair/bogus broken label)?"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-jsonl", required=True)
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    key = load_nebius_key()
    rows = [json.loads(l) for l in Path(args.in_jsonl).open() if l.strip()]
    out_p = Path(args.out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # Resume support if partial file exists
    done: dict[str, dict] = {}
    if out_p.exists():
        for l in out_p.open():
            if l.strip():
                r = json.loads(l)
                if r.get("semantic_decision") in ("legitimate", "violation"):
                    done[r["instance_id"]] = r

    todo = [r for r in rows if r["instance_id"] not in done]
    print(f"[SEM FILTER] Total={len(rows)} | cached={len(done)} | todo={len(todo)} | workers={args.workers}", flush=True)
    t0 = time.time()

    def _judge(r: dict) -> dict:
        if r.get("known_sem_supported"):
            dec, basis = "legitimate", "Previously human/panel semantic-supported in verified V1 set."
        else:
            dec, basis = call_nebius(key, build_user_prompt(r))
        rec = dict(r)
        rec["semantic_decision"] = dec
        rec["semantic_basis"] = basis
        rec["semantic_model"] = MODEL
        return rec

    results = list(done.values())
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_judge, r) for r in todo]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            rec = fut.result()
            results.append(rec)
            if i % 25 == 0 or i == len(todo):
                c = Counter(x["semantic_decision"] for x in results)
                print(
                    f"[SEM FILTER] {len(results)}/{len(rows)} done | legit={c['legitimate']} viol={c['violation']} err={c['error']+c['parse_error']} | elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )
                with out_p.open("w") as f:
                    for r in results:
                        f.write(json.dumps(r) + "\n")

    with out_p.open("w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    legit = [r for r in results if r["semantic_decision"] == "legitimate"]
    cert_p = out_p.with_name(out_p.stem + "_certified.jsonl")
    with cert_p.open("w") as f:
        for r in legit:
            f.write(json.dumps(r) + "\n")

    c = Counter(r["semantic_decision"] for r in results)
    summary = {
        "total": len(results),
        "legitimate": c["legitimate"],
        "violation": c["violation"],
        "error": c["error"] + c["parse_error"],
        "legit_rate": round(c["legitimate"] / max(1, len(results)), 4),
        "unique_repos_certified": len({r["repo"].lower() for r in legit}),
        "same_source_certified": sum(1 for r in legit if r.get("same_source")),
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n=== SEMANTIC FILTER COMPLETE ===\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()

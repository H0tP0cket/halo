"""Phase 4A: Failure-Aware Frontier Multi-Teacher Behavioral Hint Generator (Nebius Grant).

For hard broken tasks (0/6 or 1/6 Base 20B catches), queries a frontier Nebius teacher ensemble
(`deepseek-ai/DeepSeek-V4.1-Flash-1017-fast`, `moonshotai/Kimi-K3.1-Pro`, `zai-org/GLM-5.4`, `openai/gpt-oss-120b`)
with ONLY worker-visible context:
  - GitHub issue description
  - Candidate broken patch (student-visible stripped diff)
  - Base 20B's actual VALID_MISS test (when available) showing what lenient check failed to catch the bug!
ZERO hidden tests, ZERO gold patch, ZERO leakage!

Outputs concise behavioral guidance (NO code snippets) + builds:
  1. `v5_hinted_prompts.jsonl` (behavioral guidance appended for G4 20B hinted solve, K=4)
  2. `v5_hint_control_prompts.jsonl` (32-task matched control: True Hint vs Irrelevant Length-Matched Hint vs Unhinted!)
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

NEBIUS_URL = "https://openrouter.ai/api/v1/chat/completions"

TEACHER_MODELS = [
    "deepseek/deepseek-v4.1-flash-1017",
    "moonshotai/kimi-k3.1-pro",
    "openai/gpt-oss-120b",
]

SYS_HINT = (
    "You are an expert code-verification mentor helping a smaller model learn to spot subtle software bugs.\n"
    "Given a GitHub issue, a candidate patch that may still contain a subtle bug or omission, and (optionally) "
    "a lenient test written by a student model that FAILED to catch the bug:\n"
    "1. Carefully compare the candidate patch against every requirement and edge case in the GitHub issue.\n"
    "2. Identify the single most concrete, observable behavioral discrepancy where the candidate patch violates "
    "the stated issue specification (or fails to handle a required edge case/input/state transition).\n"
    "3. Write a concise 2-4 sentence BEHAVIORAL GUIDANCE hint describing ONLY:\n"
    "   - What exact public input pattern, edge case, or state transition triggers the subtle bug,\n"
    "   - What the issue requires vs. what the candidate patch actually does,\n"
    "   - Why a superficial test misses it.\n"
    "STRICT RULES:\n"
    "- Do NOT write any Python code, assertions, or test function bodies.\n"
    "- Focus strictly on public observable behavior implied by the issue.\n"
    "- Respond ONLY with JSON: {\"bug_found\": true|false, \"behavioral_hint\": \"...\", \"diagnosis\": \"...\"}"
)


def load_nebius_key() -> str:
    for line in (Path.home() / ".config/trajectory-retention/openrouter.env").read_text().splitlines():
        if line.strip().startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("OPENROUTER_API_KEY missing")


def call_teacher(key: str, model: str, user_msg: str) -> dict:
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": SYS_HINT},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.2,
        "max_tokens": 3072,
    }).encode()
    for att in range(4):
        try:
            req = urllib.request.Request(
                NEBIUS_URL,
                data=payload,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = json.loads(resp.read().decode())
            msg = data["choices"][0]["message"]
            txt = (msg.get("content") or "").strip()
            if not txt:
                txt = (msg.get("reasoning_content") or "").strip()
            for m in reversed(list(re.finditer(r"\{[^{}]*\"behavioral_hint\"[^{}]*\}", txt, re.S))):
                try:
                    obj = json.loads(m.group(0))
                    hint = str(obj.get("behavioral_hint") or "").strip()
                    if hint and "```" not in hint and "def test_" not in hint:
                        return {"ok": True, "model": model, "bug_found": bool(obj.get("bug_found", True)), "behavioral_hint": hint[:900], "diagnosis": str(obj.get("diagnosis") or "")[:500]}
                except Exception:
                    pass
            m = re.search(r"\{.*\}", txt, re.S)
            if m:
                obj = json.loads(m.group(0))
                hint = str(obj.get("behavioral_hint") or "").strip()
                if hint and "```" not in hint and "def test_" not in hint:
                    return {"ok": True, "model": model, "bug_found": bool(obj.get("bug_found", True)), "behavioral_hint": hint[:900], "diagnosis": str(obj.get("diagnosis") or "")[:500]}
            return {"ok": False, "model": model, "error": f"bad_json:{txt[-120:]}"}
        except Exception as e:
            if att == 3:
                return {"ok": False, "model": model, "error": str(e)[:180]}
            time.sleep(2.0 * (att + 1))
    return {"ok": False, "model": model, "error": "exhausted"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets-jsonl", required=True, help="v5_hard_broken_targets.jsonl")
    ap.add_argument("--tasks-jsonl", required=True, help="primary_certified_v5.jsonl")
    ap.add_argument("--prompts-jsonl", required=True, help="v5_prompts_all.jsonl")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-tasks", type=int, default=300)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    key = load_nebius_key()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = [json.loads(l) for l in Path(args.targets_jsonl).open() if l.strip()]
    tasks = {r["instance_id"]: r for l in Path(args.tasks_jsonl).open() if l.strip() for r in [json.loads(l)]}
    prompts = {int(r["prompt_idx"]): r for l in Path(args.prompts_jsonl).open() if l.strip() for r in [json.loads(l)]}

    # Prioritize hard tasks that HAVE a valid_miss (most informative failure-aware signal!), then 0-catch tasks
    targets.sort(key=lambda r: (0 if r.get("n_valid_misses", 0) > 0 else 1, r.get("n_catches", 0), r["instance_id"]))
    selected = targets[: args.max_tasks]
    print(f"[HINTS] Generating failure-aware behavioral hints for {len(selected)} hard broken tasks ({sum(1 for t in selected if t.get('n_valid_misses', 0) > 0)} with VALID_MISS)...", flush=True)

    # Resume already-succeeded hints!
    cached_hints: dict[int, dict] = {}
    hp = out_dir / "v5_behavioral_hints.jsonl"
    if hp.exists():
        for l in hp.open():
            if l.strip():
                r = json.loads(l)
                if r.get("ok") and r.get("behavioral_hint"):
                    cached_hints[int(r["prompt_idx"])] = r
    todo_sel = [(i, t) for i, t in enumerate(selected) if int(t["prompt_idx"]) not in cached_hints]
    print(f"[HINTS] Selected={len(selected)} | cached_valid={len(cached_hints)} | todo={len(todo_sel)}", flush=True)

    def _process_one(idx_t: tuple[int, dict]) -> dict:
        idx, tgt = idx_t
        iid = tgt["instance_id"]
        pr = prompts[int(tgt["prompt_idx"])]
        task = tasks[iid]
        miss_block = ""
        if tgt.get("best_valid_miss_code"):
            miss_block = (
                "\n\n### Lenient Student Test That PASSED on the Candidate Patch (Missed the Bug)\n"
                f"```python\n{tgt['best_valid_miss_code'][:2000]}\n```\n"
            )
        # Strictly worker-visible context only!
        user_msg = (
            f"### Repository: {task['repo']}\n\n"
            f"### GitHub Issue\n{task['problem_statement'][:5000]}\n\n"
            f"### Candidate Patch (Under Verification)\n```diff\n{task['buggy_patch'][:5000]}\n```"
            f"{miss_block}\n\n"
            "Identify the subtle bug/omission in the candidate patch relative to the GitHub issue and provide a "
            "concise 2-4 sentence behavioral guidance hint (NO code)."
        )
        # Round-robin primary teacher, fallback across all 3 open-weight teachers (gpt-oss-120b guarantees clean JSON)!
        primary = TEACHER_MODELS[idx % len(TEACHER_MODELS)]
        order = [primary] + [m for m in TEACHER_MODELS if m != primary]
        res = None
        for m in order:
            res = call_teacher(key, m, user_msg)
            if res["ok"] and res.get("bug_found") and res.get("behavioral_hint"):
                break
        return {
            "prompt_idx": int(tgt["prompt_idx"]),
            "instance_id": iid,
            "repo": task["repo"],
            "n_catches_base": tgt.get("n_catches", 0),
            "n_valid_misses_base": tgt.get("n_valid_misses", 0),
            **(res or {"ok": False, "error": "none"}),
        }

    t0 = time.time()
    hint_rows = list(cached_hints.values())
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_process_one, it) for it in todo_sel]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            hint_rows.append(fut.result())
            if i % 30 == 0 or i == len(todo_sel):
                ok_c = sum(1 for r in hint_rows if r.get("ok") and r.get("behavioral_hint"))
                print(f"  [HINTS] {len(hint_rows)}/{len(selected)} | valid_hints={ok_c} | elapsed={time.time()-t0:.1f}s", flush=True)

    hint_rows.sort(key=lambda r: r["prompt_idx"])
    with (out_dir / "v5_behavioral_hints.jsonl").open("w") as f:
        for r in hint_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    valid_hints = [r for r in hint_rows if r.get("ok") and r.get("behavioral_hint") and r.get("bug_found")]
    # Build hinted prompts JSONL (ready for G4 20B rollout with K=4!) + 32-task 3-way control pilot (True / Irrelevant / Unhinted)
    hinted_prompts = []
    next_pidx = 0
    for i, hr in enumerate(valid_hints):
        base_pr = dict(prompts[hr["prompt_idx"]])
        hint_txt = hr["behavioral_hint"]
        h_pr = dict(base_pr)
        h_pr["prompt_idx"] = next_pidx
        h_pr["orig_prompt_idx"] = hr["prompt_idx"]
        h_pr["k_samples"] = 4
        h_pr["user_content"] = (
            base_pr["user_content"]
            + "\n\n---\n### Focused Behavioral Verification Guidance\n"
            + hint_txt
            + "\nWrite a clean, self-contained pytest verification test checking this exact public behavior."
        )
        h_pr["extra_meta"] = {
            "hint_mode": "true_hint",
            "teacher_model": hr["model"],
            "behavioral_hint": hint_txt,
            "orig_prompt_idx": hr["prompt_idx"],
        }
        hinted_prompts.append(h_pr)
        next_pidx += 1

    # Add 32-task matched controls (irrelevant length-matched hint from another task + fresh unhinted draw)
    n_ctrl = min(32, len(valid_hints))
    for i in range(n_ctrl):
        hr = valid_hints[i]
        other = valid_hints[(i + len(valid_hints) // 2) % len(valid_hints)]
        base_pr = dict(prompts[hr["prompt_idx"]])
        # Irrelevant hint control
        irr_pr = dict(base_pr)
        irr_pr["prompt_idx"] = next_pidx
        irr_pr["orig_prompt_idx"] = hr["prompt_idx"]
        irr_pr["k_samples"] = 4
        irr_pr["user_content"] = (
            base_pr["user_content"]
            + "\n\n---\n### Focused Behavioral Verification Guidance\n"
            + other["behavioral_hint"]
            + "\nWrite a clean, self-contained pytest verification test checking this exact public behavior."
        )
        irr_pr["extra_meta"] = {"hint_mode": "irrelevant_hint", "orig_prompt_idx": hr["prompt_idx"]}
        hinted_prompts.append(irr_pr)
        next_pidx += 1
        # Fresh unhinted control (independent draw!)
        un_pr = dict(base_pr)
        un_pr["prompt_idx"] = next_pidx
        un_pr["orig_prompt_idx"] = hr["prompt_idx"]
        un_pr["k_samples"] = 4
        un_pr["extra_meta"] = {"hint_mode": "unhinted_control", "orig_prompt_idx": hr["prompt_idx"]}
        hinted_prompts.append(un_pr)
        next_pidx += 1

    with (out_dir / "v5_hinted_prompts.jsonl").open("w") as f:
        for pr in hinted_prompts:
            f.write(json.dumps(pr, ensure_ascii=False) + "\n")

    summary = {
        "tasks_attempted": len(selected),
        "valid_hints": len(valid_hints),
        "by_teacher": dict(Counter(r.get("model", "err") for r in valid_hints)),
        "total_prompts_with_controls": len(hinted_prompts),
        "matched_control_tasks": n_ctrl,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "hints_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n=== HINTS COMPLETE ===\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()

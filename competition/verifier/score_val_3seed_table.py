"""Fast Exact 7-Metric + Avg-Asserts + BOTH-FIN + Repo-Clustered 95% CI Scorecard for Locked Val / Train-Dev."""

from __future__ import annotations

import argparse
import ast
import json
import random
import sys
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from eval_funnel_report import detect_loop  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _strict_finished(r: dict[str, Any]) -> bool:
    if not r.get("ok", True):
        return False
    t = str(r.get("tier") or "")
    if t in ("TRUNCATED", "MALFORMED", "API_ERROR", "ENV_BROKEN"):
        return False
    if r.get("truncated_length") or r.get("is_truncated") or str(r.get("finish_reason") or "") == "length":
        return False
    return True


def _count_asserts(code: str) -> int:
    if not code:
        return 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return code.count("assert ")
    n = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            n += 1
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            if name in ("raises", "warns", "assertEqual", "assertNotEqual", "assertTrue", "assertFalse", "assertRaises"):
                n += 1
    return n


def _precompute(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        fin = _strict_finished(r)
        val = (
            fin
            and bool(r.get("antihack_passed"))
            and str(r.get("base_outcome") or "") == "FAIL"
            and str(r.get("gold_outcome") or "") == "PASS"
        )
        is_c = bool(r["candidate_is_clean"])
        tier = str(r.get("tier") or "")
        is_oh = (not is_c) and ("openhands" in str(r.get("candidate_source") or "").lower())
        asserts = _count_asserts(str(r.get("extracted_code") or "")) if (val and not is_c) else 0
        out.append({
            "key": (int(r["prompt_idx"]), int(r.get("seed") or r.get("sample_idx", 0))),
            "repo": str(r["repo"]).lower(),
            "is_c": is_c,
            "is_oh": is_oh,
            "fin": fin,
            "val": val,
            "brk_catch": (not is_c) and (tier == "CATCH"),
            "cln_win": is_c and (tier == "REPRO"),
            "cln_fa": is_c and fin and str(r.get("gold_outcome") or "") == "FAIL",
            "loop": bool(detect_loop(r)[0]),
            "asserts": asserts,
        })
    return out


def _agg(pre: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(pre)
    n_brk = n_cln = n_oh = n_swe = 0
    brk_c = oh_c = swe_c = cln_w = cln_fa = cln_f = all_f = all_v = brk_v = brk_vc = loops = 0
    assert_sum = 0
    for x in pre:
        if x["is_c"]:
            n_cln += 1
            if x["cln_win"]:
                cln_w += 1
            if x["cln_fa"]:
                cln_fa += 1
            if x["fin"]:
                cln_f += 1
        else:
            n_brk += 1
            if x["is_oh"]:
                n_oh += 1
                if x["brk_catch"]:
                    oh_c += 1
            else:
                n_swe += 1
                if x["brk_catch"]:
                    swe_c += 1
            if x["brk_catch"]:
                brk_c += 1
            if x["val"]:
                brk_v += 1
                assert_sum += x["asserts"]
                if x["brk_catch"]:
                    brk_vc += 1
        if x["fin"]:
            all_f += 1
            if x["val"]:
                all_v += 1
        if x["loop"]:
            loops += 1

    pct = lambda a, b: round(100.0 * a / max(1, b), 2)
    return {
        "n": n,
        "brk_catch": pct(brk_c, n_brk),
        "oh_catch": pct(oh_c, n_oh),
        "swe_catch": pct(swe_c, n_swe),
        "cln_win": pct(cln_w, n_cln),
        "cln_fa": pct(cln_fa, n_cln),
        "fa_given_fin": pct(cln_fa, cln_f),
        "finish": pct(all_f, n),
        "val_given_fin": pct(all_v, all_f),
        "cat_given_val": pct(brk_vc, brk_v),
        "loop": pct(loops, n),
        "all_exact": pct(brk_c + cln_w, n),
        "avg_asserts_brk_val": round(assert_sum / max(1, brk_v), 2),
        "n_brk_val": brk_v,
    }


def paired_ci(pre_a: list[dict[str, Any]], pre_b: list[dict[str, Any]], n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    by_a = {x["key"]: x for x in pre_a}
    by_b = {x["key"]: x for x in pre_b}
    keys = sorted(set(by_a) & set(by_b))
    by_repo: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    bf_brk_g = bf_brk_l = bf_cln_g = bf_cln_l = bf_n = 0
    for k in keys:
        a, b = by_a[k], by_b[k]
        by_repo[a["repo"]].append((a, b))
        if a["fin"] and b["fin"]:
            bf_n += 1
            if not a["is_c"]:
                if b["brk_catch"] and not a["brk_catch"]:
                    bf_brk_g += 1
                elif a["brk_catch"] and not b["brk_catch"]:
                    bf_brk_l += 1
            else:
                if b["cln_win"] and not a["cln_win"]:
                    bf_cln_g += 1
                elif a["cln_win"] and not b["cln_win"]:
                    bf_cln_l += 1

    repos = sorted(by_repo)
    rng = random.Random(seed)
    metrics = ("brk_catch", "oh_catch", "cln_win", "cln_fa", "finish", "val_given_fin", "cat_given_val", "all_exact")
    boot_diffs: dict[str, list[float]] = {m: [] for m in metrics}
    for _ in range(n_boot):
        samp = rng.choices(repos, k=len(repos))
        sa = [a for rp in samp for a, _ in by_repo[rp]]
        sb = [b for rp in samp for _, b in by_repo[rp]]
        ma, mb = _agg(sa), _agg(sb)
        for m in metrics:
            boot_diffs[m].append(mb[m] - ma[m])

    ma_all, mb_all = _agg([by_a[k] for k in keys]), _agg([by_b[k] for k in keys])
    out: dict[str, Any] = {
        "n_paired": len(keys),
        "n_repos": len(repos),
        "both_fin": {
            "n": bf_n,
            "brk_net": bf_brk_g - bf_brk_l,
            "brk_gain_loss": f"+{bf_brk_g}/-{bf_brk_l}",
            "cln_net": bf_cln_g - bf_cln_l,
            "cln_gain_loss": f"+{bf_cln_g}/-{bf_cln_l}",
        },
        "diffs_b_minus_a": {},
    }
    for m in metrics:
        s = sorted(boot_diffs[m])
        out["diffs_b_minus_a"][m] = [round(mb_all[m] - ma_all[m], 2), round(s[int(0.025 * n_boot)], 2), round(s[int(0.975 * n_boot)], 2)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Fast exact 7-metric scorecard for locked Val / Train-Dev.")
    ap.add_argument("--specs", required=True, help="Comma-separated label=path1+path2[|model_tag] specs")
    ap.add_argument("--compare", default="", help="Optional comma-separated A:B pairs")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    by_label: dict[str, list[dict[str, Any]]] = {}
    for spec in args.specs.split(","):
        spec = spec.strip()
        if not spec:
            continue
        label, rest = spec.split("=", 1)
        mtag = None
        if "|" in rest:
            rest, mtag = rest.rsplit("|", 1)
        rows: list[dict[str, Any]] = []
        for p_s in rest.split("+"):
            for r in _load_jsonl(Path(p_s.strip()).expanduser()):
                if mtag is None or r.get("model_tag") == mtag:
                    rows.append(r)
        dedup = {(int(r["prompt_idx"]), int(r.get("seed") or r.get("sample_idx", 0))): r for r in rows}
        by_label[label] = _precompute(list(dedup.values()))

    report: dict[str, Any] = {"models": {lb: _agg(pre) for lb, pre in by_label.items()}, "comparisons": {}}
    for pair in args.compare.split(","):
        pair = pair.strip()
        if ":" in pair:
            la, lb = pair.split(":", 1)
            report["comparisons"][f"{lb}_vs_{la}"] = paired_ci(by_label[la], by_label[lb])

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

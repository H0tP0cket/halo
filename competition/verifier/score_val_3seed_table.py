"""Fast Exact 7-Metric + Avg-Asserts + BOTH-FIN + Repo-Clustered 95% CI Scorecard for Locked Val / Train-Dev."""

from __future__ import annotations

import argparse
import ast
import hashlib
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


def _load_spec(spec: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    paths, _, tag = spec.partition("|")
    rows = []
    files = []
    for filename in paths.split("+"):
        path = Path(filename.strip()).expanduser()
        digest = hashlib.sha256()
        start = len(rows)
        with path.open("rb") as stream:
            for line in stream:
                digest.update(line)
                if line.strip():
                    row = json.loads(line)
                    if not tag or row.get("model_tag") == tag:
                        rows.append(row)
        if len(rows) == start:
            raise ValueError(f"No grades for model tag {tag!r} in {path}")
        files.append({"path": str(path), "sha256": digest.hexdigest(), "rows": len(rows) - start})
    if len({r.get("model_tag") for r in rows}) != 1:
        raise ValueError("Multiple model tags in one scorecard label. Select one with |model_tag.")
    models = {}
    for r in rows:
        seed, model = int(r["seed"]), r["model"]
        if not model or models.setdefault(seed, model) != model:
            raise ValueError(f"Missing or conflicting model IDs within seed {seed}")
    if len(set(models.values())) > 1:
        warnings.warn(f"Model IDs vary by seed. Verify checkpoint parity before comparing: {models}", stacklevel=2)
    return rows, {"files": files, "model_tag": rows[0].get("model_tag"), "model_by_seed": models}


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
            "key": (int(r["prompt_idx"]), int(r["seed"])),
            "identity": {
                field: r[field]
                for field in (
                    "instance_id", "repo", "candidate_is_clean", "candidate_source",
                    "candidate_patch_sha256", "pack_sha256", "arm", "grader_mode",
                )
            },
            "prompt_token_ids_sha256": r.get("prompt_token_ids_sha256"),
            "sampling_seed": r.get("sampling_seed"),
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


def _index(pre: list[dict[str, Any]]) -> dict[tuple[int, int], dict[str, Any]]:
    """Require one clean and one broken prompt per issue, each scored exactly once per seed."""
    if not pre:
        raise ValueError("Empty scorecard input")
    by_key = {}
    identity_by_prompt = {}
    token_hashes = {}
    prompt_by_side = {}
    seeds = set()
    for row in pre:
        prompt, seed = row["key"]
        if (prompt, seed) in by_key:
            raise ValueError(f"Duplicate scorecard key prompt_idx={prompt}, seed={seed}")
        by_key[prompt, seed] = row
        seeds.add(seed)
        identity = row["identity"]
        if not isinstance(identity["candidate_is_clean"], bool) or any(
            not value for field, value in identity.items() if field != "candidate_is_clean"
        ):
            raise ValueError(f"Incomplete provenance for prompt {prompt}")
        if identity_by_prompt.setdefault(prompt, identity) != identity:
            raise ValueError(f"Prompt {prompt} changed identity across seeds")
        token_hash = row["prompt_token_ids_sha256"]
        if token_hash and token_hashes.setdefault(prompt, token_hash) != token_hash:
            raise ValueError(f"Rendered prompt {prompt} changed across seeds")
        side = (identity["instance_id"], row["is_c"])
        if prompt_by_side.setdefault(side, prompt) != prompt:
            raise ValueError(f"Duplicate prompt for issue and side {side}")
    for issue, clean in prompt_by_side:
        if (issue, not clean) not in prompt_by_side:
            raise ValueError(f"Missing paired candidate for {issue}")
    for prompt in identity_by_prompt:
        for seed in seeds:
            if (prompt, seed) not in by_key:
                raise ValueError(f"Missing scorecard key prompt_idx={prompt}, seed={seed}")
    return by_key


def paired_ci(
    pre_a: list[dict[str, Any]], pre_b: list[dict[str, Any]], n_boot: int = 2000, seed: int = 42,
    *, allow_seed_subset: bool = False,
) -> dict[str, Any]:
    by_a, by_b = _index(pre_a), _index(pre_b)
    seeds_a, seeds_b = {s for _, s in by_a}, {s for _, s in by_b}
    shared = seeds_a & seeds_b
    if seeds_a != seeds_b:
        if not allow_seed_subset or not (seeds_a <= seeds_b or seeds_b <= seeds_a):
            raise ValueError(f"Different seed sets: {sorted(seeds_a)} vs {sorted(seeds_b)}. "
                             "Use --allow-seed-subset only for a planned subset.")
        warnings.warn(f"Paired comparison restricted to seeds {sorted(shared)}", stacklevel=2)
    keys_a = {k for k in by_a if k[1] in shared}
    keys_b = {k for k in by_b if k[1] in shared}
    if keys_a != keys_b:
        raise ValueError(f"Mismatched paired keys, first differing key {min(keys_a ^ keys_b)}")
    keys = sorted(keys_a)
    by_repo: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    bf_brk_g = bf_brk_l = bf_cln_g = bf_cln_l = bf_n = 0
    for k in keys:
        a, b = by_a[k], by_b[k]
        if a["identity"] != b["identity"]:
            fields = [f for f, value in a["identity"].items() if b["identity"][f] != value]
            raise ValueError(f"Different prompt provenance at key {k}: {fields}")
        for field in ("prompt_token_ids_sha256", "sampling_seed"):
            if a[field] is not None and b[field] is not None and a[field] != b[field]:
                raise ValueError(f"Different {field} at key {k}")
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
    metrics = (
        "brk_catch", "oh_catch", "swe_catch", "cln_win", "cln_fa", "fa_given_fin",
        "finish", "val_given_fin", "cat_given_val", "loop", "all_exact",
    )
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
        "paired_seeds": sorted(shared),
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
        out["diffs_b_minus_a"][m] = [
            round(mb_all[m] - ma_all[m], 2),
            round(s[int(0.025 * n_boot)], 2) if s else None,
            round(s[int(0.975 * n_boot)], 2) if s else None,
        ]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Fast exact 7-metric scorecard for locked Val / Train-Dev.")
    ap.add_argument("--specs", required=True, help="Comma-separated label=path1+path2[|model_tag] specs")
    ap.add_argument("--compare", default="", help="Optional comma-separated A:B pairs")
    ap.add_argument("--allow-seed-subset", action="store_true", help="Pair a planned subset of complete seeds.")
    ap.add_argument("--expected-prompts", type=int, help="Require this many prompts per seed in every model.")
    ap.add_argument("--expected-seeds", type=int, nargs="+", help="Require exactly these seeds in every model.")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    by_label: dict[str, list[dict[str, Any]]] = {}
    provenance = {}
    for spec in args.specs.split(","):
        spec = spec.strip()
        if not spec:
            continue
        label, rest = spec.split("=", 1)
        if not label or label in by_label:
            raise ValueError(f"Empty or duplicate model label {label!r}")
        rows, provenance[label] = _load_spec(rest)
        pre = _precompute(rows)
        keys = _index(pre)
        seeds = {s for _, s in keys}
        if args.expected_seeds and seeds != set(args.expected_seeds):
            raise ValueError(f"{label}: expected seeds {args.expected_seeds}, got {sorted(seeds)}")
        n_prompts = len({p for p, _ in keys})
        if args.expected_prompts is not None and n_prompts != args.expected_prompts:
            raise ValueError(f"{label}: expected {args.expected_prompts} prompts per seed, got {n_prompts}")
        by_label[label] = pre

    if not by_label:
        raise ValueError("Provide at least one model spec")
    report: dict[str, Any] = {"models": {lb: _agg(pre) for lb, pre in by_label.items()}, "comparisons": {}, "inputs": provenance}
    for pair in args.compare.split(","):
        pair = pair.strip()
        if pair:
            la, lb = pair.split(":", 1)
            report["comparisons"][f"{lb}_vs_{la}"] = paired_ci(
                by_label[la], by_label[lb], allow_seed_subset=args.allow_seed_subset
            )

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

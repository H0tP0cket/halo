"""Build a fixed repository manifest before sampling. Never overwrite an existing plan.

Supply complete candidate JSONLs oldest first, one protected repository per
line, and unsplit legacy parent datasets (all using the same legacy settings).
"""

import argparse
import json
from pathlib import Path

if __package__:
    from .audit_split_lineage import _split
    from .fixed_split import build_manifest
else:
    from audit_split_lineage import _split
    from fixed_split import build_manifest


def _rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", type=Path, action="append", required=True)
    parser.add_argument("--ancestor", type=Path, action="append", default=[])
    parser.add_argument("--protected", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-frac", type=float, default=0.05)
    parser.add_argument("--legacy-seed", type=int, default=42)
    parser.add_argument("--legacy-eval-frac", type=float, default=0.05)
    args = parser.parse_args()
    prior_fit, prior_holdout = set(), set()
    for path in args.ancestor:
        train, holdout = _split(path, args.legacy_seed, args.legacy_eval_frac)
        if not train:
            parser.error(f"No training rows from {path}")
        for inputs, output in ((train, prior_fit), (holdout, prior_holdout)):
            output.update((row["repo"], row["issue"].lower()) for row in inputs)
    manifest = build_manifest(
        [_rows(p) for p in args.population],
        args.protected.read_text(encoding="utf-8").splitlines(),
        prior_fit,
        prior_holdout,
        seed=args.seed,
        eval_frac=args.eval_frac,
    )
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(manifest, out, sort_keys=True, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()

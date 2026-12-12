"""Check the current internal holdout against earlier training splits.

Pass the original unsplit JSONLs. All stages must share the seed and eval fraction.
This checks split membership, not which rows a partial run consumed.
"""

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

if __package__:
    from .hf_train_halo import _repo_disjoint_split
else:
    from hf_train_halo import _repo_disjoint_split


def _split(path: Path, seed: int, eval_frac: float):
    rows = []
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number} expected a JSON object")
            repo = row.get("repo")
            issue = row.get("task_id") or row.get("instance_id")
            if not isinstance(repo, str) or not repo.strip():
                raise ValueError(f"{path}:{number} expected a nonempty repo")
            if not isinstance(issue, str) or not issue.strip():
                raise ValueError(f"{path}:{number} expected a task_id or instance_id")
            rows.append({"repo": repo.strip().lower(), "issue": issue.strip()})
    if not rows:
        raise ValueError(f"{path} contains no rows")
    with redirect_stdout(sys.stderr):
        return _repo_disjoint_split(rows, seed=seed, eval_frac=eval_frac)


def audit(current: Path, ancestors: list[Path], seed: int, eval_frac: float) -> dict:
    if not 0 < eval_frac < 1:
        raise ValueError("--eval-frac must be between 0 and 1")
    train, holdout = _split(current, seed, eval_frac)
    if not holdout or not train:
        raise ValueError(f"{current} needs both training and internal holdout rows")
    repos, issues = set(), set()
    for path in ancestors:
        fit, _ = _split(path, seed, eval_frac)
        if not fit:
            raise ValueError(f"{path} has no training rows")
        repos.update(row["repo"] for row in fit)
        issues.update(row["issue"] for row in fit)

    holdout_repos = {row["repo"] for row in holdout}
    holdout_issues = {row["issue"] for row in holdout}
    return {
        "holdout_rows": len(holdout),
        "holdout_repos": len(holdout_repos),
        "holdout_issues": len(holdout_issues),
        "overlap_rows": sum(row["repo"] in repos or row["issue"] in issues for row in holdout),
        "repo_overlap_rows": sum(row["repo"] in repos for row in holdout),
        "issue_overlap_rows": sum(row["issue"] in issues for row in holdout),
        "overlap_repos": sorted(holdout_repos & repos),
        "overlap_issues": sorted(holdout_issues & issues),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--ancestor", type=Path, action="append", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-frac", type=float, default=0.05)
    args = parser.parse_args(argv)
    try:
        report = audit(args.current, args.ancestor, args.seed, args.eval_frac)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return int(report["overlap_rows"] > 0)


if __name__ == "__main__":
    sys.exit(main())

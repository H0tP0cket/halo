"""Flag missing or unapproved task license metadata before publishing verifier data.

Use --tasks for each source manifest and --dataset for every dataset to be
published, including parent runs. Without --dataset, audit all source tasks.
Exit 1 means review is required, 2 means invalid inputs. This offline check
uses the project's recorded is_osi field, not an independent legal assessment.
"""

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path


def _rows(path: Path) -> Iterator[dict]:
    count = 0
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number} expected a JSON object")
            count += 1
            yield row
    if not count:
        raise ValueError(f"Empty input {path}")


def _identity(row: dict) -> tuple[str, str]:
    issue = row.get("instance_id") or row.get("task_id")
    repo = row.get("repo")
    if not isinstance(issue, str) or not issue.strip() or (row.get("task_id") and row["task_id"] != issue):
        raise ValueError("Missing or inconsistent issue ID")
    if not isinstance(repo, str) or not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise ValueError(f"Invalid repository for {issue}")
    return issue, repo.lower()


def audit(manifests: list[Path], datasets: list[Path]) -> dict:
    tasks = {}
    for path in manifests:
        for row in _rows(path):
            issue, repo = _identity(row)
            if issue in tasks:
                raise ValueError(f"Duplicate source task {issue}")
            commit = row.get("base_commit")
            if not isinstance(commit, str) or not re.fullmatch("[0-9a-f]{40}", commit):
                raise ValueError(f"Invalid base_commit for {issue}")
            name = row.get("license_name")
            name = name.strip() if isinstance(name, str) else ""
            tasks[issue] = (repo, commit, name, row.get("is_osi") is True)

    selected = Counter()
    for path in datasets:
        for row in _rows(path):
            issue, repo = _identity(row)
            if issue not in tasks:
                raise ValueError(f"Missing source task {issue}")
            expected, commit, _, _ = tasks[issue]
            if repo != expected or row.get("base_commit", commit) != commit:
                raise ValueError(f"Source mismatch for {issue}")
            selected[issue] += 1
    if not datasets:
        selected.update(tasks.keys())

    flags = []
    for issue in sorted(selected):
        repo, commit, name, accepted = tasks[issue]
        missing = name.casefold() in {"", "unknown", "other", "none", "noassertion", "n/a"}
        if missing or not accepted:
            flags.append(
                {
                    "instance_id": issue,
                    "repo": repo,
                    "base_commit": commit,
                    "license_name": name,
                    "reason": "unknown" if missing else "review_project_filter",
                    "rows": selected[issue],
                    "source": f"https://github.com/{repo}/tree/{commit}",
                }
            )
    return {"rows": sum(selected.values()), "tasks": len(selected), "review_tasks": len(flags), "flags": flags}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, action="append", required=True)
    parser.add_argument("--dataset", type=Path, action="append", default=[])
    args = parser.parse_args(argv)
    try:
        report = audit(args.tasks, args.dataset)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return int(bool(report["flags"]))


if __name__ == "__main__":
    sys.exit(main())

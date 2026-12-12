"""Freeze the internal split by repository before selecting training groups.

Build once from the complete candidate populations. Reuse the same manifest
for descendants. A new seed only changes training row order.
"""

import hashlib
import json
import random
from pathlib import Path


def _identity(row: dict) -> tuple[str, str]:
    repo = row.get("repo")
    issue = row.get("task_id") or row.get("instance_id")
    if not isinstance(repo, str) or not repo.strip() or not isinstance(issue, str) or not issue.strip():
        raise ValueError("Expected nonempty repo and task_id or instance_id")
    return repo.strip().lower(), issue.strip().lower()


def _digest(manifest: dict) -> str:
    payload = {k: v for k, v in manifest.items() if k != "sha256"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _validate(manifest: dict) -> None:
    if manifest.get("version") != 1 or manifest.get("sha256") != _digest(manifest):
        raise ValueError("Invalid fixed split version or checksum")
    train, held, banned, prior = (
        set(manifest[k]) for k in ("train_repos", "eval_repos", "protected_repos", "ancestor_fit_repos")
    )
    if not train or not held or not banned:
        raise ValueError("Need nonempty train, eval and protected repository lists")
    if (train | held | prior) & banned or held & (train | prior):
        raise ValueError("Overlapping repository assignments in fixed split")
    if set(manifest["issue_repos"].values()) != train | held:
        raise ValueError("Issue membership disagrees with fixed repository split")


def load_manifest(path: Path | str) -> dict:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    _validate(manifest)
    return manifest


def apply_manifest(rows: list[dict], manifest: dict, *, seed: int = 42) -> tuple[list[dict], list[dict]]:
    _validate(manifest)
    held = set(manifest["eval_repos"])
    train_rows, eval_rows = [], []
    for row in rows:
        repo, issue = _identity(row)
        if manifest["issue_repos"].get(issue) != repo:
            raise ValueError(f"Outside frozen population or mismatched repo for {issue} in {repo}")
        (eval_rows if repo in held else train_rows).append(row)
    if not train_rows or not eval_rows:
        raise ValueError("Need both train and fixed holdout rows after selection")
    random.Random(seed).shuffle(train_rows)
    return train_rows, eval_rows


def build_manifest(populations, protected, prior_fit, prior_holdout, *, seed=42, eval_frac=0.05) -> dict:
    """Stratify by first candidate population, keeping previously unseen holdouts reserved."""
    if not 0 < eval_frac < 1:
        raise ValueError("Expected 0 < eval_frac < 1")
    banned = {r.strip().lower() for r in protected}
    if "" in banned:
        raise ValueError("Empty protected repository name")
    prior = {r.strip().lower() for r, _ in prior_fit}
    known = {}
    for rows in (prior_fit, prior_holdout):
        for repo, issue in rows:
            repo, issue = repo.strip().lower(), issue.strip().lower()
            if known.setdefault(issue, repo) != repo:
                raise ValueError(f"Conflicting repository for {issue}")
    reserved = {r.strip().lower() for r, _ in prior_holdout} - prior
    held, seen, mapping = set(), set(), {}
    rng = random.Random(seed)
    for population in populations:
        cohort = set()
        for row in population:
            repo, issue = _identity(row)
            if known.setdefault(issue, repo) != repo:
                raise ValueError(f"Conflicting repository for {issue}")
            if repo not in banned:
                cohort.add(repo)
                mapping[issue] = repo
        cohort -= seen
        seen.update(cohort)
        held.update(cohort & reserved)
        candidates = sorted(cohort - prior - held)
        rng.shuffle(candidates)
        target = round(len(cohort) * eval_frac)
        held.update(candidates[: max(0, target - len(cohort & held))])
    manifest = {
        "version": 1,
        "seed": seed,
        "eval_frac": eval_frac,
        "train_repos": sorted(seen - held),
        "eval_repos": sorted(held),
        "protected_repos": sorted(banned),
        "ancestor_fit_repos": sorted(prior),
        "issue_repos": mapping,
    }
    manifest["sha256"] = _digest(manifest)
    _validate(manifest)
    return manifest

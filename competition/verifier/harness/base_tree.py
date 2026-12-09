"""Materializes a task's repository at its base commit, from GitHub or from a saved snapshot archive."""

from __future__ import annotations

import shutil
import subprocess
import tarfile
from pathlib import Path


def fetch_base_tree(repo: str, base_commit: str, dest: Path) -> bool:
    """Shallow-fetch `repo` at `base_commit` from GitHub into the new directory `dest`, without git metadata.

    Returns False when GitHub does not serve the commit.
    """
    dest.mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=dest, check=True, timeout=15)
    subprocess.run(["git", "remote", "add", "origin", f"https://github.com/{repo}.git"], cwd=dest, check=True, timeout=15)
    fetched = subprocess.run(
        ["git", "fetch", "--depth=1", "-q", "origin", base_commit], cwd=dest, capture_output=True, text=True, timeout=35
    )
    if fetched.returncode != 0:
        return False
    subprocess.run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=dest, check=True, timeout=15)
    shutil.rmtree(dest / ".git", ignore_errors=True)
    return True


def extract_base_tree(snapshot: Path, dest: Path) -> None:
    """Unpack a saved base-commit snapshot archive into the new directory `dest`."""
    dest.mkdir(parents=True)
    with tarfile.open(snapshot, "r:gz") as archive:
        archive.extractall(dest, filter="data")


def apply_patch(patch: str, workdir: Path) -> bool:
    """Apply a unified diff to `workdir` with `git apply`; False when it does not apply."""
    done = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", "-"], input=patch, cwd=workdir, capture_output=True, text=True, timeout=15
    )
    return done.returncode == 0

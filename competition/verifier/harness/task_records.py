"""Reads and extends the agent patches a task record holds: one good and one broken primary, plus extras."""

from __future__ import annotations

from typing import Any

PATCH_KINDS = ("clean", "buggy")
_EXTRA_FIELD = {"clean": "extra_clean_patches", "buggy": "extra_buggy_patches"}
_PRIMARY_FIELD = {"clean": "clean_patch", "buggy": "buggy_patch"}
_PATCH_ENTRY_FIELDS = ("source", "model", "pair_group", "patch", "patch_sha256")


def held_patches(task: dict[str, Any]) -> list[tuple[str, dict[str, Any], bool]]:
    """Return (kind, patch entry, is_primary) for every agent patch of the task: primaries first, good before broken."""
    held = [(kind, task[_PRIMARY_FIELD[kind]], True) for kind in PATCH_KINDS if task.get(_PRIMARY_FIELD[kind])]
    for kind in ("buggy", "clean"):
        held += [(kind, entry, False) for entry in task.get(_EXTRA_FIELD[kind]) or []]
    return held


def with_verified_extras(
    task: dict[str, Any], checked: list[dict[str, Any]], expected_verdict: dict[str, str], *, max_broken: int
) -> dict[str, Any]:
    """Return a copy of the task holding the checked candidates whose verdict matches their kind.

    At most `max_broken` broken patches are added, and never more good patches than broken ones.
    """
    verified = {
        kind: [c for c in checked if c["kind"] == kind and c["verdict"] == expected_verdict[kind]] for kind in PATCH_KINDS
    }
    broken = verified["buggy"][:max_broken]
    added = {"buggy": broken, "clean": verified["clean"][: len(broken)]}
    out = dict(task)
    for kind in PATCH_KINDS:
        entries = [{field: c[field] for field in _PATCH_ENTRY_FIELDS} for c in added[kind]]
        out[_EXTRA_FIELD[kind]] = list(task.get(_EXTRA_FIELD[kind]) or []) + entries
    return out

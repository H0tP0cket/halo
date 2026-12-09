"""Unified diff utilities: test/junk/root-scratch stripping, exact hunk-line symbol extraction, leak checks."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

_TEST_DIR_PARTS = {
    "test",
    "tests",
    "testing",
    "__tests__",
    "unit_tests",
    "integration_tests",
    "test_suite",
}
_TEST_FILENAMES = {
    "conftest.py",
    "pytest.ini",
    "tox.ini",
    "tests.py",
    "test.py",
}
_AGENT_DOT_DIRS = {
    ".openhands",
    ".aider",
    ".claude",
    ".cursor",
    ".codex",
    ".sweagent",
    ".tmp",
}
_AGENT_JUNK_NAMES = {
    "issue.md",
    "problem.md",
    "notes.md",
    "todo.md",
    "solution.md",
    "analysis.md",
    "summary.md",
    "tasks.md",
}

_DIFF_GIT_RE = re.compile(r"^diff --git a/(.+?) b/(.+?)\s*$")
_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")
_INDEX_LINE_RE = re.compile(r"^index [0-9a-f]+\.\.[0-9a-f]+(?: \d+)?\s*$")
_TEST_BODY_RE = re.compile(r"^\+\s*(?:async\s+)?def\s+test_[A-Za-z0-9_]*\s*\(|^\+\s*import\s+pytest\b|^\+\s*class\s+Test[A-Za-z0-9_]*\b", re.M)


@dataclass(frozen=True)
class FileDiff:
    old_path: str
    new_path: str
    raw_text: str
    is_test: bool
    is_binary: bool = False
    is_junk: bool = False
    is_new_file: bool = False

    @property
    def canonical_path(self) -> str:
        if self.new_path and self.new_path != "/dev/null":
            return self.new_path
        return self.old_path


def normalize_rel_path(path: str) -> str:
    p = path.strip()
    if p.startswith("a/") or p.startswith("b/"):
        p = p[2:]
    while p.startswith("./"):
        p = p[2:]
    return p


def is_test_path(path: str, *, is_new_file: bool = False) -> bool:
    """Return True if a repo-relative path is a test file, test config, or new root-level scratch script."""
    norm = normalize_rel_path(path).lower()
    if not norm or norm == "/dev/null":
        return False
    pp = PurePosixPath(norm)
    parts = [p.lower() for p in pp.parts]
    name = pp.name.lower()

    if name in _TEST_FILENAMES:
        return True
    if name.startswith("test_") and name.endswith(".py"):
        return True
    if name.endswith("_test.py") or name.endswith("_tests.py"):
        return True
    if any(part in _TEST_DIR_PARTS for part in parts[:-1]):
        return True
    # Structural rule: strip ALL newly-created root-level `.py` files from agent patches
    # (prevents scratch/validation/debug scripts like simple_validation.py, fixture_simulation.py,
    # investigate_grouping.py, rgb256.py without whack-a-mole filename lists!)
    if is_new_file and len(parts) == 1 and name.endswith(".py"):
        return True
    return False


def is_agent_junk_path(path: str, *, is_new_file: bool = False) -> bool:
    """Return True for binary artifacts, .pyc files, dot-dir agent logs (e.g. .openhands/TASKS.md), or root notes."""
    norm = normalize_rel_path(path).lower()
    if not norm or norm == "/dev/null":
        return False
    pp = PurePosixPath(norm)
    parts = [p.lower() for p in pp.parts]
    name = pp.name.lower()

    if "__pycache__" in parts or any(p.endswith(".egg-info") for p in parts) or name.endswith((".pyc", ".pyo", ".so", ".pyd")):
        return True
    if any(p in _AGENT_DOT_DIRS for p in parts[:-1]):
        return True
    if is_new_file and len(parts) >= 2 and parts[0].startswith("."):
        return True
    if name in _AGENT_JUNK_NAMES:
        return True
    if is_new_file and len(parts) == 1 and name.endswith((".md", ".txt", ".log", ".sh", ".json", ".yaml", ".yml", ".bmp", ".gif", ".png", ".jpg", ".jpeg")):
        return True
    return False


def ensure_trailing_newline(text: str) -> str:
    if not text:
        return ""
    return text if text.endswith("\n") else text + "\n"


def parse_unified_diff(diff_text: str) -> list[FileDiff]:
    """Split a unified diff (with or without 'diff --git' headers) into per-file blocks."""
    if not diff_text or not diff_text.strip():
        return []

    diff_text = ensure_trailing_newline(diff_text)
    lines = diff_text.splitlines(keepends=True)
    blocks: list[list[str]] = []
    cur: list[str] = []

    has_diff_git = any(line.startswith("diff --git ") for line in lines)
    if has_diff_git:
        for line in lines:
            if line.startswith("diff --git "):
                if cur:
                    blocks.append(cur)
                cur = [line]
            else:
                if cur:
                    cur.append(line)
        if cur:
            blocks.append(cur)
    else:
        for i, line in enumerate(lines):
            if line.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
                if cur:
                    blocks.append(cur)
                cur = [line]
            else:
                if cur or line.strip():
                    cur.append(line)
        if cur:
            blocks.append(cur)

    parsed: list[FileDiff] = []
    for blk in blocks:
        old_p = ""
        new_p = ""
        for line in blk[:12]:
            m = _DIFF_GIT_RE.match(line)
            if m:
                old_p = normalize_rel_path(m.group(1))
                new_p = normalize_rel_path(m.group(2))
                break
        for line in blk[:12]:
            if line.startswith("--- "):
                cand = line[4:].strip().split("\t", 1)[0]
                if cand != "/dev/null":
                    old_p = normalize_rel_path(cand)
            elif line.startswith("+++ "):
                cand = line[4:].strip().split("\t", 1)[0]
                if cand != "/dev/null":
                    new_p = normalize_rel_path(cand)
        if not old_p and not new_p:
            continue

        raw_blk = ensure_trailing_newline("".join(blk))
        is_new_file = any(
            line.startswith("new file mode") or line.strip() == "--- /dev/null"
            for line in blk[:10]
        )
        is_binary = any(
            line.startswith("Binary files ") or line.startswith("GIT binary patch")
            for line in blk[:15]
        )
        is_test = is_test_path(old_p, is_new_file=False) or is_test_path(new_p, is_new_file=is_new_file)
        # Also strip ANY newly-created `.py` file whose body defines `def test_*` / `import pytest` / `class Test*`
        if not is_test and is_new_file and new_p.lower().endswith(".py") and _TEST_BODY_RE.search(raw_blk):
            is_test = True
        is_junk = is_agent_junk_path(old_p, is_new_file=False) or is_agent_junk_path(new_p, is_new_file=is_new_file)
        parsed.append(
            FileDiff(
                old_path=old_p,
                new_path=new_p,
                raw_text=raw_blk,
                is_test=is_test,
                is_binary=is_binary,
                is_junk=is_junk,
                is_new_file=is_new_file,
            )
        )
    return parsed


def strip_git_index_lines(diff_text: str) -> str:
    out = [
        line
        for line in diff_text.splitlines(keepends=True)
        if not _INDEX_LINE_RE.match(line)
    ]
    return ensure_trailing_newline("".join(out)) if out else ""


def strip_test_hunks(
    diff_text: str,
    *,
    remove_git_index: bool = True,
    strip_binary_and_junk: bool = True,
) -> tuple[str, list[str], list[str]]:
    file_diffs = parse_unified_diff(diff_text)
    kept_blocks: list[str] = []
    stripped_files: list[str] = []
    kept_files: list[str] = []

    for fd in file_diffs:
        if fd.is_test or (strip_binary_and_junk and (fd.is_binary or fd.is_junk)):
            stripped_files.append(fd.canonical_path)
        else:
            block = strip_git_index_lines(fd.raw_text) if remove_git_index else fd.raw_text
            kept_blocks.append(ensure_trailing_newline(block))
            kept_files.append(fd.canonical_path)

    joined = "".join(kept_blocks)
    return (ensure_trailing_newline(joined) if joined else ""), stripped_files, kept_files


def changed_line_signature(diff_text: str) -> frozenset[str]:
    """Return the set of added and removed lines, whitespace-trimmed: equal for two patches that make the same edit."""
    return frozenset(
        line[0] + line[1:].strip()
        for line in diff_text.splitlines()
        if line[:1] in ("+", "-") and not line.startswith(("+++", "---")) and line[1:].strip()
    )


def extract_hunk_line_ranges(file_diff: FileDiff, *, post_patch: bool) -> list[tuple[int, int]]:
    """Return each hunk's 1-based inclusive line range in the pre-patch file, or in the post-patch file."""
    ranges: list[tuple[int, int]] = []
    for line in file_diff.raw_text.splitlines():
        m = _HUNK_HEADER_RE.match(line)
        if not m:
            continue
        start = int(m.group(3 if post_patch else 1))
        length = m.group(4 if post_patch else 2)
        span = 1 if length is None else int(length)
        # A zero-length side is a pure insertion or deletion: it names the line the change sits after.
        ranges.append((max(1, start), max(1, start + max(span, 1) - 1)))
    return ranges


def extract_exact_changed_old_lines(file_diff: FileDiff) -> list[int]:
    changed: list[int] = []
    old_line = 0
    in_hunk = False
    for line in file_diff.raw_text.splitlines():
        m = _HUNK_HEADER_RE.match(line)
        if m:
            old_line = int(m.group(1))
            in_hunk = True
            continue
        if not in_hunk:
            continue
        if line.startswith(" "):
            old_line += 1
        elif line.startswith("-"):
            changed.append(old_line)
            old_line += 1
        elif line.startswith("+"):
            changed.append(max(1, old_line))
        elif line.startswith("\\"):
            continue
        else:
            in_hunk = False
    return sorted(set(changed))


def extract_prepatch_modified_symbols(
    diff_text: str,
    base_workdir: Path,
) -> dict[str, list[str]]:
    stripped, _, _ = strip_test_hunks(diff_text)
    file_diffs = parse_unified_diff(stripped)
    out: dict[str, list[str]] = {}

    for fd in file_diffs:
        rel = fd.old_path or fd.new_path
        if not rel.endswith(".py"):
            continue
        fp = base_workdir / rel
        if not fp.is_file():
            continue
        changed_lines = extract_exact_changed_old_lines(fd)
        if not changed_lines:
            continue
        try:
            src = fp.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except SyntaxError:
            out[rel] = []
            continue

        symbols: list[str] = []

        def _hits(node: ast.AST) -> bool:
            s = getattr(node, "lineno", None)
            e = getattr(node, "end_lineno", s)
            if s is None or e is None:
                return False
            return any(s <= ln <= e for ln in changed_lines)

        def _walk(node: ast.AST, prefix: list[str]) -> None:
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.ClassDef):
                    if _hits(child):
                        qname = ".".join([*prefix, child.name])
                        symbols.append(f"class {qname}")
                        _walk(child, [*prefix, child.name])
                elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if _hits(child):
                        qname = ".".join([*prefix, child.name])
                        kind = "async def" if isinstance(child, ast.AsyncFunctionDef) else "def"
                        symbols.append(f"{kind} {qname}")
                        _walk(child, [*prefix, child.name])

        _walk(tree, [])
        out[rel] = list(dict.fromkeys(symbols))
    return out


def extract_candidate_added_lines(diff_text: str) -> list[str]:
    stripped, _, _ = strip_test_hunks(diff_text)
    added: list[str] = []
    for line in stripped.splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            content = line[1:].strip()
            if content:
                added.append(content)
    return added


def extract_candidate_only_identifiers(
    diff_text: str,
    base_workdir: Path,
) -> set[str]:
    stripped, _, kept_files = strip_test_hunks(diff_text)
    base_text = ""
    for rel in kept_files:
        fp = base_workdir / rel
        if fp.is_file():
            base_text += "\n" + fp.read_text(encoding="utf-8", errors="replace")
    base_idents = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", base_text))

    added_idents: set[str] = set()
    for line in extract_candidate_added_lines(stripped):
        code_part = line.split("#", 1)[0]
        for m in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", code_part):
            if m not in base_idents:
                added_idents.add(m)
    return added_idents


def collect_repo_top_level_packages(workdir: Path) -> set[str]:
    pkgs: set[str] = set()
    roots = [workdir]
    for sub in ("src", "lib", "python"):
        sub_p = workdir / sub
        if sub_p.is_dir():
            roots.append(sub_p)
    skip = {
        "tests",
        "test",
        "docs",
        "doc",
        "examples",
        "scripts",
        "benchmarks",
        "build",
        "dist",
        "setup",
        "conftest",
        "__pycache__",
    }
    for root in roots:
        for child in root.iterdir():
            name = child.name
            if name.startswith(".") or name.lower() in skip:
                continue
            if child.is_dir() and ((child / "__init__.py").is_file() or any(child.glob("*.py"))):
                pkgs.add(name)
            elif child.is_file() and name.endswith(".py"):
                stem = child.stem
                if stem not in skip and not stem.startswith("test_"):
                    pkgs.add(stem)
    return pkgs

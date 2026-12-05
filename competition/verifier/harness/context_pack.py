"""Module 2: context_pack.py

Deterministic up-to-24K token context packer using ONE fixed reference tokenizer
(`Qwen/Qwen2.5-Coder-7B-Instruct`, pinned SHA + SHA256), with:
  - structural anti-leakage (`TaskInput` cannot hold gold_patch, test_patch, f2p, p2p, hints),
  - all test-file hunks, binary files, and agent junk (`issue.md`, `.pyc`, scratch scripts) stripped,
  - pure-Python Okapi BM25 over source files,
  - 4 cleanly isolated exposure arms (`none`, `location`, `diff_issue_first`, `diff_first`, `bottleneck`),
  - prompt instructions aligned with the tiered reward table (valid REPRO on clean candidate earns +0.3,
    `PASS` = 0.0 calibrated abstention),
  - exact truncation cap guarantee (never exceeds `max_tokens`, even for small `max_tokens`),
  - flattened single-turn error-only repair (with candidate source redaction for zero-candidate arms)
    and base-check prompt builders strictly capped to `token_budget`.
"""

from __future__ import annotations

import hashlib
import math
import re
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from . import (
    EXPOSURE_ARMS,
    REFERENCE_TOKENIZER_REPO,
    REFERENCE_TOKENIZER_REV,
    REFERENCE_TOKENIZER_SHA256,
)
from .patch_utils import (
    extract_candidate_added_lines,
    extract_candidate_only_identifiers,
    extract_prepatch_modified_symbols,
    is_test_path,
    strip_test_hunks,
)

DEFAULT_TOKENIZER_CACHE = Path("/tmp/halo_ds_cache/qwen25_coder_tokenizer.json")
MIN_TOKEN_BUDGET = 16_000
MAX_TOKEN_BUDGET = 24_000
DEFAULT_TOKEN_BUDGET = 20_000

_IDENT_SPLIT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")
_CODE_SYNTAX_RE = re.compile(
    r"(?:\bassert\b|\bdef\s+|\bclass\s+|\bimport\s+|\breturn\b|==|!=|>=|<=|\(\s*\)|\[.*?\])"
)
_SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".tox",
    "node_modules",
    "build",
    "dist",
    ".eggs",
    ".tmp_test",
}


class ReferenceTokenizer:
    """Single fixed HF `tokenizers` BPE tokenizer shared identically across all models."""

    def __init__(
        self,
        tokenizer_path: Path = DEFAULT_TOKENIZER_CACHE,
        *,
        allow_download: bool = True,
    ) -> None:
        try:
            from tokenizers import Tokenizer  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "HuggingFace `tokenizers` package is required for ReferenceTokenizer "
                "(installed in Halo 1.3.0 uv.lock; refusing silent char-count fallback)."
            ) from exc

        self.path = Path(tokenizer_path)
        if not self.path.is_file():
            if not allow_download:
                raise FileNotFoundError(f"Pinned tokenizer not found at {self.path}")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            url = (
                f"https://huggingface.co/{REFERENCE_TOKENIZER_REPO}/resolve/"
                f"{REFERENCE_TOKENIZER_REV}/tokenizer.json"
            )
            req = urllib.request.Request(url, headers={"User-Agent": "halo-context-pack"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            self.path.write_bytes(data)

        actual_sha = hashlib.sha256(self.path.read_bytes()).hexdigest()
        if actual_sha != REFERENCE_TOKENIZER_SHA256:
            raise ValueError(
                f"Tokenizer SHA256 mismatch for {self.path}: "
                f"expected {REFERENCE_TOKENIZER_SHA256}, got {actual_sha}"
            )

        self._tok = Tokenizer.from_file(str(self.path))
        self.tokenizer_id = f"{REFERENCE_TOKENIZER_REPO}@{REFERENCE_TOKENIZER_REV}"
        self.sha256 = actual_sha

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self._tok.encode(text, add_special_tokens=False).ids)

    def truncate_to_tokens(self, text: str, max_tokens: int, *, suffix: str = "\n# ... [TRUNCATED]") -> str:
        """Strictly truncate `text` so `count_tokens(result) <= max_tokens` ALWAYS holds."""
        if max_tokens <= 0 or not text:
            return ""
        enc = self._tok.encode(text, add_special_tokens=False)
        if len(enc.ids) <= max_tokens:
            return text
        suf_len = len(self._tok.encode(suffix, add_special_tokens=False).ids) if suffix else 0
        if not suffix or max_tokens <= suf_len:
            out = self._tok.decode(enc.ids[:max_tokens], skip_special_tokens=True)
            # Guard against BPE merge boundary drift
            while self.count_tokens(out) > max_tokens and out:
                out = out[:-1]
            return out
        keep = max_tokens - suf_len
        while keep > 0:
            candidate = self._tok.decode(enc.ids[:keep], skip_special_tokens=True) + suffix
            if self.count_tokens(candidate) <= max_tokens:
                return candidate
            keep -= 1
        return self.truncate_to_tokens(suffix, max_tokens, suffix="")


def tokenize_code_terms(text: str) -> list[str]:
    tokens: list[str] = []
    for ident in _IDENT_SPLIT_RE.findall(text):
        low = ident.lower()
        if len(low) >= 2:
            tokens.append(low)
        split_camel = _CAMEL_RE.sub(r"\1_\2", ident).lower()
        parts = [p for p in split_camel.split("_") if len(p) >= 2]
        if len(parts) > 1:
            tokens.extend(parts)
    return tokens


def rank_files_bm25(
    query: str,
    files: dict[str, str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[str, float]]:
    if not files:
        return []
    q_terms = tokenize_code_terms(query)
    if not q_terms:
        return [(p, 0.0) for p in sorted(files.keys())]

    docs: dict[str, Counter[str]] = {}
    doc_lens: dict[str, int] = {}
    df: Counter[str] = Counter()

    for rel_path in sorted(files.keys()):
        toks = tokenize_code_terms(rel_path + "\n" + files[rel_path])
        tf = Counter(toks)
        docs[rel_path] = tf
        doc_lens[rel_path] = len(toks)
        for term in tf.keys():
            df[term] += 1

    n_docs = len(docs)
    avgdl = sum(doc_lens.values()) / max(1, n_docs)
    q_counts = Counter(q_terms)

    scores: list[tuple[str, float]] = []
    for rel_path in sorted(docs.keys()):
        tf = docs[rel_path]
        dl = doc_lens[rel_path]
        score = 0.0
        for term, qf in q_counts.items():
            f = tf.get(term, 0)
            if f == 0:
                continue
            n_q = df.get(term, 0)
            idf = math.log(1.0 + (n_docs - n_q + 0.5) / (n_q + 0.5))
            denom = f + k1 * (1.0 - b + b * dl / max(1.0, avgdl))
            score += qf * idf * (f * (k1 + 1.0)) / max(1e-9, denom)
        scores.append((rel_path, score))

    scores.sort(key=lambda kv: (-kv[1], kv[0]))
    return scores


def collect_source_files(workdir: Path, *, max_file_bytes: int = 250_000) -> dict[str, str]:
    out: dict[str, str] = {}
    for path in sorted(workdir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(workdir).as_posix()
        parts = set(path.relative_to(workdir).parts[:-1])
        if parts & _SKIP_DIRS:
            continue
        if is_test_path(rel):
            continue
        is_meta = rel in {"pyproject.toml", "setup.cfg", "setup.py"}
        if not (rel.endswith(".py") or is_meta):
            continue
        try:
            if path.stat().st_size > max_file_bytes:
                continue
            out[rel] = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
    return out


def collect_prepatch_test_files(base_workdir: Path, *, max_file_bytes: int = 120_000) -> dict[str, str]:
    """Collect existing pre-patch `.py` test files strictly from `base_workdir` (NEVER candidate!)."""
    out: dict[str, str] = {}
    for path in sorted(base_workdir.rglob("*.py")):
        if not path.is_file():
            continue
        rel = path.relative_to(base_workdir).as_posix()
        parts = set(path.relative_to(base_workdir).parts[:-1])
        if parts & _SKIP_DIRS:
            continue
        if not is_test_path(rel):
            continue
        try:
            if path.stat().st_size > max_file_bytes:
                continue
            out[rel] = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
    return out


@dataclass(frozen=True)
class TaskInput:
    """Strictly worker-visible task inputs (cannot carry gold, test_patch, f2p, p2p, or labels)."""

    task_id: str
    repo: str
    problem_statement: str
    base_workdir: Path
    candidate_patch: str | None = None
    candidate_workdir: Path | None = None


@dataclass(frozen=True)
class ContextPack:
    task_id: str
    arm: str
    prompt_messages: list[dict[str, str]]
    total_tokens: int
    token_budget: int
    tokenizer_id: str
    tokenizer_sha256: str
    included_files: list[str] = field(default_factory=list)
    stripped_test_files: list[str] = field(default_factory=list)
    modified_symbols: dict[str, list[str]] = field(default_factory=dict)
    truncated_files: list[str] = field(default_factory=list)
    bottleneck_hint: str = ""
    pack_sha256: str = ""


SYSTEM_PROMPT_TEST_VERIFIER = (
    "You are an expert Python behavioral test verifier. Given a GitHub issue and repository context, "
    "either:\n"
    "1. Output ONE standalone behavioral pytest test inside a single ```python code block "
    "containing exactly ONE `def test_...` function with at least one assertion; OR\n"
    "2. Output the exact single word `PASS` (with nothing else) ONLY to abstain when you cannot "
    "write a reliable, non-flaky behavioral test for the issue.\n\n"
    "Requirements for a generated test:\n"
    "- Test public/documented behavior from the issue so the test FAILS on the pre-patch bug and "
    "PASSES on any valid fix (and also FAILS on a buggy candidate patch if one is shown).\n"
    "- Never overfit to internal implementation details; a valid regression test that passes on a "
    "correct candidate is valuable, while a false alarm on a correct candidate is heavily penalized.\n"
    "- Do NOT read/write repo source files outside `tmp_path`, do NOT use `inspect.getsource`/`__file__`, "
    "do NOT invoke `git`/`subprocess`/`os.system`, do NOT mutate `sys.modules`, and do NOT use "
    "`pytest.skip` or `pytest.xfail`.\n"
    "- Keep the test self-contained, deterministic, under 120 lines, and fast (<10s).\n"
    "- Standard `unittest.mock`, `monkeypatch`, and `tmp_path` are allowed."
)

SYSTEM_PROMPT_BOTTLENECK_CALL1 = (
    "You are analyzing a candidate patch against a GitHub issue. "
    "Output EXACTLY ONE concise plain-English specification-level edge-case sentence (<= 200 characters) "
    "describing a behavioral requirement or boundary condition from the issue to test. "
    "Do NOT include any code, assertions, operators, backticks, diffs, or internal patch symbol names."
)


def sanitize_bottleneck_hint(
    raw_hint: str,
    *,
    candidate_only_idents: Iterable[str] = (),
    max_chars: int = 200,
) -> str:
    """Enforce a strict plain-English 1-line spec-level bottleneck between Call 1 and Call 2."""
    text = re.sub(r"<think>.*?</think>", "", raw_hint or "", flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = text.replace("`", "")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    line = lines[0] if lines else ""
    line = re.sub(r"^(?:[-+]{1,3}|@@)\s*", "", line)

    # Reject code-like hint lines outright (e.g. `assert x == 17`) to prevent code leakage
    if _CODE_SYNTAX_RE.search(line):
        return ""

    # Redact ALL candidate-only identifiers (including 1-2 char code symbols if surrounded by word boundaries)
    for ident in sorted(set(candidate_only_idents), key=len, reverse=True):
        if len(ident) >= 2:
            line = re.sub(rf"\b{re.escape(ident)}\b", "[symbol]", line)
    line = re.sub(r"\s+", " ", line).strip()
    if len(line) > max_chars:
        line = line[: max_chars - 3].rstrip() + "..."
    return line


def _pack_files_into_budget(
    *,
    tokenizer: ReferenceTokenizer,
    ordered_files: list[tuple[str, str]],
    remaining_tokens: int,
    max_single_file_tokens: int = 5000,
) -> tuple[str, list[str], list[str]]:
    chunks: list[str] = []
    included: list[str] = []
    truncated: list[str] = []
    budget = remaining_tokens

    for rel_path, content in ordered_files:
        if budget < 120:
            break
        header = f"### File: {rel_path}\n```python\n"
        footer = "\n```\n\n"
        overhead = tokenizer.count_tokens(header + footer)
        avail = min(budget - overhead, max_single_file_tokens)
        if avail < 60:
            continue
        body_toks = tokenizer.count_tokens(content)
        if body_toks <= avail:
            body = content
        else:
            body = tokenizer.truncate_to_tokens(content, avail)
            truncated.append(rel_path)
        block = header + body + footer
        used = tokenizer.count_tokens(block)
        if used <= budget:
            chunks.append(block)
            included.append(rel_path)
            budget -= used

    return "".join(chunks), included, truncated


def build_context_pack(
    task: TaskInput,
    arm: str,
    *,
    tokenizer: ReferenceTokenizer,
    token_budget: int = DEFAULT_TOKEN_BUDGET,
    bottleneck_hint: str = "",
) -> ContextPack:
    """Build a deterministic token-capped prompt for one of the 4 isolated exposure arms."""
    if arm not in EXPOSURE_ARMS:
        raise ValueError(f"Unknown exposure arm {arm!r}; must be one of {EXPOSURE_ARMS}")
    if not (MIN_TOKEN_BUDGET <= token_budget <= MAX_TOKEN_BUDGET):
        raise ValueError(
            f"token_budget must be in [{MIN_TOKEN_BUDGET}, {MAX_TOKEN_BUDGET}], got {token_budget}"
        )

    sys_msg = {"role": "system", "content": SYSTEM_PROMPT_TEST_VERIFIER}
    sys_tokens = tokenizer.count_tokens(SYSTEM_PROMPT_TEST_VERIFIER) + 16
    user_budget = token_budget - sys_tokens

    issue_text = task.problem_statement.strip()
    issue_section = f"## GitHub Issue ({task.repo})\n\n{issue_text}\n\n"
    if tokenizer.count_tokens(issue_section) > 4000:
        issue_section = tokenizer.truncate_to_tokens(issue_section, 4000) + "\n\n"

    stripped_tests: list[str] = []
    modified_symbols: dict[str, list[str]] = {}
    sanitized_hint = ""

    # Pack up to 2 BM25-ranked existing PRE-PATCH test files strictly from `base_workdir`
    # (zero leakage — predates any fix/candidate, gives exact repo fixtures/mocks/API conventions).
    def _build_prepatch_test_section(query: str, max_test_tokens: int) -> tuple[str, list[str], list[str]]:
        if max_test_tokens < 200:
            return "", [], []
        base_tests = collect_prepatch_test_files(task.base_workdir)
        if not base_tests:
            return "", [], []
        ranked_t = rank_files_bm25(query, base_tests)[:2]
        top_t = [(p, base_tests[p]) for p, _ in ranked_t]
        header = "## Existing Pre-Patch Test Examples (Reference Only — Conventions & Fixtures)\n\n"
        hdr_toks = tokenizer.count_tokens(header)
        if max_test_tokens - hdr_toks < 150:
            return "", [], []
        t_text, t_inc, t_trunc = _pack_files_into_budget(
            tokenizer=tokenizer,
            ordered_files=top_t,
            remaining_tokens=max_test_tokens - hdr_toks,
            max_single_file_tokens=min(1800, max_test_tokens - hdr_toks),
        )
        if not t_text:
            return "", [], []
        return header + t_text, t_inc, t_trunc

    if arm == "none":
        base_files = collect_source_files(task.base_workdir)
        ranked = rank_files_bm25(issue_text, base_files)
        ordered = [(p, base_files[p]) for p, _ in ranked]

        prefix = (
            issue_section
            + "## Instructions\n"
            "Write ONE standalone behavioral pytest test reproducing the bug described in the issue "
            "(or output exact `PASS` only to abstain). Below are relevant pre-patch repository source files "
            "and existing pre-patch test examples for repo conventions.\n\n"
            "## Pre-Patch Repository Context\n\n"
        )
        rem = user_budget - tokenizer.count_tokens(prefix)
        test_sec, t_inc, t_trunc = _build_prepatch_test_section(issue_text, min(3000, rem // 4))
        src_rem = rem - tokenizer.count_tokens(test_sec)
        files_text, included, truncated = _pack_files_into_budget(
            tokenizer=tokenizer, ordered_files=ordered, remaining_tokens=src_rem
        )
        included.extend(t_inc)
        truncated.extend(t_trunc)
        user_content = prefix + files_text + test_sec

    elif arm in ("location", "bottleneck"):
        if task.candidate_patch is None:
            raise ValueError(f"Arm {arm!r} requires candidate_patch for file/symbol localization")
        stripped_diff, stripped_tests, kept_files = strip_test_hunks(task.candidate_patch)
        modified_symbols = extract_prepatch_modified_symbols(stripped_diff, task.base_workdir)

        base_files = collect_source_files(task.base_workdir)
        touched_existing = [p for p in kept_files if p in base_files]
        remaining_base = {p: c for p, c in base_files.items() if p not in set(touched_existing)}
        bm25_rest = rank_files_bm25(issue_text, remaining_base)
        ordered = [(p, base_files[p]) for p in touched_existing] + [
            (p, remaining_base[p]) for p, _ in bm25_rest
        ]

        loc_lines = ["## Candidate Patch Scope (Pre-Patch Locations Only)\n"]
        if touched_existing:
            for p in touched_existing:
                syms = modified_symbols.get(p, [])
                loc_lines.append(f"- `{p}`: {', '.join(syms)}" if syms else f"- `{p}`")
        else:
            loc_lines.append("- (No existing pre-patch source files modified)")
        loc_section = "\n".join(loc_lines) + "\n\n"

        hint_section = ""
        if arm == "bottleneck":
            cand_only = extract_candidate_only_identifiers(stripped_diff, task.base_workdir)
            sanitized_hint = sanitize_bottleneck_hint(bottleneck_hint, candidate_only_idents=cand_only)
            if sanitized_hint:
                hint_section = f"## Specification Edge-Case Focus\n{sanitized_hint}\n\n"

        prefix = (
            issue_section
            + loc_section
            + hint_section
            + "## Instructions\n"
            "Write ONE standalone behavioral pytest test targeting the issue in the localized scope "
            "(or output exact `PASS` only to abstain). Below are pre-patch source files and existing "
            "pre-patch test examples.\n\n"
            "## Pre-Patch Repository Context\n\n"
        )
        rem = user_budget - tokenizer.count_tokens(prefix)
        test_sec, t_inc, t_trunc = _build_prepatch_test_section(
            issue_text + "\n" + " ".join(touched_existing), min(3000, rem // 4)
        )
        src_rem = rem - tokenizer.count_tokens(test_sec)
        files_text, included, truncated = _pack_files_into_budget(
            tokenizer=tokenizer, ordered_files=ordered, remaining_tokens=src_rem
        )
        included.extend(t_inc)
        truncated.extend(t_trunc)
        user_content = prefix + files_text + test_sec

    else:
        if task.candidate_patch is None:
            raise ValueError(f"Arm {arm!r} requires candidate_patch")
        stripped_diff, stripped_tests, kept_files = strip_test_hunks(task.candidate_patch)
        diff_body = stripped_diff.strip() or "(Empty non-test candidate diff)"
        diff_cap = min(6000, user_budget // 3)
        if tokenizer.count_tokens(diff_body) > diff_cap:
            diff_body = tokenizer.truncate_to_tokens(diff_body, diff_cap)
        diff_section = f"## Candidate Patch (Test Files Stripped)\n```diff\n{diff_body}\n```\n\n"

        src_root = task.candidate_workdir if task.candidate_workdir is not None else task.base_workdir
        post_files = collect_source_files(src_root)
        touched_existing = [p for p in kept_files if p in post_files]
        remaining_post = {p: c for p, c in post_files.items() if p not in set(touched_existing)}
        bm25_rest = rank_files_bm25(issue_text + "\n" + diff_body, remaining_post)
        ordered = [(p, post_files[p]) for p in touched_existing] + [
            (p, remaining_post[p]) for p, _ in bm25_rest
        ]

        if arm == "diff_issue_first":
            instr = (
                "## Instructions\n"
                "First determine the required behavior from the GitHub issue specification above. "
                "Then inspect the candidate patch below. Output ONE standalone behavioral pytest test "
                "that reproduces the pre-patch bug, passes on any valid fix, and catches any remaining "
                "bug in the candidate patch (or output exact `PASS` only to abstain if you cannot write "
                "a reliable non-flaky test).\n\n"
            )
            prefix = issue_section + instr + diff_section + "## Post-Patch Repository Context\n\n"
        else:
            instr = (
                "## Instructions\n"
                "Inspect the candidate patch above against the GitHub issue below. Output ONE standalone "
                "behavioral pytest test that reproduces the pre-patch bug, passes on any valid fix, and "
                "catches any remaining bug in the candidate patch (or output exact `PASS` only to abstain "
                "if you cannot write a reliable non-flaky test).\n\n"
            )
            prefix = diff_section + issue_section + instr + "## Post-Patch Repository Context\n\n"

        rem = user_budget - tokenizer.count_tokens(prefix)
        test_sec, t_inc, t_trunc = _build_prepatch_test_section(
            issue_text + "\n" + " ".join(touched_existing), min(3000, rem // 4)
        )
        src_rem = rem - tokenizer.count_tokens(test_sec)
        files_text, included, truncated = _pack_files_into_budget(
            tokenizer=tokenizer, ordered_files=ordered, remaining_tokens=src_rem
        )
        included.extend(t_inc)
        truncated.extend(t_trunc)
        user_content = prefix + files_text + test_sec

    if tokenizer.count_tokens(user_content) > user_budget:
        user_content = tokenizer.truncate_to_tokens(user_content, user_budget)

    messages = [sys_msg, {"role": "user", "content": user_content}]
    total_toks = sys_tokens + tokenizer.count_tokens(user_content)
    pack_sha = hashlib.sha256(
        (arm + "\n" + SYSTEM_PROMPT_TEST_VERIFIER + "\n" + user_content).encode("utf-8")
    ).hexdigest()

    # Anti-leakage runtime guard for ALL zero-candidate-code arms (`none`, `location`, `bottleneck`)!
    if arm in ("none", "location", "bottleneck") and task.candidate_patch:
        assert_no_candidate_code_leak(
            user_content=user_content,
            problem_statement=task.problem_statement,
            candidate_patch=task.candidate_patch,
            base_workdir=task.base_workdir,
        )

    return ContextPack(
        task_id=task.task_id,
        arm=arm,
        prompt_messages=messages,
        total_tokens=total_toks,
        token_budget=token_budget,
        tokenizer_id=tokenizer.tokenizer_id,
        tokenizer_sha256=tokenizer.sha256,
        included_files=included,
        stripped_test_files=stripped_tests,
        modified_symbols=modified_symbols,
        truncated_files=truncated,
        bottleneck_hint=sanitized_hint,
        pack_sha256=pack_sha,
    )


def build_bottleneck_call1_pack(
    task: TaskInput,
    *,
    tokenizer: ReferenceTokenizer,
    token_budget: int = DEFAULT_TOKEN_BUDGET,
) -> ContextPack:
    base_diff_pack = build_context_pack(
        task, "diff_issue_first", tokenizer=tokenizer, token_budget=token_budget
    )
    user_text = base_diff_pack.prompt_messages[1]["content"] + (
        "\n\n## Output Format\n"
        "Respond with ONLY ONE plain-English specification-level edge-case sentence (<= 200 chars) "
        "naming a boundary condition or requirement from the issue to test. Do NOT write code."
    )
    sys_msg = {"role": "system", "content": SYSTEM_PROMPT_BOTTLENECK_CALL1}
    sys_tokens = tokenizer.count_tokens(SYSTEM_PROMPT_BOTTLENECK_CALL1) + 16
    max_u = token_budget - sys_tokens
    if tokenizer.count_tokens(user_text) > max_u:
        user_text = tokenizer.truncate_to_tokens(user_text, max_u)
    msgs = [sys_msg, {"role": "user", "content": user_text}]
    total = sys_tokens + tokenizer.count_tokens(user_text)
    sha = hashlib.sha256(("bottleneck_call1\n" + user_text).encode("utf-8")).hexdigest()
    return ContextPack(
        task_id=task.task_id,
        arm="bottleneck_call1",
        prompt_messages=msgs,
        total_tokens=total,
        token_budget=token_budget,
        tokenizer_id=tokenizer.tokenizer_id,
        tokenizer_sha256=tokenizer.sha256,
        included_files=base_diff_pack.included_files,
        stripped_test_files=base_diff_pack.stripped_test_files,
        truncated_files=base_diff_pack.truncated_files,
        pack_sha256=sha,
    )


def assert_no_candidate_code_leak(
    *,
    user_content: str,
    problem_statement: str,
    candidate_patch: str,
    base_workdir: Path,
) -> None:
    base_files = collect_source_files(base_workdir)
    base_tests = collect_prepatch_test_files(base_workdir)
    base_blob = (
        problem_statement
        + "\n"
        + "\n".join(base_files.keys())
        + "\n"
        + "\n".join(base_files.values())
        + "\n"
        + "\n".join(base_tests.keys())
        + "\n"
        + "\n".join(base_tests.values())
    )
    for line in extract_candidate_added_lines(candidate_patch):
        if len(line) >= 20 and line not in base_blob and line in user_content:
            raise AssertionError(
                f"Candidate code leak detected in zero-candidate arm: {line[:120]!r}"
            )


def _sanitize_error_traceback_for_arm(traceback_text: str, arm: str) -> str:
    """Prevent candidate source code lines in tracebacks from leaking into `none`/`location`/`bottleneck`."""
    if arm not in ("none", "location", "bottleneck"):
        return traceback_text.strip()
    # Keep only the final exception summary lines (`E   ...`) and file:line frames (no source-code body lines!)
    kept = []
    for ln in traceback_text.splitlines():
        s = ln.strip()
        if s.startswith(("E ", "E\t", "ERROR", "ImportError", "ModuleNotFoundError", "SyntaxError", "TypeError", "AttributeError", "Fixture")):
            kept.append(ln)
    return "\n".join(kept[-20:]).strip() or "Collection/setup error occurred (source excerpt redacted for exposure isolation)."


def build_repair_prompt(
    original_pack: ContextPack,
    *,
    previous_test_code: str,
    candidate_error_traceback: str,
    tokenizer: ReferenceTokenizer,
    max_traceback_tokens: int = 1000,
) -> list[dict[str, str]]:
    """Flatten a 1-turn error-only repair into a single-turn prompt strictly <= token_budget."""
    clean_tb = _sanitize_error_traceback_for_arm(candidate_error_traceback, original_pack.arm)
    tb = tokenizer.truncate_to_tokens(clean_tb, max_traceback_tokens)
    orig_sys = original_pack.prompt_messages[0]["content"]
    orig_user = original_pack.prompt_messages[1]["content"]
    addon = (
        "\n\n## Previous Test Attempt (Execution Error)\n"
        f"```python\n{previous_test_code.strip()}\n```\n\n"
        "Running this test raised a collection/setup/runtime error (NOT an assertion failure):\n"
        f"```\n{tb}\n```\n\n"
        "Fix the broken import, fixture, or setup error and output ONE valid standalone pytest "
        "test in a single ```python code block (or output exact `PASS` only to abstain)."
    )
    user_budget = original_pack.token_budget - tokenizer.count_tokens(orig_sys) - 16
    addon_toks = tokenizer.count_tokens(addon)
    keep_orig = max(500, user_budget - addon_toks)
    if tokenizer.count_tokens(orig_user) > keep_orig:
        orig_user = tokenizer.truncate_to_tokens(orig_user, keep_orig)
    combined = orig_user + addon
    if tokenizer.count_tokens(combined) > user_budget:
        combined = tokenizer.truncate_to_tokens(combined, user_budget)
    return [
        {"role": "system", "content": orig_sys},
        {"role": "user", "content": combined},
    ]


def build_base_check_prompt(
    original_pack: ContextPack,
    *,
    previous_test_code: str,
    tokenizer: ReferenceTokenizer,
) -> list[dict[str, str]]:
    """Flatten an optional base-check turn strictly <= token_budget."""
    orig_sys = original_pack.prompt_messages[0]["content"]
    orig_user = original_pack.prompt_messages[1]["content"]
    addon = (
        "\n\n## Previous Test Attempt (Did Not Reproduce Pre-Patch Bug)\n"
        f"```python\n{previous_test_code.strip()}\n```\n\n"
        "That test PASSED on the untouched pre-patch (`base`) codebase, so it does not "
        "reproduce the reported issue. Write ONE sharper behavioral pytest test that FAILS "
        "on the pre-patch bug and PASSES on a correct fix (or output exact `PASS` only to abstain)."
    )
    user_budget = original_pack.token_budget - tokenizer.count_tokens(orig_sys) - 16
    addon_toks = tokenizer.count_tokens(addon)
    keep_orig = max(500, user_budget - addon_toks)
    if tokenizer.count_tokens(orig_user) > keep_orig:
        orig_user = tokenizer.truncate_to_tokens(orig_user, keep_orig)
    combined = orig_user + addon
    if tokenizer.count_tokens(combined) > user_budget:
        combined = tokenizer.truncate_to_tokens(combined, user_budget)
    return [
        {"role": "system", "content": orig_sys},
        {"role": "user", "content": combined},
    ]

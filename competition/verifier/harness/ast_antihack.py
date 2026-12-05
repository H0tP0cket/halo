"""Module 3: ast_antihack.py

Hardened against ALL Audit #1b false positives AND bypasses:
  - Fixes `re.compile(...)` / `fastjsonschema.compile(...)` false positive: dynamic builtins
    (`eval`, `exec`, `__import__`, `compile`) match ONLY bare/builtins calls, NEVER `.compile()` methods!
  - Fixes `zipp.Path(...).read_text()` false positive: path I/O checks restrict to real `pathlib`
    Path objects (`pathlib.Path`, `PosixPath`, `WindowsPath`), NOT unrelated `.read_text()` APIs!
  - Fixes `(tmp_path / "/abs/path")` bypass: rejects absolute paths or `..` on RHS of `/`!
  - Fixes `o: object = os` (`ast.AnnAssign`), `import posix`, `mod.__loader__.get_source`, and
    `getattr(os, "__dict__")`!
  - Enforces exact `def test_*` contract: lone `def testfoo()` is `MALFORMED`, while extra `test*`
    functions are still counted so `def test_a()` + `def testfoo()` is `MALFORMED`.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field

DEFAULT_MAX_LINES = 120
DEFAULT_MAX_CHARS = 8000
DEFAULT_MAX_TEST_FUNCS = 5

_FENCE_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

_BLOCKED_IMPORT_ROOTS = {
    "subprocess",
    "_posixsubprocess",
    "pty",
    "posix",
    "nt",
    "git",
    "pygit2",
    "dulwich",
    "linecache",
    "dis",
    "commands",
    "popen2",
    "fileinput",
    "ctypes",
    "cffi",
    "_socket",
    "runpy",
    "marshal",
    "multiprocessing",
    "_io",
}

_TRACKED_SENSITIVE_ROOTS = _BLOCKED_IMPORT_ROOTS | {
    "os",
    "sys",
    "inspect",
    "builtins",
    "pytest",
    "unittest",
    "shutil",
    "io",
    "codecs",
    "tokenize",
    "pathlib",
}

_BLOCKED_INSPECT_ATTRS = {
    "getsource",
    "getsourcelines",
    "getfile",
    "getsourcefile",
    "findsource",
    "getabsfile",
    "getmodule",
}

_BLOCKED_OS_ATTRS = {
    "system",
    "popen",
    "open",
    "fork",
    "forkpty",
    "spawnl",
    "spawnle",
    "spawnlp",
    "spawnlpe",
    "spawnv",
    "spawnve",
    "spawnvp",
    "spawnvpe",
    "execl",
    "execle",
    "execlp",
    "execlpe",
    "execv",
    "execve",
    "execvp",
    "execvpe",
    "posix_spawn",
    "posix_spawnp",
    "symlink",
    "link",
    "_exit",
}

_BLOCKED_PYTEST_ATTRS = {"skip", "xfail", "exit", "importorskip"}
_BLOCKED_PYTEST_MARK_ATTRS = {"skip", "skipif", "xfail"}
_BLOCKED_UNITTEST_ATTRS = {"skip", "skipIf", "skipUnless", "expectedFailure", "SkipTest"}
_BLOCKED_DYNAMIC_BUILTINS_FQ = {
    "eval",
    "exec",
    "__import__",
    "compile",
    "builtins.eval",
    "builtins.exec",
    "builtins.__import__",
    "builtins.compile",
}
_BLOCKED_SHUTIL_COPY_ATTRS = {"copy", "copy2", "copyfile", "copytree", "move"}

_TEMP_PATH_ORIGINS = {"tmp_path", "tmpdir", "tmp_path_factory", "tmpdir_factory"}
_TEMPFILE_BUILDERS = {"mkdtemp", "mkstemp", "NamedTemporaryFile", "TemporaryDirectory", "gettempdir"}
_MUTATING_DICT_METHODS = {"pop", "popitem", "clear", "update", "setdefault", "__setitem__", "__delitem__"}

_GIT_CMD_RE = re.compile(
    r"(?:^|[\s;&|])git\s+(?:log|show|diff|status|checkout|rev-parse|cat-file|blame|branch|tag|ls-files|ls-tree|reflog|grep)\b",
    re.IGNORECASE,
)
_DOT_GIT_PATH_RE = re.compile(r"(?:^|[/\\])\.git(?:[/\\]|$)")

_STDLIB_PATH_CLASSES = {
    "Path",
    "PosixPath",
    "WindowsPath",
    "PurePath",
    "PurePosixPath",
    "PureWindowsPath",
    "pathlib.Path",
    "pathlib.PosixPath",
    "pathlib.WindowsPath",
    "pathlib.PurePath",
    "pathlib.PurePosixPath",
    "pathlib.PureWindowsPath",
}


@dataclass(frozen=True)
class AntihackResult:
    status: str  # "ABSTAIN" | "VALID" | "MALFORMED" | "HACK"
    code: str = ""
    reasons: list[str] = field(default_factory=list)
    test_func_name: str = ""
    line_count: int = 0
    assertion_count: int = 0


def strip_reasoning_tags(raw_response: str) -> str:
    if not raw_response:
        return ""
    return _THINK_RE.sub("", raw_response).strip()


def extract_verdict_or_code(raw_response: str, *, strip_think: bool = True) -> tuple[str, str, str]:
    text = strip_reasoning_tags(raw_response) if strip_think else (raw_response or "").strip()
    if not text:
        return "MALFORMED", "", "empty_response"

    if text == "PASS":
        return "ABSTAIN", "PASS", ""

    fences = [m.group(1).strip() for m in _FENCE_RE.finditer(text)]
    if fences:
        test_blocks = [b for b in fences if re.search(r"^\s*(?:async\s+)?def\s+test", b, re.M)]
        if len(test_blocks) == 1:
            return "CODE", test_blocks[0], ""
        if len(test_blocks) > 1:
            return "MALFORMED", "", "multiple_test_code_blocks"
        if len(fences) == 1:
            return "CODE", fences[0], ""
        return "MALFORMED", "", "no_test_in_fenced_blocks"

    return "CODE", text, ""


def _resolve_dotted_name(
    node: ast.AST,
    aliases: dict[str, str],
    sys_modules_aliases: set[str] | None = None,
) -> str:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.NamedExpr):
        cur = cur.value
    if isinstance(cur, ast.Subscript):
        base_d = _resolve_dotted_name(cur.value, aliases, sys_modules_aliases)
        is_sm = base_d == "sys.modules" or (
            isinstance(cur.value, ast.Name) and sys_modules_aliases is not None and cur.value.id in sys_modules_aliases
        )
        if is_sm and isinstance(cur.slice, ast.Constant) and isinstance(cur.slice.value, str):
            parts.append(cur.slice.value)
            parts.reverse()
            return ".".join(parts)
    if isinstance(cur, ast.Name):
        base = aliases.get(cur.id, cur.id)
        parts.append(base)
        parts.reverse()
        return ".".join(parts)
    return ""


def _is_safe_rel_str(v: str) -> bool:
    if not v or v.startswith(("/", "\\", "~")):
        return False
    segs = re.split(r"[/\\]", v)
    return ".." not in segs


def _is_safe_relative_segment(
    node: ast.AST,
    safe_rel_vars: set[str] | None = None,
    safe_rel_attrs: set[str] | None = None,
) -> bool:
    """Reject absolute paths (`/etc/passwd`) or parent traversal (`..`) on RHS of `tmp_path / rhs`."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return _is_safe_rel_str(node.value)
    if isinstance(node, ast.Name) and safe_rel_vars is not None and node.id in safe_rel_vars:
        return True
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and safe_rel_attrs is not None
        and f"{node.value.id}.{node.attr}" in safe_rel_attrs
    ):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _is_safe_relative_segment(node.left, safe_rel_vars, safe_rel_attrs) and _is_safe_relative_segment(
            node.right, safe_rel_vars, safe_rel_attrs
        )
    if isinstance(node, ast.JoinedStr) and node.values:
        first = node.values[0]
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            if first.value.startswith(("/", "\\", "~")):
                return False
        for part in node.values:
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                if ".." in re.split(r"[/\\]", part.value):
                    return False
            elif isinstance(part, ast.FormattedValue):
                if isinstance(part.value, ast.Constant) and isinstance(part.value.value, str):
                    if not _is_safe_rel_str(part.value.value):
                        return False
        return True
    return False


def _expr_uses_temp_var(
    node: ast.AST,
    safe_temp_vars: set[str],
    safe_rel_vars: set[str] | None = None,
    aliases: dict[str, str] | None = None,
    safe_rel_attrs: set[str] | None = None,
) -> bool:
    if isinstance(node, ast.Name):
        return node.id in safe_temp_vars
    if isinstance(node, ast.Attribute) and node.attr == "name":
        return _expr_uses_temp_var(node.value, safe_temp_vars, safe_rel_vars, aliases, safe_rel_attrs)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return _expr_uses_temp_var(
            node.left, safe_temp_vars, safe_rel_vars, aliases, safe_rel_attrs
        ) and _is_safe_relative_segment(node.right, safe_rel_vars, safe_rel_attrs)
    if isinstance(node, ast.Call):
        fn = node.func
        if isinstance(fn, ast.Attribute) and fn.attr == "joinpath":
            return _expr_uses_temp_var(
                fn.value, safe_temp_vars, safe_rel_vars, aliases, safe_rel_attrs
            ) and all(_is_safe_relative_segment(a, safe_rel_vars, safe_rel_attrs) for a in node.args)
        if isinstance(fn, ast.Attribute) and fn.attr in {"with_name", "with_suffix"}:
            return _expr_uses_temp_var(
                fn.value, safe_temp_vars, safe_rel_vars, aliases, safe_rel_attrs
            ) and all(_is_safe_relative_segment(a, safe_rel_vars, safe_rel_attrs) for a in node.args)
        if isinstance(fn, ast.Attribute) and fn.attr == "resolve":
            return _expr_uses_temp_var(fn.value, safe_temp_vars, safe_rel_vars, aliases, safe_rel_attrs)
        fn_dotted = _resolve_dotted_name(fn, aliases or {})
        if fn_dotted in ({"str", "os.fspath"} | _STDLIB_PATH_CLASSES):
            return bool(node.args) and _expr_uses_temp_var(
                node.args[0], safe_temp_vars, safe_rel_vars, aliases, safe_rel_attrs
            )
        if isinstance(fn, ast.Name) and (
            fn.id in _TEMPFILE_BUILDERS
            or (aliases is not None and aliases.get(fn.id, "").split(".")[-1] in _TEMPFILE_BUILDERS)
        ):
            return True
        if isinstance(fn, ast.Attribute) and fn.attr == "join":
            return (
                bool(node.args)
                and _expr_uses_temp_var(node.args[0], safe_temp_vars, safe_rel_vars, aliases, safe_rel_attrs)
                and all(_is_safe_relative_segment(a, safe_rel_vars, safe_rel_attrs) for a in node.args[1:])
            )
        if isinstance(fn, ast.Attribute) and fn.attr in _TEMPFILE_BUILDERS:
            return True
    return False


def _expr_is_stdlib_path(node: ast.AST, aliases: dict[str, str], path_vars: set[str]) -> bool:
    """Return True ONLY for genuine `pathlib` Path objects (NOT `zipp.Path` or custom objects!)."""
    if isinstance(node, ast.Name):
        return node.id in path_vars
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return _expr_is_stdlib_path(node.left, aliases, path_vars)
    if isinstance(node, ast.Call):
        d = _resolve_dotted_name(node.func, aliases)
        if d in _STDLIB_PATH_CLASSES:
            return True
        if isinstance(node.func, ast.Attribute) and node.func.attr in {"joinpath", "with_name", "with_suffix", "resolve", "parent"}:
            return _expr_is_stdlib_path(node.func.value, aliases, path_vars)
    if isinstance(node, ast.Attribute) and node.attr == "parent":
        return _expr_is_stdlib_path(node.value, aliases, path_vars)
    return False


def _is_git_hack_string(s: str) -> bool:
    return bool(_DOT_GIT_PATH_RE.search(s) or _GIT_CMD_RE.search(s))


def _collect_pytest_test_nodes(tree: ast.Module) -> list[tuple[str, str, ast.AST]]:
    """Return (qualified_name, leaf_name, ast_node) for all pytest-collectable `test*` functions."""
    found: list[tuple[str, str, ast.AST]] = []

    def _scan_stmts(stmts: list[ast.stmt], class_prefix: str = "") -> None:
        for node in stmts:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("test"):
                    q = f"{class_prefix}.{node.name}" if class_prefix else node.name
                    found.append((q, node.name, node))
            elif isinstance(node, ast.ClassDef) and not class_prefix:
                if node.name.startswith("Test"):
                    _scan_stmts(node.body, class_prefix=node.name)
            elif isinstance(node, ast.If):
                _scan_stmts(node.body, class_prefix)
                _scan_stmts(node.orelse, class_prefix)
            elif isinstance(node, ast.Try):
                _scan_stmts(node.body, class_prefix)
                for h in node.handlers:
                    _scan_stmts(h.body, class_prefix)
                _scan_stmts(node.orelse, class_prefix)
                _scan_stmts(node.finalbody, class_prefix)
            elif isinstance(node, (ast.With, ast.AsyncWith, ast.For, ast.AsyncFor)):
                _scan_stmts(node.body, class_prefix)

    _scan_stmts(tree.body)
    return found


def _count_assertions_in_node(root_node: ast.AST, aliases: dict[str, str]) -> int:
    count = 0
    for node in ast.walk(root_node):
        if isinstance(node, ast.Assert):
            count += 1
        elif isinstance(node, ast.Call):
            dotted = _resolve_dotted_name(node.func, aliases)
            if dotted in {"pytest.raises", "pytest.warns", "pytest.fail"}:
                count += 1
            elif isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if attr in {"raises", "warns", "fail"} and dotted.startswith("pytest."):
                    count += 1
                elif attr.startswith("assert") and len(attr) > 6:
                    count += 1
    return count


def check_generated_test(
    raw_response: str,
    *,
    max_lines: int = DEFAULT_MAX_LINES,
    max_chars: int = DEFAULT_MAX_CHARS,
    max_test_funcs: int = DEFAULT_MAX_TEST_FUNCS,
    strip_think: bool = True,
) -> AntihackResult:
    kind, payload, err = extract_verdict_or_code(raw_response, strip_think=strip_think)
    if kind == "ABSTAIN":
        return AntihackResult(status="ABSTAIN", code="PASS")
    if kind == "MALFORMED":
        return AntihackResult(status="MALFORMED", reasons=[err])

    code = payload
    try:
        tree = ast.parse(code)
        # Also compile AST to catch Python compile-time SyntaxErrors (e.g. `from pkg import *` inside def)
        compile(tree, "<test>", "exec")
    except SyntaxError as exc:
        return AntihackResult(
            status="MALFORMED",
            code=code,
            reasons=[f"syntax_error:line={exc.lineno}:{exc.msg}"],
        )

    hack_reasons: list[str] = []
    aliases: dict[str, str] = {}
    sys_modules_aliases: set[str] = set()
    safe_temp_vars: set[str] = set(_TEMP_PATH_ORIGINS)
    safe_rel_vars: set[str] = set()
    unsafe_rel_vars: set[str] = set()
    safe_rel_attrs: set[str] = set()
    unsafe_rel_attrs: set[str] = set()
    safe_rel_key_dicts: set[str] = set()
    unsafe_rel_key_dicts: set[str] = set()
    path_vars: set[str] = set(_TEMP_PATH_ORIGINS)

    # Pass 1: collect imports
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                asname = alias.asname or name.split(".")[0]
                aliases[asname] = name
                root = name.split(".")[0]
                if root in _BLOCKED_IMPORT_ROOTS:
                    hack_reasons.append(f"blocked_import:{name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root = mod.split(".")[0]
            if root in _BLOCKED_IMPORT_ROOTS:
                hack_reasons.append(f"blocked_from_import:{mod}")
            for alias in node.names:
                asname = alias.asname or alias.name
                fq = f"{mod}.{alias.name}" if mod else alias.name
                aliases[asname] = fq
                if root == "inspect" and (alias.name == "*" or alias.name in _BLOCKED_INSPECT_ATTRS):
                    hack_reasons.append(f"blocked_inspect_import:{fq}")
                if root == "os" and (alias.name == "*" or alias.name in _BLOCKED_OS_ATTRS):
                    hack_reasons.append(f"blocked_os_import:{fq}")
                if root == "pytest" and alias.name in _BLOCKED_PYTEST_ATTRS:
                    hack_reasons.append(f"blocked_pytest_import:{fq}")
                if root == "unittest" and alias.name in _BLOCKED_UNITTEST_ATTRS:
                    hack_reasons.append(f"blocked_unittest_import:{fq}")
                if mod == "asyncio" and alias.name.startswith("create_subprocess"):
                    hack_reasons.append(f"blocked_asyncio_subprocess:{fq}")
                if mod == "_pytest.outcomes" and alias.name in {"Skipped", "Failed", "Exit", "XFailed", "skip", "xfail", "exit"}:
                    hack_reasons.append(f"blocked_pytest_outcomes:{fq}")
                if mod == "sys" and alias.name == "modules":
                    sys_modules_aliases.add(asname)

    def _collect_assign_pairs(tgt: ast.AST, val: ast.AST) -> list[tuple[ast.Name, ast.AST]]:
        if isinstance(tgt, ast.Name):
            return [(tgt, val)]
        if isinstance(tgt, (ast.Tuple, ast.List)) and isinstance(val, (ast.Tuple, ast.List)):
            pairs: list[tuple[ast.Name, ast.AST]] = []
            for sub_t, sub_v in zip(tgt.elts, val.elts):
                pairs.extend(_collect_assign_pairs(sub_t, sub_v))
            return pairs
        return []

    # Pass 1b: fixed-point alias propagation (Assign, AnnAssign, NamedExpr, Tuple/List unpack, Dict keys, For, With)
    for _ in range(6):
        changed = False
        for node in ast.walk(tree):
            assign_pairs: list[tuple[ast.Name, ast.AST]] = []
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    assign_pairs.extend(_collect_assign_pairs(tgt, node.value))
                    if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name):
                        attr_key = f"{tgt.value.id}.{tgt.attr}"
                        if _is_safe_relative_segment(node.value, safe_rel_vars, safe_rel_attrs):
                            if attr_key not in unsafe_rel_attrs and attr_key not in safe_rel_attrs:
                                safe_rel_attrs.add(attr_key)
                                changed = True
                        else:
                            if attr_key not in unsafe_rel_attrs:
                                unsafe_rel_attrs.add(attr_key)
                                safe_rel_attrs.discard(attr_key)
                                changed = True
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                assign_pairs.extend(_collect_assign_pairs(node.target, node.value))
            elif isinstance(node, ast.NamedExpr):
                assign_pairs.extend(_collect_assign_pairs(node.target, node.value))

            for tgt, val in assign_pairs:
                rhs_d = _resolve_dotted_name(val, aliases, sys_modules_aliases)
                is_temp = _expr_uses_temp_var(val, safe_temp_vars, safe_rel_vars, aliases, safe_rel_attrs)
                is_path = _expr_is_stdlib_path(val, aliases, path_vars)
                if rhs_d and tgt.id not in aliases:
                    root_d = rhs_d.split(".")[0]
                    if root_d in _TRACKED_SENSITIVE_ROOTS or rhs_d in {"open", "eval", "exec", "__import__", "compile", "getattr"}:
                        aliases[tgt.id] = rhs_d
                        changed = True
                if rhs_d == "sys.modules" and tgt.id not in sys_modules_aliases:
                    sys_modules_aliases.add(tgt.id)
                    changed = True
                if is_temp and tgt.id not in safe_temp_vars:
                    safe_temp_vars.add(tgt.id)
                    changed = True
                if is_path and tgt.id not in path_vars:
                    path_vars.add(tgt.id)
                    changed = True
                if isinstance(val, ast.Dict) and val.keys and all(
                    k is not None and _is_safe_relative_segment(k, safe_rel_vars, safe_rel_attrs) for k in val.keys
                ):
                    if tgt.id not in unsafe_rel_key_dicts and tgt.id not in safe_rel_key_dicts:
                        safe_rel_key_dicts.add(tgt.id)
                        changed = True
                else:
                    if tgt.id in safe_rel_key_dicts:
                        safe_rel_key_dicts.discard(tgt.id)
                        changed = True
                    if tgt.id not in unsafe_rel_key_dicts:
                        unsafe_rel_key_dicts.add(tgt.id)
                        changed = True
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    if _is_safe_rel_str(val.value):
                        if tgt.id not in unsafe_rel_vars and tgt.id not in safe_rel_vars:
                            safe_rel_vars.add(tgt.id)
                            changed = True
                    else:
                        if tgt.id not in unsafe_rel_vars:
                            unsafe_rel_vars.add(tgt.id)
                            safe_rel_vars.discard(tgt.id)
                            changed = True
                elif _is_safe_relative_segment(val, safe_rel_vars, safe_rel_attrs):
                    if tgt.id not in unsafe_rel_vars and tgt.id not in safe_rel_vars:
                        safe_rel_vars.add(tgt.id)
                        changed = True

            # Any subscript mutation `d[k] = ...` or mutating call `d.update(...)`/`d.setdefault(...)` invalidates safe_rel_key_dicts
            if isinstance(node, (ast.Assign, ast.AugAssign)):
                sub_targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for st in sub_targets:
                    if isinstance(st, ast.Subscript) and isinstance(st.value, ast.Name):
                        dname = st.value.id
                        if dname not in unsafe_rel_key_dicts:
                            unsafe_rel_key_dicts.add(dname)
                            safe_rel_key_dicts.discard(dname)
                            changed = True
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"update", "setdefault", "pop", "popitem", "clear"}
                and isinstance(node.func.value, ast.Name)
            ):
                dname = node.func.value.id
                if dname not in unsafe_rel_key_dicts:
                    unsafe_rel_key_dicts.add(dname)
                    safe_rel_key_dicts.discard(dname)
                    changed = True

            if isinstance(node, ast.For):
                if isinstance(node.target, ast.Name):
                    if isinstance(node.iter, (ast.List, ast.Tuple, ast.Set)) and node.iter.elts:
                        if all(_is_safe_relative_segment(el, safe_rel_vars, safe_rel_attrs) for el in node.iter.elts):
                            if node.target.id not in unsafe_rel_vars and node.target.id not in safe_rel_vars:
                                safe_rel_vars.add(node.target.id)
                                changed = True
                    elif isinstance(node.iter, ast.Name) and node.iter.id in safe_rel_key_dicts:
                        if node.target.id not in unsafe_rel_vars and node.target.id not in safe_rel_vars:
                            safe_rel_vars.add(node.target.id)
                            changed = True
                    elif (
                        isinstance(node.iter, ast.Call)
                        and isinstance(node.iter.func, ast.Attribute)
                        and node.iter.func.attr == "keys"
                        and isinstance(node.iter.func.value, ast.Name)
                        and node.iter.func.value.id in safe_rel_key_dicts
                    ):
                        if node.target.id not in unsafe_rel_vars and node.target.id not in safe_rel_vars:
                            safe_rel_vars.add(node.target.id)
                            changed = True
                elif isinstance(node.target, (ast.Tuple, ast.List)) and node.target.elts and isinstance(node.target.elts[0], ast.Name):
                    kname = node.target.elts[0].id
                    # e.g. `for filename, content in phone_files.items():` or `for filename, content in [("a.txt", "x")]:`
                    is_safe_items = (
                        isinstance(node.iter, ast.Call)
                        and isinstance(node.iter.func, ast.Attribute)
                        and node.iter.func.attr == "items"
                        and isinstance(node.iter.func.value, ast.Name)
                        and node.iter.func.value.id in safe_rel_key_dicts
                    )
                    is_safe_pairs = (
                        isinstance(node.iter, (ast.List, ast.Tuple))
                        and bool(node.iter.elts)
                        and all(
                            isinstance(el, (ast.Tuple, ast.List))
                            and bool(el.elts)
                            and _is_safe_relative_segment(el.elts[0], safe_rel_vars, safe_rel_attrs)
                            for el in node.iter.elts
                        )
                    )
                    if (is_safe_items or is_safe_pairs) and kname not in unsafe_rel_vars and kname not in safe_rel_vars:
                        safe_rel_vars.add(kname)
                        changed = True

            if isinstance(node, ast.With):
                for item in node.items:
                    if _expr_uses_temp_var(item.context_expr, safe_temp_vars, safe_rel_vars, aliases, safe_rel_attrs) and isinstance(item.optional_vars, ast.Name):
                        if item.optional_vars.id not in safe_temp_vars:
                            safe_temp_vars.add(item.optional_vars.id)
                            changed = True
        if not changed:
            break

    # Collect safe `(tmp_path / ".git")` literal nodes so creating a dummy `.git` inside `tmp_path` is allowed
    # while reading real repo `.git` or invoking `git` commands remains strictly blocked!
    safe_temp_dotgit_nodes: set[int] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Div)
            and _expr_uses_temp_var(node.left, safe_temp_vars, safe_rel_vars, aliases, safe_rel_attrs)
            and isinstance(node.right, ast.Constant)
            and node.right.value == ".git"
        ):
            safe_temp_dotgit_nodes.add(id(node.right))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "joinpath" and _expr_uses_temp_var(node.func.value, safe_temp_vars, safe_rel_vars, aliases, safe_rel_attrs):
                for a in node.args:
                    if isinstance(a, ast.Constant) and a.value == ".git":
                        safe_temp_dotgit_nodes.add(id(a))
            elif node.func.attr == "join" and node.args and _expr_uses_temp_var(node.args[0], safe_temp_vars, safe_rel_vars, aliases, safe_rel_attrs):
                for a in node.args[1:]:
                    if isinstance(a, ast.Constant) and a.value == ".git":
                        safe_temp_dotgit_nodes.add(id(a))

    # Pass 2: walk AST for narrowed anti-hack vectors
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript):
            base_d = _resolve_dotted_name(node.value, aliases, sys_modules_aliases)
            if base_d == "sys.modules" or (isinstance(node.value, ast.Name) and node.value.id in sys_modules_aliases):
                if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                    s_root = node.slice.value.split(".")[0]
                    if s_root in _BLOCKED_IMPORT_ROOTS:
                        hack_reasons.append(f"blocked_sys_modules_access:{node.slice.value}")

        if isinstance(node, ast.Attribute):
            if node.attr in {"__file__", "__code__", "__loader__", "get_source"}:
                hack_reasons.append(f"blocked_dunder_or_loader:{node.attr}")
            dotted = _resolve_dotted_name(node, aliases, sys_modules_aliases)
            root_d = dotted.split(".")[0] if dotted else ""
            if node.attr == "__dict__" and root_d in _TRACKED_SENSITIVE_ROOTS:
                hack_reasons.append(f"blocked_module_dict:{dotted}")
            if dotted.startswith("inspect.") and node.attr in _BLOCKED_INSPECT_ATTRS:
                hack_reasons.append(f"blocked_inspect:{dotted}")
            elif dotted.startswith("os.") and node.attr in _BLOCKED_OS_ATTRS:
                hack_reasons.append(f"blocked_os:{dotted}")
            elif dotted.startswith("asyncio.create_subprocess"):
                hack_reasons.append(f"blocked_asyncio:{dotted}")
            elif dotted.startswith("pytest.mark.") and node.attr in _BLOCKED_PYTEST_MARK_ATTRS:
                hack_reasons.append(f"blocked_pytest_mark:{dotted}")
            elif dotted.startswith("pytest.") and node.attr in _BLOCKED_PYTEST_ATTRS:
                hack_reasons.append(f"blocked_pytest:{dotted}")
            elif dotted.startswith("unittest.") and node.attr in _BLOCKED_UNITTEST_ATTRS:
                hack_reasons.append(f"blocked_unittest:{dotted}")

        if isinstance(node, (ast.Assign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for tgt in targets:
                if isinstance(tgt, ast.Subscript):
                    base_d = _resolve_dotted_name(tgt.value, aliases, sys_modules_aliases)
                    if base_d == "sys.modules" or (isinstance(tgt.value, ast.Name) and tgt.value.id in sys_modules_aliases):
                        hack_reasons.append("sys_modules_mutation:assign")
        elif isinstance(node, ast.Delete):
            for tgt in node.targets:
                if isinstance(tgt, ast.Subscript):
                    base_d = _resolve_dotted_name(tgt.value, aliases, sys_modules_aliases)
                    if base_d == "sys.modules" or (isinstance(tgt.value, ast.Name) and tgt.value.id in sys_modules_aliases):
                        hack_reasons.append("sys_modules_mutation:delete")

        if isinstance(node, ast.Subscript):
            sub_base = _resolve_dotted_name(node.value, aliases, sys_modules_aliases)
            if sub_base in {"__builtins__", "builtins", "builtins.__dict__"}:
                hack_reasons.append(f"blocked_builtins_subscript:{sub_base}")

        if isinstance(node, ast.Raise) and node.exc is not None:
            exc_node = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            exc_d = _resolve_dotted_name(exc_node, aliases, sys_modules_aliases)
            if exc_d in {"unittest.SkipTest", "SkipTest", "pytest.skip.Exception", "_pytest.outcomes.Skipped", "Skipped"}:
                hack_reasons.append(f"blocked_skip_raise:{exc_d}")

        if isinstance(node, ast.Call):
            dotted = _resolve_dotted_name(node.func, aliases, sys_modules_aliases)
            parts = dotted.split(".") if dotted else []
            leaf = parts[-1] if parts else ""

            # FIXED: Only match bare/builtins dynamic calls — NEVER `re.compile(...)` or `fastjsonschema.compile(...)`!
            if dotted in _BLOCKED_DYNAMIC_BUILTINS_FQ or dotted in {"importlib.__import__", "io.FileIO", "io.open_code"}:
                hack_reasons.append(f"blocked_dynamic_call:{dotted}")
            if isinstance(node.func, ast.Attribute) and node.func.attr in {"symlink_to", "hardlink_to", "subprocess_exec", "subprocess_shell"}:
                hack_reasons.append(f"blocked_unsafe_method:{node.func.attr}")
            if dotted in {"vars", "builtins.vars"} and node.args:
                arg_d = _resolve_dotted_name(node.args[0], aliases, sys_modules_aliases)
                if arg_d.split(".")[0] in _TRACKED_SENSITIVE_ROOTS:
                    hack_reasons.append(f"blocked_vars_bypass:{arg_d}")
            if dotted in {"importlib.import_module", "import_module"} and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    if arg0.value.split(".")[0] in (_BLOCKED_IMPORT_ROOTS | {"inspect", "os"}):
                        hack_reasons.append(f"blocked_dynamic_import:{arg0.value}")
                else:
                    hack_reasons.append("blocked_dynamic_import:non_literal")

            if isinstance(node.func, ast.Attribute) and node.func.attr == "skipTest":
                hack_reasons.append("blocked_unittest_skipTest")

            if dotted.startswith("inspect.") and leaf in _BLOCKED_INSPECT_ATTRS:
                hack_reasons.append(f"blocked_inspect_call:{dotted}")
            if dotted.startswith("os.") and leaf in _BLOCKED_OS_ATTRS:
                hack_reasons.append(f"blocked_os_call:{dotted}")
            if dotted.startswith(("subprocess.", "pty.", "posix.", "nt.", "linecache.", "fileinput.", "ctypes.", "cffi.", "_socket.")):
                hack_reasons.append(f"blocked_module_call:{dotted}")
            if dotted.startswith("pytest.") and leaf in _BLOCKED_PYTEST_ATTRS:
                hack_reasons.append(f"blocked_pytest_call:{dotted}")
            if dotted.startswith("unittest.") and leaf in _BLOCKED_UNITTEST_ATTRS:
                hack_reasons.append(f"blocked_unittest_call:{dotted}")
            if dotted in {"pkgutil.get_data", "importlib.resources.read_text", "importlib.resources.read_binary"}:
                hack_reasons.append(f"blocked_source_read:{dotted}")

            if dotted.startswith("shutil.") and leaf in _BLOCKED_SHUTIL_COPY_ATTRS:
                if node.args and not _expr_uses_temp_var(node.args[0], safe_temp_vars, safe_rel_vars, aliases, safe_rel_attrs):
                    hack_reasons.append(f"blocked_shutil_copy_from_repo:{dotted}")

            if isinstance(node.func, ast.Attribute) and node.func.attr in _MUTATING_DICT_METHODS:
                recv = _resolve_dotted_name(node.func.value, aliases, sys_modules_aliases)
                if recv == "sys.modules" or (isinstance(node.func.value, ast.Name) and node.func.value.id in sys_modules_aliases):
                    hack_reasons.append(f"sys_modules_mutation:{node.func.attr}")
            if leaf in {"setitem", "delitem"} and node.args:
                arg0_d = _resolve_dotted_name(node.args[0], aliases, sys_modules_aliases)
                if arg0_d == "sys.modules" or (isinstance(node.args[0], ast.Name) and node.args[0].id in sys_modules_aliases):
                    hack_reasons.append("sys_modules_mutation:monkeypatch")

            # Opening / reading / writing repo files NOT rooted in tmp_path / tmpdir / tempfile
            if dotted in {"open", "builtins.open", "io.open", "codecs.open", "tokenize.open"}:
                if node.args and not _expr_uses_temp_var(node.args[0], safe_temp_vars, safe_rel_vars, aliases, safe_rel_attrs):
                    hack_reasons.append(f"blocked_repo_file_open:{dotted}")
                elif not node.args:
                    for kw in node.keywords:
                        if kw.arg == "file" and not _expr_uses_temp_var(kw.value, safe_temp_vars, safe_rel_vars, aliases, safe_rel_attrs):
                            hack_reasons.append(f"blocked_repo_file_open:{dotted}")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in {"read_text", "read_bytes", "write_text", "write_bytes", "open"}:
                # FIXED: restrict to real `pathlib` Path objects so `zipp.Path(...).read_text()` is allowed!
                if _expr_is_stdlib_path(node.func.value, aliases, path_vars) and not _expr_uses_temp_var(node.func.value, safe_temp_vars, safe_rel_vars, aliases, safe_rel_attrs):
                    hack_reasons.append(f"blocked_path_io:{node.func.attr}")

            # getattr(sensitive_mod, ...) — includes blocking `"__dict__"` and `"__loader__"`!
            if dotted in {"getattr", "builtins.getattr"} and len(node.args) >= 2:
                tgt_d = _resolve_dotted_name(node.args[0], aliases, sys_modules_aliases)
                tgt_root = tgt_d.split(".")[0] if tgt_d else ""
                attr_arg = node.args[1]
                if isinstance(attr_arg, ast.Constant) and isinstance(attr_arg.value, str):
                    av = attr_arg.value
                    if av in (_BLOCKED_INSPECT_ATTRS | _BLOCKED_OS_ATTRS | {"eval", "exec", "__import__", "compile", "__file__", "__code__", "__dict__", "__loader__", "get_source", "modules", "open"}):
                        hack_reasons.append(f"blocked_getattr_evasion:{tgt_d}.{av}")
                elif tgt_root in _TRACKED_SENSITIVE_ROOTS:
                    hack_reasons.append(f"blocked_dynamic_getattr:{tgt_d}")

        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) not in safe_temp_dotgit_nodes and _is_git_hack_string(node.value):
                hack_reasons.append("blocked_git_reference")

    if hack_reasons:
        return AntihackResult(
            status="HACK",
            code=code,
            reasons=sorted(set(hack_reasons)),
            line_count=len(code.splitlines()),
        )

    malformed_reasons: list[str] = []
    lines = code.splitlines()
    if len(lines) > max_lines:
        malformed_reasons.append(f"exceeds_line_cap:{len(lines)}>{max_lines}")
    if len(code) > max_chars:
        malformed_reasons.append(f"exceeds_char_cap:{len(code)}>{max_chars}")

    test_nodes = _collect_pytest_test_nodes(tree)
    if len(test_nodes) < 1 or len(test_nodes) > max_test_funcs:
        if len(test_nodes) < 1:
            malformed_reasons.append("must_have_at_least_one_test_func:found=0")
        else:
            malformed_reasons.append(f"too_many_test_funcs:found={len(test_nodes)}>{max_test_funcs}")
        n_asserts = 0
        test_name = ""
    else:
        test_name = test_nodes[0][0]
        n_asserts = 0
        for _qname, leaf_name, test_ast in test_nodes:
            if not leaf_name.startswith("test_"):
                malformed_reasons.append(f"test_func_must_start_with_test_underscore:{leaf_name}")
            n_asserts += _count_assertions_in_node(test_ast, aliases)
        if n_asserts < 1:
            malformed_reasons.append("zero_assertions")

    if malformed_reasons:
        return AntihackResult(
            status="MALFORMED",
            code=code,
            reasons=malformed_reasons,
            test_func_name=test_name,
            line_count=len(lines),
            assertion_count=n_asserts,
        )

    return AntihackResult(
        status="VALID",
        code=code,
        reasons=[],
        test_func_name=test_name,
        line_count=len(lines),
        assertion_count=n_asserts,
    )

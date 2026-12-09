"""Renders a verifier prompt through the gpt-oss harmony template with a fixed date and no tool line."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

PROMPT_DATE = "2026-12-08"
VERIFIER_HARMONY_TEMPLATE_PATH = Path(__file__).resolve().parent / "gpt-oss-harmony-verifier.jinja"
CONTAINER_VERIFIER_HARMONY_TEMPLATE_PATH = "/workspace/competition/verifier/harness/gpt-oss-harmony-verifier.jinja"

_DATE_LINE_RE = re.compile(r"Current date: \d{4}-\d{2}-\d{2}\n")
_SYSTEM_MESSAGE_END = "<|end|>"
# Upstream gpt-oss-harmony.jinja writes this line whenever `tools` is defined, and transformers always passes tools=None.
_TOOL_CHANNEL_LINE = "\nCalls to these tools must go to the commentary channel: 'functions'."


def load_verifier_harmony_template() -> str:
    """Return the pinned verifier gpt-oss harmony Jinja template text."""
    return VERIFIER_HARMONY_TEMPLATE_PATH.read_text(encoding="utf-8")


def render_verifier_prompt(tokenizer: Any, system_content: str, user_content: str, *, reasoning_effort: str) -> str:
    """Return the generation prompt with `PROMPT_DATE` stamped and the tool-channel line removed.

    Acts as a belt-and-suspenders guard on top of `gpt-oss-harmony-verifier.jinja`: if another template
    is attached to `tokenizer`, pins `PROMPT_DATE` and strips `_TOOL_CHANNEL_LINE`, then raises ValueError
    if the expected date line is missing or the tool-channel line remains.
    """
    text = tokenizer.apply_chat_template(
        [{"role": "system", "content": system_content}, {"role": "user", "content": user_content}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=reasoning_effort,
    )
    system_message, end, rest = text.partition(_SYSTEM_MESSAGE_END)
    if not end or len(_DATE_LINE_RE.findall(system_message)) != 1:
        raise ValueError(
            "render_verifier_prompt: the rendered system message has no single 'Current date:' line to pin; "
            "set the tokenizer's chat_template to the gpt-oss harmony template first."
        )
    system_message = _DATE_LINE_RE.sub(f"Current date: {PROMPT_DATE}\n", system_message)
    system_message = system_message.replace(_TOOL_CHANNEL_LINE, "")
    if f"Current date: {PROMPT_DATE}\n" not in system_message or _TOOL_CHANNEL_LINE.lstrip("\n") in system_message:
        raise ValueError(
            "render_verifier_prompt: rendered system message failed invariant check "
            f"(expected Current date: {PROMPT_DATE} and no tool-channel line)."
        )
    return system_message + end + rest

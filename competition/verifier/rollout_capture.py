"""Lossless records for one tokenized prompt and one vLLM completion."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

_ANALYSIS = re.compile(r"<\|channel\|>analysis<\|message\|>(.*?)(?:<\|end\|>|<\|return\|>|$)", re.S)
_FINAL = re.compile(r"<\|channel\|>final<\|message\|>(.*?)(?:<\|end\|>|<\|return\|>|<\|call\|>|$)", re.S)


def _last_channels(raw_text: str) -> tuple[str, str]:
    """Preserve the existing scorer's last-channel interpretation separately from the full token trace."""
    cut = raw_text
    for marker in ("<|return|>", "<|endoftext|>", "<|call|>"):
        cut = cut.partition(marker)[0]
    analysis = _ANALYSIS.findall(cut)
    finals = _FINAL.findall(cut)
    final = finals[-1].strip() if finals else ""
    if not final and "<|channel|>" not in cut:
        final = cut.strip()
    return analysis[-1].strip() if analysis else "", final


def _require_ids(ids: Any, name: str, count: int) -> None:
    if not isinstance(ids, list) or not ids or any(type(t) is not int or t < 0 for t in ids):
        raise ValueError(f"Missing or invalid {name}. Use a vLLM server supporting return_token_ids.")
    if type(count) is not int or len(ids) != count:
        raise ValueError(f"{name} has {len(ids)} tokens but vLLM reported {count}.")


def capture_completion(
    body: dict[str, Any], response: dict[str, Any], *, legacy_truncation: bool = False
) -> dict[str, Any]:
    """Check the engine's ids and preserve every channel, including any partial final turn."""
    (choice,) = response["choices"]
    prompt = choice.get("prompt_token_ids")
    echoed_prompt = response.get("prompt_token_ids")
    if prompt is None:
        prompt = echoed_prompt
    elif echoed_prompt is not None and echoed_prompt != prompt:
        raise ValueError("Conflicting prompt_token_ids returned by vLLM.")
    completion = choice.get("token_ids")
    usage = response["usage"]
    _require_ids(prompt, "prompt_token_ids", usage["prompt_tokens"])
    _require_ids(completion, "token_ids", usage["completion_tokens"])
    if prompt != body["prompt"]:
        raise ValueError("vLLM served prompt ids different from the submitted prompt.")
    raw = choice.get("text")
    if not isinstance(raw, str):
        raise ValueError("Completion has no raw text.")
    reason = choice.get("finish_reason")
    if reason not in ("stop", "length"):
        raise ValueError(f"Unexpected completion finish_reason: {reason!r}")
    if "max_tokens" in body and len(completion) > body["max_tokens"]:
        raise ValueError("Completion exceeds requested max_tokens.")
    # A stop token can be the final allowed token. Only opt into the old count rule for historical replay.
    truncated = reason == "length" or (legacy_truncation and len(completion) == body["max_tokens"])
    reasoning, content = _last_channels(raw)
    prompt_bytes = json.dumps(prompt, separators=(",", ":")).encode()
    return {
        # The legacy loop metric changes its behavior when a row contains "raw_text".
        "raw_completion_text": raw,
        "raw_text_len": len(raw),
        "content": content,
        "reasoning_content": reasoning,
        "finish_reason": reason,
        "hit_max_tokens": truncated,
        "truncated_length": truncated,
        "is_truncated": truncated,
        "is_abstain": not truncated and content == "PASS",
        "has_call_token": "<|call|>" in raw,
        "input_tokens": len(prompt),
        "output_tokens": len(completion),
        "prompt_token_ids": body["prompt"],
        "prompt_token_ids_sha256": hashlib.sha256(prompt_bytes).hexdigest(),
        "completion_token_ids": completion,
        "stop_reason": choice.get("stop_reason"),
        "sampling_seed": body["seed"],
    }

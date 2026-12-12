"""Lossless records for one tokenized prompt and one vLLM completion."""

from __future__ import annotations

import hashlib
import json
from typing import Any


def _require_ids(ids: Any, name: str, count: int) -> None:
    if not isinstance(ids, list) or not ids or any(type(t) is not int or t < 0 for t in ids):
        raise ValueError(f"Missing or invalid {name}. Use a vLLM server supporting return_token_ids.")
    if len(ids) != count:
        raise ValueError(f"{name} has {len(ids)} tokens but vLLM reported {count}.")


def capture_completion(body: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
    """Check the engine's ids and preserve every channel, including any partial final turn."""
    (choice,) = response["choices"]
    prompt = choice.get("prompt_token_ids")
    if prompt is None:
        prompt = response.get("prompt_token_ids")
    completion = choice.get("token_ids")
    usage = response["usage"]
    _require_ids(prompt, "prompt_token_ids", usage["prompt_tokens"])
    _require_ids(completion, "token_ids", usage["completion_tokens"])
    if prompt != body["prompt"]:
        raise ValueError("vLLM served prompt ids different from the submitted prompt.")
    if not isinstance(choice.get("text"), str) or not choice.get("finish_reason"):
        raise ValueError("Completion has no raw text or finish reason.")
    prompt_bytes = json.dumps(prompt, separators=(",", ":")).encode()
    return {
        # The legacy loop metric changes its behavior when a row contains "raw_text".
        "raw_completion_text": choice["text"],
        "prompt_token_ids": body["prompt"],
        "prompt_token_ids_sha256": hashlib.sha256(prompt_bytes).hexdigest(),
        "completion_token_ids": completion,
        "stop_reason": choice.get("stop_reason"),
        "sampling_seed": body["seed"],
    }

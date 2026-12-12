"""Verify token identity and preservation of incomplete and multi-channel vLLM turns."""

from __future__ import annotations

import hashlib
import json
import unittest

if __package__:
    from .rollout_capture import capture_completion
else:
    from rollout_capture import capture_completion


class RolloutCaptureTest(unittest.TestCase):
    def setUp(self):
        self.body = {"prompt": [200006, 42], "seed": 123, "return_token_ids": True}
        self.choice = {
            "prompt_token_ids": [200006, 42],
            "token_ids": [47, 81, 200002],
            "text": (
                "<|channel|>analysis<|message|> one\n<|end|>"
                "<|start|>assistant<|channel|>analysis<|message|> two <|end|>"
                "<|start|>assistant<|channel|>final<|message|>PASS<|return|>"
            ),
            "finish_reason": "stop",
            "stop_reason": 200002,
        }
        self.response = {"choices": [self.choice], "usage": {"prompt_tokens": 2, "completion_tokens": 3}}

    def test_round_trip_keeps_both_analysis_blocks_and_engine_ids(self):
        row = json.loads(json.dumps(capture_completion(self.body, self.response)))
        self.assertEqual(row["raw_completion_text"], self.choice["text"])
        self.assertNotIn("raw_text", row)
        self.assertEqual(row["prompt_token_ids_sha256"], hashlib.sha256(b"[200006,42]").hexdigest())
        self.assertEqual(row["prompt_token_ids"] + row["completion_token_ids"], [200006, 42, 47, 81, 200002])
        self.assertEqual(row["sampling_seed"], 123)
        self.assertEqual(row["stop_reason"], 200002)

    def test_length_stop_preserves_unfinished_text_and_no_synthetic_terminal_id(self):
        self.response["prompt_token_ids"] = self.choice.pop("prompt_token_ids")
        self.choice.update(text="<|channel|>analysis<|message|>partial ", token_ids=[1, 2, 3], finish_reason="length")
        del self.choice["stop_reason"]
        row = capture_completion(self.body, self.response)
        self.assertEqual(row["raw_completion_text"], self.choice["text"])
        self.assertEqual(row["completion_token_ids"], [1, 2, 3])
        self.assertIsNone(row["stop_reason"])

    def test_missing_ids_and_count_mismatch_are_rejected(self):
        for key in ("prompt_token_ids", "token_ids"):
            for invalid in (None, [], [1], [1, True, 3], [1, 2, -1]):
                with self.subTest(key=key, invalid=invalid), self.assertRaisesRegex(ValueError, key):
                    capture_completion(self.body, {**self.response, "choices": [{**self.choice, key: invalid}]})

    def test_different_prompt_with_same_length_is_rejected(self):
        self.choice["prompt_token_ids"] = [200006, 43]
        with self.assertRaisesRegex(ValueError, "served prompt ids"):
            capture_completion(self.body, self.response)

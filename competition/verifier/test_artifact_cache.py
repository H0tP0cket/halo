"""Regression tests for stale, partial, corrupt and duplicated shard data."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

if __package__:
    from . import hf_vllm_runner as runner
    from .artifact_cache import (
        cache_hit,
        fingerprint,
        publish_cache,
        require_keys,
        validate_prompts,
        validate_rollouts,
    )
else:
    import hf_vllm_runner as runner
    from artifact_cache import cache_hit, fingerprint, publish_cache, require_keys, validate_prompts, validate_rollouts


class CacheTests(unittest.TestCase):
    def test_both_hashes_required(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "shard.jsonl"
            p.write_text('{"a":1}\n')
            inputs = {"model": "m", "temp": 0.6, "prompt": "abc", "grader": "g1", "seed": 42}
            digest = fingerprint(inputs)
            self.assertFalse(cache_hit(p, digest))
            publish_cache(p, digest)
            self.assertTrue(cache_hit(p, fingerprint(dict(reversed(inputs.items())))))
            for k in inputs:
                self.assertFalse(cache_hit(p, fingerprint({**inputs, k: "new"})))
            p.write_text('{"a":2}\n')
            self.assertFalse(cache_hit(p, digest))
            p.with_name(p.name + ".cache.json").write_text("{")
            self.assertFalse(cache_hit(p, digest))

    def test_same_count_wrong_members(self):
        a, b, c = [{"k": i} for i in range(3)]
        require_keys([a, b], [b, a], ("k",))
        for out, want in (([a, c], [a, b]), ([a, a], [a, b]), ([a, b], [a, a])):
            with self.assertRaises(ValueError):
                require_keys(out, want, ("k",))

    def test_rollout_provenance(self):
        p = {"prompt_idx": 2, "instance_id": "issue", "candidate_patch_sha256": "p", "pack_sha256": "s"}
        with self.assertRaises(ValueError):
            validate_prompts([p, dict(p, prompt_idx="2")])
        r = dict(p, model="m", sample_idx=1)
        validate_rollouts([r], [(p, 1)], "m")
        for k in r:
            with self.assertRaises(ValueError):
                validate_rollouts([dict(r, **{k: "stale"})], [(p, 1)], "m")


class GenerationIntegrationTest(unittest.TestCase):
    """Exercise the actual HF shard path with the model and HTTP server replaced."""

    def test_rollout_reuse_checks_weights_sampling_and_output(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            model = d / "weights"
            model.mkdir()
            weights = model / "model.safetensors"
            weights.write_bytes(b"ab")
            p = {
                "instance_id": "a",
                "repo": "r",
                "prompt_idx": 1,
                "candidate_is_clean": False,
                "system_content": "s",
                "user_content": "u",
            }
            (d / "in_shard_0.jsonl").write_text(json.dumps(p))
            (d / "gpt-oss-harmony-verifier.jinja").write_text("template")
            args = SimpleNamespace(
                job_dir=folder,
                shard_idx=0,
                k_broken=1,
                k_clean=1,
                seed_base=42,
                model_id=str(model),
                temperature=0.6,
                top_p=0.95,
                max_new_tokens=2,
                concurrency=1,
            )
            tok = MagicMock()
            tok.apply_chat_template.return_value = "Current date: 2026-12-10\n<|end|>"
            tok.convert_tokens_to_ids.return_value = 5
            tok.encode.return_value = [11, 20]
            server = MagicMock()
            server.__enter__.return_value = server
            server.status = 200
            calls = []
            completion = [7, 5]

            def respond(req, timeout):
                if not isinstance(req, str):
                    body = json.loads(req.data)
                    if body["max_tokens"] == 2:
                        self.assertTrue(body["return_token_ids"])
                        calls.append(body)
                        server.read.return_value = json.dumps(
                            {
                                "usage": {"prompt_tokens": 2, "completion_tokens": 2},
                                "choices": [
                                    {
                                        "prompt_token_ids": body["prompt"],
                                        "token_ids": completion,
                                        "text": "PASS",
                                        "finish_reason": "stop",
                                    }
                                ],
                            }
                        ).encode()
                return server

            fake = MagicMock()
            fake.AutoTokenizer.from_pretrained.return_value = tok
            with (
                patch.dict(sys.modules, {"transformers": fake}),
                patch.object(sys, "path", list(sys.path)),
                patch("importlib.metadata.version", return_value="1.0"),
                patch.object(runner.subprocess, "Popen") as proc,
                patch.object(runner.urllib.request, "urlopen", side_effect=respond),
            ):
                proc.return_value.poll.return_value = None
                runner._worker_rollout(args)
                runner._worker_rollout(args)
                self.assertEqual(len(calls), 1)
                out = d / "shard_0.jsonl"
                self.assertTrue(json.loads(out.read_text())["is_abstain"])
                self.assertEqual(json.loads(out.read_text())["completion_token_ids"], [7, 5])
                args.seed_base += 1
                runner._worker_rollout(args)
                self.assertEqual(calls[-1]["seed"], 143)
                weights.write_bytes(b"cd")
                runner._worker_rollout(args)
                out.write_text("{}\n")
                runner._worker_rollout(args)
                self.assertEqual(len(calls), 4)
                args.seed_base += 1
                completion.pop()
                archived = out.read_bytes()
                with self.assertRaisesRegex(ValueError, "token_ids has 1 tokens"):
                    runner._worker_rollout(args)
                self.assertEqual(out.read_bytes(), archived)

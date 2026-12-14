"""Run the submission adapter and the actual validation worker with a local HTTP test double."""

import io
import json
import os
import runpy
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

if __package__:
    from . import submission_generation as generation
else:
    import submission_generation as generation


class SubmissionGenerationTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        self.python = root / "bin" / "python"
        self.python.parent.mkdir()
        (root / "pyvenv.cfg").touch()
        self.nccl = root / "lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2"
        self.nccl.parent.mkdir(parents=True)
        self.nccl.touch()
        for p in (self.python, self.python.with_name("vllm")):
            p.touch(mode=0o700)
        model = root / "model"
        model.mkdir()
        (model / "config.json").write_text("{}")
        prompts = [
            {
                "instance_id": "fixture",
                "repo": "example/test",
                "arm": "pre_plus_diff",
                "prompt_idx": i,
                "candidate_patch_sha256": str(i),
                "candidate_is_clean": i == 11,
                "pack_sha256": f"pack-{i}",
                "system_content": "system",
                "user_content": f"question {i}",
            }
            for i in (11, 5)
        ]
        self.settings = {
            "model_id": str(model),
            "prompts": prompts,
            "seeds": [43, 42, 44],
            "max_new_tokens": 3072,
            "temperature": 0.6,
            "top_p": 0.95,
            "reasoning_effort": "medium",
            "thinking_token_budget": None,
            "ban_call_token": True,
            "vllm_python": str(self.python),
        }

    def _run(self, *, reject_bias=False, corrupt=False):
        tokenizer = MagicMock()
        tokenizer.convert_tokens_to_ids.side_effect = {
            "<|call|>": 200012,
            "<|return|>": 200002,
            "<|endoftext|>": 199999,
        }.__getitem__

        def render(messages, **kwargs):
            self.assertEqual(kwargs, {"reasoning_effort": "medium", "add_generation_prompt": True, "tokenize": False})
            return "Current date: 2026-12-12\n<|end|>" + messages[1]["content"]

        def encode(text, *, add_special_tokens):
            self.assertFalse(add_special_tokens)
            self.assertTrue(text.startswith("Current date: 2026-12-08\n<|end|>question "))
            return [8, int(text.rsplit(" ", 1)[-1])]

        tokenizer.apply_chat_template.side_effect = render
        tokenizer.encode.side_effect = encode
        transformers = MagicMock()
        transformers.AutoTokenizer.from_pretrained.return_value = tokenizer

        def reply(request, timeout):
            response = MagicMock()
            response.__enter__.return_value = response
            response.status = 200
            if isinstance(request, str):
                return response
            body = json.loads(request.data)
            if reject_bias:
                raise urllib.error.HTTPError(request.full_url, 400, "rejected", {}, io.BytesIO(b"unsupported"))
            self.assertEqual(body["logit_bias"], {"200012": -100.0})
            self.assertEqual(body["stop_token_ids"], [199999, 200002])
            if body["max_tokens"] == 4:
                response.read.return_value = b"{}"
                return response
            self.assertEqual(body["max_tokens"], 3072)
            self.assertEqual((body["temperature"], body["top_p"], body["top_k"], body["min_p"]), (0.6, 0.95, -1, 0.0))
            self.assertTrue(body["return_token_ids"])
            self.assertFalse(body["skip_special_tokens"])
            self.assertNotIn("thinking_token_budget", body)
            response.read.return_value = json.dumps(
                {
                    "choices": [
                        {
                            "prompt_token_ids": body["prompt"],
                            "token_ids": [7, 200002],
                            "text": "<|channel|>final<|message|>PASS<|return|>",
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 2},
                }
            ).encode()
            return response

        def run(command, *, env, check):
            self.assertTrue(check)
            self.assertEqual(command[0], str(self.python))
            self.assertEqual(env["PATH"].split(os.pathsep)[0], str(self.python.parent))
            self.assertEqual(env["VLLM_NCCL_SO_PATH"], str(self.nccl))
            self.assertEqual(env["LD_LIBRARY_PATH"].split(os.pathsep)[0], str(self.nccl.parent))
            self.assertEqual(env["VIRTUAL_ENV"], str(self.python.parent.parent))
            if command[-1] == "--verify":
                self.assertTrue(Path(command[1]).is_file())
                return
            with (
                patch.dict(sys.modules, {"transformers": transformers}),
                patch.object(sys, "path", [str(Path(command[1]).parent), *sys.path]),
                patch.object(sys, "argv", command[1:]),
                patch("subprocess.Popen") as server,
                patch("urllib.request.urlopen", side_effect=reply),
                patch("importlib.metadata.version", return_value="0.32.0"),
                patch("time.sleep"),
            ):
                server.return_value.poll.return_value = None
                runpy.run_path(command[1], run_name="__main__")
                if "base_snapshot" in self.settings:
                    transformers.AutoTokenizer.from_pretrained.assert_called_once_with(str(self.settings["base_snapshot"]))
                self.assertIn("triton", server.call_args.args[0])
                server.return_value.terminate.assert_called_once()
            if corrupt:
                output = Path(command[command.index("--out-dir") + 1]) / "merged_rollouts.jsonl"
                lines = output.read_text().splitlines()
                lines[0] = json.dumps(dict(json.loads(lines[0]), sampling_seed=1))
                output.write_text("\n".join(lines))

        with patch.object(generation.subprocess, "run", side_effect=run) as invoke:
            result = generation.generate_vllm(**self.settings)
        self.assertEqual(invoke.call_count, 2)
        return result

    def test_worker_contract(self):
        self.settings["base_snapshot"] = self.python.parent.parent / "base"
        self.settings["base_snapshot"].mkdir()
        rows = self._run()
        self.assertEqual(len(rows), 6)
        for i, r in enumerate(rows):
            self.assertEqual(r["prompt_idx"], [5, 11][i % 2])
            self.assertEqual(r["seed"], self.settings["seeds"][i // 2])
            self.assertEqual(r["sampling_seed"], r["seed"] * 100003 + r["prompt_idx"])
            self.assertEqual(r["prompt_token_ids"], [8, r["prompt_idx"]])
            self.assertEqual(r["content"], "PASS")
            self.assertTrue(r["is_abstain"])

    def test_rejected_bias_aborts_without_fallback(self):
        with self.assertRaisesRegex(RuntimeError, "logit_bias"):
            self._run(reject_bias=True)

    def test_detects_modified_worker_seed(self):
        with self.assertRaisesRegex(ValueError, "sampling seed"):
            self._run(corrupt=True)

    def test_no_implicit_fallback_or_ignored_options(self):
        for key, value in (("ban_call_token", False), ("reasoning_effort", "low"), ("seeds", [42, 42])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                generation.generate_vllm(**{**self.settings, key: value})
        self.python.with_name("vllm").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "--vllm-python"):
            generation.generate_vllm(**self.settings)

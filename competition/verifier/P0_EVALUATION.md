# Reproducing the paired verifier evaluation

The training interpreter grades offline snapshots. A separate interpreter serves the BF16 model
with the vLLM release and Harmony patches used for validation. Substituting the raw quantized
base changes the comparison.

## Prepare the runtime

Use the public Halo Hopper 1.3.0 training image on one H200. Point `VLLM_PYTHON` to the
absolute path of a Halo-patched vLLM 0.32.0 Python on this node, or apply this separate image
preparation step from the checkout root with a fresh scratch directory. It downloads wheels
and leaves the training environment intact. No restart is required.

```bash
bash competition/verifier/prepare_eval_engine.sh /tmp/verifier-engine
export VLLM_PYTHON=/tmp/verifier-engine/bin/python
```

The script follows `Dockerfile.vllm` for the source edits and NCCL override. Save the resolved
package versions with run logs. Budget scratch for wheels, the model cache, snapshots and
a second BF16 copy under /tmp when merging. Run untrusted repository code and generated tests
in a disposable, isolated worker without credentials. The Python network guard alone is
insufficient isolation.

## Score one model

Set `MODEL` to `unsloth/gpt-oss-20b-BF16` for Base or the complete trained checkpoint ID.
Set `DATA` to the packaged dataset ID or its local directory. Use distinct output paths for
each run. The command makes no installs or uploads.

```bash
python competition/verifier/eval_submission.py --model "$MODEL" --dataset "$DATA" \
  --arm pre_plus_diff --engine vllm --vllm-python "$VLLM_PYTHON" \
  --seeds 42 43 44 --out /tmp/verifier-result.json
```

For paired results replace `--model "$MODEL"` with
`--base-model unsloth/gpt-oss-20b-BF16 --trained-model "$MODEL"`.
Use medium reasoning without a thinking cap, 3,072 output tokens, temperature 0.6 and top-p
0.95. The call token is suppressed. Each draw uses 100003 times the seed plus the frozen
prompt index. The `none` arm is a patch-blind diagnostic. Transformers generation is a separate
diagnostic. Keep wheel-dependent Dev results separate from this zero-install benchmark.

## Build artifacts before distribution

Keep the held-out split sealed during development. The packager checks the frozen roster
and regenerates prompts from the archived base and candidate patches. Use empty output
directories. Only the prompt text goes into the model. The dataset also holds grader-only
solutions and targets.

```bash
python competition/verifier/package_hf_eval_dataset.py --splits-dir "$LOCKED_DIR" --out-dir "$BUNDLE"
python competition/verifier/package_adapter_chain.py --adapter "$CHILD" --parent "$PARENT" --out "$EXPORT"
```

Repeat `--parent` oldest first for multiple ancestors. Omit it for a single-stage model.
Preserve the recorded run/checkpoint suffix or supply a cached snapshot of the recorded Hub ID.
Legacy manifests only identify paths. Verify each weight digest independently. Keep the complete
export including `parents/`. The verifier merges the chain in order. A generic PEFT loader may
only load the last adapter. Neither command publishes artifacts.

Before reporting a score, check the complete command from a clean checkout with a nonsealed
fixture on the target image. Check setup duration, model and artifact digests, output count,
execution errors and isolation. CPU tests alone cannot certify GPU parity.

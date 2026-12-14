# Score Patch Replay

Run from this checkout inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with one visible H200. Use a disposable worker with no credentials or private mounts. The grader runs third-party Python and generated tests. Restrict outbound traffic at the worker boundary. The Python network guard alone cannot isolate this code.

## Prepare the worker once

Mount a large scratch volume at `/data`. Allow space for the BF16 weights, a second copy during LoRA merging, engine wheels and extracted repositories. Check disk, RAM and GPU availability first.

```bash
df -h /data
free -h
nvidia-smi
mkdir -p /data/tmp /data/hf
export TMPDIR=/data/tmp HF_HOME=/data/hf
bash competition/verifier/prepare_eval_engine.sh /tmp/verifier-engine
```

Preparation downloads dependencies into a new environment and applies the checkout's vLLM patches. If the worker already has the isolated Halo vLLM 0.32.0 environment, skip preparation and pass its interpreter with `--vllm-python /absolute/path/to/bin/python`. The scorer uses the training image's Python for grading and the separate interpreter for generation. It needs local port 8000 free.

## Run one evaluation

```bash
python competition/verifier/release/eval.py --model sidsri06/halo-patch-replay-20b --dataset sidsri06/halo-patch-replay-eval --out /tmp/verifier-result.json
```

For the baseline, set `--model unsloth/gpt-oss-20b-BF16` and use another output file. To run both models sequentially with paired confidence intervals, use

```bash
python competition/verifier/release/eval.py \
  --base-model unsloth/gpt-oss-20b-BF16 \
  --trained-model sidsri06/halo-patch-replay-20b \
  --dataset sidsri06/halo-patch-replay-eval --out /tmp/verifier-paired.json
```

The scorer installs nothing and uploads nothing. It can read the packaged dataset and adapter from local directories. It fetches the BF16 base at [the training revision](https://huggingface.co/unsloth/gpt-oss-20b-BF16/tree/5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e) for tokenization and adapter merging. Keep any bundled `parents/` directories and `parent_adapter_chain.json` together. For a disconnected worker, populate the same Hub cache first and export `HF_HUB_OFFLINE=1`.

## Read the score

Each of 80 issues has one clean and one broken candidate. Each prompt contains the issue, one candidate diff and pre-change context. The model receives no reference fix or candidate label. The evaluator uses the fixed Harmony template, medium reasoning, a 3,072-token output limit, temperature 0.6, top-p 0.95 and seeds 42, 43 and 44. The sampling seed is `100003 * seed + prompt_idx`.

The main percentage is `result.overall.scorecard_pct.all_exact`. It counts broken candidates caught plus clean candidates verified across all 480 attempts. A successful test must fail on the original repository and pass on the reference fix. It must also fail on a broken candidate or pass on a clean one. Truncated responses and abstentions earn zero. Check `brk_catch` and `cln_win` separately. The fraction `overall.point.clean_false_reject_at1` counts tests rejecting clean patches without consulting the reference.

The paired file uses `base` and `trained` in place of `result`. The three values at `paired_comparison.scorecard_pp.diffs_b_minus_a.all_exact` are the trained-minus-base difference in percentage points and its repository-bootstrap 95% interval. Check the complete record counts, grading errors, input hashes and per-seed scores before comparing runs. GPU scheduling can change samples even with fixed seeds.

## Check the command offline

```bash
python competition/verifier/release/eval.py --help
python -m unittest competition.verifier.release.eval_test
```

The tests construct synthetic Parquet shards and run the real grader with stubbed generations. To check a local full-size bundle without downloads or generation, run `python competition/verifier/release/eval.py --preflight --dataset /path/to/bundle`. It checks shard numbering, prompt and patch hashes, candidate order, archive readability and population size. It cannot certify model execution or prove the identity of a different bundle of the same size.

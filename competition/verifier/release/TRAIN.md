# Train the Patch Replay adapter

Run from this checkout inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with one visible H200. Mount a persistent volume at `/data` and choose a new output directory outside the checkout. The run uses the image's dependencies and this checkout's Halo code. The original trainer ran for 1,959.56 seconds. Use the separate evaluation command for scoring.

```sh
python competition/verifier/release/train.py --output /data/halo-arm-c
```

The default input is [the training JSONL on the Hub](https://huggingface.co/datasets/sidsri06/halo-patch-replay-train/blob/main/data/prod_r1_full_grpo.jsonl). To supply a local copy, add `--dataset /data/prod_r1_full_grpo.jsonl`. To check the local input, recipe, Harmony template and seven training source files without loading weights or writing checkpoints, run

```sh
python competition/verifier/release/train.py --dataset /data/prod_r1_full_grpo.jsonl --check-only
```

The runner checks the file hashes before preparing the data. [train.yaml](train.yaml) preserves the original job recipe. The runner relocates its three paths and pins [unsloth/gpt-oss-20b-BF16](https://huggingface.co/unsloth/gpt-oss-20b-BF16/tree/5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e) at the revision recorded in the adapter. The fit starts from that base with no parent adapter. The recipe alone lacks the per-group weights and offsets prepared by [the launcher](../hf_train_halo.py).

## What reaches the loss

[The dataset builder](../v5/build_prod_grpo_dataset.py) puts 170 training groups first and 20 internal validation groups last. The file digest fixes that boundary. The runner shuffles only the training rows with seed 42. The two splits cover 115 and 13 disjoint repositories. Halo reads the original sampled IDs, including unfinished completions. Its internal `test` key refers to those 20 validation groups.

- The fit contains 85 broken and 85 clean prompts. It trains attention LoRA at rank 64 and alpha 128 with live sinks. One epoch covers 665 completions and 1,321,270 completion tokens. Eight microbatches per update give 83 full steps and one final step with a single completion. The sampler kept 168 of 170 groups inside one update.
- Halo uses probability-weighted offline GRPO with a negative log-probability floor of −3 and a KL coefficient of 0.04. The 23 training groups tagged `pure_catch_vs_valid_miss` each contain a catch and a valid miss. They also include nine other completions. The final-channel marker appears in 88 of the 92 completions. Starting at the last such marker, tokens receive triple weight for both the policy and KL terms. The denominator is the sum of token weights within that completion. Four truncated completions have no marker and keep uniform weights.
- After group z-normalization, the launcher splits half the group's positive advantage mass equally among the catches as an addition and among the valid misses as a subtraction. It multiplies all training advantages by 0.9356326199663748 to preserve the sum of group mean absolute advantages. The internal validation rows use the same final-channel rule, zero offsets and scale one.

## Check the result

The output contains `inputs.json`, `run.yaml`, the prepared Arrow splits under `groups/` and the final PEFT adapter under `checkpoints/checkpoint-84/`. The runner checks cumulative output-token counts across all 84 steps and prints the adapter SHA-256. The archived weights have SHA-256 `9b7916bbd0a4434a99724b029f8f39f8b681a76535e95e78c756a731c01c1dd8`. Matching the token history checks batching. GPU arithmetic can still change the fitted weights. No upload runs as part of this command.

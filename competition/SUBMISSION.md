# Patch Replay

**Track** ft-gpt-oss · **Model** openai/gpt-oss-20b · **Branch** release-1213 (planned public branch)
**Team lead** @H0tP0cket · **Partners** white-circle, nebius, openrouter

## What changed and why

Given a Python issue, repository context and a proposed fix, the model writes an executable regression test. We want the test to catch incomplete fixes while passing valid alternatives. We trained an attention adapter with Halo offline GRPO. The sampler keeps sibling completions together when possible. For prompts with a catch and a valid miss, we put more weight on the final test and strengthen the preference for the catch.

## Result

Arm C is the provisional candidate. The paired evaluation is pending. Exact counts correct outcomes across all attempts, including unfinished generations in the denominator. We report broken catches and clean wins separately because either side can drive the headline score.

## How to reproduce

Use the [worker setup](verifier/release/EVAL.md) on a single H200. The [training guide](verifier/release/TRAIN.md) describes the BF16 base, dataset and fit. The Hub names below are provisional.

```bash
python competition/verifier/release/eval.py --base-model unsloth/gpt-oss-20b-BF16 --trained-model sidsri06/halo-patch-replay-20b --dataset sidsri06/halo-patch-replay-eval --out /tmp/verifier-paired.json
```

## What it builds on

OpenAI GPT-OSS, Unsloth BF16 weights, Scale-SWE, SWE-rebench, White Circle Python tasks and the Nebius and NVIDIA agent trajectories. [Source details](verifier/release/SOURCES.md) accompany the manifest links.

## Limits

Offline Python tasks omit dependency-heavy environments. A brittle test can reject a valid patch. Development validation informed selection.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @H0tP0cket, 2026-12-01

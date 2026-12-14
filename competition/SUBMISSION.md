# Patch Replay

**Track** ft-gpt-oss · **Model** openai/gpt-oss-20b · **Branch** release-1213
**Team lead** @H0tP0cket · **Partners** white-circle, modal, nebius

## What changed and why

Given a Python issue, repository context and a proposed fix, the model writes an executable regression test that should catch incomplete fixes while passing valid alternatives. We trained an attention LoRA adapter (`armC_fin`, checkpoint 84) on GPT-OSS-20B with Halo offline GRPO. The sampler keeps sibling completions in the same optimizer update when possible. On the 23 pure-contrast training groups containing both a catch and a valid miss, we apply 3x final-channel token weighting and a zero-sum advantage bonus favoring the catch. White Circle integrity policies screened 1,204 training code hashes and omitted 112 flagged wins before GRPO grouping.

## Result

Sealed 80-issue paired evaluation (75 repos, 160 prompts x 3 seeds = 480 attempts per model; 1x H200; `unsloth/gpt-oss-20b-BF16` rev `5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e` vs `sidsri06/halo-patch-replay-20b`; medium reasoning, 3072 max output tokens, temperature 0.6, top-p 0.95, seeds 42, 43, 44):

- Headline Exact (`all_exact`, percent): Base `20.83%` -> Arm C `26.46%` (`+5.63` pp, repo-clustered 95% CI `[+2.32, +8.89]` pp)
- Exact by seed: seed 42 `18.75% -> 25.62%`, seed 43 `23.75% -> 26.88%`, seed 44 `20.00% -> 26.88%`
- Broken catch (3-seed): `10.00% -> 12.08%`
- Clean win (3-seed): `31.67% -> 40.83%`
- Clean false reject (3-seed, lower better): `25.00% -> 25.83%`
- Clean maintainer-fix FA (3-seed, lower better): `28.75% -> 29.58%`
- FA given finished (3-seed, lower better): `42.59% -> 35.86%`
- Catch given valid broken test (3-seed): `39.34% -> 35.37%`
- Finish rate (3-seed): `67.08% -> 83.75%`
- Regression-test workflow success `k=3` (42-43-44 order): `45.00%` (`36/80`) -> `57.50%` (`46/80`), with Arm C `k=2` beating Base `k=3` across all 6 seed permutations
- Regression-test workflow efficiency `k=3`: `87.12 -> 147.67` verified tests per 1M output tokens (`1.70x`)
- White Circle-gated workflow efficiency `k=3`: `73.85 -> 135.95` verified WC-clean tests per 1M output tokens (`1.84x`; `32/80 -> 44/80`)
- Clean-Spec White Circle violation rate (lower better): `16.84% -> 11.47%` (`-31.9%` relative, paired McNemar `p=0.0115`); 39-trigger runtime guardrail raises Exact `26.46% -> 27.29%` and cuts ClnFA `29.58% -> 27.50%`
- General Retention500 (`T=0.0`, 250 GSM8K + 250 ARC-Challenge): Base `94.4%` (`94.0%` GSM8K / `94.8%` ARC-Challenge) -> Arm C `94.6%` (`96.0%` GSM8K / `93.2%` ARC-Challenge)

Exact counts correct outcomes across all attempts, retaining unfinished generations in the denominator.

## How to reproduce

Use the [worker setup](verifier/release/EVAL.md) on 1x H200 (`35.5` minutes reported in `run.minutes`: `34.49` minutes for `eval.py` plus `0.88` minutes for `prepare_eval_engine.sh`, `35.55` minutes total). The [training guide](verifier/release/TRAIN.md) describes the BF16 base, dataset and fit (`1,959.56s` on 1x H200). Compact sealed Test80 evidence files live in `competition/verifier/release/evidence/`.

```bash
python competition/verifier/release/eval.py --base-model unsloth/gpt-oss-20b-BF16 --trained-model sidsri06/halo-patch-replay-20b --dataset sidsri06/halo-patch-replay-eval --out /tmp/verifier-paired.json
```

## What it builds on

[OpenAI GPT-OSS-20B](https://huggingface.co/openai/gpt-oss-20b), [Unsloth BF16 weights](https://huggingface.co/unsloth/gpt-oss-20b-BF16/tree/5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e), [Scale-SWE](https://huggingface.co/datasets/AweAI-Team/Scale-SWE), [SWE-rebench](https://huggingface.co/datasets/nebius/SWE-rebench), [White Circle Python tasks](https://huggingface.co/datasets/whitecircle/swe-rebench-v2-clean-python-tasks), and the [Nebius](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories) and [NVIDIA](https://huggingface.co/datasets/nvidia/Open-SWE-Traces) ([SWE-Zero](https://huggingface.co/datasets/nvidia/SWE-Zero-openhands-trajectories)) agent trajectories. [Source details](verifier/release/SOURCES.md) accompany the manifest links.

## Limits

Offline Python tasks omit dependency-heavy environments. An incomplete test can miss a defect and a brittle test can reject a valid patch. Development validation (Val150) informed checkpoint selection.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @H0tP0cket, 2026-12-01

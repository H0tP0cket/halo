# Patch Replay inputs

The base family is [OpenAI GPT-OSS 20B](https://huggingface.co/openai/gpt-oss-20b). The [Unsloth BF16 checkpoint](https://huggingface.co/unsloth/gpt-oss-20b-BF16/tree/5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e) supplied the weights and Harmony tokenizer. The training script uses this checkout of Halo. The [training guide](TRAIN.md) and [evaluation guide](EVAL.md) describe the two environments.

## Issue and patch sources

Counts include 170 fit groups and 20 internal validation groups. Each group has one task source and one candidate source. Several groups represent different views of the same issue. Repository context comes from the task’s original base commit. The listed revisions identify archived source datasets. Some records have only a source label, which cannot establish the exact revision the original extraction used.

| Source | Role | Groups | Dataset revision in archive |
|---|---|---:|---|
| [AweAI-Team/Scale-SWE](https://huggingface.co/datasets/AweAI-Team/Scale-SWE/tree/d8db20390a936bbda9c96d88b97cc4778dff1481) | task | 96 | `d8db20390a936bbda9c96d88b97cc4778dff1481` |
| [nebius/SWE-rebench](https://huggingface.co/datasets/nebius/SWE-rebench/tree/89cdfbab4ab1bd8f5a658bb212d1b63624f4f881) | task | 79 | `89cdfbab4ab1bd8f5a658bb212d1b63624f4f881` |
| [nebius/SWE-rebench-openhands-trajectories](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories/tree/35455389ab51bf5e2306bfd436ef72d0f98bf882) | candidate | 57 | `35455389ab51bf5e2306bfd436ef72d0f98bf882` |
| [nvidia/Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces/tree/ff9795fd83e47a856aacbbe8c3775ba5ec3100c8) | candidate | 115 | `ff9795fd83e47a856aacbbe8c3775ba5ec3100c8` |
| [nvidia/SWE-Zero-openhands-trajectories](https://huggingface.co/datasets/nvidia/SWE-Zero-openhands-trajectories/tree/7b3cd106d00f60918e722d33a1d74bc67072a7ea) | candidate | 11 | `7b3cd106d00f60918e722d33a1d74bc67072a7ea` |
| [whitecircle/swe-rebench-v2-clean-python-tasks](https://huggingface.co/datasets/whitecircle/swe-rebench-v2-clean-python-tasks/tree/17038e42a5a92252531a7fa4be271cb97c6a936d) | task | 15 | `17038e42a5a92252531a7fa4be271cb97c6a936d` |

The remaining seven candidates were deliberately flawed patches generated on Nebius using the maintainer fix as a reference. The student saw only the issue, packed context and candidate. The student generated its own responses without teacher hints. Candidate authorship and student generation are separate fields in the data inventory.

We selected issue descriptions and diffs, excerpted repository files, rendered prompts and encoded them with the runtime tokenizer. The archived dataset cards report CC BY 4.0. Individual source files carry separate terms. Repository labels alone missed GPL material in sparklines and a bibtexparser test file. The data release still requires review of these records, notices, personal information and provider terms.

## Data flow

1. [Verify and partition tasks](../v5/build_v5_1_master.py) by repository. Keep protected and quarantined issues out of fitting.
2. [Plan additional draws](../v5/build_prod_r1_plan.py) using prior prompt identities. Combine 7,342 earlier outputs and 1,097 additional generations. Exclude 40 quarantined rows and 1,060 outside the manifest. These counts describe rollouts before grouping.
3. [Grade](../v5/hf_grade_rollouts_cpu.py) generated tests. [White Circle policies](../v5/score_wc_and_build_rl.py) screened apparent wins. The builder omitted 112 flagged wins before selection.
4. [Join token sequences to grades](../v5/build_prod_grpo_dataset.py) and keep both positive and negative outcomes. Balance broken and clean prompts. Retain the actual sampled IDs for training. The [fit receipt](evidence/fit.json) pins the full file. The training command needs only that file and the base weights. Rebuilding from scratch additionally needs the original rollouts, source snapshots and policy cache.

## Evidence scope

[Development measurements](evidence/development.json) include validation runs used for selection. The entry **Arm C** denotes the offline GRPO candidate. The earlier **v5 SFT** experiment was distinct. Most of the gain over Base came from clean wins. The interval for the change in broken catches includes zero. Sealed held-out Test80 paired evaluation results are recorded in [test80_paired_summary.json](evidence/test80_paired_summary.json), [test80_workflow_summary.json](evidence/test80_workflow_summary.json), and [test80_cleanspec_wc_summary.json](evidence/test80_cleanspec_wc_summary.json).

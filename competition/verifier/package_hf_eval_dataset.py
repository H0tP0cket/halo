"""Package locked zero-install tasks into a local or Hub-ready Parquet dataset.

python competition/verifier/package_hf_eval_dataset.py --splits-dir <locked_dir> --out-dir <new_output>
modal run competition/verifier/package_hf_eval_dataset.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

try:
    import modal
except ModuleNotFoundError as exc:
    if exc.name != "modal":
        raise
    modal = None

_VERIFIER_DIR = (
    Path("/workspace/competition/verifier")
    if modal is not None and not modal.is_local()
    else Path(__file__).resolve().parent
)
if str(_VERIFIER_DIR) not in sys.path:
    sys.path.insert(0, str(_VERIFIER_DIR))

import eval_submission as es  # noqa: E402
from harness.context_pack import (  # noqa: E402
    SYSTEM_PROMPT_UNVERIFIED_PATCH,
    ReferenceTokenizer,
    validate_p0_prompt,
)
from harness.env_provisioner import EnvProvisioner  # noqa: E402
from harness.grader import ExecutionCache, VerifierGrader  # noqa: E402
from harness.paired_prompts import HIDDEN_ARM, pack_task  # noqa: E402

PRIMARY_ARM = "pre_plus_diff"

DATASET_README = """---
configs:
- config_name: tasks
  data_files:
  - split: test
    path: tasks/test-*.parquet
- config_name: prompts
  data_files:
  - split: test
    path: prompts/test-*.parquet
license: other
task_categories:
- other
language:
- en
pretty_name: Halo ft-gpt-oss Offline PR Verification Test Benchmark (P0, n=80)
---

# Halo `ft-gpt-oss` Offline PR Verification Test Benchmark (locked v2 tasks, P0 prompts)

This White Circle Halo Competition dataset contains 80 zero-install Python GitHub PR verification
tasks from the locked split. In {same_source} of 80 tasks, both candidate patches carry the same
source tag. A tag can identify an agent framework without identifying its underlying model.
Each task includes a stripped offline base-commit `.tar.gz` repository snapshot (`snapshot_tar_gz`) for
offline `pytest` grading in the Halo training image.

## Configs

- **`tasks` (`split="test"`, 80 rows):** Task metadata, issue description, verified `clean_patch`, verified
  `buggy_patch`, `gold_patch`, `f2p`, license metadata, temporal slice tags, and binary offline base-commit
  snapshot (`snapshot_tar_gz`).
- **`prompts` (`split="test"`, 320 rows):** Exact rendered prompts for both evaluation arms
  (`pre_plus_diff` primary, 160 rows, and `none` patch-blind control, 160 rows).
  Both use the unverified-patch instruction and the same 20,000-token reference packing budget as validation.
  Prompt text is regenerated from the base snapshots and the two frozen candidate patches.
  Gold solutions and maintainer regression tests are reserved for grading.

## Usage

Set `HF_DATASET_ID` to the dataset ID or the local Parquet directory, and `VLLM_PYTHON` to the Python
interpreter prepared as described in `competition/verifier/P0_EVALUATION.md`. Run from the project root. The example uses the BF16 mirror
of `openai/gpt-oss-20b` used for the validation baseline.

```bash
python competition/verifier/eval_submission.py \\
  --model unsloth/gpt-oss-20b-BF16 \\
  --dataset "$HF_DATASET_ID" \\
  --engine vllm --vllm-python "$VLLM_PYTHON" \\
  --arm pre_plus_diff \\
  --seeds 42 43 44
```
"""

JSON_TASK_FIELDS = (
    "clean_patch",
    "buggy_patch",
    "f2p",
    "extra_buggy_patches",
    "extra_clean_patches",
    "pinned_wheels",
)


def _dataset_readme(tasks: list[dict[str, Any]]) -> str:
    return DATASET_README.format(same_source=sum(t["same_source"] for t in tasks))


def _check_locked_tasks(tasks: list[dict[str, Any]], locked: dict[str, Any]) -> None:
    ids = [t["instance_id"] for t in tasks]
    repos = sorted({t["repo"].lower() for t in tasks})
    if len(ids) != 80 or len(set(ids)) != len(ids) or ids != locked["ids"] or repos != sorted(locked["repos"]):
        raise ValueError("Task order, IDs or repositories differ from the locked Test split")
    if any(t["install_mode"] != "zero_install" or t.get("pinned_wheels") for t in tasks):
        raise ValueError("The offline benchmark only supports zero-install tasks")


def _pack_prompts(tasks: list[dict[str, Any]], snap_dir: Path, tokenizer: ReferenceTokenizer) -> dict[str, list[dict]]:
    """Use the same builder as Val, requiring a frozen snapshot for each task."""
    prompts: dict[str, list[dict]] = {PRIMARY_ARM: [], HIDDEN_ARM: []}
    for task in tasks:
        iid = task["instance_id"]
        for side in ("clean_patch", "buggy_patch"):
            patch = task[side]
            if hashlib.sha256(patch["patch"].encode()).hexdigest() != patch["patch_sha256"]:
                raise ValueError(f"Stale {side} hash for {iid}")
        snapshot = snap_dir / f"{iid}.tar.gz"
        if not snapshot.is_file():
            raise FileNotFoundError(f"Missing offline snapshot: {snapshot}")
        packed = pack_task(
            task,
            snapshot=snapshot,
            shown_arm=PRIMARY_ARM,
            system_prompt=SYSTEM_PROMPT_UNVERIFIED_PATCH,
            tokenizer=tokenizer,
            with_extras=False,
        )
        if "error" in packed:
            raise ValueError(f"Failed to package {iid}: {packed['error']}")
        for arm, rows in prompts.items():
            pair = packed["rows"][arm]
            if [r["candidate_is_clean"] for r in pair] != [True, False]:
                raise ValueError(f"Expected exactly one clean and one broken candidate for {iid}")
            for row in pair:
                if arm == PRIMARY_ARM:
                    validate_p0_prompt(row)
                rows.append({"prompt_idx": len(rows), **row})
    return prompts


def build_and_verify_dataset(splits_dir: Path, out_dir: Path) -> dict[str, Any]:
    # The Modal launcher need not have PyArrow installed locally.
    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415

    t0 = time.monotonic()
    tasks_raw = [
        json.loads(ln)
        for ln in (splits_dir / "test_tasks.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    locked = json.loads((splits_dir / "locked_split_v2.json").read_text(encoding="utf-8"))
    _check_locked_tasks(tasks_raw, locked["test_judge_80"])
    snap_dir = splits_dir / "test_snapshots"
    prompts = _pack_prompts(tasks_raw, snap_dir, ReferenceTokenizer())
    task_rows: list[dict[str, Any]] = []
    total_snap_bytes = 0
    for t in tasks_raw:
        iid = t["instance_id"]
        sf = snap_dir / f"{iid}.tar.gz"
        sb = sf.read_bytes()
        total_snap_bytes += len(sb)
        row: dict[str, Any] = {}
        for k, v in t.items():
            if k in JSON_TASK_FIELDS:
                row[k] = json.dumps(v, ensure_ascii=False)
            else:
                row[k] = v
        row["snapshot_tar_gz"] = sb
        task_rows.append(row)

    tasks_dir = out_dir / "tasks"
    prompts_dir = out_dir / "prompts"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    prompts_dir.mkdir(parents=True, exist_ok=True)
    # Clean stale parquet files if re-running
    for stale in list(tasks_dir.glob("*.parquet")) + list(prompts_dir.glob("*.parquet")):
        stale.unlink()

    # Shard tasks into 4 parquet files (~60 MB each) for reliable HF Hub uploads & fast streaming
    n_shards = 4
    shard_size = (len(task_rows) + n_shards - 1) // n_shards
    task_shard_sizes: list[int] = []
    for si in range(n_shards):
        chunk = task_rows[si * shard_size : (si + 1) * shard_size]
        if not chunk:
            continue
        tbl = pa.Table.from_pylist(chunk)
        p_out = tasks_dir / f"test-{si:05d}-of-{n_shards:05d}.parquet"
        # Snappy on already-gzipped tar.gz bytes is fast and avoids wasting CPU recompressing blobs
        pq.write_table(tbl, p_out, compression="snappy")
        task_shard_sizes.append(p_out.stat().st_size)

    all_prompts = prompts[PRIMARY_ARM] + prompts[HIDDEN_ARM]
    p_tbl = pa.Table.from_pylist(all_prompts)
    p_parquet = prompts_dir / "test-00000-of-00001.parquet"
    pq.write_table(p_tbl, p_parquet, compression="zstd")

    (out_dir / "README.md").write_text(_dataset_readme(tasks_raw), encoding="utf-8")

    # Round-trip verification through exact `eval_submission.load_eval_bundle(hf_dataset=...)`
    rt_results: dict[str, Any] = {}
    for arm, expected in prompts.items():
        t_loaded, p_loaded, snaps_loaded = es.load_eval_bundle(
            local_dir=None,
            hf_dataset=str(out_dir),
            split_prefix="test",
            arm=arm,
            limit_tasks=None,
        )
        if t_loaded != tasks_raw or p_loaded != expected:
            raise ValueError(f"{arm} changed task or prompt records in Parquet round-trip")
        if len(snaps_loaded) != len(task_rows) or any(
            snaps_loaded.get(t["instance_id"]) != t["snapshot_tar_gz"] for t in task_rows
        ):
            raise ValueError(f"{arm} changed offline snapshots in Parquet round-trip")
        rt_results[arm] = {
            "n_tasks": len(t_loaded),
            "n_prompts": len(p_loaded),
            "n_snapshots": len(snaps_loaded),
            "p0_idx": p_loaded[0]["prompt_idx"],
            "p159_idx": p_loaded[-1]["prompt_idx"],
        }

    # Verify offline snapshot provisioning + grading on 3 tasks under BOTH default backend AND forced sitecustomize fallback
    t3, p3, s3 = es.load_eval_bundle(
        local_dir=None,
        hf_dataset=str(out_dir),
        split_prefix="test",
        arm=PRIMARY_ARM,
        limit_tasks=3,
    )
    dummy_gens = [
        {
            "prompt_idx": int(p["prompt_idx"]),
            "seed": 42,
            "instance_id": p["instance_id"],
            "input_tokens": 100,
            "output_tokens": 5,
            "hit_max_tokens": False,
            "is_truncated": False,
            "is_abstain": True,
            "analysis_text": "smoke check",
            "final_text": "PASS",
            "raw_text": "<|channel|>final<|message|>PASS<|return|>",
        }
        for p in p3
    ]
    graded_default, net_default = es.grade_generations_subset(
        tasks=t3,
        prompts=p3,
        snapshots=s3,
        gens=dummy_gens,
        grade_workers=3,
    )
    if len(graded_default) != 6 or any(r["tier"] != "ABSTAIN" for r in graded_default):
        raise ValueError("Offline smoke grading failed")

    # Now verify forced `python_sitecustomize_only` fallback (simulates plain Docker without `--cap-add` / unshare)

    with tempfile.TemporaryDirectory(prefix="halo_fallback_chk_") as td:
        prov_fb = EnvProvisioner(python_bin=sys.executable, work_root=Path(td) / "prov")
        prov_fb._net_backend = "python_sitecustomize_only"
        grader_fb = VerifierGrader(
            provisioner=prov_fb,
            cache=ExecutionCache(db_path=Path(td) / "cache.sqlite"),
            timeout_sec=10,
            check_flaky=False,
            block_network=True,
        )
        env0 = es.provision_from_offline_snapshot(
            prov_fb, task_row=t3[0], snapshot_bytes=s3[t3[0]["instance_id"]], extract_root=Path(td) / "snaps"
        )
        # Verify a test trying to open an outbound TCP socket is blocked under `python_sitecustomize_only`
        probe_test = (
            "def test_netblock_fallback():\n"
            "    import socket\n"
            "    try:\n"
            "        socket.create_connection(('1.1.1.1', 80), timeout=1)\n"
            "        assert False, 'network was not blocked!'\n"
            "    except (OSError, PermissionError, RuntimeError):\n"
            "        assert True\n"
        )
        t_sha = hashlib.sha256(probe_test.encode("utf-8")).hexdigest()
        res_fb, _ = grader_fb._run_test_code_on_variant(
            env=env0, variant=env0.base, test_code=probe_test, test_sha=t_sha
        )
        if res_fb.outcome.value != "PASS":
            raise ValueError(f"sitecustomize fallback probe failed: {res_fb}")

    return {
        "ok": True,
        "out_dir": str(out_dir),
        "n_tasks": len(task_rows),
        "total_snapshot_mb": round(total_snap_bytes / (1024 * 1024), 2),
        "task_parquet_shards_mb": [round(x / (1024 * 1024), 2) for x in task_shard_sizes],
        "prompts_parquet_mb": round(p_parquet.stat().st_size / (1024 * 1024), 2),
        "roundtrip": rt_results,
        "default_net_backend": net_default,
        "sitecustomize_fallback_verified": True,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(build_and_verify_dataset(args.splits_dir, args.out_dir), indent=2) + "\n")
elif modal is not None:
    HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
    VOL_NAME = "halo-verifier-vol"

    app = modal.App("halo-package-hf-eval-dataset")
    image = modal.Image.from_registry(HALO_IMAGE)
    if modal.is_local():
        image = image.add_local_dir(
            str(Path(__file__).resolve().parents[2]),
            remote_path="/workspace",
            ignore=[
                ".git",
                ".git/**",
                "checkpoints",
                "checkpoints/**",
                "*.log",
                "__pycache__",
                "**/__pycache__/**",
            ],
        )
    vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

    @app.function(
        image=image,
        cpu=4.0,
        memory=8192,
        timeout=600,
        volumes={"/vol": vol},
    )
    def package_on_modal() -> dict[str, Any]:
        vol.reload()
        res = build_and_verify_dataset(
            splits_dir=Path("/vol/splits_v2"),
            out_dir=Path("/vol/hf_eval_dataset_test_p0"),
        )
        vol.commit()
        return res

    @app.local_entrypoint()
    def main() -> None:
        res = package_on_modal.remote()
        sys.stdout.write(json.dumps(res, indent=2) + "\n")

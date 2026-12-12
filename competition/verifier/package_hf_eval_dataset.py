"""Package the locked 80-task offline Test benchmark into a Hugging Face Parquet dataset and verify round-trip loading.

Builds a pure-Parquet HF dataset directory with YAML `configs:` (`tasks` and `prompts`) so
`datasets.load_dataset(repo_or_dir, "tasks", split="test")` and `load_dataset(repo_or_dir, "prompts", split="test")`
work out-of-the-box in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` with ZERO custom loading scripts,
ZERO tokens, and ZERO runtime GitHub cloning.

Run on Modal CPU (reads `/vol/splits_v2`, writes `/vol/hf_eval_dataset_test_v2`, verifies round-trip + sandbox fallback):
    modal run competition/verifier/package_hf_eval_dataset.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VOL_NAME = "halo-verifier-vol"

app = modal.App("halo-package-hf-eval-dataset")
image = modal.Image.from_registry(HALO_IMAGE)
if modal.is_local():
    image = image.add_local_dir(
        str(Path(__file__).resolve().parents[2]),
        remote_path="/workspace",
        ignore=[".git", ".git/**", "checkpoints", "checkpoints/**", "*.log", "__pycache__", "**/__pycache__/**"],
    )
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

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
pretty_name: Halo ft-gpt-oss Offline PR Verification Test Benchmark (v2, n=80)
---

# Halo `ft-gpt-oss` Offline PR Verification Test Benchmark (v2)

This White Circle Halo Competition dataset contains 80 OSI-licensed, zero-install Python GitHub PR verification
tasks from 75 repositories held out from training. In {same_source} of 80 tasks, the buggy and clean agent
patches come from the same source. The 31 post-June-2024 tasks include 8 from spring 2026.
Each task includes a stripped offline base-commit `.tar.gz` repository snapshot (`snapshot_tar_gz`) for
zero-network, zero-cloning, deterministic `pytest` evaluation inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.

## Configs

- **`tasks` (`split="test"`, 80 rows):** Task metadata, issue description, verified `clean_patch`, verified
  `buggy_patch`, `gold_patch`, `f2p`, license metadata, temporal slice tags, and binary offline base-commit
  snapshot (`snapshot_tar_gz`).
- **`prompts` (`split="test"`, 320 rows):** Exact rendered prompts for both evaluation arms
  (`diff_issue_first`: 160 rows; `none` patch-blind control: 160 rows).

## Usage

```bash
python competition/verifier/eval_submission.py \\
  --model openai/gpt-oss-20b \\
  --dataset <HF_DATASET_ID> \\
  --arm diff_issue_first \\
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


def build_and_verify_dataset(splits_dir: Path, out_dir: Path) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    sys.path.insert(0, "/workspace/competition/verifier")
    import eval_submission as es
    from harness.env_provisioner import EnvProvisioner

    t0 = time.monotonic()
    tasks_raw = [
        json.loads(ln)
        for ln in (splits_dir / "test_tasks.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    prompts_diff = [
        json.loads(ln)
        for ln in (splits_dir / "test_prompts_diff.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    prompts_none = [
        json.loads(ln)
        for ln in (splits_dir / "test_prompts_none.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    assert len(tasks_raw) == 80, f"Expected 80 test tasks, got {len(tasks_raw)}"
    assert len(prompts_diff) == 160, f"Expected 160 diff prompts, got {len(prompts_diff)}"
    assert len(prompts_none) == 160, f"Expected 160 none prompts, got {len(prompts_none)}"

    snap_dir = splits_dir / "test_snapshots"
    task_rows: list[dict[str, Any]] = []
    total_snap_bytes = 0
    for t in tasks_raw:
        iid = t["instance_id"]
        sf = snap_dir / f"{iid}.tar.gz"
        if not sf.is_file():
            raise FileNotFoundError(f"Missing offline snapshot: {sf}")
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

    all_prompts = prompts_diff + prompts_none
    p_tbl = pa.Table.from_pylist(all_prompts)
    p_parquet = prompts_dir / "test-00000-of-00001.parquet"
    pq.write_table(p_tbl, p_parquet, compression="zstd")

    (out_dir / "README.md").write_text(_dataset_readme(tasks_raw), encoding="utf-8")

    # Round-trip verification through exact `eval_submission.load_eval_bundle(hf_dataset=...)`
    rt_results: dict[str, Any] = {}
    for arm in ("diff_issue_first", "none"):
        t_loaded, p_loaded, snaps_loaded = es.load_eval_bundle(
            local_dir=None,
            hf_dataset=str(out_dir),
            split_prefix="test",
            arm=arm,
            limit_tasks=None,
        )
        assert len(t_loaded) == 80, f"{arm}: expected 80 tasks, got {len(t_loaded)}"
        assert len(p_loaded) == 160, f"{arm}: expected 160 prompts, got {len(p_loaded)}"
        assert len(snaps_loaded) == 80, f"{arm}: expected 80 snapshots, got {len(snaps_loaded)}"
        assert isinstance(t_loaded[0]["clean_patch"], dict) and "patch" in t_loaded[0]["clean_patch"]
        assert isinstance(t_loaded[0]["buggy_patch"], dict) and "patch" in t_loaded[0]["buggy_patch"]
        assert isinstance(t_loaded[0]["f2p"], list)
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
        arm="diff_issue_first",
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
    assert len(graded_default) == 6 and all(r["tier"] == "ABSTAIN" for r in graded_default)

    # Now verify forced `python_sitecustomize_only` fallback (simulates plain Docker without `--cap-add` / unshare)
    import hashlib
    from harness.grader import ExecutionCache, VerifierGrader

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
        assert res_fb.outcome.value == "PASS", f"sitecustomize fallback probe failed: {res_fb}"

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
        out_dir=Path("/vol/hf_eval_dataset_test_v2"),
    )
    vol.commit()
    return res


@app.local_entrypoint()
def main() -> None:
    res = package_on_modal.remote()
    print(json.dumps(res, indent=2))

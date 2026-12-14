"""Fast Pure-Torch + Safetensors PEFT LoRA Merger (Zero `peft` Dependency, Zero HF Hub Quota).

Materializes a local `/vol/adapters/...` directory (or HF Hub adapter repo) containing `adapter_config.json`
and `adapter_model.safetensors` onto its BF16 base model (`unsloth/gpt-oss-20b-BF16`) into a temporary `/tmp`
directory for bit-exact vLLM serving or Round-2 RL initialization.

Supports chained adapters via optional `parent_adapter_chain.json` (list of ancestor adapter paths applied in order).
Entries beginning with `./parents/` refer to directories inside the top adapter's snapshot.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja")
CHAIN_FILE = "parent_adapter_chain.json"


def _ensure_use_cache_true(model_dir: Path) -> None:
    for fname in ("config.json", "generation_config.json"):
        fp = model_dir / fname
        if not fp.is_file():
            continue
        data = json.loads(fp.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            continue
        changed = False
        if data.get("use_cache") is not True:
            data["use_cache"] = True
            changed = True
        tc = data.get("text_config")
        if isinstance(tc, dict) and "use_cache" in tc and tc.get("use_cache") is not True:
            tc["use_cache"] = True
            changed = True
        if changed:
            fp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _resolve_adapter_dir(model_ref: str) -> Path | None:
    """Return local directory if `model_ref` is a PEFT adapter (adapter_config.json without config.json), else None."""
    p = Path(model_ref)
    if p.is_dir():
        if (p / "adapter_config.json").is_file() and not (p / "config.json").is_file():
            return p
        return None
    # Check if remote HF Hub repo is a PEFT adapter
    try:
        from huggingface_hub import HfApi, snapshot_download

        token = os.environ.get("HF_TOKEN")
        api = HfApi(token=token)
        files = set(api.list_repo_files(model_ref, repo_type="model"))
        if "adapter_config.json" in files and "config.json" not in files:
            return Path(snapshot_download(model_ref, token=token))
    except Exception:
        pass
    return None


def parent_refs(adapter: Path) -> list[str]:
    manifest = adapter / CHAIN_FILE
    refs = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else []
    if not isinstance(refs, list) or any(not isinstance(ref, str) or not ref.strip() for ref in refs):
        raise ValueError(f"Expected an ordered list of adapter references in {manifest}")
    if len(refs) != len(set(refs)):
        raise ValueError(f"Duplicate parent in {manifest}")
    return refs


def resolve_adapter_chain(adapter: Path) -> list[Path]:
    chain = []
    for ref in parent_refs(adapter):
        if ref.startswith("./"):
            # Check directories only. HF cache files are links to the snapshot's blob store.
            path = (adapter / ref).resolve()
            if (
                not ref.startswith("./parents/")
                or ".." in ref.split("/")
                or "\\" in ref
                or not path.is_relative_to(adapter.resolve() / "parents")
            ):
                raise ValueError(f"Unsafe bundled adapter reference: {ref}")
            parent = _resolve_adapter_dir(str(path)) if path.is_dir() else None
        else:
            parent = _resolve_adapter_dir(ref)
        if parent is None:
            raise FileNotFoundError(f"Ancestor adapter missing: {ref}")
        chain.append(parent)
    return [*chain, adapter]


def _load_lora_deltas(adapter_dirs: list[Path]) -> tuple[str, dict[str, list[tuple[Any, Any, float]]]]:
    """Load all (lora_A, lora_B, scale) updates keyed by base model tensor name across an adapter chain."""
    from safetensors.torch import load_file

    base_id = ""
    deltas: dict[str, list[tuple[Any, Any, float]]] = {}
    for ad in adapter_dirs:
        cfg = json.loads((ad / "adapter_config.json").read_text(encoding="utf-8"))
        if not base_id:
            b = str(cfg.get("base_model_name_or_path") or "")
            if b and not b.startswith("/") and not Path(b).is_dir():
                base_id = b
        r = float(cfg["r"])
        alpha = float(cfg["lora_alpha"])
        scale = alpha / r
        if cfg.get("use_rslora"):
            import math
            scale = alpha / math.sqrt(r)
        sd = load_file(str(ad / "adapter_model.safetensors"), device="cpu")
        a_map: dict[str, Any] = {}
        b_map: dict[str, Any] = {}
        for k, v in sd.items():
            clean = k
            if clean.startswith("base_model.model."):
                clean = clean[len("base_model.model.") :]
            if clean.endswith(".lora_A.weight"):
                a_map[clean[: -len(".lora_A.weight")] + ".weight"] = v
            elif clean.endswith(".lora_B.weight"):
                b_map[clean[: -len(".lora_B.weight")] + ".weight"] = v
        assert set(a_map) == set(b_map) and a_map, f"Mismatched or empty LoRA A/B keys in {ad}"
        for base_key in sorted(a_map):
            deltas.setdefault(base_key, []).append((a_map[base_key], b_map[base_key], scale))
    if not base_id:
        base_id = "unsloth/gpt-oss-20b-BF16"
    return base_id, deltas


def materialize_model_if_adapter(
    model_ref: str, tag: str, work_root: Path = Path("/tmp/peft_merged"), *, base_snapshot: Path | None = None
) -> tuple[str, bool]:
    """If `model_ref` is a PEFT adapter, merge onto base BF16 into `work_root/tag` and return `(merged_path, True)`.
    Otherwise return `(model_ref, False)` unchanged."""
    ad_dir = _resolve_adapter_dir(model_ref)
    if ad_dir is None:
        return model_ref, False

    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file, save_file

    t0 = time.monotonic()
    chain = resolve_adapter_chain(ad_dir)
    base_id, deltas = _load_lora_deltas(chain)
    base_dir = base_snapshot or Path(base_id)
    if base_snapshot is None and not base_dir.is_dir():
        base_dir = Path(snapshot_download(base_id, token=os.environ.get("HF_TOKEN")))

    out_dir = work_root / tag
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy non-safetensors metadata from base, then prefer adapter's tokenizer/chat_template if present
    for f in base_dir.iterdir():
        if f.name.endswith(".safetensors") or f.name.startswith("."):
            continue
        if f.is_file():
            shutil.copy2(f, out_dir / f.name)
    for extra in TOKENIZER_FILES:
        if (ad_dir / extra).is_file():
            shutil.copy2(ad_dir / extra, out_dir / extra)

    idx_path = base_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        shard_to_keys: dict[str, set[str]] = {}
        for k, sh in wmap.items():
            shard_to_keys.setdefault(sh, set()).add(k)
        shard_files = sorted(shard_to_keys)
    else:
        shard_files = sorted(p.name for p in base_dir.glob("*.safetensors"))
        shard_to_keys = {sf: set(deltas) for sf in shard_files}

    matched = 0
    max_delta = 0.0
    rewritten_shards = 0
    for sf in shard_files:
        src_sf = base_dir / sf
        dst_sf = out_dir / sf
        hit_keys = [k for k in deltas if k in shard_to_keys.get(sf, set())]
        if not hit_keys:
            os.symlink(src_sf.resolve(), dst_sf)
            continue
        tensors = load_file(str(src_sf), device="cpu")
        for k in hit_keys:
            if k not in tensors:
                continue
            w = tensors[k]
            wf = w.float()
            for a_t, b_t, sc in deltas[k]:
                upd = (b_t.float() @ a_t.float()) * sc
                md = float(upd.abs().max().item())
                if md > max_delta:
                    max_delta = md
                wf = wf + upd
            tensors[k] = wf.to(w.dtype)
            matched += 1
        save_file(tensors, str(dst_sf))
        rewritten_shards += 1

    assert matched == len(deltas), f"Only matched {matched}/{len(deltas)} LoRA keys when merging {ad_dir}"
    assert max_delta > 1e-8, f"Zero LoRA weight delta when merging {ad_dir}!"
    _ensure_use_cache_true(out_dir)
    print(
        f"[FAST MERGE {tag}] Merged {len(chain)} adapter(s) ({matched} tensors, max_delta={max_delta:.3e}, "
        f"rewrote {rewritten_shards}/{len(shard_files)} shards) -> {out_dir} in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return str(out_dir), True

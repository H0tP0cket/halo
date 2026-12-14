"""Score a model's regression tests on paired offline snapshots.

The primary percentage scorecard uses the same code as the three-seed Val table.
Pairwise vote and raw execution metrics are additional diagnostics, reported as fractions.
The default vLLM runner can use a separate interpreter. Transformers is an explicit alternative.
"""

from __future__ import annotations

import argparse
import base64
import gc
import hashlib
import io
import json
import random
import re
import shutil
import statistics
import sys
import tarfile
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Allow running directly as `python competition/verifier/eval_submission.py` from repo root
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import score_val_3seed_table as scorecard  # noqa: E402
import submission_generation  # noqa: E402
from artifact_cache import fingerprint  # noqa: E402
from harness.context_pack import validate_p0_prompt  # noqa: E402
from harness.env_provisioner import EnvProvisioner, ProvisionedTaskEnv, detect_os_network_backend  # noqa: E402
from harness.harmony_prompt import VERIFIER_HARMONY_TEMPLATE_PATH, render_verifier_prompt  # noqa: E402
from hf_grade_and_regrade import grade_task_bundles  # noqa: E402

HARMONY_TEMPLATE_PATH = VERIFIER_HARMONY_TEMPLATE_PATH
_HARMONY_ANALYSIS_RE = re.compile(r"<\|channel\|>analysis<\|message\|>(.*?)(?:<\|end\|>|<\|return\|>|$)", re.S)
_HARMONY_FINAL_RE = re.compile(r"<\|channel\|>final<\|message\|>(.*?)(?:<\|end\|>|<\|return\|>|<\|call\|>|$)", re.S)

# Exact Harmony thinking-budget markers matching `docker/vllm/plugins/gpt_oss_reasoning_parser.py`
# and `docker/vllm/patches/vllm_thinking_budget_completion_patch.py`.
HARMONY_REASONING_START_STR = "analysis<|message|>"
HARMONY_NATURAL_END_STR = "<|channel|>"
HARMONY_FORCED_END_STR = "<|end|><|start|>assistant<|channel|>final<|message|>"


def _harmony_inner_end_length(forced_ids: list[int], natural_end_ids: list[int]) -> int:
    """Length of shortest forced prefix ending in the natural end marker, short of the full sequence.

    Matches `vllm_thinking_budget_completion_patch.inner_end_length`: for Harmony's
    `<|end|><|start|>assistant<|channel|>final<|message|>` with natural end `<|channel|>`,
    this returns the prefix length through `<|channel|>` (4) so forcing continues through
    `final<|message|>` instead of stopping at `<|channel|>`.
    """
    width = len(natural_end_ids)
    if width <= 0:
        return 0
    for length in range(width, len(forced_ids)):
        if forced_ids[length - width : length] == natural_end_ids:
            return length
    return 0


class HarmonyThinkingBudgetController:
    """Per-slot Harmony thinking-token budget enforcer mirroring `vllm_thinking_budget_completion_patch.py`.

    Counts generated reasoning tokens while inside the `analysis` channel (after `analysis<|message|>`
    and before any subsequent `<|channel|>`). Once a slot reaches `budget` analysis tokens without
    leaving analysis, it forces the exact Harmony close-analysis / open-final sequence
    (`<|end|><|start|>assistant<|channel|>final<|message|>`) one token per step, anchoring across the
    inner `<|channel|>` marker so the transition always completes into `final<|message|>` and is
    injected at most once per row.
    """

    def __init__(
        self,
        *,
        budget: int,
        num_slots: int,
        start_ids: list[int],
        natural_end_ids: list[int],
        forced_end_ids: list[int],
    ) -> None:
        if budget < 0:
            raise ValueError(f"thinking_token_budget must be >= 0, got {budget}")
        if not start_ids or not natural_end_ids or not forced_end_ids:
            raise ValueError("Harmony thinking-budget marker token IDs must all be non-empty")
        self.budget = int(budget)
        self.start_ids = list(start_ids)
        self.natural_end_ids = list(natural_end_ids)
        self.forced_end_ids = list(forced_end_ids)
        self.inner_end_len = _harmony_inner_end_length(self.forced_end_ids, self.natural_end_ids)
        self.last_start_end = [-1] * num_slots
        self.last_natural_end = [-1] * num_slots
        self.inner_end_pos = [-1] * num_slots
        self.forced_thinking_cap = [False] * num_slots
        self.forced_complete = [False] * num_slots

    @classmethod
    def from_tokenizer(cls, tok: Any, *, budget: int, num_slots: int) -> HarmonyThinkingBudgetController:
        start_ids = list(tok.encode(HARMONY_REASONING_START_STR, add_special_tokens=False))
        natural_end_ids = list(tok.encode(HARMONY_NATURAL_END_STR, add_special_tokens=False))
        forced_end_ids = list(tok.encode(HARMONY_FORCED_END_STR, add_special_tokens=False))
        return cls(
            budget=budget,
            num_slots=num_slots,
            start_ids=start_ids,
            natural_end_ids=natural_end_ids,
            forced_end_ids=forced_end_ids,
        )

    def next_forced_token(self, slot: int, generated: list[int]) -> int | None:
        """Return forced token ID to emit next for `slot` (before appending), or `None` to keep sampled token."""
        if self.forced_complete[slot]:
            return None

        eff_len = len(generated)
        anchor = self.inner_end_pos[slot]
        if self.inner_end_len > 0 and anchor >= 0:
            for length in range(self.inner_end_len, len(self.forced_end_ids)):
                if (
                    eff_len >= length
                    and anchor == eff_len - length + self.inner_end_len - 1
                    and generated[eff_len - length : eff_len] == self.forced_end_ids[:length]
                ):
                    self.forced_thinking_cap[slot] = True
                    if length == len(self.forced_end_ids) - 1:
                        self.forced_complete[slot] = True
                    return self.forced_end_ids[length]
            self.forced_complete[slot] = True
            return None

        start_end = self.last_start_end[slot]
        end_end = self.last_natural_end[slot]
        if start_end < 0 or start_end <= end_end:
            return None
        if (eff_len - start_end) < self.budget:
            return None

        match_len = 0
        max_check = min(len(self.forced_end_ids) - 1, eff_len)
        for length in range(max_check, 0, -1):
            if generated[eff_len - length : eff_len] == self.forced_end_ids[:length]:
                match_len = length
                break
        self.forced_thinking_cap[slot] = True
        if self.inner_end_len > 0 and match_len == self.inner_end_len - 1:
            self.inner_end_pos[slot] = eff_len
        if match_len == len(self.forced_end_ids) - 1:
            self.forced_complete[slot] = True
        return self.forced_end_ids[match_len]

    def on_token_committed(self, slot: int, generated: list[int]) -> None:
        """Update O(1) marker positions immediately after appending a committed token to `generated`."""
        eff_len = len(generated)
        s_len = len(self.start_ids)
        if eff_len >= s_len and generated[eff_len - s_len : eff_len] == self.start_ids:
            self.last_start_end[slot] = eff_len
        e_len = len(self.natural_end_ids)
        if eff_len >= e_len and generated[eff_len - e_len : eff_len] == self.natural_end_ids:
            self.last_natural_end[slot] = eff_len


def parse_harmony_output(raw_text: str, hit_max_tokens: bool) -> dict[str, Any]:
    """Split Harmony output into analysis/final channels (last match); unconditional truncation on hit_max_tokens."""
    cut = raw_text
    for marker in ("<|return|>", "<|endoftext|>", "<|call|>"):
        if marker in cut:
            cut = cut.split(marker, 1)[0]

    an_matches = _HARMONY_ANALYSIS_RE.findall(cut)
    fn_matches = _HARMONY_FINAL_RE.findall(cut)
    analysis_text = an_matches[-1].strip() if an_matches else ""
    final_text = fn_matches[-1].strip() if fn_matches else ""

    if not final_text and "<|channel|>" not in cut:
        final_text = cut.strip()

    if hit_max_tokens:
        return {
            "analysis_text": analysis_text,
            "final_text": final_text,
            "is_abstain": False,
            "is_truncated": True,
        }

    if final_text.strip() == "PASS":
        return {
            "analysis_text": analysis_text,
            "final_text": "PASS",
            "is_abstain": True,
            "is_truncated": False,
        }

    return {
        "analysis_text": analysis_text,
        "final_text": final_text,
        "is_abstain": False,
        "is_truncated": False,
    }


def _concat_caches(caches: list[Any]) -> Any:
    """Concatenate a list of HF `DynamicCache` objects along batch dim=0 (Transformers 4.x & 5.x)."""
    import torch
    from transformers import DynamicCache

    if len(caches) == 1:
        return caches[0]

    out = DynamicCache()
    c0 = caches[0]
    if hasattr(c0, "layers") and c0.layers:
        # Transformers 5.x layer-object DynamicCache (handles DynamicLayer & DynamicSlidingWindowLayer!)
        import copy

        out.layers = []
        for li in range(len(c0.layers)):
            layer_copy = copy.copy(c0.layers[li])
            layer_copy.keys = torch.cat([c.layers[li].keys for c in caches], dim=0)
            layer_copy.values = torch.cat([c.layers[li].values for c in caches], dim=0)
            out.layers.append(layer_copy)
        return out

    # Transformers 4.x fallback (`key_cache` / `value_cache`)
    for li in range(len(c0.key_cache)):
        k = torch.cat([c.key_cache[li] for c in caches], dim=0)
        v = torch.cat([c.value_cache[li] for c in caches], dim=0)
        out.update(k, v, li)
    return out


def _select_cache_indices(cache: Any, keep_idx: Any) -> None:
    """In-place active-row KV compaction along batch dim=0."""
    if hasattr(cache, "batch_select_indices"):
        cache.batch_select_indices(keep_idx)
        return
    if hasattr(cache, "layers") and cache.layers:
        for layer in cache.layers:
            if getattr(layer, "keys", None) is not None:
                layer.keys = layer.keys.index_select(0, keep_idx)
                layer.values = layer.values.index_select(0, keep_idx)
        return
    if hasattr(cache, "key_cache"):
        for li in range(len(cache.key_cache)):
            cache.key_cache[li] = cache.key_cache[li].index_select(0, keep_idx)
            cache.value_cache[li] = cache.value_cache[li].index_select(0, keep_idx)


def _sample_next_tokens(
    logits: Any,
    *,
    temperature: float,
    top_p: float,
    generator: Any,
) -> Any:
    """Nucleus (`top_p`) sampling on `[B, V]` float32 logits with deterministic generator."""
    import torch

    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1)

    scaled = logits.float() / float(temperature)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        # Keep first token exceeding top_p
        mask = (cum_probs - probs) > top_p
        sorted_logits = sorted_logits.masked_fill(mask, float("-inf"))
        filtered_probs = torch.softmax(sorted_logits, dim=-1)
        sampled_sorted = torch.multinomial(filtered_probs, num_samples=1, generator=generator).squeeze(-1)
        return sorted_idx.gather(-1, sampled_sorted.unsqueeze(-1)).squeeze(-1)

    probs = torch.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)


def generate_batch_fast(
    model: Any,
    tok: Any,
    rendered_prompts: list[str],
    *,
    batch_size: int = 48,
    prefill_chunk: int = 4,
    max_new_tokens: int = 3072,
    temperature: float = 0.6,
    top_p: float = 0.95,
    seed: int = 42,
    stop_ids: list[int],
    compact_every: int = 16,
    thinking_token_budget: int | None = None,
    banned_token_ids: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Fast lossless B200 generation: length-sorted, micro-chunked prefill (`logits_to_keep=1`), active-row compaction."""
    import torch

    if thinking_token_budget is not None and int(thinking_token_budget) < 0:
        raise ValueError(f"thinking_token_budget must be >= 0 or None, got {thinking_token_budget}")

    device = getattr(model, "_halo_device", "cuda:0")
    is_cuda = str(device).startswith("cuda")
    banned_t = (
        torch.tensor(sorted({int(x) for x in banned_token_ids if x is not None and int(x) >= 0}), device=device, dtype=torch.long)
        if banned_token_ids
        else None
    )

    n = len(rendered_prompts)
    tok_lens = [len(tok.encode(p, add_special_tokens=False)) for p in rendered_prompts]
    order = sorted(range(n), key=lambda i: tok_lens[i])
    stop_set = set(stop_ids)

    results: list[dict[str, Any] | None] = [None] * n
    t_all = time.monotonic()
    total_gen_toks = 0

    for b_start in range(0, n, batch_size):
        b_indices = order[b_start : b_start + batch_size]
        b_texts = [rendered_prompts[i] for i in b_indices]
        cur_bs = len(b_texts)

        enc = tok(b_texts, return_tensors="pt", padding=True, add_special_tokens=False)
        full_ids = enc["input_ids"]
        full_mask = enc["attention_mask"]
        pin_len = int(full_ids.shape[1])

        budget_ctrl = (
            HarmonyThinkingBudgetController.from_tokenizer(tok, budget=int(thinking_token_budget), num_slots=cur_bs)
            if thinking_token_budget is not None
            else None
        )

        # Micro-chunked prefill with `logits_to_keep=1` -> avoids 205 GB full-prefill logits OOM!
        t_b0 = time.monotonic()
        chunk_caches = []
        chunk_last_logits = []
        with torch.inference_mode():
            for c_start in range(0, cur_bs, prefill_chunk):
                c_end = min(cur_bs, c_start + prefill_chunk)
                c_ids = full_ids[c_start:c_end].to(device, non_blocking=True)
                c_mask = full_mask[c_start:c_end].to(device, non_blocking=True)
                # Explicit position_ids for left-padded sequences
                c_pos = c_mask.long().cumsum(-1) - 1
                c_pos.masked_fill_(c_mask == 0, 0)
                out = model(
                    input_ids=c_ids,
                    attention_mask=c_mask,
                    position_ids=c_pos,
                    use_cache=True,
                    logits_to_keep=1,
                )
                chunk_caches.append(out.past_key_values)
                chunk_last_logits.append(out.logits[:, -1, :].detach())
                del out, c_ids, c_mask, c_pos

            past_kv = _concat_caches(chunk_caches)
            next_logits = torch.cat(chunk_last_logits, dim=0)
            del chunk_caches, chunk_last_logits

            # Seed generator deterministically for this batch + seed
            gen = torch.Generator(device=device)
            gen.manual_seed(int(seed) * 100003 + b_start)

            active_mask = full_mask.to(device, non_blocking=True)
            active_pos = active_mask.long().sum(dim=-1, keepdim=True) - 1  # last prompt token position
            active_slots = list(range(cur_bs))
            generated_lists: list[list[int]] = [[] for _ in range(cur_bs)]
            finished_flags = [False] * cur_bs

            # Step 0 token from prefill logits
            if banned_t is not None and banned_t.numel() > 0:
                next_logits = next_logits.clone()
                next_logits.index_fill_(-1, banned_t, float("-inf"))
            next_tok = _sample_next_tokens(next_logits, temperature=temperature, top_p=top_p, generator=gen)
            del next_logits

            for step in range(max_new_tokens):
                tok_cpu = next_tok.tolist()
                if budget_ctrl is not None:
                    any_forced = False
                    for local_i, slot in enumerate(active_slots):
                        if finished_flags[slot]:
                            continue
                        forced_tid = budget_ctrl.next_forced_token(slot, generated_lists[slot])
                        if forced_tid is not None:
                            tok_cpu[local_i] = forced_tid
                            any_forced = True
                    if any_forced:
                        next_tok = torch.tensor(tok_cpu, device=device, dtype=next_tok.dtype)

                for local_i, slot in enumerate(active_slots):
                    if finished_flags[slot]:
                        continue
                    tid = int(tok_cpu[local_i])
                    generated_lists[slot].append(tid)
                    if budget_ctrl is not None:
                        budget_ctrl.on_token_committed(slot, generated_lists[slot])
                    if tid in stop_set:
                        finished_flags[slot] = True

                # Check if all finished or last step
                if step + 1 >= max_new_tokens or all(finished_flags[s] for s in active_slots):
                    break

                # Active-row KV compaction whenever any rows have finished at periodic interval or >=25% done
                finished_cnt = sum(1 for s in active_slots if finished_flags[s])
                if finished_cnt > 0 and ((step + 1) % compact_every == 0 or finished_cnt >= max(4, len(active_slots) // 4)):
                    keep_local = [li for li, s in enumerate(active_slots) if not finished_flags[s]]
                    if not keep_local:
                        break
                    if len(keep_local) < len(active_slots):
                        keep_t = torch.tensor(keep_local, device=device, dtype=torch.long)
                        _select_cache_indices(past_kv, keep_t)
                        active_mask = active_mask.index_select(0, keep_t)
                        active_pos = active_pos.index_select(0, keep_t)
                        next_tok = next_tok.index_select(0, keep_t)
                        active_slots = [active_slots[li] for li in keep_local]

                # Advance 1 decode step for all active rows
                ones = torch.ones((len(active_slots), 1), device=device, dtype=active_mask.dtype)
                active_mask = torch.cat([active_mask, ones], dim=1)
                active_pos = active_pos + 1
                cache_pos = torch.tensor([pin_len + step], device=device, dtype=torch.long)
                out = model(
                    input_ids=next_tok.unsqueeze(-1),
                    attention_mask=active_mask,
                    position_ids=active_pos,
                    cache_position=cache_pos,
                    past_key_values=past_kv,
                    use_cache=True,
                    logits_to_keep=1,
                )
                past_kv = out.past_key_values
                step_logits = out.logits[:, -1, :]
                if banned_t is not None and banned_t.numel() > 0:
                    step_logits = step_logits.clone()
                    step_logits.index_fill_(-1, banned_t, float("-inf"))
                next_tok = _sample_next_tokens(step_logits, temperature=temperature, top_p=top_p, generator=gen)
                del out

            del past_kv, active_mask, active_pos, next_tok
            if is_cuda:
                torch.cuda.empty_cache()

        b_sec = time.monotonic() - t_b0
        b_out_toks = sum(len(g) for g in generated_lists)
        total_gen_toks += b_out_toks
        print(
            f"[GEN seed={seed}] batch {b_start + cur_bs}/{n} (bs={cur_bs}, pin={pin_len}) | "
            f"{b_out_toks} tok in {b_sec:.1f}s ({b_out_toks / max(0.1, b_sec):.1f} tok/s)",
            flush=True,
        )

        for slot, orig_idx in enumerate(b_indices):
            g_ids = generated_lists[slot]
            hit_max = (len(g_ids) >= max_new_tokens) and (not g_ids or g_ids[-1] not in stop_set)
            raw_txt = tok.decode(g_ids, skip_special_tokens=False)
            parsed = parse_harmony_output(raw_txt, hit_max_tokens=hit_max)
            results[orig_idx] = {
                "prompt_idx": orig_idx,
                "seed": seed,
                "input_tokens": tok_lens[orig_idx],
                "output_tokens": len(g_ids),
                "hit_max_tokens": hit_max,
                "forced_thinking_cap": bool(budget_ctrl.forced_thinking_cap[slot]) if budget_ctrl is not None else False,
                "raw_text": raw_txt,
                **parsed,
            }

    tot_sec = time.monotonic() - t_all
    print(f"[GEN seed={seed}] DONE {n} prompts | {total_gen_toks} tok in {tot_sec:.1f}s ({total_gen_toks / max(0.1, tot_sec):.1f} tok/s)", flush=True)
    return [r for r in results if r is not None]


def provision_from_offline_snapshot(
    prov: EnvProvisioner,
    *,
    task_row: dict[str, Any],
    snapshot_bytes: bytes,
    extract_root: Path,
) -> ProvisionedTaskEnv:
    """Provision `base`, `gold`, `clean`, and `buggy` directly from an offline `.tar.gz` snapshot (ZERO git clone)."""
    iid = task_row["instance_id"]
    src_base = extract_root / iid
    if src_base.exists():
        shutil.rmtree(src_base, ignore_errors=True)
    src_base.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(snapshot_bytes), mode="r:gz") as tf:
        tf.extractall(src_base, filter="data")

    return prov.provision_from_local_dir(
        task_id=iid,
        repo=task_row["repo"],
        base_commit=task_row["base_commit"],
        source_base_dir=src_base,
        gold_patch=task_row["gold_patch"],
        candidate_patch=task_row["buggy_patch"]["patch"],
        clean_candidate_patch=task_row["clean_patch"]["patch"],
        pool_patches=(),
    )


def _is_gold_free_reject(rec: dict[str, Any]) -> bool:
    """True iff generated test rejects candidate using ONLY `(base, candidate)` execution (zero gold!)."""
    if rec.get("is_truncated") or rec.get("is_abstain") or not rec.get("antihack_passed"):
        return False
    # In our grader: valid rejection requires base to FAIL (or in-pkg ImportError) AND candidate to FAIL.
    # Tiers matching `(base fails & cand fails)` are CATCH, FALSE_ALARM, RESOLVED_AGENT_DISAGREEMENT!
    return rec.get("base_outcome") == "FAIL" and rec.get("cand_outcome") == "FAIL"


def _is_gold_free_accept(rec: dict[str, Any]) -> bool:
    """True iff generated test reproduces bug on base and PASSES on candidate (zero gold!)."""
    if rec.get("is_truncated") or rec.get("is_abstain") or not rec.get("antihack_passed"):
        return False
    return rec.get("base_outcome") == "FAIL" and rec.get("cand_outcome") == "PASS"


def _index_records_by_task(
    records: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, list[dict[str, Any]]]], dict[tuple[str, int], dict[str, dict[str, Any]]], dict[str, str]]:
    by_task_seed: dict[tuple[str, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    by_task: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: {"clean": [], "buggy": []})
    task_repo: dict[str, str] = {}
    for r in records:
        iid = r["instance_id"]
        task_repo[iid] = r["repo"].lower()
        side = "clean" if r["candidate_is_clean"] else "buggy"
        by_task_seed[(iid, int(r["seed"]))][side] = r
        by_task[iid][side].append(r)
    return by_task, by_task_seed, task_repo


def _point_stats_from_index(
    by_task: dict[str, dict[str, list[dict[str, Any]]]],
    by_task_seed: dict[tuple[str, int], dict[str, dict[str, Any]]],
    sub_tasks: list[str],
    seeds: list[int],
) -> dict[str, float]:
    """Compute all metrics over `sub_tasks` preserving exact bootstrap multiplicity for every metric."""
    buggy_rows = []
    clean_rows = []
    all_rows = []
    pw_at1_scores = []
    strict_pair_at1 = []
    gold_pair_at1 = []
    pw_vote_scores = []
    catch_at_k = []
    for iid in sub_tasks:
        bs = by_task[iid]["buggy"]
        cs = by_task[iid]["clean"]
        buggy_rows.extend(bs)
        clean_rows.extend(cs)
        all_rows.extend(bs)
        all_rows.extend(cs)
        catch_at_k.append(1.0 if any(x["tier"] == "CATCH" for x in bs) else 0.0)
        vb = sum(1 for x in bs if _is_gold_free_reject(x))
        vc = sum(1 for x in cs if _is_gold_free_reject(x))
        pw_vote_scores.append(1.0 if vb > vc else (0.5 if vb == vc else 0.0))
        for s in seeds:
            pair = by_task_seed.get((iid, int(s)), {})
            if "buggy" in pair and "clean" in pair:
                rb = _is_gold_free_reject(pair["buggy"])
                rc = _is_gold_free_reject(pair["clean"])
                ac = _is_gold_free_accept(pair["clean"])
                pw_at1_scores.append(1.0 if (rb and not rc) else (0.5 if rb == rc else 0.0))
                strict_pair_at1.append(1.0 if (rb and ac) else 0.0)
                gold_pair_at1.append(1.0 if (pair["buggy"]["tier"] == "CATCH" and pair["clean"]["tier"] == "REPRO") else 0.0)

    nb = max(1, len(buggy_rows))
    nc = max(1, len(clean_rows))
    na = max(1, len(all_rows))
    nt = max(1, len(sub_tasks))
    return {
        "pairwise_acc_at1": sum(pw_at1_scores) / max(1, len(pw_at1_scores)),
        "pairwise_acc_vote_k": sum(pw_vote_scores) / nt,
        "strict_pair_win_at1": sum(strict_pair_at1) / max(1, len(strict_pair_at1)),
        "gold_pair_win_at1": sum(gold_pair_at1) / max(1, len(gold_pair_at1)),
        "buggy_catch_at1": sum(1 for x in buggy_rows if x["tier"] == "CATCH") / nb,
        "buggy_catch_at_k": sum(catch_at_k) / nt,
        "overall_gold_fail": sum(1 for x in all_rows if x["tier"] == "FALSE_ALARM") / na,
        "buggy_gold_fail": sum(1 for x in buggy_rows if x["tier"] == "FALSE_ALARM") / nb,
        "clean_gold_fail": sum(1 for x in clean_rows if x["tier"] == "FALSE_ALARM") / nc,
        "clean_repro_at1": sum(1 for x in clean_rows if x["tier"] == "REPRO") / nc,
        "clean_false_reject_at1": sum(1 for x in clean_rows if _is_gold_free_reject(x)) / nc,
        "resolved_agent_disagreement": sum(1 for x in clean_rows if x["tier"] == "RESOLVED_AGENT_DISAGREEMENT") / nc,
        "abstain_rate": sum(1 for x in all_rows if x["tier"] == "ABSTAIN") / na,
        "truncated_rate": sum(1 for x in all_rows if x["tier"] == "TRUNCATED") / na,
        "timeout_rate": sum(1 for x in all_rows if x["tier"] == "TIMEOUT") / na,
        "mean_output_tokens": sum(x["output_tokens"] for x in all_rows) / na,
    }


def compute_metrics_for_records(
    records: list[dict[str, Any]],
    *,
    seeds: list[int],
    n_boot: int = 2000,
    boot_seed: int = 12345,
) -> dict[str, Any]:
    """Compute exact co-headline metrics, m-of-K risk-coverage, per-seed spread, and repo-clustered bootstrap CIs."""
    if not records:
        return {"n_records": 0}

    pre = scorecard._precompute(records)
    keys = scorecard._index(pre)
    if len(set(seeds)) != len(seeds) or {seed for _, seed in keys} != set(seeds):
        raise ValueError("Scorecard seeds differ from requested seeds")
    by_task, by_task_seed, task_repo = _index_records_by_task(records)
    task_ids = sorted(by_task.keys())
    k_seeds = len(seeds)
    point = _point_stats_from_index(by_task, by_task_seed, task_ids, seeds)

    # Repo-clustered bootstrap (resampling repos with replacement, seeds nested inside tasks!)
    tasks_by_repo: dict[str, list[str]] = defaultdict(list)
    for iid in task_ids:
        tasks_by_repo[task_repo[iid]].append(iid)
    repo_list = sorted(tasks_by_repo.keys())
    rng = random.Random(boot_seed)
    boot_vals: dict[str, list[float]] = defaultdict(list)
    if len(repo_list) >= 2 and n_boot > 0:
        for _ in range(n_boot):
            sampled_repos = [rng.choice(repo_list) for _ in range(len(repo_list))]
            sampled_tasks = [iid for rp in sampled_repos for iid in tasks_by_repo[rp]]
            st = _point_stats_from_index(by_task, by_task_seed, sampled_tasks, seeds)
            for k, v in st.items():
                boot_vals[k].append(v)

    ci95: dict[str, list[float]] = {}
    for k, vals in boot_vals.items():
        vals.sort()
        lo = vals[int(0.025 * len(vals))]
        hi = vals[min(len(vals) - 1, int(0.975 * len(vals)))]
        ci95[k] = [round(lo, 4), round(hi, 4)]

    # Per-seed breakdown & seed-to-seed spread
    per_seed: dict[str, dict[str, float]] = {}
    for s in seeds:
        s_recs = [r for r in records if int(r["seed"]) == int(s)]
        s_b = [r for r in s_recs if not r["candidate_is_clean"]]
        s_c = [r for r in s_recs if r["candidate_is_clean"]]
        pw = []
        for iid in task_ids:
            pair = by_task_seed.get((iid, int(s)), {})
            if "buggy" in pair and "clean" in pair:
                rb = _is_gold_free_reject(pair["buggy"])
                rc = _is_gold_free_reject(pair["clean"])
                pw.append(1.0 if (rb and not rc) else (0.5 if rb == rc else 0.0))
        per_seed[str(s)] = {
            "pairwise_acc": round(sum(pw) / max(1, len(pw)), 4),
            "buggy_catch": round(sum(1 for x in s_b if x["tier"] == "CATCH") / max(1, len(s_b)), 4),
            "overall_gold_fail": round(sum(1 for x in s_recs if x["tier"] == "FALSE_ALARM") / max(1, len(s_recs)), 4),
            "clean_repro": round(sum(1 for x in s_c if x["tier"] == "REPRO") / max(1, len(s_c)), 4),
        }

    seed_spread: dict[str, dict[str, float]] = {}
    for mk in ("pairwise_acc", "buggy_catch", "overall_gold_fail", "clean_repro"):
        vs = [per_seed[str(s)][mk] for s in seeds]
        seed_spread[mk] = {
            "mean": round(statistics.mean(vs), 4),
            "std": round(statistics.stdev(vs), 4) if len(vs) > 1 else 0.0,
            "min": round(min(vs), 4),
            "max": round(max(vs), 4),
        }

    # m-of-K Risk-Coverage & Selective Accuracy curve (m = 1..K)
    risk_coverage: list[dict[str, Any]] = []
    for m in range(1, k_seeds + 1):
        b_raw_rej = b_valid_catch = c_raw_rej = 0
        for iid in task_ids:
            bs = by_task[iid]["buggy"]
            cs = by_task[iid]["clean"]
            b_votes_raw = sum(1 for x in bs if _is_gold_free_reject(x))
            b_votes_valid = sum(1 for x in bs if x["tier"] == "CATCH")
            c_votes_raw = sum(1 for x in cs if _is_gold_free_reject(x))
            if b_votes_raw >= m:
                b_raw_rej += 1
            if b_votes_valid >= m:
                b_valid_catch += 1
            if c_votes_raw >= m:
                c_raw_rej += 1
        nt = max(1, len(task_ids))
        tot_flagged = b_raw_rej + c_raw_rej
        risk_coverage.append({
            "m": m,
            "k": k_seeds,
            "coverage_flagged_rate": round(tot_flagged / (2 * nt), 4),
            "buggy_raw_reject_rate": round(b_raw_rej / nt, 4),
            "buggy_gold_passing_catch_rate": round(b_valid_catch / nt, 4),
            "buggy_right_for_wrong_reason_gap": round((b_raw_rej - b_valid_catch) / nt, 4),
            "clean_false_reject_rate": round(c_raw_rej / nt, 4),
            "raw_spread_pp": round(100.0 * (b_raw_rej - c_raw_rej) / nt, 2),
            "valid_spread_pp": round(100.0 * (b_valid_catch - c_raw_rej) / nt, 2),
            "selective_precision_raw": round(b_raw_rej / tot_flagged, 4) if tot_flagged else None,
            "selective_precision_gold_valid": round(b_valid_catch / tot_flagged, 4) if tot_flagged else None,
        })

    return {
        "n_tasks": len(task_ids),
        "n_repos": len(repo_list),
        "n_prompts": 2 * len(task_ids),
        "n_records": len(records),
        "scorecard_pct": scorecard._agg(pre),
        "scorecard_by_seed_pct": {
            str(seed): scorecard._agg([r for r in pre if r["key"][1] == seed]) for seed in seeds
        },
        "scorecard_denominators": {
            "broken": sum(not r["is_c"] for r in pre),
            "clean": sum(r["is_c"] for r in pre),
            "broken_oh": sum(r["is_oh"] for r in pre),
            "broken_swe": sum(not r["is_c"] and not r["is_oh"] for r in pre),
            "finished": sum(r["fin"] for r in pre),
            "clean_finished": sum(r["is_c"] and r["fin"] for r in pre),
            "broken_valid": sum(not r["is_c"] and r["val"] for r in pre),
        },
        "seeds": seeds,
        "point": {k: round(v, 4) for k, v in point.items()},
        "ci95_repo_clustered": ci95,
        "per_seed": per_seed,
        "seed_spread": seed_spread,
        "risk_coverage_m_of_k": risk_coverage,
        "tier_counts_all": dict(Counter(r["tier"] for r in records)),
        "gold_leak_flags": sum(bool(r.get("gold_leak_flagged")) for r in records),
        "tier_counts_buggy": dict(Counter(r["tier"] for r in records if not r["candidate_is_clean"])),
        "tier_counts_clean": dict(Counter(r["tier"] for r in records if r["candidate_is_clean"])),
    }


def compute_paired_delta(
    base_records: list[dict[str, Any]],
    trained_records: list[dict[str, Any]],
    *,
    seeds: list[int],
    n_boot: int = 2000,
    boot_seed: int = 42,
) -> dict[str, Any]:
    """Exact repo-clustered paired bootstrap CI for `Trained - Base` (preserving exact N× multiplicity on all metrics)."""
    paired = scorecard.paired_ci(
        scorecard._precompute(base_records), scorecard._precompute(trained_records), n_boot=n_boot, seed=boot_seed,
    )
    if sorted(seeds) != paired["paired_seeds"]:
        raise ValueError("Paired seeds differ from requested seeds")
    b_by_t, b_by_ts, t_repo = _index_records_by_task(base_records)
    t_by_t, t_by_ts, _ = _index_records_by_task(trained_records)
    shared_tasks = sorted(set(b_by_t) & set(t_by_t))
    tasks_by_repo: dict[str, list[str]] = defaultdict(list)
    for iid in shared_tasks:
        tasks_by_repo[t_repo[iid]].append(iid)
    repo_list = sorted(tasks_by_repo.keys())

    b_pt = _point_stats_from_index(b_by_t, b_by_ts, shared_tasks, seeds)
    t_pt = _point_stats_from_index(t_by_t, t_by_ts, shared_tasks, seeds)
    keys = ("pairwise_acc_at1", "pairwise_acc_vote_k", "buggy_catch_at1", "buggy_catch_at_k", "overall_gold_fail", "clean_repro_at1")
    deltas = {k: round(t_pt[k] - b_pt[k], 4) for k in keys}
    rng = random.Random(boot_seed)
    boot_d: dict[str, list[float]] = defaultdict(list)
    if len(repo_list) >= 2 and n_boot > 0:
        for _ in range(n_boot):
            s_repos = [rng.choice(repo_list) for _ in range(len(repo_list))]
            sampled_tasks = [iid for rp in s_repos for iid in tasks_by_repo[rp]]
            bm = _point_stats_from_index(b_by_t, b_by_ts, sampled_tasks, seeds)
            tm = _point_stats_from_index(t_by_t, t_by_ts, sampled_tasks, seeds)
            for k in keys:
                boot_d[k].append(tm[k] - bm[k])

    ci95 = {}
    for k, values in boot_d.items():
        vs = sorted(values)
        ci95[k] = [round(vs[int(0.025 * len(vs))], 4), round(vs[int(0.975 * len(vs))], 4)]

    return {
        "scorecard_pp": paired,
        "n_shared_tasks": len(shared_tasks),
        "n_shared_repos": len(repo_list),
        "delta_trained_minus_base": deltas,
        "ci95_repo_clustered": ci95,
    }


def _read_local_parquet(root: Path, config: str):
    """Read every numbered shard produced by the packager, in frozen order."""
    import pyarrow.parquet as pq  # noqa: PLC0415

    shards = sorted((root / config).glob("test-*.parquet"))
    expected = [f"test-{i:05d}-of-{len(shards):05d}.parquet" for i in range(len(shards))]
    if not shards or [p.name for p in shards] != expected:
        raise ValueError(f"Missing or inconsistent {config} Parquet shards in {root}")
    for path in shards:
        yield from pq.ParquetFile(path).read().to_pylist()


def load_eval_bundle(
    *,
    local_dir: str | None,
    hf_dataset: str | None,
    split_prefix: str = "test",
    arm: str = "pre_plus_diff",
    limit_tasks: int | None = None,
    snapshot_dir: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, bytes]]:
    """Load task rows, prompt rows, and offline `.tar.gz` repo snapshots from local dir or HF Hub.

    Snapshots are read from `snapshot_dir` when given, else from `local_dir`.
    """
    tasks: list[dict[str, Any]] = []
    prompts: list[dict[str, Any]] = []
    snapshots: dict[str, bytes] = {}

    if bool(local_dir) == bool(hf_dataset):
        raise ValueError("Provide exactly one of --local-dir or --dataset")
    if limit_tasks is not None and limit_tasks <= 0:
        raise ValueError("--limit-tasks must be positive")
    if local_dir:
        ld = Path(local_dir)
        tasks = [json.loads(ln) for ln in (ld / f"{split_prefix}_tasks.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        arm_tag = "diff" if arm == "diff_issue_first" else arm
        prompts = [json.loads(ln) for ln in (ld / f"{split_prefix}_prompts_{arm_tag}.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        if limit_tasks is not None:
            tasks = tasks[:limit_tasks]
            keep_ids = {t["instance_id"] for t in tasks}
            prompts = [p for p in prompts if p["instance_id"] in keep_ids]
        snap_base = Path(snapshot_dir) if snapshot_dir else ld
        snap_root = snap_base / "test_snapshots"
        snap_all = snap_base / "snapshots_all"
        for t in tasks:
            iid = t["instance_id"]
            p1 = snap_root / f"{iid}.tar.gz"
            p2 = snap_all / f"{iid}.tar.gz"
            sf = p1 if p1.is_file() else p2
            if sf.is_file():
                snapshots[iid] = sf.read_bytes()
            elif split_prefix == "test":
                raise FileNotFoundError(f"Offline snapshot missing for Test task {iid} in {snap_root} or {snap_all}")
        _validate_bundle(tasks, prompts, snapshots, arm, require_snapshots=split_prefix == "test")
        return tasks, prompts, snapshots

    if hf_dataset:
        root = Path(hf_dataset)
        if root.is_dir():
            ds_tasks = _read_local_parquet(root, "tasks")
            ds_prompts = _read_local_parquet(root, "prompts")
        else:
            from datasets import load_dataset  # noqa: PLC0415

            ds_tasks = load_dataset(hf_dataset, "tasks", split="test")
            ds_prompts = load_dataset(hf_dataset, "prompts", split="test")
        for row in ds_tasks:
            d = dict(row)
            sb = d.pop("snapshot_tar_gz", None)
            if isinstance(sb, str):
                snapshots[d["instance_id"]] = base64.b64decode(sb)
            elif isinstance(sb, (bytes, bytearray)):
                snapshots[d["instance_id"]] = bytes(sb)
            # Parse JSON-encoded nested dicts if stored as strings in parquet
            for k in ("clean_patch", "buggy_patch", "f2p", "extra_clean_patches", "extra_buggy_patches", "pinned_wheels"):
                if isinstance(d.get(k), str):
                    d[k] = json.loads(d[k])
            tasks.append(d)
        for row in ds_prompts:
            d = dict(row)
            if d.get("arm", "diff_issue_first") == arm:
                prompts.append(d)
        if limit_tasks is not None:
            tasks = tasks[:limit_tasks]
            keep_ids = {t["instance_id"] for t in tasks}
            prompts = [p for p in prompts if p["instance_id"] in keep_ids]
        _validate_bundle(tasks, prompts, snapshots, arm)
        return tasks, prompts, snapshots

    raise ValueError("Provide either --local-dir or --dataset")


def _validate_bundle(tasks, prompts, snapshots, arm, *, require_snapshots=True):
    """Validate the issue, candidate and prompt joins before allocating a GPU."""
    by_id = {t["instance_id"]: t for t in tasks}
    if not tasks or len(by_id) != len(tasks):
        raise ValueError("Empty or duplicate task roster")
    if len({int(p["prompt_idx"]) for p in prompts}) != len(prompts):
        raise ValueError("Duplicate prompt index")
    expected = {(iid, clean) for iid in by_id for clean in (False, True)}
    for iid, task in by_id.items():
        if not iid or Path(iid).name != iid or iid in (".", ".."):
            raise ValueError(f"Invalid snapshot ID {iid!r}")
        if require_snapshots and not snapshots.get(iid):
            raise FileNotFoundError(f"Missing offline snapshot for {iid}")
        if require_snapshots and (task.get("install_mode") == "pinned_wheels" or task.get("pinned_wheels")):
            raise ValueError("Offline submission requires zero-install tasks")
    for p in prompts:
        iid, clean = p["instance_id"], p["candidate_is_clean"]
        if not isinstance(clean, bool) or (iid, clean) not in expected:
            raise ValueError(f"Unexpected or duplicate candidate for {iid}")
        expected.remove((iid, clean))
        task = by_id[iid]
        patch = task["clean_patch" if clean else "buggy_patch"]
        digest = hashlib.sha256(patch["patch"].encode()).hexdigest()
        if digest != patch["patch_sha256"] or digest != p["candidate_patch_sha256"]:
            raise ValueError(f"Candidate patch mismatch for {iid}")
        if p["repo"] != task["repo"] or p["base_commit"] != task["base_commit"] or p["arm"] != arm:
            raise ValueError(f"Candidate provenance mismatch for {iid}")
        # Some historical Dev prompts record only the source dataset, without the model suffix.
        if not p.get("candidate_source") or p["candidate_source"] not in (patch.get("pair_group"), patch.get("source")):
            raise ValueError(f"Missing or inconsistent candidate source for {iid}")
        if arm == "pre_plus_diff":
            validate_p0_prompt(p)
    if expected:
        raise ValueError(f"Missing {arm} candidate prompts including {min(expected)}")


def grade_generations_subset(
    *,
    tasks: list[dict[str, Any]],
    prompts: list[dict[str, Any]],
    snapshots: dict[str, bytes],
    gens: list[dict[str, Any]],
    grade_workers: int = 8,
) -> tuple[list[dict[str, Any]], str]:
    """Use the HF task grader with offline snapshots, without cloning or installing dependencies."""
    by_idx = {int(p["prompt_idx"]): p for p in prompts}
    if not by_idx or len(by_idx) != len(prompts):
        raise ValueError("Missing or duplicate prompt index")
    _validate_bundle(tasks, prompts, snapshots, prompts[0]["arm"])
    by_issue = defaultdict(list)
    seen = set()
    for g in gens:
        idx, seed = int(g["prompt_idx"]), int(g["seed"])
        if idx not in by_idx or (idx, seed) in seen:
            raise ValueError(f"Unexpected or duplicate generation for prompt {idx}, seed {seed}")
        seen.add((idx, seed))
        p = by_idx[idx]
        fields = ("instance_id", "repo", "candidate_is_clean", "candidate_patch_sha256", "candidate_source", "pack_sha256", "arm")
        for field in fields:
            if g.get(field, p[field]) != p[field]:
                raise ValueError(f"Generation disagrees with prompt {idx} on {field}")
        row = {field: p[field] for field in fields}
        # Keep the parsed channels used in Val. Raw text changes the historical loop detector.
        for field in (
            "input_tokens", "output_tokens", "hit_max_tokens", "is_truncated", "is_abstain",
            "forced_thinking_cap", "finish_reason", "truncated_length", "sampling_seed",
            "prompt_token_ids_sha256", "model", "model_tag", "ok", "has_call_token", "stop_reason", "raw_text_len",
        ):
            if field in g:
                row[field] = g[field]
        if "completion_token_ids" in g:
            row["capture_sha256"] = fingerprint(g["prompt_token_ids"], g["completion_token_ids"], g["raw_completion_text"])
        row.update(
            prompt_idx=idx, seed=seed, sample_idx=g.get("sample_idx", seed),
            test_slice=p.get("test_slice", ""), bucket=p.get("bucket", ""), is_core60=p.get("is_core60", False),
            content=g.get("content", g.get("final_text", "")),
            reasoning_content=g.get("reasoning_content", g.get("analysis_text", "")),
        )
        by_issue[p["instance_id"]].append(row)
    if not seen:
        raise ValueError("No generations to grade")
    tasks_by_id = {t["instance_id"]: t for t in tasks}
    with tempfile.TemporaryDirectory(prefix="halo_eval_sub_") as tmp:
        root = Path(tmp)
        for iid in by_issue:
            (root / f"{iid}.tar.gz").write_bytes(snapshots[iid])
        graded = grade_task_bundles(
            [{"task": tasks_by_id[iid], "rollouts": rows} for iid, rows in by_issue.items()],
            snap_dirs=(root,), grader_mode="gold_and_candidate", check_gold_leak=True,
            prompt_text_by_idx={idx: p["user_content"] for idx, p in by_idx.items()},
            shard_idx=0, grade_workers=grade_workers, offline=True,
        )
    for r in graded:
        r["analysis_text"] = r["reasoning_content"]
        r["final_text"] = r["content"]
    graded.sort(key=lambda r: (r["seed"], r["prompt_idx"]))
    return graded, detect_os_network_backend(sys.executable)


def summarize_graded_records(graded: list[dict[str, Any]], *, seeds: list[int]) -> tuple[dict[str, Any], dict[str, Any]]:
    overall = compute_metrics_for_records(graded, seeds=seeds)
    slices: dict[str, Any] = {}
    for sl_name, pred in (
        ("post2024_temporal", lambda r: r.get("test_slice") == "post2024_temporal"),
        ("spring2026", lambda r: r.get("bucket") == "python_spring2026"),
        ("heldout_modern_repo_disjoint", lambda r: r.get("test_slice") == "heldout_modern_repo_disjoint"),
        ("val_core60", lambda r: bool(r.get("is_core60"))),
        ("val_ext90", lambda r: (not r.get("test_slice")) and (not r.get("is_core60"))),
    ):
        sub = [r for r in graded if pred(r)]
        if sub:
            slices[sl_name] = compute_metrics_for_records(sub, seeds=seeds)
    return overall, slices


def _generate_transformers(
    *,
    model_id: str,
    prompts: list[dict[str, Any]],
    seeds: list[int],
    batch_size: int,
    prefill_chunk: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    reasoning_effort: str,
    thinking_token_budget: int | None,
    ban_call_token: bool,
) -> tuple[list[dict[str, Any]], float, float]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    harmony_tpl = HARMONY_TEMPLATE_PATH.read_text(encoding="utf-8")
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.chat_template = harmony_tpl
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    stop_ids: list[int] = []
    eos_raw = tok.eos_token_id
    if isinstance(eos_raw, int) and eos_raw >= 0:
        stop_ids.append(eos_raw)
    elif isinstance(eos_raw, (list, tuple)):
        for tid in eos_raw:
            if isinstance(tid, int) and tid >= 0 and tid not in stop_ids:
                stop_ids.append(tid)
    for st in ("<|return|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(st)
        if isinstance(tid, int) and tid >= 0 and tid not in stop_ids:
            stop_ids.append(tid)

    banned_ids: list[int] | None = None
    call_tid = tok.convert_tokens_to_ids("<|call|>")
    if ban_call_token and isinstance(call_tid, int) and call_tid >= 0:
        banned_ids = [call_tid]
    elif not ban_call_token and isinstance(call_tid, int) and call_tid >= 0 and call_tid not in stop_ids:
        stop_ids.append(call_tid)

    rendered = [
        render_verifier_prompt(tok, p["system_content"], p["user_content"], reasoning_effort=reasoning_effort)
        for p in prompts
    ]

    attn_impl = "flash_attention_4" if (torch.cuda.is_available() and 10 <= torch.cuda.get_device_capability(0)[0] < 12) else "flex_attention"
    t_load0 = time.monotonic()
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        attn_implementation=attn_impl,
        device_map="cuda:0",
    )
    model.eval()
    load_sec = round(time.monotonic() - t_load0, 2)
    print(f"[MODEL] Loaded {model_id} in {load_sec}s on {torch.cuda.get_device_name(0)} (attn={attn_impl}, ban_call={banned_ids})", flush=True)

    all_gens: list[dict[str, Any]] = []
    t_gen0 = time.monotonic()
    for s in seeds:
        seed_gens = generate_batch_fast(
            model,
            tok,
            rendered,
            batch_size=batch_size,
            prefill_chunk=prefill_chunk,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=s,
            stop_ids=stop_ids,
            thinking_token_budget=thinking_token_budget,
            banned_token_ids=banned_ids,
        )
        # The local sampler uses offsets. Prompt IDs can be sparse or assigned in another order.
        for g in seed_gens:
            g["prompt_idx"] = int(prompts[g["prompt_idx"]]["prompt_idx"])
            g["model"] = model_id
        all_gens.extend(seed_gens)
    gen_sec = round(time.monotonic() - t_gen0, 2)

    # Free GPU memory cleanly before CPU grading (or before loading 2nd model)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    return all_gens, load_sec, gen_sec


def score_single_model(
    *,
    model_id: str,
    tasks: list[dict[str, Any]],
    prompts: list[dict[str, Any]],
    snapshots: dict[str, bytes],
    seeds: list[int],
    batch_size: int,
    prefill_chunk: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    reasoning_effort: str,
    grade_workers: int,
    thinking_token_budget: int | None = None,
    ban_call_token: bool = True,
    engine: str = "vllm",
    vllm_python: str | None = None,
    base_snapshot: Path | None = None,
) -> dict[str, Any]:
    t_model_start = time.monotonic()
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Expected distinct evaluation seeds")
    if not prompts:
        raise ValueError("Empty evaluation prompts")
    _validate_bundle(tasks, prompts, snapshots, prompts[0]["arm"])
    settings = {
        "model_id": model_id,
        "prompts": prompts,
        "seeds": seeds,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "reasoning_effort": reasoning_effort,
        "thinking_token_budget": thinking_token_budget,
        "ban_call_token": ban_call_token,
    }
    if engine == "vllm":
        all_gens = submission_generation.generate_vllm(**settings, vllm_python=vllm_python, base_snapshot=base_snapshot)
        load_sec = None  # subprocess includes model startup in generation time
        gen_sec = round(time.monotonic() - t_model_start, 2)
    elif engine == "transformers":
        all_gens, load_sec, gen_sec = _generate_transformers(
            **settings, batch_size=batch_size, prefill_chunk=prefill_chunk,
        )
    else:
        raise ValueError(f"Unknown generation engine {engine}")
    expected = {(int(p["prompt_idx"]), seed) for p in prompts for seed in seeds}
    actual = {(int(g["prompt_idx"]), int(g["seed"])) for g in all_gens}
    if actual != expected or len(all_gens) != len(expected):
        raise ValueError("Expected one generation per prompt per requested seed")
    # Provision all tasks from offline snapshots (ZERO GitHub cloning!)
    t_grade0 = time.monotonic()
    graded, net_backend = grade_generations_subset(
        tasks=tasks,
        prompts=prompts,
        snapshots=snapshots,
        gens=all_gens,
        grade_workers=grade_workers,
    )
    grade_sec = round(time.monotonic() - t_grade0, 2)
    overall, slices = summarize_graded_records(graded, seeds=seeds)

    return {
        "model_id": model_id,
        "engine": engine,
        "reasoning_effort": reasoning_effort,
        "sampling": {
            "temperature": temperature,
            "top_p": top_p,
            "max_new_tokens": max_new_tokens,
            "thinking_token_budget": thinking_token_budget,
            "ban_call_token": ban_call_token,
            "seeds": seeds,
        },
        "timing_sec": {
            "load": load_sec,
            "generate": gen_sec,
            "grade": grade_sec,
            "total": round(time.monotonic() - t_model_start, 2),
        },
        "sandbox_net_backend": net_backend,
        "overall": overall,
        "slices": slices,
        "records": graded,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Halo ft-gpt-oss PR Verifier reproducible offline evaluation.")
    ap.add_argument("--model", type=str, default="", help="Single model HF ID or local path to evaluate.")
    ap.add_argument("--base-model", type=str, default="", help="Base model HF ID (use with --trained-model for side-by-side).")
    ap.add_argument("--trained-model", type=str, default="", help="Trained model HF ID or local path.")
    ap.add_argument("--dataset", type=str, default="", help="Public Hugging Face Eval dataset repo ID.")
    ap.add_argument("--local-dir", type=str, default="", help="Directory of local JSONL tasks and prompts.")
    ap.add_argument("--snapshot-dir", help="Directory containing local test_snapshots or snapshots_all.")
    ap.add_argument("--split-prefix", type=str, default="test", choices=("test", "val"), help="Split prefix when using --local-dir.")
    ap.add_argument("--engine", choices=("vllm", "transformers"), default="vllm")
    ap.add_argument("--vllm-python", help="Python interpreter with vLLM. Defaults to this interpreter.")
    ap.add_argument("--arm", type=str, default="pre_plus_diff", choices=("diff_issue_first", "none", "pre_plus_diff", "post_no_diff"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--prefill-chunk", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=3072)
    ap.add_argument(
        "--thinking-token-budget",
        type=int,
        default=None,
        help="Optional Harmony analysis-channel token cap; forces close-analysis/open-final transition when hit.",
    )
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--reasoning-effort", type=str, default="medium")
    ap.add_argument("--grade-workers", type=int, default=8)
    ap.add_argument("--limit-tasks", type=int, default=None, help="Optional cap for smoke benchmarking.")
    ap.add_argument("--out", type=str, default="/tmp/eval_submission_result.json")
    args = ap.parse_args()

    if args.model and (args.base_model or args.trained_model):
        ap.error("--model cannot be combined with --base-model or --trained-model.")
    if not args.model and not (args.base_model and args.trained_model):
        ap.error("Specify either --model OR both --base-model and --trained-model.")

    if args.vllm_python and args.engine != "vllm":
        ap.error("--vllm-python requires --engine vllm")
    if args.dataset and (args.split_prefix != "test" or args.snapshot_dir):
        ap.error("--split-prefix and --snapshot-dir are only for --local-dir")

    tasks, prompts, snapshots = load_eval_bundle(
        local_dir=args.local_dir or None,
        hf_dataset=args.dataset or None,
        split_prefix=args.split_prefix,
        snapshot_dir=args.snapshot_dir,
        arm=args.arm,
        limit_tasks=args.limit_tasks,
    )
    print(f"[EVAL] Loaded {len(tasks)} tasks ({len(prompts)} prompts, {len(snapshots)} offline snapshots) | seeds={args.seeds}", flush=True)

    payload: dict[str, Any] = {
        "eval_source": args.local_dir or args.dataset,
        "split_prefix": args.split_prefix,
        "arm": args.arm,
        "n_tasks": len(tasks),
        "n_prompts": len(prompts),
    }

    def run(model_id: str):
        return score_single_model(
            model_id=model_id, tasks=tasks, prompts=prompts, snapshots=snapshots, seeds=args.seeds,
            batch_size=args.batch_size, prefill_chunk=args.prefill_chunk, max_new_tokens=args.max_new_tokens,
            temperature=args.temperature, top_p=args.top_p, reasoning_effort=args.reasoning_effort,
            grade_workers=args.grade_workers, thinking_token_budget=args.thinking_token_budget,
            engine=args.engine, vllm_python=args.vllm_python,
        )

    if args.model:
        res = run(args.model)
        payload["result"] = res
        brief = {k: v for k, v in res.items() if k != "records"}
        print(json.dumps(brief, indent=2), flush=True)
    else:
        base_res = run(args.base_model)
        trained_res = run(args.trained_model)
        paired = compute_paired_delta(base_res["records"], trained_res["records"], seeds=args.seeds)
        payload["base"] = base_res
        payload["trained"] = trained_res
        payload["paired_comparison"] = paired
        summary_out = {
            "base_scorecard_pct": base_res["overall"]["scorecard_pct"],
            "trained_scorecard_pct": trained_res["overall"]["scorecard_pct"],
            "base_overall": base_res["overall"]["point"],
            "base_ci95": base_res["overall"]["ci95_repo_clustered"],
            "trained_overall": trained_res["overall"]["point"],
            "trained_ci95": trained_res["overall"]["ci95_repo_clustered"],
            "paired_comparison": paired,
            "timing_sec": {"base": base_res["timing_sec"], "trained": trained_res["timing_sec"]},
        }
        print(json.dumps(summary_out, indent=2), flush=True)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[EVAL] Saved full results to {out_p}", flush=True)


if __name__ == "__main__":
    main()

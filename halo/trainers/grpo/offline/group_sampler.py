"""Offline GRPO's DP-sharded group sampler and the train and eval loaders built on it."""

import logging
import random
from collections import defaultdict
from functools import partial

import datasets
from torch.utils.data import BatchSampler, DataLoader, Dataset, Sampler
from transformers.trainer_utils import seed_worker

from halo.runtime.consensus import rank_min
from halo.runtime.ranks import get_global_world_size, is_global_main_process
from halo.trainers.loop.dataloaders import resolve_data_seed

logger = logging.getLogger(__name__)


def _count_straddles(ordered_blocks: list[list[int]], step_size: int) -> int:
    pos = 0
    straddles = 0
    for blk in ordered_blocks:
        end = pos + len(blk)
        if len(blk) <= step_size and (pos // step_size) != ((end - 1) // step_size):
            straddles += 1
        pos = end
    return straddles


def _pack_once(
    by_sz_orig: dict[int, list[list[int]]],
    oversized: list[list[int]],
    step_size: int,
    rng: random.Random | None,
) -> tuple[int, int, list[int]]:
    by_sz = {s: list(v) for s, v in by_sz_orig.items()}
    if rng is not None:
        for v in by_sz.values():
            rng.shuffle(v)

    full_bins_blocks: list[list[list[int]]] = []

    def _find_exact_combo(target: int, max_sz: int, avail: dict[int, int]) -> list[int] | None:
        if target == 0:
            return []
        for s in range(min(target, max_sz), 0, -1):
            if avail.get(s, 0) > 0:
                avail[s] -= 1
                sub = _find_exact_combo(target - s, s, avail)
                if sub is not None:
                    return [s, *sub]
                avail[s] += 1
        return None

    avail_counts = {s: len(v) for s, v in by_sz.items()}
    while True:
        sizes_present = [s for s, c in avail_counts.items() if c > 0]
        if not sizes_present:
            break
        if rng is not None:
            rng.shuffle(sizes_present)
        found: list[int] | None = None
        for lead in sizes_present:
            avail_counts[lead] -= 1
            sub = _find_exact_combo(step_size - lead, step_size - lead, avail_counts)
            if sub is not None:
                found = [lead, *sub]
                break
            avail_counts[lead] += 1
        if found is None:
            break
        full_bins_blocks.append([by_sz[s].pop() for s in found])

    if rng is not None:
        rng.shuffle(full_bins_blocks)

    leftovers = [blk for s in sorted(by_sz.keys(), reverse=True) for blk in by_sz[s]]
    partial_bins: list[list[list[int]]] = []
    for blk in leftovers:
        placed = False
        for b in partial_bins:
            if sum(len(x) for x in b) + len(blk) <= step_size:
                b.append(blk)
                placed = True
                break
        if not placed:
            partial_bins.append([blk])

    ordered_blocks: list[list[int]] = [
        *[blk for bin_blks in full_bins_blocks for blk in bin_blks],
        *oversized,
        *[blk for bin_blks in partial_bins for blk in bin_blks],
    ]
    n_straddles = _count_straddles(ordered_blocks, step_size)
    flat = [idx for blk in ordered_blocks for idx in blk]
    return n_straddles, len(partial_bins), flat


def _pack_group_blocks(blocks: list[list[int]], step_size: int, rng: random.Random | None = None) -> list[int]:
    """Bin-pack whole sibling groups into exact ``step_size`` windows so sibling completions share the
    exact same optimizer step (gradient accumulation boundary) without straddling."""
    if step_size <= 1:
        return [idx for blk in blocks for idx in blk]
    oversized: list[list[int]] = []
    by_sz: dict[int, list[list[int]]] = defaultdict(list)
    for blk in blocks:
        if len(blk) >= step_size:
            oversized.append(blk)
        else:
            by_sz[len(blk)].append(blk)

    best: tuple[int, int, list[int]] | None = None
    n_tries = 24 if rng is not None else 1
    for _ in range(n_tries):
        cand = _pack_once(by_sz, oversized, step_size, rng)
        if best is None or (cand[0], cand[1]) < (best[0], best[1]):
            best = cand
            if best[0] == 0:
                break
    assert best is not None
    return best[2]


class MultiGroupSampler(Sampler):
    """Cut contiguously across DP ranks, then shuffled with a rank-independent seed. A group may straddle ranks:
    advantages are precomputed and the ``1/group_size`` weight rides each row. :class:`GroupedLoaderMixin` equalizes
    per-rank counts. When ``group_paired=True``, whole groups stay intact across DP sharding and are bin-packed into
    ``step_size`` windows so sibling completions share the same optimizer update."""

    def __init__(self, group_ids, rank, world_size, shuffle=True, seed=0, *, group_paired: bool = False, step_size: int = 1):
        self.shuffle = shuffle
        # Rank-independent seed: the ranks sharing one DP slice (TP/ETP/CP siblings, a pipeline chain) must
        # iterate it in identical order.
        self.seed = seed
        self._epoch = 0
        self.group_paired = bool(group_paired)
        self.step_size = max(1, int(step_size))
        groups = defaultdict(list)
        for idx, gid in enumerate(group_ids):
            groups[gid].append(idx)
        blocks = list(groups.values())
        if self.group_paired:
            if world_size > 1:
                per_rank, remainder = divmod(len(blocks), world_size)
                start = rank * per_rank + min(rank, remainder)
                blocks = blocks[start : start + per_rank + (1 if rank < remainder else 0)]
            self._group_blocks = blocks
            if shuffle:
                rng = random.Random(seed)
                shuffled = [list(b) for b in blocks]
                rng.shuffle(shuffled)
                indices = _pack_group_blocks(shuffled, self.step_size, rng)
            else:
                indices = [idx for blk in blocks for idx in blk]
        else:
            self._group_blocks = None
            indices = [idx for group in blocks for idx in group]
            if world_size > 1:
                per_rank, remainder = divmod(len(indices), world_size)
                start = rank * per_rank + min(rank, remainder)
                indices = indices[start : start + per_rank + (1 if rank < remainder else 0)]
            if shuffle:
                random.Random(seed).shuffle(indices)
        self.indices_sequence = indices
        if is_global_main_process():
            logger.info(
                f"MultiGroupSampler (rank {rank}, group_paired={self.group_paired}, step_size={self.step_size}): "
                f"Created sequence of {len(self.indices_sequence)} indices from {len(groups)} groups"
            )

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def __iter__(self):
        if self.group_paired and self._group_blocks is not None:
            if self.shuffle:
                rng = random.Random(self.seed + self._epoch + 1)
                shuffled = [list(b) for b in self._group_blocks]
                rng.shuffle(shuffled)
                indices = _pack_group_blocks(shuffled, self.step_size, rng)
            else:
                indices = [idx for blk in self._group_blocks for idx in blk]
            # Respect world-level equalization truncation if GroupedLoaderMixin trimmed indices_sequence.
            return iter(indices[: len(self.indices_sequence)])
        indices = self.indices_sequence.copy()
        if self.shuffle:
            # +1 offset so epoch 0 differs from the init shuffle.
            random.Random(self.seed + self._epoch + 1).shuffle(indices)
        return iter(indices)

    def __len__(self):
        return len(self.indices_sequence)


class GroupedLoaderMixin:
    """Mixed in ahead of the spine's DP loader mixin, whose loaders these replace."""

    def _cache_group_ids(self, train_dataset, eval_dataset) -> None:
        if self.accelerator.is_main_process:
            logger.info("Extracting group_ids from training dataset...")
        self._cached_train_group_ids = list(train_dataset["group_id"])
        if self.accelerator.is_main_process:
            logger.info(
                f"Training dataset info: {len(train_dataset)} examples, {len(set(self._cached_train_group_ids))} unique groups"
            )

        if eval_dataset is not None:
            if self.accelerator.is_main_process:
                logger.info("Extracting group_ids from evaluation dataset...")
            self._cached_eval_group_ids = list(eval_dataset["group_id"])
            if self.accelerator.is_main_process:
                logger.info(
                    f"Eval dataset info: {len(eval_dataset)} examples, {len(set(self._cached_eval_group_ids))} unique groups"
                )
        else:
            self._cached_eval_group_ids = None

    def get_train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        dataloader = self._build_grouped_dataloader(
            self.train_dataset,
            self._cached_train_group_ids,
            batch_size=self.args.per_device_train_batch_size,
            shuffle=True,
        )
        return self._prepare_dataloader(dataloader, num_processes=1, process_index=0)

    def get_eval_dataloader(self, eval_dataset: str | Dataset | None = None) -> DataLoader:
        def build(dataset):
            group_ids = self._cached_eval_group_ids if dataset is self.eval_dataset else None
            if group_ids is None and dataset is not None and "group_id" in dataset.column_names:
                group_ids = list(dataset["group_id"])
            eval_dataloader = self._build_grouped_dataloader(
                dataset, group_ids, batch_size=self.args.per_device_eval_batch_size, shuffle=False
            )
            # Already sharded by the sampler; num_processes=1 avoids accelerator re-sharding.
            return self._prepare_dataloader(eval_dataloader, num_processes=1, process_index=0)

        if eval_dataset is None or isinstance(eval_dataset, str) or eval_dataset is self.eval_dataset:
            return self._cached_eval_dataloader(eval_dataset, build)
        if isinstance(eval_dataset, datasets.Dataset):
            # Not the constructor's "eval" split: keyed by its fingerprint, which an attached reference
            # column derives from the scores' digest.
            return self._cached_eval_dataloader(eval_dataset, build, key=f"eval/{eval_dataset._fingerprint}")
        raise ValueError(
            f"Offline GRPO evaluates a map-style datasets.Dataset, since its sampler cuts rows by group and equalizes "
            f"the batch counts across ranks; got {type(eval_dataset).__name__}."
        )

    def _build_grouped_dataloader(self, dataset, group_ids, *, batch_size: int, shuffle: bool) -> DataLoader:
        """COLLECTIVE when the world has peers. Batch count equalized to the world minimum, else faster ranks exit and
        block the next all-reduce. The sampler already shards, so accelerate places devices only."""
        dp_size, dp_rank = self.dp_shard_geometry()
        group_paired = bool(getattr(self.args, "group_paired", False)) and shuffle
        grad_accum = max(1, int(getattr(self.args, "gradient_accumulation_steps", 1)))
        sampler = MultiGroupSampler(
            group_ids=group_ids,
            rank=dp_rank,
            world_size=dp_size,
            shuffle=shuffle,
            seed=resolve_data_seed(self.args) if shuffle else 0,
            group_paired=group_paired,
            step_size=batch_size * grad_accum if group_paired else 1,
        )
        if get_global_world_size() > 1:
            # compute_loss gathers every batch: a rank with an extra batch blocks its peers.
            (min_batches,) = rank_min([len(sampler) // batch_size])
            if min_batches == 0:
                raise ValueError(
                    f"Batch-count equalization left 0 full batches on the smallest rank "
                    f"(batch_size={batch_size}, world min over ranks) — the dataset split is too "
                    f"small for this world size; eval/training would silently run on nothing."
                )
            if min_batches * batch_size < len(sampler.indices_sequence):
                sampler.indices_sequence = sampler.indices_sequence[: min_batches * batch_size]

        dataset, params = self._loader_params(dataset, batch_size, "grouped")
        del params["batch_size"]
        params["batch_sampler"] = BatchSampler(sampler=sampler, batch_size=batch_size, drop_last=True)
        if self.args.dataloader_num_workers > 0:
            params["worker_init_fn"] = partial(seed_worker, num_workers=self.args.dataloader_num_workers, rank=dp_rank)
        return DataLoader(dataset, **params)

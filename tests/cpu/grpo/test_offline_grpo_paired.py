"""Pair sibling updates and keep the final-channel mask aligned to sampled token IDs."""

from math import sqrt

import pytest

from halo.data.collators.offline_grpo import OfflineGRPOCPDataCollatorWithPadding, OfflineGRPODataCollatorWithPadding
from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows
from halo.trainers.grpo.offline.group_sampler import MultiGroupSampler


def test_paired_shards_pack_complementary_sizes_without_repeating_or_losing_rows():
    ids = [group for group, size in enumerate([3, 5, 2, 6] * 2) for _ in range(size)]
    ranks = []
    for rank in range(2):
        sampler = MultiGroupSampler(ids, rank, 2, group_paired=True, step_size=8, seed=42)
        sampler.set_epoch(3)
        order = list(sampler)
        assert order == list(sampler)
        assert sorted(order) == list(range(rank * 16, (rank + 1) * 16))
        for group in range(rank * 4, (rank + 1) * 4):
            positions = [pos for pos, i in enumerate(order) if ids[i] == group]
            assert positions == list(range(positions[0], positions[0] + ids.count(group)))
            assert positions[0] // 8 == positions[-1] // 8
        ranks.append({ids[i] for i in order})
    assert ranks[0].isdisjoint(ranks[1])


def test_oversized_group_keeps_every_sibling_in_order():
    ids = [0] * 9 + [1] * 4 + [2] * 4
    order = list(MultiGroupSampler(ids, 0, 1, group_paired=True, step_size=8))
    assert sorted(order) == list(range(17))
    assert order[8:] == list(range(9))


class _Tokenizer:
    def __len__(self):
        return 100


def _rows(offsets):
    pair = [{"sampled_token_ids": ids} for ids in ([2, 3, 1, 2, 3, 4], [1, 2])]
    return tokenize_offline_grpo_rows(
        {
            "prompt": [{"sampled_token_ids": [7]}] * 2,
            "completions": [pair, pair],
            "rewards": [[1.0, -1.0]] * 2,
            "final_weight": [3.0, 1.0],
            "advantage_offsets": [offsets, [0.0, 0.0]],
            "advantage_scale": [0.8, 0.8],
        },
        [9, 10],
        processing_class=_Tokenizer(),
        max_prompt_length=1,
        max_completion_length=6,
        advantage_method="z_norm",
        best_completion_emphasis=0.0,
        final_channel_weight=3.0,
        final_marker_ids=(2, 3),
    )


def test_offsets_follow_normalization_and_last_marker_controls_weighted_suffix():
    z = 1 / (sqrt(2) + 1e-4)
    rows = _rows([0.5 * z, -0.5 * z])
    assert rows["advantage"] == pytest.approx([1.2 * z, -1.2 * z, 0.8 * z, -0.8 * z])
    assert rows["completion_token_weights"] == [[1, 1, 1, 3, 3, 3], [1, 1], [1] * 6, [1, 1]]
    pair = [{k: v[i] for k, v in rows.items()} for i in range(2)]
    padded = OfflineGRPODataCollatorWithPadding()(pair)
    expected = [[1, 1, 1, 3, 3, 3], [1, 1, 0, 0, 0, 0]]
    assert padded["completion_token_weights"].tolist() == expected
    cp = OfflineGRPOCPDataCollatorWithPadding(cp_size=2)(pair)
    assert cp["completion_token_weights"].tolist() == [[0, *row, 0] for row in expected]


def test_wrong_number_of_advantage_offsets_raises_before_collation():
    with pytest.raises(ValueError, match="row 9: 1 advantage_offsets for 2 completions"):
        _rows([0.5])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

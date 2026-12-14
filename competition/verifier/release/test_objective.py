"""Detection bonuses conserve L1 mass across groups of unequal size."""

from math import sqrt
from statistics import mean, stdev

import pytest

from competition.verifier.hf_train_halo import _compute_detection_adv_adjustments, _row_final_weight
from competition.verifier.release.train import prepare_rows


def test_detection_bonus_targets_valid_misses_and_preserves_split_mass():
    contrast = {
        "candidate_is_clean": False,
        "rewards": [1, 1, -1, -1],
        "outcomes": ["VALID_CATCH", "VALID_CATCH", "VALID_MISS", "TRUNCATED"],
    }
    rows = [
        contrast,
        {**contrast, "candidate_is_clean": True},
        {"candidate_is_clean": False, "rewards": [1, -1], "outcomes": ["VALID_CATCH", "TRUNCATED"]},
    ]
    offsets, scale, matched = _compute_detection_adv_adjustments(rows, 0.5, "z_norm")
    z = 1 / (sqrt(4 / 3) + 1e-4)
    assert matched == 1
    assert offsets[0] == pytest.approx([z / 2, z / 2, -z, 0])
    assert offsets[1:] == [[0, 0, 0, 0], [0, 0]]
    assert 0 < scale < 1
    before, after = [], []
    for row, delta in zip(rows, offsets, strict=True):
        rewards = row["rewards"]
        base = [(r - mean(rewards)) / (stdev(rewards) + 1e-4) for r in rewards]
        adjusted = [(adv + d) * scale for adv, d in zip(base, delta, strict=True)]
        assert sum(adjusted) == pytest.approx(0)
        before.append(mean(map(abs, base)))
        after.append(mean(map(abs, adjusted)))
    assert sum(after) == pytest.approx(sum(before))


def test_channel_weight_scope_is_independent_of_detection_bonus():
    rows = [
        {"candidate_is_clean": False, "group_tag": "pure_catch_vs_valid_miss"},
        {"candidate_is_clean": False, "group_tag": "mixed"},
        {"candidate_is_clean": True},
    ]
    assert [_row_final_weight(r, 3.0, "pure_contrast") for r in rows] == [3.0, 1.0, 1.0]
    assert [_row_final_weight(r, 3.0, "broken") for r in rows] == [3.0, 3.0, 1.0]


def test_detection_bonus_rejects_misaligned_or_nonstandardized_inputs():
    row = {"rewards": [1, -1], "outcomes": ["VALID_CATCH"]}
    with pytest.raises(ValueError, match="1 outcomes for 2 rewards"):
        _compute_detection_adv_adjustments([row], 0.5, "z_norm")
    with pytest.raises(ValueError, match="requires advantage_method='z_norm'"):
        _compute_detection_adv_adjustments([row], 0.5, "minmax")


def test_internal_holdout_has_no_train_bonus_or_effect_on_the_scale():
    pair = {
        "candidate_is_clean": False,
        "group_tag": "pure_catch_vs_valid_miss",
        "prompt": {"sampled_token_ids": [1]},
        "completions": [{"sampled_token_ids": [2]}, {"sampled_token_ids": [3, 4]}],
        "rewards": [1, -1],
        "outcomes": ["VALID_CATCH", "VALID_MISS"],
    }
    held = {**pair, "prompt": {"sampled_token_ids": [5]}}
    clean = {**pair, "prompt": {"sampled_token_ids": [6]}, "candidate_is_clean": True, "group_tag": "clean"}
    groups, stats = prepare_rows([pair], [held, clean])
    assert stats["detection_bonus_groups"] == stats["weighted_train_groups"] == 1
    train = groups["train"][0]
    assert train["advantage_scale"] == pytest.approx(2 / 3)
    assert train["final_weight"] == 3.0
    z = 1 / (sqrt(2) + 1e-4)
    assert train["advantage_offsets"] == pytest.approx([z / 2, -z / 2])
    assert [r["final_weight"] for r in groups["test"]] == [3.0, 1.0]
    for row in groups["test"]:
        assert row["advantage_offsets"] == [0.0, 0.0]
        assert row["advantage_scale"] == 1.0

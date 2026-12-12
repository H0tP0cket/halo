"""A sampled length cut has no implicit terminal token."""

import pytest
from datasets import Dataset

from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows


class _Tokenizer:
    bos_token_id = 1
    eos_token_id = 99

    def __len__(self):
        return 100


def _tokenize(second):
    data = Dataset.from_list(
        [
            {
                "prompt": {"sampled_token_ids": [3, 4]},
                "completions": [{"sampled_token_ids": [5, 99]}, second],
                "rewards": [1.0, -1.0],
            }
        ]
    )
    return tokenize_offline_grpo_rows(
        data[:],
        [0],
        processing_class=_Tokenizer(),
        max_prompt_length=2,
        max_completion_length=3,
        advantage_method="z_norm",
        best_completion_emphasis=0.0,
        eos_token_ids=frozenset({99}),
    )


def test_sampled_stop_and_length_cut_keep_only_emitted_tokens():
    columns = _tokenize({"sampled_token_ids": [6]})
    assert columns["prompt_input_ids"] == [[3, 4], [3, 4]]
    assert columns["completion_input_ids"] == [[5, 99], [6]]
    assert columns["advantage"][0] > 0 > columns["advantage"][1]
    batch = OfflineGRPODataCollatorWithPadding()([{k: v[i] for k, v in columns.items()} for i in range(2)])
    assert batch["completion_input_ids"].tolist() == [[5, 99], [6, 0]]
    assert batch["completion_attention_mask"].tolist() == [[1, 1], [1, 0]]


@pytest.mark.parametrize("ids", [[], [-1], [100], [1, 2, 3, 4]])
def test_sampled_ids_refuse_invalid_or_over_budget_sequences(ids):
    with pytest.raises(ValueError, match="sampled"):
        _tokenize({"sampled_token_ids": ids})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

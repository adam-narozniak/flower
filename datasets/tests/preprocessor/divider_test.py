# Copyright 2026 Flower Labs GmbH. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Behavioral tests for Divider."""

from typing import cast

import pytest

from datasets import Dataset, DatasetDict
from flwr_datasets.preprocessor import Divider


@pytest.fixture(name="source_dataset")
def source_dataset_fixture() -> DatasetDict:
    """Create splits with globally identifiable rows."""
    return DatasetDict(
        {
            "train": Dataset.from_dict({"row_id": list(range(10))}),
            "valid": Dataset.from_dict({"row_id": list(range(100, 104))}),
            "test": Dataset.from_dict({"row_id": list(range(200, 202))}),
        }
    )


def _rows_by_split(dataset: DatasetDict) -> dict[str, list[int]]:
    """Return row identifiers for every output split."""
    return {split_name: list(split["row_id"]) for split_name, split in dataset.items()}


def test_fractional_sizes_select_exact_contiguous_rows(
    source_dataset: DatasetDict,
) -> None:
    """Preserve source order, retained splits, and an unallocated remainder."""
    divider = Divider(
        {"train_first": 0.2, "train_second": 0.5},
        divide_split="train",
    )

    result = divider(source_dataset)

    assert _rows_by_split(result) == {
        "train_first": [0, 1],
        "train_second": [2, 3, 4, 5, 6],
        "valid": [100, 101, 102, 103],
        "test": [200, 201],
    }


def test_integer_sizes_drop_unconfigured_splits(source_dataset: DatasetDict) -> None:
    """Select exact counts and omit every split not named by the configuration."""
    divider = Divider(
        {"first": 3, "second": 2},
        divide_split="train",
        drop_remaining_splits=True,
    )

    result = divider(source_dataset)

    assert _rows_by_split(result) == {
        "first": [0, 1, 2],
        "second": [3, 4],
    }


def test_nested_config_divides_multiple_source_splits(
    source_dataset: DatasetDict,
) -> None:
    """Apply each nested mapping to its named source and retain unused splits."""
    divider = Divider(
        {
            "train": {"train_first": 0.3, "train_second": 0.2},
            "valid": {"valid_first": 0.5, "valid_second": 0.5},
        }
    )

    result = divider(source_dataset)

    assert _rows_by_split(result) == {
        "train_first": [0, 1, 2],
        "train_second": [3, 4],
        "valid_first": [100, 101],
        "valid_second": [102, 103],
        "test": [200, 201],
    }


def test_infers_source_independently_for_each_single_split_dataset() -> None:
    """Reuse an implicit divider without retaining a prior dataset's split name."""
    divider = Divider({"first": 1, "second": 1})
    alpha = DatasetDict({"alpha": Dataset.from_dict({"row_id": [0, 1]})})
    beta = DatasetDict({"beta": Dataset.from_dict({"row_id": [2, 3]})})

    first_result = divider(alpha)
    second_result = divider(beta)

    assert _rows_by_split(first_result) == {"first": [0], "second": [1]}
    assert _rows_by_split(second_result) == {"first": [2], "second": [3]}


def test_consumed_split_name_can_be_reused(source_dataset: DatasetDict) -> None:
    """Allow replacing a divided source split with an output of the same name."""
    result = Divider({"train": 0.5}, divide_split="train")(source_dataset)

    assert _rows_by_split(result) == {
        "train": [0, 1, 2, 3, 4],
        "valid": [100, 101, 102, 103],
        "test": [200, 201],
    }


def test_nested_config_warns_when_divide_split_is_also_given() -> None:
    """Explain that a source selector is ignored for an already nested config."""
    with pytest.warns(UserWarning, match="will be ignored"):
        Divider(
            {"train": {"first": 0.5, "second": 0.5}},
            divide_split="test",
        )


def test_single_level_config_requires_source_for_multi_split_dataset(
    source_dataset: DatasetDict,
) -> None:
    """Reject an ambiguous source selection through the public error boundary."""
    with pytest.raises(ValueError, match="`divide_split`"):
        Divider({"first": 1})(source_dataset)


def test_output_cannot_collide_with_retained_split(
    source_dataset: DatasetDict,
) -> None:
    """Reject an output name already used by a split that remains in the result."""
    divider = Divider({"valid": 0.5}, divide_split="train")

    with pytest.raises(ValueError, match="duplicated"):
        divider(source_dataset)


def test_nested_output_cannot_collide_with_retained_split(
    source_dataset: DatasetDict,
) -> None:
    """Apply retained-split collision checks to nested configurations too."""
    divider = Divider({"train": {"valid": 0.5}})

    with pytest.raises(ValueError, match="duplicated"):
        divider(source_dataset)


def test_nested_outputs_must_have_unique_names() -> None:
    """Reject one output name assigned from more than one source split."""
    with pytest.raises(ValueError, match="contains duplicates"):
        Divider(
            {
                "train": {"shared": 0.5},
                "valid": {"shared": 0.5},
            }
        )


@pytest.mark.parametrize(
    ("divide_config", "message"),
    [
        ({"first": 0.0}, "greater than 0"),
        ({"first": 1.1}, "smaller or equal to 1"),
        ({"first": 0.6, "second": 0.5}, "sum of the fractions"),
    ],
)
def test_rejects_invalid_fraction_sizes(
    source_dataset: DatasetDict,
    divide_config: dict[str, float],
    message: str,
) -> None:
    """Require positive fractions no greater than one in total."""
    divider = Divider(divide_config, divide_split="train")

    with pytest.raises(ValueError, match=message):
        divider(source_dataset)


def test_rejects_integer_total_larger_than_source(
    source_dataset: DatasetDict,
) -> None:
    """Reject requested sample counts that exceed the selected source."""
    divider = Divider({"first": 6, "second": 5}, divide_split="train")

    with pytest.raises(ValueError, match="sum of the sample numbers"):
        divider(source_dataset)


def test_rejects_size_that_would_create_empty_output(
    source_dataset: DatasetDict,
) -> None:
    """Reject a fraction that rounds down to an empty dataset."""
    divider = Divider({"first": 0.01}, divide_split="train")

    with pytest.raises(ValueError, match="size 0"):
        divider(source_dataset)


def test_rejects_mixed_integer_and_fraction_sizes() -> None:
    """Reject a dynamically supplied config with inconsistent size units."""
    invalid_config = cast(dict[str, float], {"first": 1, "second": 0.5})

    with pytest.raises(ValueError, match="does not match required type"):
        Divider(invalid_config)

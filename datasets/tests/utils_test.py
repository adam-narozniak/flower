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
"""Tests for public dataset utility behavior."""

import pytest

from datasets import Dataset, DatasetDict
from flwr_datasets.partitioner import IidPartitioner
from flwr_datasets.utils import concatenate_divisions, divide_dataset


def _create_partitioner(num_rows: int = 40) -> IidPartitioner:
    """Create a four-partition IID partitioner with identifiable rows."""
    partitioner = IidPartitioner(num_partitions=4)
    partitioner.dataset = Dataset.from_dict({"row_id": list(range(num_rows))})
    return partitioner


@pytest.mark.parametrize(
    ("division", "expected_rows"),
    [
        ([1.0], [range(0, 40)]),
        ((0.8, 0.2), [range(0, 32), range(32, 40)]),
        ([0.6, 0.2, 0.2], [range(0, 24), range(24, 32), range(32, 40)]),
        (
            [0.4, 0.2, 0.2, 0.2],
            [range(0, 16), range(16, 24), range(24, 32), range(32, 40)],
        ),
    ],
)
def test_divide_dataset_preserves_rows_for_sequence_config(
    division: list[float] | tuple[float, ...], expected_rows: list[range]
) -> None:
    """Return ordered list splits containing the configured source rows."""
    dataset = Dataset.from_dict({"row_id": list(range(40))})

    divided_dataset = divide_dataset(dataset, division)

    assert isinstance(divided_dataset, list)
    assert [list(split["row_id"]) for split in divided_dataset] == [
        list(rows) for rows in expected_rows
    ]


@pytest.mark.parametrize(
    ("division", "expected_rows"),
    [
        ({"all": 1.0}, {"all": range(0, 40)}),
        (
            {"train": 0.8, "test": 0.2},
            {"train": range(0, 32), "test": range(32, 40)},
        ),
        (
            {"train": 0.6, "valid": 0.2, "test": 0.2},
            {
                "train": range(0, 24),
                "valid": range(24, 32),
                "test": range(32, 40),
            },
        ),
        (
            {"0": 0.4, "1": 0.2, "2": 0.2, "3": 0.2},
            {
                "0": range(0, 16),
                "1": range(16, 24),
                "2": range(24, 32),
                "3": range(32, 40),
            },
        ),
    ],
)
def test_divide_dataset_preserves_names_and_rows_for_mapping_config(
    division: dict[str, float], expected_rows: dict[str, range]
) -> None:
    """Return named splits containing the configured source rows."""
    dataset = Dataset.from_dict({"row_id": list(range(40))})

    divided_dataset = divide_dataset(dataset, division)

    assert isinstance(divided_dataset, DatasetDict)
    assert list(divided_dataset) == list(expected_rows)
    assert {
        split_name: list(split["row_id"])
        for split_name, split in divided_dataset.items()
    } == {split_name: list(rows) for split_name, rows in expected_rows.items()}


@pytest.mark.parametrize(
    ("division", "expected_rows"),
    [
        ([0.8], [range(0, 32)]),
        ((0.2, 0.1), [range(0, 8), range(8, 12)]),
        ([0.6, 0.2, 0.1], [range(0, 24), range(24, 32), range(32, 36)]),
        (
            [0.4, 0.2, 0.1, 0.2],
            [range(0, 16), range(16, 24), range(24, 28), range(28, 36)],
        ),
    ],
)
def test_divide_dataset_warns_when_sequence_config_leaves_rows_unused(
    division: list[float] | tuple[float, ...], expected_rows: list[range]
) -> None:
    """Make intentional data omission visible while returning requested rows."""
    dataset = Dataset.from_dict({"row_id": list(range(40))})

    with pytest.warns(UserWarning, match="below 1.*Some data will not be used"):
        divided_dataset = divide_dataset(dataset, division)

    assert isinstance(divided_dataset, list)
    assert [list(split["row_id"]) for split in divided_dataset] == [
        list(rows) for rows in expected_rows
    ]


@pytest.mark.parametrize(
    ("division", "expected_rows"),
    [
        ({"train": 0.8}, {"train": range(0, 32)}),
        (
            {"train": 0.2, "test": 0.1},
            {"train": range(0, 8), "test": range(8, 12)},
        ),
        (
            {"train": 0.6, "valid": 0.2, "test": 0.1},
            {
                "train": range(0, 24),
                "valid": range(24, 32),
                "test": range(32, 36),
            },
        ),
        (
            {"0": 0.4, "1": 0.2, "2": 0.1, "3": 0.2},
            {
                "0": range(0, 16),
                "1": range(16, 24),
                "2": range(24, 28),
                "3": range(28, 36),
            },
        ),
    ],
)
def test_divide_dataset_warns_when_mapping_config_leaves_rows_unused(
    division: dict[str, float], expected_rows: dict[str, range]
) -> None:
    """Make named data omission visible while preserving names and rows."""
    dataset = Dataset.from_dict({"row_id": list(range(40))})

    with pytest.warns(UserWarning, match="below 1.*Some data will not be used"):
        divided_dataset = divide_dataset(dataset, division)

    assert isinstance(divided_dataset, DatasetDict)
    assert {
        split_name: list(split["row_id"])
        for split_name, split in divided_dataset.items()
    } == {split_name: list(rows) for split_name, rows in expected_rows.items()}


@pytest.mark.parametrize(
    ("division", "division_id"),
    [([0.8, 0.2], 1), ({"train": 0.8, "test": 0.2}, "test")],
)
def test_concatenate_divisions_preserves_selected_rows(
    division: list[float] | dict[str, float], division_id: int | str
) -> None:
    """Concatenate the selected division from every partition in order."""
    partitioner = _create_partitioner()

    concatenated = concatenate_divisions(partitioner, division, division_id)

    assert list(concatenated["row_id"]) == [8, 9, 18, 19, 28, 29, 38, 39]


@pytest.mark.parametrize(
    ("division", "division_id"),
    [([0.2, 0.1], 1), ({"train": 0.2, "test": 0.1}, "test")],
)
def test_concatenate_divisions_warns_when_config_leaves_rows_unused(
    division: list[float] | dict[str, float], division_id: int | str
) -> None:
    """Expose data omission and concatenate only the requested division."""
    partitioner = _create_partitioner()

    with pytest.warns(UserWarning, match="below 1.*Some data will not be used"):
        concatenated = concatenate_divisions(partitioner, division, division_id)

    assert list(concatenated["row_id"]) == [2, 12, 22, 32]


def test_concatenate_divisions_warns_when_some_partitions_contribute_no_rows() -> None:
    """Report empty divisions while retaining rows from non-empty divisions."""
    partitioner = _create_partitioner(num_rows=5)

    with pytest.warns(UserWarning, match=r"3 division\(s\) have length zero"):
        concatenated = concatenate_divisions(partitioner, [0.5, 0.5], 0)

    assert list(concatenated["row_id"]) == [0]


def test_concatenate_divisions_rejects_an_empty_result() -> None:
    """Reject concatenation when every partition contributes an empty division."""
    partitioner = _create_partitioner(num_rows=4)

    with pytest.raises(ValueError, match="concatenated dataset is of length 0"):
        concatenate_divisions(partitioner, [0.5, 0.5], 1)


def test_divide_dataset_rejects_zero_fraction() -> None:
    """Reject zero fractions before attempting to divide the dataset."""
    dataset = Dataset.from_dict({"row_id": list(range(4))})

    with pytest.raises(ValueError, match="must be greater than 0"):
        divide_dataset(dataset, [0.8, 0.0])

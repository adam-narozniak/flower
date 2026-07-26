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
"""Tests for IidPartitioner."""

import pytest

from datasets import Dataset
from flwr_datasets.partitioner import IidPartitioner


def _create_partitioner(num_partitions: int, num_rows: int) -> IidPartitioner:
    """Create an IidPartitioner bound to a dataset with identifiable rows."""
    partitioner = IidPartitioner(num_partitions=num_partitions)
    partitioner.dataset = Dataset.from_dict({"feature": list(range(num_rows))})
    return partitioner


@pytest.mark.parametrize(
    ("num_partitions", "num_rows", "expected_sizes"),
    [
        (1, 5, [5]),
        (3, 6, [2, 2, 2]),
        (3, 8, [3, 3, 2]),
    ],
)
def test_partitions_are_balanced_and_cover_rows_exactly_once(
    num_partitions: int, num_rows: int, expected_sizes: list[int]
) -> None:
    """Balance sizes and assign every row to exactly one partition."""
    partitioner = _create_partitioner(num_partitions, num_rows)

    partitions = [
        partitioner.load_partition(partition_id)
        for partition_id in range(num_partitions)
    ]
    assigned_rows = [
        row for partition in partitions for row in list(partition["feature"])
    ]

    assert [len(partition) for partition in partitions] == expected_sizes
    assert sorted(assigned_rows) == list(range(num_rows))
    assert len(assigned_rows) == len(set(assigned_rows))


def test_num_partitions_is_available_before_dataset_assignment() -> None:
    """Expose the configured partition count without requiring a dataset."""
    partitioner = IidPartitioner(num_partitions=3)

    assert partitioner.num_partitions == 3
    assert not partitioner.is_dataset_assigned()


@pytest.mark.parametrize("num_partitions", [0, -1])
def test_num_partitions_must_be_positive(num_partitions: int) -> None:
    """Reject non-positive partition counts at construction."""
    with pytest.raises(ValueError, match="must be greater than zero"):
        IidPartitioner(num_partitions=num_partitions)


@pytest.mark.parametrize("partition_id", [-1, 3])
def test_partition_id_must_be_in_range(partition_id: int) -> None:
    """Reject partition IDs outside the configured range."""
    partitioner = _create_partitioner(num_partitions=3, num_rows=6)

    with pytest.raises(ValueError):
        partitioner.load_partition(partition_id)

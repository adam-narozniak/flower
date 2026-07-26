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
"""Tests for SizePartitioner."""

import warnings
from collections.abc import Sequence

import pytest

from datasets import Dataset
from flwr_datasets.partitioner import SizePartitioner


def _create_partitioner(
    partition_sizes: Sequence[int], num_rows: int
) -> SizePartitioner:
    """Create a SizePartitioner bound to a dataset with identifiable rows."""
    partitioner = SizePartitioner(partition_sizes=partition_sizes)
    partitioner.dataset = Dataset.from_dict({"feature": list(range(num_rows))})
    return partitioner


def test_partitions_follow_requested_sizes() -> None:
    """Create disjoint partitions with the requested sizes."""
    partitioner = _create_partitioner(partition_sizes=(2, 3, 1), num_rows=6)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        partition_id_to_indices = partitioner.partition_id_to_indices

    assert partitioner.num_partitions == 3
    assert set(partition_id_to_indices) == {0, 1, 2}
    assert [len(partition_id_to_indices[i]) for i in range(3)] == [2, 3, 1]

    assigned_indices = [
        index for indices in partition_id_to_indices.values() for index in indices
    ]
    assert len(assigned_indices) == len(set(assigned_indices))
    assert set(assigned_indices) == set(range(6))
    for partition_id, indices in partition_id_to_indices.items():
        assert partitioner.load_partition(partition_id)["feature"] == indices


def test_undersubscribed_dataset_warns_and_leaves_rows_unassigned() -> None:
    """Warn when requested sizes leave rows outside every partition."""
    partitioner = _create_partitioner(partition_sizes=[2, 3, 1], num_rows=8)

    with pytest.warns(UserWarning, match="smaller than the size of the dataset"):
        partition_id_to_indices = partitioner.partition_id_to_indices

    assigned_indices = [
        index for indices in partition_id_to_indices.values() for index in indices
    ]
    assert [len(partition_id_to_indices[i]) for i in range(3)] == [2, 3, 1]
    assert len(assigned_indices) == len(set(assigned_indices)) == 6
    assert set(assigned_indices) < set(range(8))


def test_partition_sizes_cannot_exceed_dataset_size() -> None:
    """Reject requested sizes whose sum exceeds the bound dataset."""
    partitioner = _create_partitioner(partition_sizes=[2, 3, 1], num_rows=5)

    with pytest.raises(ValueError, match="greater than the size of the dataset"):
        _ = partitioner.partition_id_to_indices


@pytest.mark.parametrize(
    ("partition_sizes", "message"),
    [
        (1, "must be a sequence"),
        ([], "must not be empty"),
        ([1, 2.5], "must be integers"),
        ([0, 1], "must be greater than zero"),
        ([-1, 2], "must be greater than zero"),
    ],
)
def test_invalid_partition_sizes_raise(partition_sizes: object, message: str) -> None:
    """Reject malformed partition-size specifications at construction."""
    with pytest.raises(ValueError, match=message):
        SizePartitioner(partition_sizes=partition_sizes)  # type: ignore[arg-type]

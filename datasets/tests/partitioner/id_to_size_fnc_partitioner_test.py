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
"""Tests for partitioners that derive sizes from partition IDs."""

from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import NDArray

from datasets import Dataset
from flwr_datasets.partitioner import (
    ExponentialPartitioner,
    IdToSizeFncPartitioner,
    LinearPartitioner,
    SquarePartitioner,
)

PartitionerFactory = Callable[[int], IdToSizeFncPartitioner]


def _bind_dataset(
    partitioner: IdToSizeFncPartitioner, num_rows: int
) -> IdToSizeFncPartitioner:
    """Bind a dataset with identifiable rows to a size-function partitioner."""
    partitioner.dataset = Dataset.from_dict({"feature": list(range(num_rows))})
    return partitioner


def _assert_partition_contract(
    partitioner: IdToSizeFncPartitioner, expected_sizes: list[int]
) -> None:
    """Assert public sizes, mappings, and exact-once row coverage."""
    partitions = [
        partitioner.load_partition(partition_id)
        for partition_id in range(len(expected_sizes))
    ]
    assigned_rows = [
        row for partition in partitions for row in list(partition["feature"])
    ]

    assert partitioner.num_partitions == len(expected_sizes)
    assert [len(partition) for partition in partitions] == expected_sizes
    assert partitioner.partition_id_to_size == dict(enumerate(expected_sizes))
    assert sorted(assigned_rows) == list(range(len(partitioner.dataset)))
    for partition_id, partition in enumerate(partitions):
        assert (
            list(partition["feature"])
            == partitioner.partition_id_to_indices[partition_id]
        )


def test_custom_function_controls_partition_sizes() -> None:
    """Use the supplied callable rather than a built-in size curve."""

    def reverse_partition_ids(
        partition_ids: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        return partition_ids[::-1]

    partitioner = _bind_dataset(
        IdToSizeFncPartitioner(
            num_partitions=3,
            partition_id_to_size_fn=reverse_partition_ids,
        ),
        num_rows=60,
    )

    _assert_partition_contract(partitioner, expected_sizes=[30, 20, 10])


@pytest.mark.parametrize(
    ("partitioner_factory", "num_rows", "expected_sizes"),
    [
        (LinearPartitioner, 7, [7]),
        (LinearPartitioner, 61, [10, 20, 31]),
        (SquarePartitioner, 71, [5, 20, 46]),
        (ExponentialPartitioner, 100, [9, 24, 67]),
    ],
    ids=["linear-single", "linear", "square", "exponential"],
)
def test_exported_size_curves(
    partitioner_factory: PartitionerFactory,
    num_rows: int,
    expected_sizes: list[int],
) -> None:
    """Produce the documented size curve and assign rounding remainder last."""
    partitioner = _bind_dataset(partitioner_factory(len(expected_sizes)), num_rows)

    _assert_partition_contract(partitioner, expected_sizes)


@pytest.mark.parametrize("num_partitions", [0, -1])
def test_num_partitions_must_be_positive(num_partitions: int) -> None:
    """Reject non-positive partition counts at construction."""
    with pytest.raises(ValueError, match="must be greater than zero"):
        IdToSizeFncPartitioner(
            num_partitions=num_partitions,
            partition_id_to_size_fn=np.square,
        )


@pytest.mark.parametrize(
    "partitioner_factory",
    [LinearPartitioner, SquarePartitioner, ExponentialPartitioner],
)
@pytest.mark.parametrize("num_partitions", [0, -1])
def test_exported_size_curves_inherit_partition_count_validation(
    partitioner_factory: PartitionerFactory,
    num_partitions: int,
) -> None:
    """Apply the base partition-count contract to every built-in size curve."""
    with pytest.raises(ValueError, match="must be greater than zero"):
        partitioner_factory(num_partitions)


def test_every_partition_must_receive_a_sample() -> None:
    """Reject a specification that would create empty partitions."""
    partitioner = _bind_dataset(LinearPartitioner(num_partitions=100), num_rows=10)

    with pytest.raises(
        ValueError, match="partitions sizes that are not greater than 0"
    ):
        partitioner.load_partition(0)

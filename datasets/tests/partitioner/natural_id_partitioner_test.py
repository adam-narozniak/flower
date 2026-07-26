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
"""Tests for NaturalIdPartitioner."""

import pytest

from datasets import Dataset
from flwr_datasets.partitioner import NaturalIdPartitioner


def _create_dataset(natural_ids: list[str]) -> Dataset:
    """Create an in-memory dataset with identifiable rows."""
    num_rows = len(natural_ids)
    return Dataset.from_dict(
        {
            "feature": list(range(num_rows)),
            "label": [index % 2 for index in range(num_rows)],
            "natural_id": natural_ids,
        }
    )


def _create_partitioner(natural_ids: list[str]) -> NaturalIdPartitioner:
    """Bind a NaturalIdPartitioner to an in-memory dataset."""
    partitioner = NaturalIdPartitioner(partition_by="natural_id")
    partitioner.dataset = _create_dataset(natural_ids)
    return partitioner


def test_partitions_match_sorted_natural_ids_and_preserve_rows() -> None:
    """Map sorted natural IDs to partitions and preserve columns and rows."""
    partitioner = _create_partitioner(["b", "a", "c", "b", "a", "c", "b"])

    first_partition = partitioner.load_partition(0)
    assert partitioner.num_partitions == 3
    assert partitioner.partition_id_to_natural_id == {0: "a", 1: "b", 2: "c"}

    for partition_id, natural_id in partitioner.partition_id_to_natural_id.items():
        partition = (
            first_partition
            if partition_id == 0
            else partitioner.load_partition(partition_id)
        )
        expected_rows = [
            row for row in partitioner.dataset if row["natural_id"] == natural_id
        ]

        assert set(partition["natural_id"]) == {natural_id}
        assert partition.column_names == ["feature", "label", "natural_id"]
        assert list(partition) == expected_rows


def test_mapping_is_independent_of_row_order() -> None:
    """Assign the same partition IDs when natural IDs appear in another order."""
    first = _create_partitioner(["b", "a", "a"])
    second = _create_partitioner(["a", "b", "a"])

    assert first.num_partitions == second.num_partitions == 2
    assert first.partition_id_to_natural_id == second.partition_id_to_natural_id


def test_load_first_and_metadata_first_are_equivalent() -> None:
    """Keep lazy preparation independent of which public API is used first."""
    natural_ids = ["b", "a", "c", "b", "a"]
    load_first = _create_partitioner(natural_ids)
    metadata_first = _create_partitioner(natural_ids)

    load_first_partition = load_first.load_partition(1)
    assert metadata_first.num_partitions == 3
    metadata_first_partition = metadata_first.load_partition(1)

    assert (
        load_first.partition_id_to_natural_id
        == metadata_first.partition_id_to_natural_id
    )
    assert list(load_first_partition) == list(metadata_first_partition)
    assert list(load_first.load_partition(1)) == list(load_first_partition)


def test_partition_column_must_exist() -> None:
    """Reject a partition column that is absent from the bound dataset."""
    partitioner = NaturalIdPartitioner(partition_by="missing")
    partitioner.dataset = _create_dataset(["a", "b"])

    with pytest.raises(ValueError):
        _ = partitioner.num_partitions


def test_partition_mapping_cannot_be_replaced() -> None:
    """Reject replacing the partition-to-natural-ID mapping."""
    partitioner = _create_partitioner(["a", "b"])

    with pytest.raises(
        AttributeError, match="Setting the partition_id_to_natural_id.*not allowed"
    ):
        partitioner.partition_id_to_natural_id = {0: "a"}

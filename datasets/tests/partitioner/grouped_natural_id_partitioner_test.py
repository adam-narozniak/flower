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
"""Tests for GroupedNaturalIdPartitioner."""

from typing import Literal

import pytest

from datasets import Dataset
from flwr_datasets.partitioner import GroupedNaturalIdPartitioner

Mode = Literal["allow-smaller", "allow-bigger", "drop-reminder", "strict"]


def _create_dataset(natural_ids: list[str]) -> Dataset:
    """Create an in-memory dataset with two identifiable rows per natural ID."""
    repeated_ids = natural_ids * 2
    num_rows = len(repeated_ids)
    return Dataset.from_dict(
        {
            "feature": list(range(num_rows)),
            "label": [index % 2 for index in range(num_rows)],
            "natural_id": repeated_ids,
        }
    )


def _create_partitioner(
    natural_ids: list[str],
    group_size: int,
    mode: Mode,
    *,
    sort_unique_ids: bool,
) -> GroupedNaturalIdPartitioner:
    """Bind a GroupedNaturalIdPartitioner to an in-memory dataset."""
    partitioner = GroupedNaturalIdPartitioner(
        partition_by="natural_id",
        group_size=group_size,
        mode=mode,
        sort_unique_ids=sort_unique_ids,
    )
    partitioner.dataset = _create_dataset(natural_ids)
    return partitioner


def _assert_grouping(
    partitioner: GroupedNaturalIdPartitioner,
    expected_groups: list[list[str]],
) -> None:
    """Assert both public mappings and complete grouped partition rows."""
    expected_partition_mapping = dict(enumerate(expected_groups))
    expected_inverse_mapping = {
        natural_id: partition_id
        for partition_id, group in expected_partition_mapping.items()
        for natural_id in group
    }

    assert partitioner.num_partitions == len(expected_groups)
    assert partitioner.partition_id_to_natural_ids == expected_partition_mapping
    assert partitioner.natural_id_to_partition_id == expected_inverse_mapping

    assigned_natural_ids = [
        natural_id for group in expected_groups for natural_id in group
    ]
    assert len(assigned_natural_ids) == len(set(assigned_natural_ids))

    for partition_id, group in expected_partition_mapping.items():
        partition = partitioner.load_partition(partition_id)
        expected_rows = [
            row
            for natural_id in group
            for row in partitioner.dataset
            if row["natural_id"] == natural_id
        ]

        assert set(partition["natural_id"]) == set(group)
        assert sorted(partition, key=lambda row: row["feature"]) == sorted(
            expected_rows, key=lambda row: row["feature"]
        )


@pytest.mark.parametrize(
    ("sort_unique_ids", "expected_groups"),
    [
        (
            False,
            [["d", "b"], ["a", "c"], ["g", "f"], ["e"]],
        ),
        (
            True,
            [["a", "b"], ["c", "d"], ["e", "f"], ["g"]],
        ),
    ],
)
def test_sorting_changes_group_assignment(
    sort_unique_ids: bool, expected_groups: list[list[str]]
) -> None:
    """Make sorted and encounter-order grouping observably different."""
    partitioner = _create_partitioner(
        ["d", "b", "a", "c", "g", "f", "e"],
        group_size=2,
        mode="allow-smaller",
        sort_unique_ids=sort_unique_ids,
    )

    _assert_grouping(partitioner, expected_groups)


@pytest.mark.parametrize(
    ("mode", "natural_ids", "group_size", "expected_groups"),
    [
        (
            "allow-bigger",
            ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k"],
            4,
            [["a", "b", "c", "d", "e", "f"], ["g", "h", "i", "j", "k"]],
        ),
        (
            "drop-reminder",
            ["a", "b", "c", "d", "e", "f", "g"],
            2,
            [["a", "b"], ["c", "d"], ["e", "f"]],
        ),
        (
            "strict",
            ["a", "b", "c", "d", "e", "f"],
            2,
            [["a", "b"], ["c", "d"], ["e", "f"]],
        ),
    ],
)
def test_modes_create_expected_groups(
    mode: Mode,
    natural_ids: list[str],
    group_size: int,
    expected_groups: list[list[str]],
) -> None:
    """Apply each remainder mode to explicit natural-ID groups."""
    partitioner = _create_partitioner(
        natural_ids,
        group_size=group_size,
        mode=mode,
        sort_unique_ids=True,
    )

    _assert_grouping(partitioner, expected_groups)


def test_allow_smaller_accepts_group_larger_than_unique_ids() -> None:
    """Create one smaller group when the requested group is larger."""
    partitioner = _create_partitioner(
        ["c", "a", "b"],
        group_size=5,
        mode="allow-smaller",
        sort_unique_ids=True,
    )

    _assert_grouping(partitioner, [["a", "b", "c"]])


def test_load_first_and_metadata_first_are_equivalent() -> None:
    """Keep lazy preparation independent of which public API is used first."""
    natural_ids = ["d", "b", "a", "c", "e"]
    load_first = _create_partitioner(
        natural_ids,
        group_size=2,
        mode="allow-smaller",
        sort_unique_ids=False,
    )
    metadata_first = _create_partitioner(
        natural_ids,
        group_size=2,
        mode="allow-smaller",
        sort_unique_ids=False,
    )

    load_first_partition = load_first.load_partition(0)
    assert metadata_first.num_partitions == 3
    metadata_first_partition = metadata_first.load_partition(0)

    assert (
        load_first.partition_id_to_natural_ids
        == metadata_first.partition_id_to_natural_ids
    )
    assert (
        load_first.natural_id_to_partition_id
        == metadata_first.natural_id_to_partition_id
    )
    assert list(load_first_partition) == list(metadata_first_partition)
    assert list(load_first.load_partition(0)) == list(load_first_partition)


@pytest.mark.parametrize("group_size", [0, -1])
def test_group_size_must_be_positive(group_size: int) -> None:
    """Reject non-positive group sizes at construction."""
    with pytest.raises(ValueError, match="must be a positive integer"):
        GroupedNaturalIdPartitioner(
            partition_by="natural_id",
            group_size=group_size,
        )


def test_strict_mode_requires_even_groups() -> None:
    """Reject a strict grouping with a remainder."""
    partitioner = _create_partitioner(
        ["a", "b", "c"],
        group_size=2,
        mode="strict",
        sort_unique_ids=True,
    )

    with pytest.raises(ValueError, match="perfectly divisible by the group size"):
        _ = partitioner.num_partitions


@pytest.mark.parametrize("mode", ["allow-bigger", "drop-reminder", "strict"])
def test_only_allow_smaller_accepts_oversized_groups(mode: Mode) -> None:
    """Reject an oversized group in every mode except allow-smaller."""
    partitioner = _create_partitioner(
        ["a", "b", "c"],
        group_size=4,
        mode=mode,
        sort_unique_ids=True,
    )

    with pytest.raises(ValueError, match="group size needs to be smaller"):
        _ = partitioner.num_partitions


def test_mode_must_be_supported() -> None:
    """Reject an unknown remainder mode when grouping is materialized."""
    partitioner = GroupedNaturalIdPartitioner(
        partition_by="natural_id",
        group_size=2,
        mode="unknown",  # type: ignore[arg-type]
    )
    partitioner.dataset = _create_dataset(["a", "b"])

    with pytest.raises(ValueError, match="not a valid mode"):
        _ = partitioner.num_partitions


def test_partition_column_must_exist() -> None:
    """Reject a partition column that is absent from the dataset."""
    partitioner = GroupedNaturalIdPartitioner(
        partition_by="missing",
        group_size=2,
    )
    partitioner.dataset = _create_dataset(["a", "b"])

    with pytest.raises(ValueError):
        _ = partitioner.num_partitions

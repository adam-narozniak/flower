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
"""Tests for VerticalSizePartitioner."""

from collections import Counter

import pytest

from flwr_datasets.partitioner import VerticalSizePartitioner
from tests.partitioner.vertical_test_utils import (
    assert_values_preserved,
    create_vertical_dataset,
    load_partitions,
)


@pytest.mark.parametrize(
    ("partition_sizes", "column_names", "expected_columns"),
    [
        pytest.param([3], ["a", "b", "c"], [["a", "b", "c"]], id="one"),
        pytest.param(
            [1, 3, 1],
            ["a", "b", "c", "d", "e"],
            [["a"], ["b", "c", "d"], ["e"]],
            id="uneven",
        ),
        pytest.param(
            [0, 2, 0],
            ["a", "b"],
            [[], ["a", "b"], []],
            id="zero-sized",
        ),
    ],
)
def test_integer_sizes_assign_columns_exactly(
    partition_sizes: list[int],
    column_names: list[str],
    expected_columns: list[list[str]],
) -> None:
    """Assign exact ordered column counts, including documented empty partitions."""
    dataset = create_vertical_dataset(column_names)
    partitioner = VerticalSizePartitioner(
        partition_sizes=partition_sizes,
        shuffle=False,
    )
    partitioner.dataset = dataset

    partitions = load_partitions(partitioner)

    assert [partition.column_names for partition in partitions] == expected_columns
    assert_values_preserved(dataset, partitions)


@pytest.mark.parametrize(
    ("partition_sizes", "column_names", "expected_columns"),
    [
        pytest.param([1.0], ["a", "b", "c"], [["a", "b", "c"]], id="one"),
        pytest.param(
            [0.5, 0.5],
            ["a", "b", "c", "d"],
            [["a", "b"], ["c", "d"]],
            id="even",
        ),
        pytest.param(
            [0.0, 0.5, 0.5],
            ["a", "b", "c", "d"],
            [[], ["a", "b"], ["c", "d"]],
            id="zero-sized",
        ),
    ],
)
def test_fraction_sizes_assign_columns_exactly(
    partition_sizes: list[float],
    column_names: list[str],
    expected_columns: list[list[str]],
) -> None:
    """Assign divisible fractional column counts exactly."""
    dataset = create_vertical_dataset(column_names)
    partitioner = VerticalSizePartitioner(
        partition_sizes=partition_sizes,
        shuffle=False,
    )
    partitioner.dataset = dataset

    partitions = load_partitions(partitioner)

    assert [partition.column_names for partition in partitions] == expected_columns
    assert_values_preserved(dataset, partitions)


def test_drop_shared_and_active_columns_compose() -> None:
    """Apply all special-column policies without losing ordinary column values."""
    dataset = create_vertical_dataset(
        ["f0", "f1", "f2", "f3", "target", "row_id", "drop_me"]
    )
    partitioner = VerticalSizePartitioner(
        partition_sizes=[2, 2],
        drop_columns=["drop_me"],
        shared_columns=["row_id"],
        active_party_columns=["target"],
        active_party_columns_mode="add_to_last",
        shuffle=False,
    )
    partitioner.dataset = dataset

    partitions = load_partitions(partitioner)

    assert [partition.column_names for partition in partitions] == [
        ["f0", "f1", "row_id"],
        ["f2", "f3", "target", "row_id"],
    ]
    assert_values_preserved(dataset, partitions)


def test_shared_columns_give_zero_sized_partitions_rows() -> None:
    """Retain source rows when an otherwise empty partition has a shared column."""
    dataset = create_vertical_dataset(["a", "b", "row_id"])
    partitioner = VerticalSizePartitioner(
        partition_sizes=[0, 2],
        shared_columns="row_id",
        shuffle=False,
    )
    partitioner.dataset = dataset

    partitions = load_partitions(partitioner)

    assert [partition.column_names for partition in partitions] == [
        ["row_id"],
        ["a", "b", "row_id"],
    ]
    assert_values_preserved(dataset, partitions)


@pytest.mark.parametrize(
    ("mode", "expected_columns"),
    [
        pytest.param(
            "add_to_first",
            [["a", "b", "target"], ["c", "d"]],
            id="add-first",
        ),
        pytest.param(
            "add_to_last",
            [["a", "b"], ["c", "d", "target"]],
            id="add-last",
        ),
        pytest.param(
            "create_as_first",
            [["target"], ["a", "b"], ["c", "d"]],
            id="create-first",
        ),
        pytest.param(
            "create_as_last",
            [["a", "b"], ["c", "d"], ["target"]],
            id="create-last",
        ),
        pytest.param(
            "add_to_all",
            [["a", "b", "target"], ["c", "d", "target"]],
            id="add-all",
        ),
        pytest.param(
            1,
            [["a", "b"], ["c", "d", "target"]],
            id="integer-index",
        ),
    ],
)
def test_active_party_modes_place_column_as_requested(
    mode: str | int,
    expected_columns: list[list[str]],
) -> None:
    """Produce the complete ordered column schema documented by each mode."""
    dataset = create_vertical_dataset(["a", "b", "c", "d", "target"])
    partitioner = VerticalSizePartitioner(
        partition_sizes=[2, 2],
        active_party_columns="target",
        active_party_columns_mode=mode,  # type: ignore[arg-type]
        shuffle=False,
    )
    partitioner.dataset = dataset

    partitions = load_partitions(partitioner)

    assert [partition.column_names for partition in partitions] == expected_columns
    assert_values_preserved(dataset, partitions)


def test_seed_reproduces_and_changes_shuffled_column_groups() -> None:
    """Reproduce one shuffled split while allowing another seed to change it."""
    column_names = [f"feature_{index}" for index in range(9)]
    dataset = create_vertical_dataset(column_names)

    def partition_columns(seed: int) -> list[list[str]]:
        partitioner = VerticalSizePartitioner(
            partition_sizes=[3, 3, 3],
            shuffle=True,
            seed=seed,
        )
        partitioner.dataset = dataset
        partitions = load_partitions(partitioner)
        assert_values_preserved(dataset, partitions)
        return [partition.column_names for partition in partitions]

    first = partition_columns(1)

    assert partition_columns(1) == first
    assert partition_columns(2) != first
    assert Counter(column for columns in first for column in columns) == Counter(
        column_names
    )


def test_load_first_and_num_partitions_first_are_equivalent() -> None:
    """Keep seeded column planning independent of the first public operation."""
    dataset = create_vertical_dataset([f"feature_{index}" for index in range(9)])
    load_first = VerticalSizePartitioner(
        partition_sizes=[3, 3, 3],
        shuffle=True,
        seed=123,
    )
    metadata_first = VerticalSizePartitioner(
        partition_sizes=[3, 3, 3],
        shuffle=True,
        seed=123,
    )
    load_first.dataset = dataset
    metadata_first.dataset = dataset

    _ = load_first.load_partition(0)
    assert metadata_first.num_partitions == 3

    assert [partition.column_names for partition in load_partitions(load_first)] == [
        partition.column_names for partition in load_partitions(metadata_first)
    ]


@pytest.mark.parametrize(
    ("partition_sizes", "message"),
    [
        pytest.param("not-a-list", "must be a list", id="container"),
        pytest.param([], None, id="empty"),
        pytest.param([0.5, 1], "all floats or all ints", id="mixed"),
        pytest.param([0.3, 0.3], "must sum to 1.0", id="fraction-sum"),
        pytest.param([-0.5, 1.5], "must be >= 0.0", id="fraction-range"),
        pytest.param([2, -1], "must be >= 0", id="negative-count"),
    ],
)
def test_partition_sizes_must_be_valid(
    partition_sizes: object,
    message: str | None,
) -> None:
    """Reject unsupported containers, mixed values, and invalid sizes."""
    with pytest.raises(ValueError, match=message):
        VerticalSizePartitioner(
            partition_sizes=partition_sizes,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        pytest.param(
            {"drop_columns": [1, "a"]},
            "must be strings",
            id="drop-elements",
        ),
        pytest.param(
            {"shared_columns": ["a", 1]},
            "must be strings",
            id="shared-elements",
        ),
        pytest.param(
            {"active_party_columns": ["a", None]},
            "must be strings",
            id="active-elements",
        ),
        pytest.param(
            {"drop_columns": 1},
            "must be a string or a list",
            id="drop-container",
        ),
        pytest.param(
            {"shared_columns": 1},
            "must be a string or a list",
            id="shared-container",
        ),
        pytest.param(
            {"active_party_columns": 1},
            "must be a string or a list",
            id="active-container",
        ),
    ],
)
def test_optional_column_lists_must_contain_strings(
    arguments: dict[str, object],
    message: str,
) -> None:
    """Reject invalid containers and entries for optional column arguments."""
    with pytest.raises(TypeError, match=message):
        VerticalSizePartitioner(
            partition_sizes=[1],
            **arguments,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param(
            {"drop_columns": ["x"], "shared_columns": ["x"]},
            id="drop-shared",
        ),
        pytest.param(
            {"drop_columns": ["x"], "active_party_columns": ["x"]},
            id="drop-active",
        ),
        pytest.param(
            {"shared_columns": ["x"], "active_party_columns": ["x"]},
            id="shared-active",
        ),
    ],
)
def test_special_column_roles_must_not_overlap(
    arguments: dict[str, list[str]],
) -> None:
    """Reject columns assigned conflicting drop, shared, or active roles."""
    with pytest.raises(ValueError, match="must not overlap"):
        VerticalSizePartitioner(
            partition_sizes=[1],
            **arguments,  # type: ignore[arg-type]
        )


def test_active_party_mode_must_be_supported() -> None:
    """Reject an unknown string placement mode."""
    with pytest.raises(ValueError, match="active_party_columns_mode"):
        VerticalSizePartitioner(
            partition_sizes=[1],
            active_party_columns_mode="unsupported",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        pytest.param(
            {"drop_columns": ["missing"]},
            "Drop column 'missing' not found",
            id="drop",
        ),
        pytest.param(
            {"shared_columns": ["missing"]},
            "Shared column 'missing' not found",
            id="shared",
        ),
        pytest.param(
            {"active_party_columns": ["missing"]},
            "Active party column 'missing' not found",
            id="active",
        ),
    ],
)
def test_special_columns_must_exist(
    arguments: dict[str, list[str]],
    message: str,
) -> None:
    """Reject missing drop, shared, and active-party columns after binding."""
    partitioner = VerticalSizePartitioner(
        partition_sizes=[4],
        shuffle=False,
        **arguments,  # type: ignore[arg-type]
    )
    partitioner.dataset = create_vertical_dataset(["a", "b", "c", "d"])

    with pytest.raises(ValueError, match=message):
        partitioner.load_partition(0)


@pytest.mark.parametrize("partition_sizes", [[2], [4]])
def test_integer_sizes_must_account_for_every_divided_column(
    partition_sizes: list[int],
) -> None:
    """Reject count totals smaller or larger than the available core schema."""
    partitioner = VerticalSizePartitioner(
        partition_sizes=partition_sizes,
        shuffle=False,
    )
    partitioner.dataset = create_vertical_dataset(["a", "b", "c"])

    with pytest.raises(ValueError, match="Sum of partition sizes cannot differ"):
        partitioner.load_partition(0)


@pytest.mark.parametrize("mode", [-1, 2])
def test_integer_active_party_mode_must_be_in_range(mode: int) -> None:
    """Reject active-party target indices outside the base partition range."""
    partitioner = VerticalSizePartitioner(
        partition_sizes=[2, 2],
        active_party_columns="target",
        active_party_columns_mode=mode,
        shuffle=False,
    )
    partitioner.dataset = create_vertical_dataset(["a", "b", "c", "d", "target"])

    with pytest.raises(ValueError, match="Invalid partition index"):
        partitioner.load_partition(0)


@pytest.mark.parametrize("partition_id", [-1, 2])
def test_partition_id_must_be_in_range(partition_id: int) -> None:
    """Reject loaded partition IDs outside the determined partition range."""
    partitioner = VerticalSizePartitioner(
        partition_sizes=[2, 2],
        shuffle=False,
    )
    partitioner.dataset = create_vertical_dataset(["a", "b", "c", "d"])

    with pytest.raises(IndexError, match="partition_id.*out of range"):
        partitioner.load_partition(partition_id)

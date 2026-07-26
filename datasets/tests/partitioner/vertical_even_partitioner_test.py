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
"""Tests for VerticalEvenPartitioner."""

from collections import Counter
from typing import Literal

import pytest

from datasets import Dataset
from flwr_datasets.partitioner import VerticalEvenPartitioner

ActiveMode = (
    Literal[
        "add_to_first",
        "add_to_last",
        "create_as_first",
        "create_as_last",
        "add_to_all",
    ]
    | int
)


def _create_dataset(
    column_names: list[str],
    *,
    num_rows: int = 4,
) -> Dataset:
    """Create deterministic columns whose values identify their source."""
    return Dataset.from_dict(
        {
            column_name: [column_index * 100 + row_id for row_id in range(num_rows)]
            for column_index, column_name in enumerate(column_names)
        }
    )


def _load_partitions(
    partitioner: VerticalEvenPartitioner,
) -> list[Dataset]:
    """Load every partition through the public API."""
    return [
        partitioner.load_partition(partition_id)
        for partition_id in range(partitioner.num_partitions)
    ]


def _assert_values_preserved(dataset: Dataset, partitions: list[Dataset]) -> None:
    """Assert each selected column retains every source row and value."""
    for partition in partitions:
        assert partition.num_rows == dataset.num_rows
        for column_name in partition.column_names:
            assert list(partition[column_name]) == list(dataset[column_name])


@pytest.mark.parametrize(
    ("num_partitions", "column_names", "expected_sizes"),
    [
        pytest.param(1, ["a", "b", "c"], [3], id="one-partition"),
        pytest.param(2, ["a", "b", "c", "d"], [2, 2], id="divisible"),
        pytest.param(3, ["a", "b", "c", "d", "e"], [2, 2, 1], id="uneven"),
    ],
)
def test_columns_are_split_evenly_and_values_are_preserved(
    num_partitions: int,
    column_names: list[str],
    expected_sizes: list[int],
) -> None:
    """Assign every column once using balanced, order-preserving groups."""
    dataset = _create_dataset(column_names)
    partitioner = VerticalEvenPartitioner(
        num_partitions=num_partitions,
        shuffle=False,
    )
    partitioner.dataset = dataset

    partitions = _load_partitions(partitioner)
    assigned_columns = [
        column_name
        for partition in partitions
        for column_name in partition.column_names
    ]

    assert partitioner.num_partitions == num_partitions
    assert [len(partition.column_names) for partition in partitions] == expected_sizes
    assert assigned_columns == column_names
    _assert_values_preserved(dataset, partitions)


def test_drop_shared_and_active_columns_compose() -> None:
    """Apply all special-column policies without losing ordinary column values."""
    dataset = _create_dataset(["f0", "f1", "f2", "f3", "target", "row_id", "drop_me"])
    partitioner = VerticalEvenPartitioner(
        num_partitions=2,
        drop_columns=["drop_me"],
        shared_columns=["row_id"],
        active_party_columns=["target"],
        active_party_columns_mode="add_to_last",
        shuffle=False,
    )
    partitioner.dataset = dataset

    partitions = _load_partitions(partitioner)

    assert [partition.column_names for partition in partitions] == [
        ["f0", "f1", "row_id"],
        ["f2", "f3", "target", "row_id"],
    ]
    assert all("drop_me" not in partition.column_names for partition in partitions)
    _assert_values_preserved(dataset, partitions)


@pytest.mark.parametrize(
    ("mode", "expected_num_partitions", "active_partition_ids"),
    [
        pytest.param("add_to_first", 2, [0], id="add-first"),
        pytest.param("add_to_last", 2, [1], id="add-last"),
        pytest.param("create_as_first", 3, [0], id="create-first"),
        pytest.param("create_as_last", 3, [2], id="create-last"),
        pytest.param("add_to_all", 2, [0, 1], id="add-all"),
        pytest.param(1, 2, [1], id="integer-index"),
    ],
)
def test_active_party_modes_place_column_as_requested(
    mode: ActiveMode,
    expected_num_partitions: int,
    active_partition_ids: list[int],
) -> None:
    """Place the active column in exactly the partitions selected by each mode."""
    dataset = _create_dataset(["a", "b", "c", "d", "target"])
    partitioner = VerticalEvenPartitioner(
        num_partitions=2,
        active_party_columns="target",
        active_party_columns_mode=mode,
        shuffle=False,
    )
    partitioner.dataset = dataset

    partitions = _load_partitions(partitioner)
    actual_active_partition_ids = [
        partition_id
        for partition_id, partition in enumerate(partitions)
        if "target" in partition.column_names
    ]
    ordinary_columns = [
        column_name
        for partition in partitions
        for column_name in partition.column_names
        if column_name != "target"
    ]

    assert partitioner.num_partitions == expected_num_partitions
    assert actual_active_partition_ids == active_partition_ids
    assert Counter(ordinary_columns) == Counter(["a", "b", "c", "d"])
    if mode in {"create_as_first", "create_as_last"}:
        assert partitions[active_partition_ids[0]].column_names == ["target"]
    _assert_values_preserved(dataset, partitions)


def test_seed_reproduces_and_changes_shuffled_column_groups() -> None:
    """Reproduce one shuffled split while allowing another seed to change it."""
    column_names = [f"feature_{index}" for index in range(9)]
    dataset = _create_dataset(column_names)

    def partition_columns(seed: int) -> list[list[str]]:
        partitioner = VerticalEvenPartitioner(
            num_partitions=3,
            shuffle=True,
            seed=seed,
        )
        partitioner.dataset = dataset
        partitions = _load_partitions(partitioner)
        _assert_values_preserved(dataset, partitions)
        return [partition.column_names for partition in partitions]

    first = partition_columns(1)

    assert partition_columns(1) == first
    assert partition_columns(2) != first
    assert Counter(column for columns in first for column in columns) == Counter(
        column_names
    )


@pytest.mark.parametrize("num_partitions", [0, -1])
def test_num_partitions_must_be_positive(num_partitions: int) -> None:
    """Reject non-positive partition counts."""
    with pytest.raises(ValueError, match="num_partitions"):
        VerticalEvenPartitioner(num_partitions=num_partitions)


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param({"drop_columns": [1, "a"]}, id="drop"),
        pytest.param({"shared_columns": ["a", 1]}, id="shared"),
        pytest.param({"active_party_columns": ["a", None]}, id="active"),
    ],
)
def test_optional_column_lists_must_contain_strings(
    arguments: dict[str, object],
) -> None:
    """Reject non-string entries in every optional column-list argument."""
    with pytest.raises(TypeError, match="must be strings"):
        VerticalEvenPartitioner(
            num_partitions=2,
            **arguments,  # type: ignore[arg-type]
        )


def test_active_party_mode_must_be_supported() -> None:
    """Reject an unknown string placement mode."""
    with pytest.raises(ValueError, match="active_party_columns_mode"):
        VerticalEvenPartitioner(
            num_partitions=2,
            active_party_columns_mode="unsupported",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("shared_columns", "active_party_columns", "message"),
    [
        pytest.param(["missing"], None, "Shared column", id="shared"),
        pytest.param(None, ["missing"], "Active party column", id="active"),
    ],
)
def test_special_columns_must_exist(
    shared_columns: list[str] | None,
    active_party_columns: list[str] | None,
    message: str,
) -> None:
    """Reject missing shared and active-party columns after dataset binding."""
    partitioner = VerticalEvenPartitioner(
        num_partitions=2,
        shared_columns=shared_columns,
        active_party_columns=active_party_columns,
        shuffle=False,
    )
    partitioner.dataset = _create_dataset(["a", "b", "c", "d"])

    with pytest.raises(ValueError, match=message):
        partitioner.load_partition(0)


@pytest.mark.parametrize("mode", [-1, 2])
def test_integer_active_party_mode_must_be_in_range(mode: int) -> None:
    """Reject active-party target indices outside the base partition range."""
    partitioner = VerticalEvenPartitioner(
        num_partitions=2,
        active_party_columns="target",
        active_party_columns_mode=mode,
        shuffle=False,
    )
    partitioner.dataset = _create_dataset(["a", "b", "target"])

    with pytest.raises(ValueError, match="Invalid partition index"):
        partitioner.load_partition(0)


@pytest.mark.parametrize("partition_id", [-1, 2])
def test_partition_id_must_be_in_range(partition_id: int) -> None:
    """Reject loaded partition IDs outside the determined partition range."""
    partitioner = VerticalEvenPartitioner(
        num_partitions=2,
        shuffle=False,
    )
    partitioner.dataset = _create_dataset(["a", "b", "c", "d"])

    with pytest.raises(ValueError, match="Invalid partition_id"):
        partitioner.load_partition(partition_id)

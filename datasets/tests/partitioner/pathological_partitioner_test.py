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
"""Tests for PathologicalPartitioner."""

# Test factory mirrors the configurable public constructor.
# pylint: disable=too-many-arguments

from typing import Literal

import pytest

from datasets import Dataset
from flwr_datasets.partitioner import PathologicalPartitioner

ClassAssignmentMode = Literal["random", "deterministic", "first-deterministic"]


def _create_dataset(
    *,
    num_rows: int = 48,
    num_labels: int = 4,
    string_labels: bool = False,
    labels: list[int] | None = None,
) -> Dataset:
    """Create deterministic rows with categorical labels."""
    if labels is None:
        labels = [index % num_labels for index in range(num_rows)]
    dataset_labels: list[int] | list[str]
    if string_labels:
        dataset_labels = [str(label) for label in labels]
    else:
        dataset_labels = labels
    return Dataset.from_dict(
        {
            "label": dataset_labels,
            "row_id": list(range(len(dataset_labels))),
        }
    )


def _create_partitioner(
    dataset: Dataset,
    *,
    num_partitions: int = 4,
    num_classes_per_partition: int = 2,
    class_assignment_mode: ClassAssignmentMode = "random",
    shuffle: bool = False,
    seed: int | None = 42,
) -> PathologicalPartitioner:
    """Create a partitioner bound to a dataset."""
    partitioner = PathologicalPartitioner(
        num_partitions=num_partitions,
        partition_by="label",
        num_classes_per_partition=num_classes_per_partition,
        class_assignment_mode=class_assignment_mode,
        shuffle=shuffle,
        seed=seed,
    )
    partitioner.dataset = dataset
    return partitioner


def _load_partitions(
    partitioner: PathologicalPartitioner,
) -> list[Dataset]:
    """Load every partition through the public API."""
    return [
        partitioner.load_partition(partition_id)
        for partition_id in range(partitioner.num_partitions)
    ]


@pytest.mark.parametrize("string_labels", [False, True], ids=["integer", "string"])
@pytest.mark.parametrize(
    "class_assignment_mode",
    ["random", "deterministic", "first-deterministic"],
)
def test_partitions_have_requested_classes_and_cover_rows_exactly_once(
    string_labels: bool,
    class_assignment_mode: ClassAssignmentMode,
) -> None:
    """Honor the class constraint without losing or duplicating rows."""
    dataset = _create_dataset(string_labels=string_labels)
    partitioner = _create_partitioner(
        dataset,
        class_assignment_mode=class_assignment_mode,
    )

    partitions = _load_partitions(partitioner)
    assigned_row_ids = [
        row_id for partition in partitions for row_id in partition["row_id"]
    ]

    assert partitioner.num_partitions == 4
    assert all(len(set(partition["label"])) == 2 for partition in partitions)
    assert sorted(assigned_row_ids) == list(range(dataset.num_rows))


@pytest.mark.parametrize("string_labels", [False, True], ids=["integer", "string"])
def test_deterministic_mode_assigns_cyclic_labels(string_labels: bool) -> None:
    """Assign the documented consecutive labels to each partition."""
    partitioner = _create_partitioner(
        _create_dataset(string_labels=string_labels),
        class_assignment_mode="deterministic",
    )

    partitions = _load_partitions(partitioner)

    for partition_id, partition in enumerate(partitions):
        expected_labels: set[int] | set[str] = {
            partition_id,
            (partition_id + 1) % 4,
        }
        if string_labels:
            expected_labels = {str(label) for label in expected_labels}
        assert set(partition["label"]) == expected_labels


@pytest.mark.parametrize("string_labels", [False, True], ids=["integer", "string"])
def test_first_deterministic_mode_assigns_mandatory_label(
    string_labels: bool,
) -> None:
    """Give each partition its documented deterministic first label."""
    partitioner = _create_partitioner(
        _create_dataset(string_labels=string_labels),
        class_assignment_mode="first-deterministic",
    )

    partitions = _load_partitions(partitioner)

    for partition_id, partition in enumerate(partitions):
        expected_label: int | str = partition_id
        if string_labels:
            expected_label = str(expected_label)
        assert expected_label in set(partition["label"])


def test_random_mode_uses_seeded_class_assignment() -> None:
    """Reproduce one class assignment while letting a different seed change it."""
    dataset = _create_dataset()
    first = _create_partitioner(dataset, shuffle=False, seed=123)
    replay = _create_partitioner(dataset, shuffle=False, seed=123)
    different_seed = _create_partitioner(dataset, shuffle=False, seed=124)

    first_row_ids = [list(partition["row_id"]) for partition in _load_partitions(first)]
    replay_row_ids = [
        list(partition["row_id"]) for partition in _load_partitions(replay)
    ]
    different_seed_row_ids = [
        list(partition["row_id"]) for partition in _load_partitions(different_seed)
    ]

    assert replay_row_ids == first_row_ids
    assert different_seed_row_ids != first_row_ids


def test_load_first_and_num_partitions_first_are_equivalent() -> None:
    """Keep seeded preparation independent of the first public operation."""
    dataset = _create_dataset()
    load_first = _create_partitioner(dataset, seed=123)
    metadata_first = _create_partitioner(dataset, seed=123)

    _ = load_first.load_partition(0)
    assert metadata_first.num_partitions == 4

    assert [
        list(partition["row_id"]) for partition in _load_partitions(load_first)
    ] == [list(partition["row_id"]) for partition in _load_partitions(metadata_first)]


@pytest.mark.parametrize("string_labels", [False, True], ids=["integer", "string"])
def test_unused_classes_warning_recommends_supported_mode(
    string_labels: bool,
) -> None:
    """Explain how to prioritize using every class."""
    partitioner = _create_partitioner(
        _create_dataset(string_labels=string_labels),
        num_classes_per_partition=1,
        class_assignment_mode="random",
        seed=0,
    )

    with pytest.warns(
        UserWarning,
        match="class_assignment_mode='first-deterministic'",
    ) as warnings:
        partitioner.load_partition(0)

    assert len(warnings) == 1
    assert "first_class_deterministic_assignment" not in str(warnings[0].message)


@pytest.mark.parametrize("string_labels", [False, True], ids=["integer", "string"])
def test_label_cannot_be_assigned_to_more_partitions_than_samples(
    string_labels: bool,
) -> None:
    """Reject a class allocation that cannot give each partition a sample."""
    dataset = _create_dataset(
        labels=[0] * 5 + [1] * 5 + [2] * 10,
        string_labels=string_labels,
    )
    partitioner = _create_partitioner(
        dataset,
        num_partitions=10,
        num_classes_per_partition=3,
    )

    with pytest.raises(ValueError, match="Label: 0 is needed"):
        partitioner.load_partition(0)


@pytest.mark.parametrize("string_labels", [False, True], ids=["integer", "string"])
def test_requested_classes_cannot_exceed_available_classes(
    string_labels: bool,
) -> None:
    """Reject a per-partition class count that the dataset cannot supply."""
    partitioner = _create_partitioner(
        _create_dataset(num_labels=2, string_labels=string_labels),
        num_classes_per_partition=3,
    )

    with pytest.raises(ValueError, match="greater than the number of unique classes"):
        partitioner.load_partition(0)


def test_num_partitions_cannot_exceed_rows() -> None:
    """Reject configurations that would require more partitions than samples."""
    partitioner = _create_partitioner(
        _create_dataset(num_rows=3, num_labels=3),
        num_partitions=4,
    )

    with pytest.raises(ValueError, match="smaller than the number of samples"):
        partitioner.load_partition(0)


def test_class_assignment_mode_must_be_supported() -> None:
    """Reject unknown class-assignment modes."""
    partitioner = PathologicalPartitioner(
        num_partitions=4,
        partition_by="label",
        num_classes_per_partition=2,
        class_assignment_mode="unsupported",  # type: ignore[arg-type]
    )
    partitioner.dataset = _create_dataset()

    with pytest.raises(ValueError, match="supported class_assignment_mode"):
        partitioner.load_partition(0)


def test_partition_column_must_exist() -> None:
    """Reject a missing label column."""
    partitioner = PathologicalPartitioner(
        num_partitions=2,
        partition_by="missing",
        num_classes_per_partition=1,
    )
    partitioner.dataset = Dataset.from_dict({"row_id": [0, 1]})

    with pytest.raises(ValueError, match="missing"):
        partitioner.load_partition(0)


@pytest.mark.parametrize("partition_id", [-1, 4])
def test_partition_id_must_be_in_range(partition_id: int) -> None:
    """Reject partition IDs outside the configured range."""
    partitioner = _create_partitioner(
        _create_dataset(),
        class_assignment_mode="deterministic",
    )

    with pytest.raises(KeyError):
        partitioner.load_partition(partition_id)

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
"""Tests for DistributionPartitioner."""

# Test factory mirrors the configurable public constructor.
# pylint: disable=too-many-arguments

from collections import Counter

import numpy as np
import pytest

from datasets import Dataset
from flwr_datasets.common.typing import NDArrayFloat, NDArrayInt
from flwr_datasets.partitioner import DistributionPartitioner

Label = int | str
Distribution = NDArrayInt | NDArrayFloat


def _create_dataset(
    label_counts: list[int],
    *,
    label_values: list[Label] | None = None,
) -> Dataset:
    """Create deterministic, identifiable rows with chosen label counts."""
    if label_values is None:
        label_values = list(range(len(label_counts)))
    labels = [
        label
        for label, count in zip(label_values, label_counts, strict=True)
        for _ in range(count)
    ]
    return Dataset.from_dict(
        {
            "label": labels,
            "row_id": list(range(len(labels))),
        }
    )


def _create_partitioner(
    dataset: Dataset,
    *,
    distribution: Distribution,
    num_partitions: int = 4,
    num_unique_labels_per_partition: int = 2,
    preassigned_num_samples_per_label: int = 0,
    rescale: bool = False,
    shuffle: bool = False,
    seed: int | None = 42,
) -> DistributionPartitioner:
    """Create a partitioner bound to a dataset."""
    partitioner = DistributionPartitioner(
        distribution_array=distribution,
        num_partitions=num_partitions,
        num_unique_labels_per_partition=num_unique_labels_per_partition,
        partition_by="label",
        preassigned_num_samples_per_label=preassigned_num_samples_per_label,
        rescale=rescale,
        shuffle=shuffle,
        seed=seed,
    )
    partitioner.dataset = dataset
    return partitioner


def _load_partitions(
    partitioner: DistributionPartitioner,
) -> list[Dataset]:
    """Load every partition through the public API."""
    return [
        partitioner.load_partition(partition_id)
        for partition_id in range(partitioner.num_partitions)
    ]


@pytest.mark.parametrize(
    "label_values",
    [
        pytest.param([0, 1, 2, 3], id="integer"),
        pytest.param(["bird", "cat", "dog", "fox"], id="string"),
    ],
)
def test_raw_distribution_maps_labels_to_expected_partitions(
    label_values: list[Label],
) -> None:
    """Apply each raw distribution value to its documented label and partition."""
    dataset = _create_dataset(
        [3, 7, 11, 15],
        label_values=label_values,
    )
    partitioner = _create_partitioner(
        dataset,
        distribution=np.array(
            [
                [1, 2],
                [3, 4],
                [5, 6],
                [7, 8],
            ]
        ),
    )

    partitions = _load_partitions(partitioner)
    label_counts = [dict(Counter(partition["label"])) for partition in partitions]
    assigned_row_ids = [
        row_id for partition in partitions for row_id in partition["row_id"]
    ]

    assert partitioner.num_partitions == 4
    assert label_counts == [
        {label_values[0]: 1, label_values[1]: 3},
        {label_values[1]: 4, label_values[2]: 5},
        {label_values[2]: 6, label_values[3]: 7},
        {label_values[3]: 8, label_values[0]: 2},
    ]
    assert sorted(assigned_row_ids) == list(range(dataset.num_rows))


def test_raw_distribution_repeats_label_cycle_across_partitions() -> None:
    """Map later distribution buckets after the first complete label cycle."""
    dataset = _create_dataset([6, 8, 10, 12])
    partitioner = _create_partitioner(
        dataset,
        distribution=np.array(
            [
                [1, 5],
                [2, 6],
                [3, 7],
                [4, 8],
            ]
        ),
        num_partitions=8,
        num_unique_labels_per_partition=1,
    )

    partitions = _load_partitions(partitioner)
    label_counts = [dict(Counter(partition["label"])) for partition in partitions]
    assigned_row_ids = [
        row_id for partition in partitions for row_id in partition["row_id"]
    ]

    assert label_counts == [
        {0: 1},
        {1: 2},
        {2: 3},
        {3: 4},
        {0: 5},
        {1: 6},
        {2: 7},
        {3: 8},
    ]
    assert sorted(assigned_row_ids) == list(range(dataset.num_rows))


def test_rescaling_maps_divisible_label_counts_exactly() -> None:
    """Rescale every label while preserving its partition mapping and all rows."""
    dataset = _create_dataset([20, 20, 20, 20])
    partitioner = _create_partitioner(
        dataset,
        distribution=np.array([[1, 2]] * 4),
        preassigned_num_samples_per_label=1,
        rescale=True,
    )

    partitions = _load_partitions(partitioner)
    label_counts = [dict(Counter(partition["label"])) for partition in partitions]
    assigned_row_ids = [
        row_id for partition in partitions for row_id in partition["row_id"]
    ]

    assert label_counts == [
        {0: 7, 1: 7},
        {1: 13, 2: 7},
        {2: 13, 3: 7},
        {3: 13, 0: 13},
    ]
    assert sorted(assigned_row_ids) == list(range(dataset.num_rows))


def test_seed_reproduces_and_changes_rounding_remainder_assignment() -> None:
    """Use the seed for random allocation of rescaling remainders."""
    dataset = _create_dataset([21, 21, 21, 21])
    distribution = np.array([[1, 2]] * 4)
    first = _create_partitioner(
        dataset,
        distribution=distribution.copy(),
        preassigned_num_samples_per_label=1,
        rescale=True,
        seed=1,
    )
    replay = _create_partitioner(
        dataset,
        distribution=distribution.copy(),
        preassigned_num_samples_per_label=1,
        rescale=True,
        seed=1,
    )
    different_seed = _create_partitioner(
        dataset,
        distribution=distribution.copy(),
        preassigned_num_samples_per_label=1,
        rescale=True,
        seed=2,
    )

    first_row_ids = [list(partition["row_id"]) for partition in _load_partitions(first)]
    replay_row_ids = [
        list(partition["row_id"]) for partition in _load_partitions(replay)
    ]
    different_seed_row_ids = [
        list(partition["row_id"]) for partition in _load_partitions(different_seed)
    ]

    assert replay_row_ids == first_row_ids
    assert different_seed_row_ids != first_row_ids
    assert sorted(row_id for rows in first_row_ids for row_id in rows) == list(
        range(dataset.num_rows)
    )


def test_load_first_and_num_partitions_first_are_equivalent() -> None:
    """Keep seeded preparation independent of configuration metadata access."""
    dataset = _create_dataset([21, 21, 21, 21])
    distribution = np.array([[1, 2]] * 4)
    load_first = _create_partitioner(
        dataset,
        distribution=distribution.copy(),
        preassigned_num_samples_per_label=1,
        rescale=True,
        seed=123,
    )
    metadata_first = _create_partitioner(
        dataset,
        distribution=distribution.copy(),
        preassigned_num_samples_per_label=1,
        rescale=True,
        seed=123,
    )

    _ = load_first.load_partition(0)
    assert metadata_first.num_partitions == 4

    assert [
        list(partition["row_id"]) for partition in _load_partitions(load_first)
    ] == [list(partition["row_id"]) for partition in _load_partitions(metadata_first)]


def test_num_partitions_is_available_before_dataset_binding() -> None:
    """Retain configuration-only partition-count access."""
    partitioner = DistributionPartitioner(
        distribution_array=np.ones((4, 2)),
        num_partitions=4,
        num_unique_labels_per_partition=2,
        partition_by="label",
        preassigned_num_samples_per_label=0,
    )

    assert partitioner.num_partitions == 4


@pytest.mark.parametrize("partition_id", [-1, 4])
def test_partition_id_must_be_in_range(partition_id: int) -> None:
    """Reject partition IDs outside the configured range."""
    partitioner = _create_partitioner(
        _create_dataset([3, 7, 11, 15]),
        distribution=np.array([[1, 2], [3, 4], [5, 6], [7, 8]]),
    )

    with pytest.raises(KeyError):
        partitioner.load_partition(partition_id)


def test_distribution_must_be_numpy_array() -> None:
    """Reject non-NumPy distribution inputs."""
    partitioner = DistributionPartitioner(
        distribution_array=[[1, 2]] * 4,  # type: ignore[arg-type]
        num_partitions=4,
        num_unique_labels_per_partition=2,
        partition_by="label",
        preassigned_num_samples_per_label=0,
    )
    partitioner.dataset = _create_dataset([20, 20, 20, 20])

    with pytest.raises(TypeError, match="NumPy array"):
        partitioner.load_partition(0)


def test_distribution_must_be_two_dimensional() -> None:
    """Reject a distribution without both label and bucket dimensions."""
    partitioner = _create_partitioner(
        _create_dataset([20, 20, 20, 20]),
        distribution=np.array([1, 2, 3, 4]),
    )

    with pytest.raises(ValueError, match="2-dimensional"):
        partitioner.load_partition(0)


@pytest.mark.parametrize(
    ("distribution", "message"),
    [
        pytest.param(np.ones((3, 2)), "number of rows", id="rows"),
        pytest.param(np.ones((4, 1)), "number of columns", id="columns"),
    ],
)
def test_distribution_shape_must_match_configuration(
    distribution: Distribution,
    message: str,
) -> None:
    """Reject distribution dimensions that disagree with labels or buckets."""
    partitioner = _create_partitioner(
        _create_dataset([20, 20, 20, 20]),
        distribution=distribution,
    )

    with pytest.raises(ValueError, match=message):
        partitioner.load_partition(0)


def test_labels_per_partition_cannot_exceed_available_labels() -> None:
    """Reject a requested label count larger than the dataset can supply."""
    partitioner = _create_partitioner(
        _create_dataset([20, 20, 20, 20]),
        distribution=np.ones((4, 5)),
        num_unique_labels_per_partition=5,
    )

    with pytest.raises(ValueError, match="num_unique_labels_per_partition"):
        partitioner.load_partition(0)


def test_raw_distribution_sums_cannot_exceed_label_counts() -> None:
    """Reject raw bucket totals larger than the corresponding source label."""
    partitioner = _create_partitioner(
        _create_dataset([5, 5, 5, 5]),
        distribution=np.array([[3, 3]] * 4),
    )

    with pytest.raises(ValueError, match="distribution array exceeds"):
        partitioner.load_partition(0)


def test_preassigned_samples_must_leave_room_for_every_bucket() -> None:
    """Reject a preassignment that exhausts a label before rescaling."""
    partitioner = _create_partitioner(
        _create_dataset([20, 20, 20, 20]),
        distribution=np.array([[1, 2]] * 4),
        preassigned_num_samples_per_label=10,
        rescale=True,
    )

    with pytest.raises(ValueError, match="preassigned_num_samples_per_label"):
        partitioner.load_partition(0)


def test_num_partitions_must_be_divisible_by_unique_labels() -> None:
    """Reject a partition count that cannot repeat the label assignment cycle."""
    partitioner = _create_partitioner(
        _create_dataset([20, 20, 20, 20]),
        distribution=np.ones((4, 2)),
        num_partitions=5,
    )

    with pytest.raises(ValueError, match="not divisible"):
        partitioner.load_partition(0)


def test_num_partitions_cannot_exceed_rows() -> None:
    """Reject configurations with more partitions than source rows."""
    partitioner = _create_partitioner(
        _create_dataset([1, 1, 1, 1]),
        distribution=np.ones((4, 4)),
        num_partitions=8,
        rescale=True,
    )

    with pytest.raises(ValueError, match="number of samples"):
        partitioner.load_partition(0)


def test_partition_column_must_exist() -> None:
    """Reject a missing label column."""
    partitioner = DistributionPartitioner(
        distribution_array=np.ones((2, 2)),
        num_partitions=2,
        num_unique_labels_per_partition=2,
        partition_by="missing",
        preassigned_num_samples_per_label=0,
    )
    partitioner.dataset = Dataset.from_dict({"row_id": list(range(20))})

    with pytest.raises(ValueError, match="missing"):
        partitioner.load_partition(0)

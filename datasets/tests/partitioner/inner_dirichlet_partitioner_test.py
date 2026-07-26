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
"""Tests for InnerDirichletPartitioner."""

import warnings
from collections import Counter

import numpy as np
import pytest

from datasets import Dataset
from flwr_datasets.common.typing import NDArrayFloat, NDArrayInt
from flwr_datasets.partitioner import InnerDirichletPartitioner

Alpha = int | float | list[float] | NDArrayFloat
PartitionSizes = list[int] | NDArrayInt


def _create_dataset(
    *,
    num_rows: int = 90,
    num_labels: int = 3,
    labels: list[int] | list[str] | None = None,
) -> Dataset:
    """Create deterministic, identifiable rows with categorical labels."""
    if labels is None:
        labels = [index % num_labels for index in range(num_rows)]
    return Dataset.from_dict(
        {
            "label": labels,
            "row_id": list(range(len(labels))),
        }
    )


def _create_partitioner(
    dataset: Dataset,
    *,
    partition_sizes: PartitionSizes,
    alpha: Alpha = 1.0,
    shuffle: bool = False,
    seed: int | None = 42,
) -> InnerDirichletPartitioner:
    """Create a partitioner bound to a dataset."""
    partitioner = InnerDirichletPartitioner(
        partition_sizes=partition_sizes,
        partition_by="label",
        alpha=alpha,
        shuffle=shuffle,
        seed=seed,
    )
    partitioner.dataset = dataset
    return partitioner


def _partition_row_ids(
    partitioner: InnerDirichletPartitioner,
) -> list[list[int]]:
    """Load every partition and return its row IDs."""
    return [
        list(partitioner.load_partition(partition_id)["row_id"])
        for partition_id in range(partitioner.num_partitions)
    ]


@pytest.mark.parametrize(
    "partition_sizes",
    [
        pytest.param([43, 20, 30, 20], id="list"),
        pytest.param(np.array([43, 20, 30, 20]), id="array"),
    ],
)
def test_partitions_have_requested_sizes_and_cover_rows_exactly_once(
    partition_sizes: PartitionSizes,
) -> None:
    """Honor sizes in partition-ID order without losing or duplicating rows."""
    dataset = _create_dataset(num_rows=113)
    partitioner = _create_partitioner(
        dataset,
        partition_sizes=partition_sizes,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        partition_row_ids = _partition_row_ids(partitioner)
    assigned_row_ids = [row_id for rows in partition_row_ids for row_id in rows]

    assert partitioner.num_partitions == 4
    assert [len(rows) for rows in partition_row_ids] == [43, 20, 30, 20]
    assert sorted(assigned_row_ids) == list(range(dataset.num_rows))


def test_class_assignment_is_independent_of_label_encounter_order() -> None:
    """Keep asymmetric alpha mapped to a stable sorted class order."""

    def partition_label_counts(labels: list[int]) -> list[Counter[int]]:
        dataset = _create_dataset(labels=labels)
        partitioner = _create_partitioner(
            dataset,
            partition_sizes=[30, 30, 30],
            alpha=[0.1, 1.0, 10.0],
        )
        return [
            Counter(partitioner.load_partition(partition_id)["label"])
            for partition_id in range(partitioner.num_partitions)
        ]

    assert partition_label_counts([0, 1, 2] * 30) == partition_label_counts(
        [2, 0, 1] * 30
    )


@pytest.mark.parametrize(
    "labels",
    [
        pytest.param([10, 20, 30] * 4, id="non-zero-integer"),
        pytest.param(["cat", "dog", "bird"] * 4, id="string"),
    ],
)
def test_non_zero_based_and_string_labels_are_supported(
    labels: list[int] | list[str],
) -> None:
    """Assign every row when labels are not zero-based class indices."""
    dataset = _create_dataset(labels=labels)
    partitioner = _create_partitioner(
        dataset,
        partition_sizes=[4, 4, 4],
    )

    assigned_row_ids = [
        row_id for rows in _partition_row_ids(partitioner) for row_id in rows
    ]

    assert sorted(assigned_row_ids) == list(range(dataset.num_rows))


@pytest.mark.parametrize(
    "alpha",
    [
        pytest.param(1, id="integer"),
        pytest.param([1.0, 1.0, 1.0], id="list"),
        pytest.param(np.array([1.0, 1.0, 1.0]), id="array"),
    ],
)
def test_equivalent_alpha_forms_produce_same_seeded_partitions(
    alpha: Alpha,
) -> None:
    """Treat scalar, list, and array forms as one symmetric concentration."""
    dataset = _create_dataset()
    expected = _partition_row_ids(
        _create_partitioner(
            dataset,
            partition_sizes=[30, 30, 30],
            alpha=1.0,
            seed=123,
        )
    )
    actual = _partition_row_ids(
        _create_partitioner(
            dataset,
            partition_sizes=[30, 30, 30],
            alpha=alpha,
            seed=123,
        )
    )

    assert actual == expected


def test_seed_reproduces_and_changes_loaded_membership() -> None:
    """Reproduce one draw while allowing a different seed to change it."""
    dataset = _create_dataset()
    first = _create_partitioner(
        dataset,
        partition_sizes=[30, 30, 30],
        seed=1,
    )
    replay = _create_partitioner(
        dataset,
        partition_sizes=[30, 30, 30],
        seed=1,
    )
    different_seed = _create_partitioner(
        dataset,
        partition_sizes=[30, 30, 30],
        seed=2,
    )

    first_row_ids = _partition_row_ids(first)

    assert _partition_row_ids(replay) == first_row_ids
    assert _partition_row_ids(different_seed) != first_row_ids


def test_load_first_and_num_partitions_first_are_equivalent() -> None:
    """Keep seeded preparation independent of the first public operation."""
    dataset = _create_dataset()
    load_first = _create_partitioner(
        dataset,
        partition_sizes=[30, 30, 30],
        alpha=0.5,
        seed=123,
    )
    metadata_first = _create_partitioner(
        dataset,
        partition_sizes=[30, 30, 30],
        alpha=0.5,
        seed=123,
    )

    _ = load_first.load_partition(0)
    assert metadata_first.num_partitions == 3

    assert _partition_row_ids(load_first) == _partition_row_ids(metadata_first)


def test_lower_alpha_produces_more_label_concentration() -> None:
    """Make a low concentration parameter create stronger label skew."""
    num_rows = 1_200
    dataset = _create_dataset(num_rows=num_rows, num_labels=4)

    def mean_label_concentration(alpha: float) -> float:
        concentrations = []
        for seed in range(5):
            partitioner = _create_partitioner(
                dataset,
                partition_sizes=[300, 300, 300, 300],
                alpha=alpha,
                seed=seed,
            )
            largest_label_counts: list[int] = []
            for partition_id in range(partitioner.num_partitions):
                counts = Counter(partitioner.load_partition(partition_id)["label"])
                largest_label_counts.append(max(counts.values()))
            concentrations.append(sum(largest_label_counts) / num_rows)
        return float(np.mean(concentrations))

    low_alpha_concentration = mean_label_concentration(0.1)
    high_alpha_concentration = mean_label_concentration(100.0)

    # Require a material aggregate effect while allowing normal per-draw variation.
    assert low_alpha_concentration > high_alpha_concentration + 0.2


def test_undersubscribed_sizes_warn_and_select_a_subset() -> None:
    """Warn and assign the requested subset when sizes omit source rows."""
    dataset = _create_dataset(num_rows=12)
    partitioner = _create_partitioner(
        dataset,
        partition_sizes=[2, 3, 4],
    )

    with pytest.warns(UserWarning, match="does not sum to the whole dataset size"):
        partition_row_ids = _partition_row_ids(partitioner)

    assigned_row_ids = [row_id for rows in partition_row_ids for row_id in rows]
    assert [len(rows) for rows in partition_row_ids] == [2, 3, 4]
    assert len(assigned_row_ids) == 9
    assert len(set(assigned_row_ids)) == 9
    assert set(assigned_row_ids) < set(range(dataset.num_rows))


def test_num_partitions_repeats_undersubscribed_size_warning() -> None:
    """Retain the current warning timing on repeated metadata access."""
    partitioner = _create_partitioner(
        _create_dataset(num_rows=12),
        partition_sizes=[2, 3, 4],
    )

    with pytest.warns(UserWarning, match="does not sum to the whole dataset size"):
        assert partitioner.num_partitions == 3
    with pytest.warns(UserWarning, match="does not sum to the whole dataset size"):
        assert partitioner.num_partitions == 3


@pytest.mark.parametrize("partition_id", [-1, 3])
def test_partition_id_must_be_in_range(partition_id: int) -> None:
    """Reject partition IDs outside the configured range."""
    partitioner = _create_partitioner(
        _create_dataset(),
        partition_sizes=[30, 30, 30],
    )

    with pytest.raises(KeyError):
        partitioner.load_partition(partition_id)


@pytest.mark.parametrize(
    "alpha",
    [
        pytest.param(0, id="zero-scalar"),
        pytest.param(-0.5, id="negative-scalar"),
        pytest.param([0.5, 0.0, 0.5], id="zero-list-element"),
        pytest.param(np.array([0.5, -0.5, 0.5]), id="negative-array-element"),
    ],
)
def test_alpha_values_must_be_positive(alpha: Alpha) -> None:
    """Reject non-positive scalar and vector concentration values after binding."""
    partitioner = _create_partitioner(
        _create_dataset(),
        partition_sizes=[30, 30, 30],
        alpha=alpha,
    )

    with pytest.raises(ValueError, match="strictly greater than zero"):
        partitioner.load_partition(0)


@pytest.mark.parametrize(
    "alpha",
    [
        pytest.param([1.0, 1.0], id="list"),
        pytest.param(np.array([1.0, 1.0]), id="array"),
    ],
)
def test_alpha_length_must_match_unique_classes(alpha: Alpha) -> None:
    """Reject concentration vectors with the wrong class count."""
    partitioner = _create_partitioner(
        _create_dataset(),
        partition_sizes=[30, 30, 30],
        alpha=alpha,
    )

    with pytest.raises(ValueError, match="unique classes"):
        partitioner.load_partition(0)


def test_partition_sizes_must_be_non_negative() -> None:
    """Reject negative requested partition sizes at construction."""
    with pytest.raises(ValueError, match="greater or equal to zero"):
        InnerDirichletPartitioner(
            partition_sizes=[30, -1, 30],
            partition_by="label",
            alpha=1.0,
        )


def test_partition_sizes_cannot_exceed_rows() -> None:
    """Reject a total requested size larger than the bound dataset."""
    partitioner = _create_partitioner(
        _create_dataset(num_rows=90),
        partition_sizes=[40, 30, 30],
    )

    with pytest.raises(ValueError, match="sum of the `partition_sizes`"):
        partitioner.load_partition(0)


def test_partition_column_must_exist() -> None:
    """Reject a missing label column."""
    partitioner = InnerDirichletPartitioner(
        partition_sizes=[10, 10],
        partition_by="missing",
        alpha=1.0,
    )
    partitioner.dataset = Dataset.from_dict({"row_id": list(range(20))})

    with pytest.raises(ValueError, match="missing"):
        partitioner.load_partition(0)

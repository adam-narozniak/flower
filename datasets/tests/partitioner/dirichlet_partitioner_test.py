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
"""Tests for DirichletPartitioner."""

# Test factory mirrors the configurable public constructor.
# pylint: disable=too-many-arguments

from collections import Counter

import numpy as np
import pytest
from numpy.typing import NDArray

from datasets import Dataset
from flwr_datasets.partitioner import DirichletPartitioner

Alpha = int | float | list[float] | NDArray[np.float64]


def _create_dataset(
    *,
    num_rows: int = 300,
    num_labels: int = 3,
    reverse: bool = False,
) -> Dataset:
    """Create deterministic, identifiable rows with balanced labels."""
    row_ids = list(range(num_rows))
    labels = [row_id % num_labels for row_id in row_ids]
    if reverse:
        row_ids.reverse()
        labels.reverse()
    return Dataset.from_dict({"label": labels, "row_id": row_ids})


def _create_partitioner(
    dataset: Dataset,
    *,
    num_partitions: int = 3,
    alpha: Alpha = 1.0,
    min_partition_size: int = 10,
    self_balancing: bool = False,
    shuffle: bool = True,
    seed: int | None = 42,
) -> DirichletPartitioner:
    """Create a partitioner bound to a dataset."""
    partitioner = DirichletPartitioner(
        num_partitions=num_partitions,
        partition_by="label",
        alpha=alpha,
        min_partition_size=min_partition_size,
        self_balancing=self_balancing,
        shuffle=shuffle,
        seed=seed,
    )
    partitioner.dataset = dataset
    return partitioner


def _partition_row_ids(
    partitioner: DirichletPartitioner,
) -> list[list[int]]:
    """Load every partition and return its row IDs."""
    return [
        list(partitioner.load_partition(partition_id)["row_id"])
        for partition_id in range(partitioner.num_partitions)
    ]


@pytest.mark.parametrize("self_balancing", [False, True])
def test_partitions_cover_rows_and_meet_minimum_size(
    self_balancing: bool,
) -> None:
    """Assign every row once and satisfy the configured minimum size."""
    dataset = _create_dataset()
    partitioner = _create_partitioner(
        dataset,
        min_partition_size=10,
        self_balancing=self_balancing,
    )

    partition_row_ids = _partition_row_ids(partitioner)
    assigned_row_ids = [row_id for rows in partition_row_ids for row_id in rows]

    assert partitioner.num_partitions == 3
    assert sorted(assigned_row_ids) == list(range(dataset.num_rows))
    assert all(len(rows) >= 10 for rows in partition_row_ids)


def test_self_balancing_limits_an_oversized_partition() -> None:
    """Constrain a dominant partition when self-balancing is enabled."""
    num_rows = 900
    dataset = _create_dataset(num_rows=num_rows, num_labels=5)
    unbalanced = _create_partitioner(
        dataset,
        alpha=0.05,
        min_partition_size=10,
        self_balancing=False,
        shuffle=False,
        seed=5,
    )
    balanced = _create_partitioner(
        dataset,
        alpha=0.05,
        min_partition_size=10,
        self_balancing=True,
        shuffle=False,
        seed=5,
    )

    unbalanced_sizes = [len(rows) for rows in _partition_row_ids(unbalanced)]
    balanced_sizes = [len(rows) for rows in _partition_row_ids(balanced)]
    even_partition_size = num_rows / 3

    assert max(unbalanced_sizes) > 2 * even_partition_size
    assert max(balanced_sizes) < 1.5 * even_partition_size


def test_repeated_loads_are_stable() -> None:
    """Return the same loaded rows after lazy partition generation."""
    partitioner = _create_partitioner(_create_dataset())

    first = _partition_row_ids(partitioner)
    second = _partition_row_ids(partitioner)

    assert second == first


def test_load_first_and_num_partitions_first_are_equivalent() -> None:
    """Keep seeded preparation independent of the first public operation."""
    dataset = _create_dataset()
    load_first = _create_partitioner(dataset, alpha=0.5, seed=123)
    metadata_first = _create_partitioner(dataset, alpha=0.5, seed=123)

    _ = load_first.load_partition(0)
    assert metadata_first.num_partitions == 3

    assert _partition_row_ids(load_first) == _partition_row_ids(metadata_first)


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
    """Treat scalar, list, and array forms as the same concentration vector."""
    dataset = _create_dataset()
    expected = _partition_row_ids(_create_partitioner(dataset, alpha=1.0, seed=123))
    actual = _partition_row_ids(_create_partitioner(dataset, alpha=alpha, seed=123))

    assert actual == expected


def test_seed_reproduces_and_changes_loaded_membership() -> None:
    """Reproduce one draw while allowing a different seed to change it."""
    dataset = _create_dataset()
    first = _create_partitioner(dataset, alpha=0.5, shuffle=False, seed=1)
    replay = _create_partitioner(dataset, alpha=0.5, shuffle=False, seed=1)
    different_seed = _create_partitioner(dataset, alpha=0.5, shuffle=False, seed=2)

    first_row_ids = _partition_row_ids(first)

    assert _partition_row_ids(replay) == first_row_ids
    assert _partition_row_ids(different_seed) != first_row_ids


def test_lower_alpha_produces_more_label_concentration() -> None:
    """Make a low concentration parameter create stronger label skew."""
    num_rows = 1_200
    dataset = _create_dataset(num_rows=num_rows, num_labels=4)

    def mean_label_concentration(alpha: float) -> float:
        concentrations = []
        for seed in range(5):
            partitioner = _create_partitioner(
                dataset,
                num_partitions=4,
                alpha=alpha,
                min_partition_size=10,
                shuffle=False,
                seed=seed,
            )
            largest_label_counts: list[int] = []
            for partition_id in range(partitioner.num_partitions):
                counts = Counter(partitioner.load_partition(partition_id)["label"])
                largest_label_counts.append(max(counts.values()))
            concentrations.append(sum(largest_label_counts) / num_rows)
        return float(np.mean(concentrations))

    low_alpha_concentration = mean_label_concentration(0.5)
    high_alpha_concentration = mean_label_concentration(100.0)

    # Require a material aggregate effect while allowing normal per-draw variation.
    assert low_alpha_concentration > high_alpha_concentration + 0.15


def test_row_order_does_not_change_partition_label_counts() -> None:
    """Preserve each partition's label distribution when source rows are reversed."""
    forward = _create_partitioner(_create_dataset(reverse=False), shuffle=False)
    reversed_rows = _create_partitioner(_create_dataset(reverse=True), shuffle=False)

    forward_counts = [
        Counter(forward.load_partition(partition_id)["label"])
        for partition_id in range(forward.num_partitions)
    ]
    reversed_counts = [
        Counter(reversed_rows.load_partition(partition_id)["label"])
        for partition_id in range(reversed_rows.num_partitions)
    ]

    assert reversed_counts == forward_counts


@pytest.mark.parametrize("partition_id", [-1, 3])
def test_partition_id_must_be_in_range(partition_id: int) -> None:
    """Reject partition IDs outside the configured range."""
    partitioner = _create_partitioner(_create_dataset())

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
    """Reject non-positive scalar and vector concentration values."""
    with pytest.raises(ValueError, match="strictly greater than zero"):
        DirichletPartitioner(
            num_partitions=3,
            partition_by="label",
            alpha=alpha,
        )


@pytest.mark.parametrize(
    "alpha",
    [
        pytest.param([0.5, 0.5], id="list"),
        pytest.param(np.array([0.5, 0.5]), id="array"),
    ],
)
def test_alpha_vector_length_must_match_num_partitions(alpha: Alpha) -> None:
    """Reject concentration vectors with the wrong number of entries."""
    with pytest.raises(ValueError, match="length"):
        DirichletPartitioner(
            num_partitions=3,
            partition_by="label",
            alpha=alpha,
        )


@pytest.mark.parametrize("num_partitions", [0, -1])
def test_num_partitions_must_be_positive_at_construction(
    num_partitions: int,
) -> None:
    """Reject non-positive partition counts without requiring a dataset."""
    with pytest.raises(ValueError, match="greater than zero"):
        DirichletPartitioner(
            num_partitions=num_partitions,
            partition_by="label",
            alpha=1.0,
        )


def test_num_partitions_cannot_exceed_rows_after_binding() -> None:
    """Reject a partition count that the bound dataset cannot support."""
    partitioner = _create_partitioner(
        _create_dataset(num_rows=3),
        num_partitions=4,
    )

    with pytest.raises(ValueError, match="number of samples"):
        partitioner.load_partition(0)


def test_num_partitions_triggers_bound_dataset_validation() -> None:
    """Retain dataset-dependent validation on metadata access."""
    partitioner = _create_partitioner(
        _create_dataset(num_rows=3),
        num_partitions=4,
        min_partition_size=1,
    )

    with pytest.raises(ValueError, match="smaller than the number of samples"):
        _ = partitioner.num_partitions


def test_partition_column_must_exist() -> None:
    """Reject a missing label column."""
    partitioner = DirichletPartitioner(
        num_partitions=2,
        partition_by="missing",
        alpha=1.0,
    )
    partitioner.dataset = Dataset.from_dict({"row_id": list(range(20))})

    with pytest.raises(ValueError, match="missing"):
        partitioner.load_partition(0)

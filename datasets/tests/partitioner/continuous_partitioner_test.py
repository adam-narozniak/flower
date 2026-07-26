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
"""Tests for ContinuousPartitioner."""

# Test factory mirrors the configurable public constructor.
# pylint: disable=too-many-arguments

import numpy as np
import pytest

from datasets import Dataset
from flwr_datasets.partitioner import ContinuousPartitioner


def _create_partitioner(
    *,
    num_partitions: int,
    strictness: float,
    num_rows: int,
    scores: list[float] | None = None,
    partition_by: str = "score",
    shuffle: bool = True,
    seed: int | None = 42,
) -> ContinuousPartitioner:
    """Create a partitioner bound to deterministic, identifiable rows."""
    if scores is None:
        scores = np.linspace(0, 10, num_rows).tolist()
    dataset = Dataset.from_dict(
        {
            partition_by: scores,
            "row_id": list(range(num_rows)),
        }
    )
    partitioner = ContinuousPartitioner(
        num_partitions=num_partitions,
        partition_by=partition_by,
        strictness=strictness,
        shuffle=shuffle,
        seed=seed,
    )
    partitioner.dataset = dataset
    return partitioner


def _partition_row_ids(
    partitioner: ContinuousPartitioner,
) -> list[list[int]]:
    """Load every partition and return its row IDs."""
    return [
        list(partitioner.load_partition(partition_id)["row_id"])
        for partition_id in range(partitioner.num_partitions)
    ]


@pytest.mark.parametrize(
    ("num_partitions", "num_rows"),
    [(1, 5), (3, 8), (5, 50), (10, 10)],
)
def test_partitions_are_balanced_and_cover_rows_exactly_once(
    num_partitions: int, num_rows: int
) -> None:
    """Assign every row once and keep partition sizes within one row."""
    partitioner = _create_partitioner(
        num_partitions=num_partitions,
        strictness=0.5,
        num_rows=num_rows,
    )

    partition_row_ids = _partition_row_ids(partitioner)
    assigned_rows = [row_id for rows in partition_row_ids for row_id in rows]
    sizes = [len(rows) for rows in partition_row_ids]

    assert sorted(assigned_rows) == list(range(num_rows))
    assert max(sizes) - min(sizes) <= 1


def test_fixed_seed_reproduces_loaded_partitions() -> None:
    """Return identical row sequences for independently seeded partitioners."""
    first = _create_partitioner(
        num_partitions=4,
        strictness=0.7,
        num_rows=40,
        seed=123,
    )
    second = _create_partitioner(
        num_partitions=4,
        strictness=0.7,
        num_rows=40,
        seed=123,
    )

    assert _partition_row_ids(first) == _partition_row_ids(second)


def test_zero_strictness_uses_seeded_random_assignment() -> None:
    """Let the seed affect IID row assignment at zero strictness."""
    first = _create_partitioner(
        num_partitions=4,
        strictness=0.0,
        num_rows=100,
        shuffle=False,
        seed=1,
    )
    replay = _create_partitioner(
        num_partitions=4,
        strictness=0.0,
        num_rows=100,
        shuffle=False,
        seed=1,
    )
    different_seed = _create_partitioner(
        num_partitions=4,
        strictness=0.0,
        num_rows=100,
        shuffle=False,
        seed=2,
    )

    first_row_ids = _partition_row_ids(first)

    assert _partition_row_ids(replay) == first_row_ids
    assert _partition_row_ids(different_seed) != first_row_ids


def test_zero_strictness_is_independent_of_property_values() -> None:
    """Make IID assignments independent of finite property values."""

    def row_ids(scores: list[float]) -> list[list[int]]:
        partitioner = _create_partitioner(
            num_partitions=4,
            strictness=0.0,
            num_rows=len(scores),
            scores=scores,
            shuffle=False,
            seed=42,
        )
        return _partition_row_ids(partitioner)

    expected = row_ids([float(index) for index in range(20)])

    assert row_ids([1.0] * 20) == expected
    assert row_ids([3.14] * 20) == expected
    assert row_ids([3e38] * 20) == expected


def test_strictness_increases_property_partition_association() -> None:
    """Make a high strictness reflect the property more strongly than a low one."""

    def association(strictness: float) -> float:
        num_rows = 400
        scores = (
            np.random.default_rng(2026).permutation(num_rows).astype(float).tolist()
        )
        partitioner = _create_partitioner(
            num_partitions=4,
            strictness=strictness,
            num_rows=num_rows,
            scores=scores,
            shuffle=False,
            seed=42,
        )
        row_to_partition = np.empty(num_rows, dtype=np.int64)
        for partition_id, row_ids in enumerate(_partition_row_ids(partitioner)):
            row_to_partition[row_ids] = partition_id
        score_ranks = np.argsort(np.argsort(scores))
        return float(np.corrcoef(score_ranks, row_to_partition)[0, 1])

    low_association = association(0.1)
    high_association = association(0.9)

    assert high_association > low_association + 0.5


def test_max_strictness_orders_values_across_partitions() -> None:
    """Order rows by the continuous property when noise and shuffling are disabled."""
    partitioner = _create_partitioner(
        num_partitions=3,
        strictness=1.0,
        num_rows=30,
        shuffle=False,
    )

    partition_values = [
        list(partitioner.load_partition(partition_id)["score"])
        for partition_id in range(partitioner.num_partitions)
    ]
    values = [value for partition in partition_values for value in partition]

    assert values == sorted(values)
    assert all(partition == sorted(partition) for partition in partition_values)


def test_num_partitions_is_public() -> None:
    """Expose the configured number of partitions."""
    partitioner = _create_partitioner(
        num_partitions=3,
        strictness=0.5,
        num_rows=30,
    )

    assert partitioner.num_partitions == 3


@pytest.mark.parametrize("num_partitions", [0, -1])
def test_num_partitions_must_be_positive(num_partitions: int) -> None:
    """Reject non-positive partition counts."""
    with pytest.raises(ValueError, match="greater than 0"):
        _create_partitioner(
            num_partitions=num_partitions,
            strictness=0.5,
            num_rows=10,
        )


@pytest.mark.parametrize("strictness", [-0.1, 1.1])
def test_strictness_must_be_between_zero_and_one(strictness: float) -> None:
    """Reject strictness outside the closed unit interval."""
    with pytest.raises(ValueError, match="between 0 and 1"):
        _create_partitioner(
            num_partitions=3,
            strictness=strictness,
            num_rows=10,
        )


def test_partition_column_must_exist() -> None:
    """Reject a missing continuous-property column."""
    dataset = Dataset.from_dict({"row_id": list(range(10))})
    partitioner = ContinuousPartitioner(
        num_partitions=3,
        partition_by="missing",
        strictness=0.5,
    )
    partitioner.dataset = dataset

    with pytest.raises(ValueError, match="missing"):
        partitioner.load_partition(0)


@pytest.mark.parametrize(
    "invalid_value", [None, float("nan"), float("inf"), float("-inf")]
)
@pytest.mark.parametrize("strictness", [0.0, 0.5])
def test_partition_column_values_must_be_finite(
    invalid_value: float | None, strictness: float
) -> None:
    """Reject missing and infinite continuous-property values."""
    partitioner = _create_partitioner(
        num_partitions=2,
        strictness=strictness,
        num_rows=4,
        scores=[1.0, invalid_value, 3.0, 4.0],  # type: ignore[list-item]
    )

    with pytest.raises(ValueError, match="non-finite"):
        partitioner.load_partition(0)


@pytest.mark.parametrize(
    ("value", "strictness", "num_rows"),
    [(3.14, 1.0, 10), (1e20, 0.5, 100)],
)
def test_positive_strictness_requires_nonconstant_values(
    value: float, strictness: float, num_rows: int
) -> None:
    """Reject ordinary and very large constant property values."""
    partitioner = _create_partitioner(
        num_partitions=4,
        strictness=strictness,
        num_rows=num_rows,
        scores=[value] * num_rows,
    )

    with pytest.raises(ValueError, match="near-zero std"):
        partitioner.load_partition(0)


def test_num_partitions_cannot_exceed_rows() -> None:
    """Reject configurations that would create empty partitions."""
    partitioner = _create_partitioner(
        num_partitions=4,
        strictness=0.5,
        num_rows=3,
    )

    with pytest.raises(ValueError, match="less than or equal"):
        partitioner.load_partition(0)


@pytest.mark.parametrize("partition_id", [-1, 2])
def test_partition_id_must_be_in_range(partition_id: int) -> None:
    """Reject partition IDs outside the configured range."""
    partitioner = _create_partitioner(
        num_partitions=2,
        strictness=0.5,
        num_rows=10,
    )

    with pytest.raises(KeyError):
        partitioner.load_partition(partition_id)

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
"""Tests for ShardPartitioner."""

# Test factory mirrors the configurable public constructor.
# pylint: disable=too-many-arguments

import pytest

from datasets import Dataset
from flwr_datasets.partitioner import ShardPartitioner


def _create_dataset(
    *,
    num_rows: int = 113,
    num_labels: int = 3,
) -> Dataset:
    """Create deterministic, identifiable rows with interleaved labels."""
    return Dataset.from_dict(
        {
            "label": [row_id % num_labels for row_id in range(num_rows)],
            "row_id": list(range(num_rows)),
        }
    )


def _create_partitioner(
    dataset: Dataset,
    *,
    num_partitions: int = 3,
    num_shards_per_partition: int | None,
    shard_size: int | None,
    keep_incomplete_shard: bool = False,
    shuffle: bool = False,
    seed: int | None = 42,
) -> ShardPartitioner:
    """Create a partitioner bound to a dataset."""
    partitioner = ShardPartitioner(
        num_partitions=num_partitions,
        partition_by="label",
        num_shards_per_partition=num_shards_per_partition,
        shard_size=shard_size,
        keep_incomplete_shard=keep_incomplete_shard,
        shuffle=shuffle,
        seed=seed,
    )
    partitioner.dataset = dataset
    return partitioner


def _partition_row_ids(
    partitioner: ShardPartitioner,
) -> list[list[int]]:
    """Load every partition and return its row IDs."""
    return [
        list(partitioner.load_partition(partition_id)["row_id"])
        for partition_id in range(partitioner.num_partitions)
    ]


@pytest.mark.parametrize(
    (
        "num_shards_per_partition",
        "shard_size",
        "keep_incomplete_shard",
        "expected_sizes",
        "assigned_rows",
    ),
    [
        pytest.param(3, 10, False, [30, 30, 30], 90, id="fixed-shards-and-size"),
        pytest.param(None, 10, False, [30, 40, 40], 110, id="drop-incomplete"),
        pytest.param(None, 10, True, [33, 40, 40], 113, id="keep-incomplete"),
        pytest.param(3, None, False, [36, 36, 36], 108, id="infer-size"),
    ],
)
def test_shard_policies_assign_unique_rows_with_expected_sizes(
    num_shards_per_partition: int | None,
    shard_size: int | None,
    keep_incomplete_shard: bool,
    expected_sizes: list[int],
    assigned_rows: int,
) -> None:
    """Honor each supported sizing policy without duplicating source rows."""
    dataset = _create_dataset()
    partitioner = _create_partitioner(
        dataset,
        num_shards_per_partition=num_shards_per_partition,
        shard_size=shard_size,
        keep_incomplete_shard=keep_incomplete_shard,
    )

    partition_row_ids = _partition_row_ids(partitioner)
    row_ids = [row_id for rows in partition_row_ids for row_id in rows]

    assert partitioner.num_partitions == 3
    assert sorted(len(rows) for rows in partition_row_ids) == expected_sizes
    assert len(row_ids) == assigned_rows
    assert len(set(row_ids)) == assigned_rows
    if assigned_rows == dataset.num_rows:
        assert set(row_ids) == set(range(dataset.num_rows))
    else:
        assert set(row_ids) < set(range(dataset.num_rows))


def test_partitions_are_built_from_label_homogeneous_shards() -> None:
    """Assign two complete, label-homogeneous shards to each partition."""
    dataset = _create_dataset(num_rows=30, num_labels=6)
    partitioner = _create_partitioner(
        dataset,
        num_shards_per_partition=2,
        shard_size=5,
    )

    partitions = [
        partitioner.load_partition(partition_id)
        for partition_id in range(partitioner.num_partitions)
    ]
    assigned_row_ids = [
        row_id for partition in partitions for row_id in partition["row_id"]
    ]

    for partition in partitions:
        labels = list(partition["label"])
        shards = [labels[:5], labels[5:]]
        assert len(labels) == 10
        assert all(len(set(shard)) == 1 for shard in shards)
        assert shards[0][0] != shards[1][0]
    assert sorted(assigned_row_ids) == list(range(dataset.num_rows))


def test_seed_reproduces_and_changes_shard_assignment() -> None:
    """Reproduce one shard assignment while allowing another seed to change it."""
    dataset = _create_dataset()
    first = _create_partitioner(
        dataset,
        num_shards_per_partition=3,
        shard_size=10,
        seed=1,
    )
    replay = _create_partitioner(
        dataset,
        num_shards_per_partition=3,
        shard_size=10,
        seed=1,
    )
    different_seed = _create_partitioner(
        dataset,
        num_shards_per_partition=3,
        shard_size=10,
        seed=2,
    )

    first_row_ids = _partition_row_ids(first)

    assert _partition_row_ids(replay) == first_row_ids
    assert _partition_row_ids(different_seed) != first_row_ids


def test_load_first_and_num_partitions_first_are_equivalent() -> None:
    """Keep sorting and seeded preparation independent of the first operation."""
    dataset = _create_dataset()
    load_first = _create_partitioner(
        dataset,
        num_shards_per_partition=3,
        shard_size=10,
        seed=123,
    )
    metadata_first = _create_partitioner(
        dataset,
        num_shards_per_partition=3,
        shard_size=10,
        seed=123,
    )

    _ = load_first.load_partition(0)
    assert metadata_first.num_partitions == 3

    assert list(load_first.dataset["label"]) == sorted(dataset["label"])
    assert list(metadata_first.dataset["label"]) == sorted(dataset["label"])
    assert _partition_row_ids(load_first) == _partition_row_ids(metadata_first)


@pytest.mark.parametrize("partition_id", [-1, 3])
def test_partition_id_must_be_in_range(partition_id: int) -> None:
    """Reject partition IDs outside the configured range."""
    partitioner = _create_partitioner(
        _create_dataset(),
        num_shards_per_partition=3,
        shard_size=10,
    )

    with pytest.raises(KeyError):
        partitioner.load_partition(partition_id)


@pytest.mark.parametrize(
    ("num_partitions", "num_shards_per_partition", "shard_size", "parameter"),
    [
        pytest.param(0, 1, 1, "num_partitions", id="num-partitions"),
        pytest.param(3, 0, 1, "num_shards_per_partition", id="num-shards"),
        pytest.param(3, 1, 0, "shard_size", id="shard-size"),
    ],
)
def test_size_parameters_must_be_positive(
    num_partitions: int,
    num_shards_per_partition: int,
    shard_size: int,
    parameter: str,
) -> None:
    """Reject non-positive constructor size parameters."""
    with pytest.raises(ValueError, match=parameter):
        ShardPartitioner(
            num_partitions=num_partitions,
            partition_by="label",
            num_shards_per_partition=num_shards_per_partition,
            shard_size=shard_size,
        )


def test_explicit_shards_must_fit_dataset() -> None:
    """Reject fixed shard counts and sizes requiring more rows than available."""
    partitioner = _create_partitioner(
        _create_dataset(num_rows=10),
        num_shards_per_partition=2,
        shard_size=10,
    )

    with pytest.raises(ValueError, match="implied minimum dataset"):
        partitioner.load_partition(0)


def test_shard_size_must_allow_nonempty_partitions() -> None:
    """Reject a shard size producing fewer usable shards than partitions."""
    partitioner = _create_partitioner(
        _create_dataset(num_rows=20),
        num_shards_per_partition=None,
        shard_size=10,
    )

    with pytest.raises(ValueError, match="empty partitions"):
        partitioner.load_partition(0)


def test_shard_size_is_required_without_fixed_shard_count() -> None:
    """Require at least one way to determine the shard layout."""
    partitioner = _create_partitioner(
        _create_dataset(num_rows=30),
        num_shards_per_partition=None,
        shard_size=None,
    )

    with pytest.raises(ValueError, match="shard_size needs to be specified"):
        partitioner.load_partition(0)


def test_num_partitions_cannot_exceed_rows() -> None:
    """Reject configurations with more partitions than source rows."""
    partitioner = _create_partitioner(
        _create_dataset(num_rows=2, num_labels=2),
        num_partitions=3,
        num_shards_per_partition=1,
        shard_size=1,
    )

    with pytest.raises(ValueError, match="number of samples"):
        partitioner.load_partition(0)


def test_partition_column_must_exist() -> None:
    """Reject a missing label column."""
    partitioner = ShardPartitioner(
        num_partitions=3,
        partition_by="missing",
        num_shards_per_partition=1,
        shard_size=10,
    )
    partitioner.dataset = Dataset.from_dict({"row_id": list(range(30))})

    with pytest.raises(ValueError, match="missing"):
        partitioner.load_partition(0)

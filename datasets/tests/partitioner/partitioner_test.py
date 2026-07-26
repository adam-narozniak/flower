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
"""Tests for the Partitioner dataset lifecycle."""

import pytest

from datasets import Dataset, DatasetDict
from flwr_datasets.partitioner import Partitioner


class _DummyPartitioner(Partitioner):
    """Minimal concrete partitioner used to test the base-class contract."""

    def load_partition(self, partition_id: int) -> Dataset:
        """Return the assigned dataset."""
        del partition_id
        return self.dataset

    @property
    def num_partitions(self) -> int:
        """Return the single partition exposed by this test double."""
        return 1


def _dataset() -> Dataset:
    """Create a small in-memory dataset."""
    return Dataset.from_dict({"feature": [0, 1, 2]})


def test_dataset_is_initially_unassigned() -> None:
    """Report that no dataset has been assigned after construction."""
    partitioner = _DummyPartitioner()

    assert not partitioner.is_dataset_assigned()


def test_dataset_getter_requires_assignment() -> None:
    """Reject reading the dataset before it has been assigned."""
    partitioner = _DummyPartitioner()

    with pytest.raises(AttributeError, match="should be set before using it"):
        _ = partitioner.dataset


def test_dataset_can_be_assigned_once() -> None:
    """Expose the exact Dataset object after one assignment."""
    dataset = _dataset()
    partitioner = _DummyPartitioner()

    partitioner.dataset = dataset

    assert partitioner.is_dataset_assigned()
    assert partitioner.dataset is dataset


def test_dataset_cannot_be_reassigned() -> None:
    """Reject a second assignment and keep the stored dataset."""
    dataset = _dataset()
    replacement = Dataset.from_dict({"feature": [3, 4]})
    partitioner = _DummyPartitioner()
    partitioner.dataset = dataset

    with pytest.raises(ValueError, match="assigned only once"):
        partitioner.dataset = replacement

    assert partitioner.dataset is dataset


def test_dataset_rejects_dataset_dict() -> None:
    """Reject DatasetDict because a partitioner binds to one Dataset split."""
    partitioner = _DummyPartitioner()
    dataset_dict = DatasetDict({"train": _dataset()})

    with pytest.raises(TypeError, match="should be of type `datasets.Dataset`"):
        partitioner.dataset = dataset_dict

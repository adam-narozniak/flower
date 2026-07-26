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
"""Shared helpers for vertical partitioner tests."""

from datasets import Dataset
from flwr_datasets.partitioner import Partitioner


def create_vertical_dataset(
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


def load_partitions(partitioner: Partitioner) -> list[Dataset]:
    """Load every partition through the public API."""
    return [
        partitioner.load_partition(partition_id)
        for partition_id in range(partitioner.num_partitions)
    ]


def assert_values_preserved(dataset: Dataset, partitions: list[Dataset]) -> None:
    """Assert each selected column retains every source row and value."""
    for partition in partitions:
        if partition.column_names:
            assert partition.num_rows == dataset.num_rows
        else:
            assert partition.num_rows == 0
        for column_name in partition.column_names:
            assert list(partition[column_name]) == list(dataset[column_name])

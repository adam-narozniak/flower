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
"""Behavioral tests for Merger."""

import pytest

from datasets import Dataset, DatasetDict
from flwr_datasets.preprocessor import Merger


@pytest.fixture(name="source_dataset")
def source_dataset_fixture() -> DatasetDict:
    """Create splits whose rows and origins remain identifiable after merging."""
    return DatasetDict(
        {
            "train": Dataset.from_dict(
                {
                    "row_id": [0, 1, 2],
                    "origin": ["train", "train", "train"],
                }
            ),
            "valid": Dataset.from_dict(
                {
                    "row_id": [100, 101],
                    "origin": ["valid", "valid"],
                }
            ),
            "test": Dataset.from_dict(
                {
                    "row_id": [200],
                    "origin": ["test"],
                }
            ),
            "unused": Dataset.from_dict(
                {
                    "row_id": [300],
                    "origin": ["unused"],
                }
            ),
        }
    )


def _rows(dataset: DatasetDict, split: str) -> list[tuple[int, str]]:
    """Return row identifiers and origins for one result split."""
    return list(
        zip(
            dataset[split]["row_id"],
            dataset[split]["origin"],
            strict=True,
        )
    )


def test_merges_exact_rows_in_configured_order(
    source_dataset: DatasetDict,
) -> None:
    """Preserve tuple order, rename singleton inputs, and omit unused splits."""
    merger = Merger(
        {
            "combined": ("valid", "train"),
            "held_out": ("test",),
        }
    )

    result = merger(source_dataset)

    assert set(result) == {"combined", "held_out"}
    assert _rows(result, "combined") == [
        (100, "valid"),
        (101, "valid"),
        (0, "train"),
        (1, "train"),
        (2, "train"),
    ]
    assert _rows(result, "held_out") == [(200, "test")]


def test_rejects_missing_source_split(source_dataset: DatasetDict) -> None:
    """Name the unavailable source split at the public error boundary."""
    merger = Merger({"combined": ("train", "missing")})

    with pytest.raises(ValueError, match="'missing' is not present"):
        merger(source_dataset)


def test_reused_source_warns_and_remains_available_to_each_output(
    source_dataset: DatasetDict,
) -> None:
    """Warn about intentional duplication without suppressing either result."""
    with pytest.warns(UserWarning, match="used 'train'"):
        merger = Merger(
            {
                "train_valid": ("train", "valid"),
                "train_test": ("train", "test"),
            }
        )

    result = merger(source_dataset)

    assert _rows(result, "train_valid") == [
        (0, "train"),
        (1, "train"),
        (2, "train"),
        (100, "valid"),
        (101, "valid"),
    ]
    assert _rows(result, "train_test") == [
        (0, "train"),
        (1, "train"),
        (2, "train"),
        (200, "test"),
    ]

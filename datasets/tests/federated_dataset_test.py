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
"""Federated Dataset tests."""
# pylint: disable=W0212, C0103, C0206


import unittest
from unittest.mock import Mock, patch

import numpy as np
import pytest
from parameterized import parameterized, parameterized_class

import datasets
from datasets import Dataset, DatasetDict, concatenate_datasets
from flwr_datasets.federated_dataset import FederatedDataset
from flwr_datasets.partitioner import (
    IidPartitioner,
    NaturalIdPartitioner,
    Partitioner,
    ShardPartitioner,
)
from flwr_datasets.preprocessor.divider import Divider
from tests.mock_utils import (
    _load_mocked_dataset,
    _load_mocked_dataset_dict_by_partial_download,
)

mocked_by_partial_download_datasets = [
    "flwrlabs/pacs",
    "flwrlabs/cinic10",
    "flwrlabs/caltech101",
    "flwrlabs/office-home",
    "flwrlabs/fed-isic2019",
]

natural_id_datasets = [
    "flwrlabs/femnist",
]

mocked_natural_id_datasets = [
    "flwrlabs/ucf101",
    "flwrlabs/ambient-acoustic-context",
]

_LOCAL_SCHEMA_CASES = [
    ("image_and_class_labels", "cifar100", "", 100),
    ("image_and_label", "svhn", "cropped_digits", 10),
    ("text_and_nullable_values", "sentiment140", "", 30),
    ("nested_audio_and_class_label", "speech_commands", "v0.01", 10),
]


_EXTERNAL_DATASET_CASES: list[tuple[str, str | None, str]] = [
    # Downloaded image datasets
    ("mnist", "test", ""),
    ("cifar10", "test", ""),
    ("fashion_mnist", "test", ""),
    ("sasha/dog-food", "test", ""),
    ("zh-plus/tiny-imagenet", "valid", ""),
    ("Mike0307/MNIST-M", "test", ""),
    ("flwrlabs/usps", "test", ""),
    # Downloaded tabular datasets
    ("scikit-learn/adult-census-income", None, ""),
    ("jlh/uci-mushrooms", None, ""),
    ("scikit-learn/iris", None, ""),
    # Partially downloaded image datasets
    ("flwrlabs/pacs", None, ""),
    ("flwrlabs/cinic10", "test", ""),
    ("flwrlabs/caltech101", None, ""),
    ("flwrlabs/office-home", None, ""),
    ("flwrlabs/fed-isic2019", "test", ""),
]


def _create_artificial_dataset_dict() -> DatasetDict:
    """Create a small two-split dataset with identifiable rows."""
    train = Dataset.from_dict(
        {
            "id": list(range(10)),
            "source": ["train"] * 10,
        }
    )
    test = Dataset.from_dict(
        {
            "id": list(range(100, 105)),
            "source": ["test"] * 5,
        }
    )
    return DatasetDict({"train": train, "test": test})


class FederatedDatasetLocalContractTest(unittest.TestCase):
    """Test FederatedDataset behavior with a small in-memory dataset."""

    def setUp(self) -> None:
        """Patch dataset loading with a fresh fixture for every test."""
        self.dataset = _create_artificial_dataset_dict()
        self.mock_load_dataset: Mock = self.enterContext(
            patch("flwr_datasets.federated_dataset.datasets.load_dataset")
        )
        self.mock_load_dataset.return_value = self.dataset

    def test_integer_partitioner_partitions_rows_exactly_once(self) -> None:
        """Bind the integer shorthand and return every row exactly once."""
        fds = FederatedDataset(
            dataset="does-not-matter",
            partitioners={"train": 3},
            shuffle=False,
        )

        partitions = [fds.load_partition(partition_id) for partition_id in range(3)]
        assigned_ids = [
            row_id for partition in partitions for row_id in list(partition["id"])
        ]
        partitioner = fds.partitioners["train"]

        self.assertIsInstance(partitioner, IidPartitioner)
        self.assertEqual(partitioner.num_partitions, 3)
        self.assertEqual(sorted(len(partition) for partition in partitions), [3, 3, 4])
        self.assertEqual(sorted(assigned_ids), list(self.dataset["train"]["id"]))

    @parameterized.expand(  # type: ignore
        _LOCAL_SCHEMA_CASES,
    )
    def test_partition_preserves_hugging_face_schema(
        self,
        _: str,
        dataset_name: str,
        subset: str,
        num_rows: int,
    ) -> None:
        """Preserve encoded and nested Hugging Face features in a partition."""
        dataset = _load_mocked_dataset(
            dataset_name=dataset_name,
            num_rows=[num_rows],
            split_names=["train"],
            subset=subset,
        )
        self.mock_load_dataset.return_value = dataset
        fds = FederatedDataset(
            dataset=dataset_name,
            subset=subset or None,
            partitioners={"train": 2},
            shuffle=False,
        )

        partition = fds.load_partition(0)

        self.assertGreater(len(partition), 0)
        self.assertEqual(partition.column_names, dataset["train"].column_names)
        self.assertEqual(partition.features, dataset["train"].features)

    def test_load_split_returns_requested_content(self) -> None:
        """Return the requested split without substituting another split."""
        fds = FederatedDataset(
            dataset="does-not-matter",
            partitioners={"train": 2},
            shuffle=False,
        )

        loaded_test = fds.load_split("test")

        self.assertEqual(list(loaded_test["id"]), list(self.dataset["test"]["id"]))

    def test_routes_each_split_to_its_partitioner(self) -> None:
        """Use the partitioner associated with the requested split."""
        fds = FederatedDataset(
            dataset="does-not-matter",
            partitioners={"train": 2, "test": 2},
            shuffle=False,
        )

        train_partition = fds.load_partition(0, "train")
        test_partition = fds.load_partition(0, "test")

        self.assertEqual(set(train_partition["source"]), {"train"})
        self.assertEqual(set(test_partition["source"]), {"test"})

    def test_omitted_split_matches_explicit_split(self) -> None:
        """Infer the split when exactly one partitioner is configured."""
        fds = FederatedDataset(
            dataset="does-not-matter",
            partitioners={"train": 2},
            shuffle=False,
        )

        inferred = fds.load_partition(0)
        explicit = fds.load_partition(0, "train")

        self.assertEqual(inferred.to_dict(), explicit.to_dict())

    def test_mapping_preprocessor_is_applied_before_partitioning(self) -> None:
        """Expose and partition the split created by the mapping shorthand."""
        fds = FederatedDataset(
            dataset="does-not-matter",
            partitioners={"full": 3},
            preprocessor={"full": ("train", "test")},
            shuffle=False,
        )

        full = fds.load_split("full")
        partitions = [
            fds.load_partition(partition_id, "full") for partition_id in range(3)
        ]
        assigned_ids = [
            row_id for partition in partitions for row_id in list(partition["id"])
        ]

        self.assertEqual(
            list(full["id"]),
            list(self.dataset["train"]["id"]) + list(self.dataset["test"]["id"]),
        )
        self.assertEqual(sorted(assigned_ids), sorted(full["id"]))

    def test_callable_preprocessor_result_is_exposed(self) -> None:
        """Expose the DatasetDict returned by a callable preprocessor."""

        def select_evaluation_rows(dataset: DatasetDict) -> DatasetDict:
            return DatasetDict({"evaluation": dataset["test"].select([1, 3])})

        fds = FederatedDataset(
            dataset="does-not-matter",
            partitioners={"evaluation": 2},
            preprocessor=select_evaluation_rows,
            shuffle=False,
        )

        evaluation = fds.load_split("evaluation")

        self.assertEqual(list(evaluation["id"]), [101, 103])

    def test_loading_is_lazy_and_forwards_dataset_arguments_once(self) -> None:
        """Load lazily, forward arguments exactly, and reuse the prepared dataset."""
        fds = FederatedDataset(
            dataset="repo/name",
            subset="variant",
            partitioners={"train": 2},
            shuffle=False,
            num_proc=2,
        )
        self.mock_load_dataset.assert_not_called()

        _ = fds.load_split("train")
        _ = fds.load_split("test")

        self.mock_load_dataset.assert_called_once_with(
            path="repo/name",
            name="variant",
            num_proc=2,
        )


@parameterized_class(
    ("dataset_name", "test_split", "subset"),
    _EXTERNAL_DATASET_CASES,
)
class ExternalDatasetCompatibilityTest(unittest.TestCase):
    """Test FDS behavior against live or partially downloaded datasets.

    Partial downloads reduce the size of selected large external datasets.
    """

    pytestmark = pytest.mark.external
    dataset_name = ""
    test_split: str | None = ""
    subset = ""

    def setUp(self) -> None:
        """Download and patch subsets of selected large external datasets."""
        if self.dataset_name in mocked_by_partial_download_datasets:
            split_names = ["train"]
            skip_take_lists = [[(0, 30), (1000, 30), (2000, 40)]]
            # If the dataset has split test update the mocking to include it
            if self.test_split is not None:
                split_names.append(self.test_split)
                skip_take_lists.append([(0, 30), (100, 30), (200, 40)])
            mock_return_value = _load_mocked_dataset_dict_by_partial_download(
                dataset_name=self.dataset_name,
                split_names=split_names,
                skip_take_lists=skip_take_lists,
                subset_name=None if self.subset == "" else self.subset,
            )
            self.mock_load_dataset: Mock = self.enterContext(
                patch("flwr_datasets.federated_dataset.datasets.load_dataset")
            )
            self.mock_load_dataset.return_value = mock_return_value

    @parameterized.expand(  # type: ignore
        [
            (
                "10",
                10,
            ),
            (
                "100",
                100,
            ),
        ]
    )
    def test_load_partition_size(self, _: str, train_num_partitions: int) -> None:
        """Test if the partition size is correct based on the number of partitions."""
        dataset_fds = FederatedDataset(
            dataset=self.dataset_name, partitioners={"train": train_num_partitions}
        )
        # Compute the actual partition sizes
        partition_sizes = []
        for node_id in range(train_num_partitions):
            partition_sizes.append(len(dataset_fds.load_partition(node_id, "train")))

        #  Create the expected sizes of partitions
        dataset = datasets.load_dataset(self.dataset_name)
        full_train_length = len(dataset["train"])
        expected_sizes = []
        default_partition_size = full_train_length // train_num_partitions
        mod = full_train_length % train_num_partitions
        for i in range(train_num_partitions):
            expected_sizes.append(default_partition_size + (1 if i < mod else 0))
        self.assertEqual(partition_sizes, expected_sizes)

    def test_load_split(self) -> None:
        """Test if the load_split works with the correct split name."""
        if self.test_split is None:
            return
        dataset_fds = FederatedDataset(
            dataset=self.dataset_name, partitioners={"train": 100}
        )
        dataset_fds_test = dataset_fds.load_split(self.test_split)
        dataset_test = datasets.load_dataset(self.dataset_name)[self.test_split]
        self.assertEqual(len(dataset_fds_test), len(dataset_test))

    def test_multiple_partitioners(self) -> None:
        """Test if the dataset works when multiple partitioners are specified."""
        if self.test_split is None:
            return
        num_train_partitions = 100
        num_test_partitions = 100
        dataset_fds = FederatedDataset(
            dataset=self.dataset_name,
            partitioners={
                "train": num_train_partitions,
                self.test_split: num_test_partitions,
            },
        )
        dataset_test_partition0 = dataset_fds.load_partition(0, self.test_split)

        dataset = datasets.load_dataset(self.dataset_name)
        expected_len = len(dataset[self.test_split]) // num_test_partitions
        mod = len(dataset[self.test_split]) % num_test_partitions
        expected_len += 1 if 0 < mod else 0
        self.assertEqual(len(dataset_test_partition0), expected_len)

    def test_no_need_for_split_keyword_if_one_partitioner(self) -> None:
        """Test if partitions got with and without split args are the same."""
        fds = FederatedDataset(dataset=self.dataset_name, partitioners={"train": 10})
        partition_loaded_with_no_split_arg = fds.load_partition(0)
        partition_loaded_with_verbose_split_arg = fds.load_partition(0, "train")
        self.assertTrue(
            datasets_are_equal(
                partition_loaded_with_no_split_arg,
                partition_loaded_with_verbose_split_arg,
            )
        )

    def test_resplit_dataset_into_one(self) -> None:
        """Test resplit into a single dataset."""
        if self.test_split is None:
            return
        dataset = datasets.load_dataset(self.dataset_name)
        dataset_length = sum(len(ds) for ds in dataset.values())
        fds = FederatedDataset(
            dataset=self.dataset_name,
            partitioners={"train": 100},
            preprocessor={"full": ("train", self.test_split)},
        )
        full = fds.load_split("full")
        self.assertEqual(dataset_length, len(full))

    # pylint: disable=protected-access
    def test_resplit_dataset_to_change_names(self) -> None:
        """Test preprocessor to change the names of the partitions."""
        if self.test_split is None:
            return
        fds = FederatedDataset(
            dataset=self.dataset_name,
            partitioners={"new_train": 100},
            preprocessor={
                "new_train": ("train",),
                "new_" + self.test_split: (self.test_split,),
            },
        )
        _ = fds.load_partition(0, "new_train")
        assert fds._dataset is not None
        self.assertEqual(
            set(fds._dataset.keys()), {"new_train", "new_" + self.test_split}
        )

    def test_resplit_dataset_by_callable(self) -> None:
        """Test preprocessor to change the names of the partitions."""
        if self.test_split is None:
            return

        def resplit(dataset: DatasetDict) -> DatasetDict:
            return DatasetDict(
                {
                    "full": concatenate_datasets(
                        [dataset["train"], dataset[self.test_split]]
                    )
                }
            )

        fds = FederatedDataset(
            dataset=self.dataset_name, partitioners={"train": 100}, preprocessor=resplit
        )
        full = fds.load_split("full")
        dataset = datasets.load_dataset(self.dataset_name)
        dataset_length = sum(len(ds) for ds in dataset.values())
        self.assertEqual(len(full), dataset_length)

    def test_use_load_dataset_kwargs(self) -> None:
        """Test if the FederatedDataset works correctly with load_dataset_kwargs."""
        try:
            fds = FederatedDataset(
                dataset=self.dataset_name,
                shuffle=False,
                partitioners={"train": 10},
                num_proc=2,
            )
            _ = fds.load_partition(0)
        # Try to catch as broad as possible
        except Exception as e:  # pylint: disable=broad-except
            self.fail(
                f"Error when using load_dataset_kwargs: {e}. "
                f"This code should not raise any exceptions."
            )


class ShufflingResplittingOnArtificialDatasetTest(unittest.TestCase):
    """Test shuffling and resplitting using small artificial dataset.

    The purpose of this class is to ensure the order of samples remains as expected.

    The load_dataset method is mocked and the artificial dataset is returned.
    """

    def _dummy_setup(self, train_rows: int = 10, test_rows: int = 5) -> DatasetDict:
        """Create a dummy DatasetDict with train, test splits."""
        data_train = {
            "features": list(range(train_rows)),
            "labels": list(range(100, 100 + train_rows)),
        }
        data_test = {
            "features": [200] + [201] * (test_rows - 1),
            "labels": [202] + [203] * (test_rows - 1),
        }
        train_dataset = Dataset.from_dict(data_train)
        test_dataset = Dataset.from_dict(data_test)
        return DatasetDict({"train": train_dataset, "test": test_dataset})

    @patch("datasets.load_dataset")
    def test_shuffling_applied(self, mock_func: Mock) -> None:
        """Test if argument is used."""
        dummy_ds = self._dummy_setup()
        mock_func.return_value = dummy_ds

        expected_result = dummy_ds.shuffle(seed=42)["train"]["features"]
        fds = FederatedDataset(
            dataset="does-not-matter", partitioners={"train": 10}, shuffle=True, seed=42
        )
        train = fds.load_split("train")
        # This should be shuffled
        result = train["features"]

        self.assertEqual(expected_result, result)

    @patch("datasets.load_dataset")
    def test_shuffling_not_applied(self, mock_func: Mock) -> None:
        """Test if argument is not used."""
        dummy_ds = self._dummy_setup()
        mock_func.return_value = dummy_ds

        expected_result = dummy_ds["train"]["features"]
        fds = FederatedDataset(
            dataset="does-not-matter",
            partitioners={"train": 10},
            shuffle=False,
        )
        train = fds.load_split("train")
        # This should not be shuffled
        result = train["features"]

        self.assertEqual(expected_result, result)

    @patch("datasets.load_dataset")
    def test_shuffling_before_to_resplitting_applied(self, mock_func: Mock) -> None:
        """Check if the order is met and if the shuffling happens."""

        def resplit(dataset: DatasetDict) -> DatasetDict:
            #  "Move" the last sample from test to train
            return DatasetDict(
                {
                    "train": concatenate_datasets(
                        [dataset["train"], dataset["test"].select([0])]
                    ),
                    "test": dataset["test"].select(range(1, dataset["test"].num_rows)),
                }
            )

        dummy_ds = self._dummy_setup()
        mock_func.return_value = dummy_ds

        expected_result = concatenate_datasets(
            [dummy_ds["train"].shuffle(42), dummy_ds["test"].shuffle(42).select([0])]
        )["features"]
        fds = FederatedDataset(
            dataset="does-not-matter",
            partitioners={"train": 10},
            preprocessor=resplit,
            shuffle=True,
        )
        train = fds.load_split("train")
        # This should not be shuffled
        result = train["features"]

        self.assertEqual(expected_result, result)


class PartitionersSpecificationForFederatedDatasets(unittest.TestCase):
    """Test the specifications of partitioners for `FederatedDataset`."""

    dataset_name = "cifar10"
    test_split = "test"

    @patch("datasets.load_dataset")
    def test_reuses_binding_after_partitioner_replaces_working_dataset(
        self, mock_load_dataset: Mock
    ) -> None:
        """Allow repeated FDS calls after a partitioner transforms its dataset."""
        dataset = Dataset.from_dict({"label": [1, 0, 1, 0], "id": list(range(4))})
        mock_load_dataset.return_value = DatasetDict({"train": dataset})
        partitioner = ShardPartitioner(
            num_partitions=2,
            partition_by="label",
            num_shards_per_partition=1,
            shard_size=2,
            shuffle=False,
            seed=42,
        )
        fds = FederatedDataset(
            dataset="does-not-matter",
            partitioners={"train": partitioner},
            shuffle=False,
        )

        first_load = fds.load_partition(0)
        second_load = fds.load_partition(0)
        fds.partitioners["train"] = IidPartitioner(num_partitions=2)
        _ = fds.load_partition(0)
        fds.partitioners["train"] = partitioner
        restored_load = fds.load_partition(0)

        self.assertEqual(first_load["id"], second_load["id"])
        self.assertEqual(first_load["id"], restored_load["id"])

    @patch("datasets.load_dataset")
    def test_binds_natural_id_partitioner(self, mock_load_dataset: Mock) -> None:
        """Bind a NaturalIdPartitioner to one FDS split."""
        dataset = Dataset.from_dict(
            {
                "natural_id": ["b", "a", "b"],
                "feature": [0, 1, 2],
            }
        )
        mock_load_dataset.return_value = DatasetDict({"train": dataset})
        partitioner = NaturalIdPartitioner(partition_by="natural_id")
        fds = FederatedDataset(
            dataset="does-not-matter",
            partitioners={"train": partitioner},
            shuffle=False,
        )

        partitions = [fds.load_partition(i) for i in range(2)]

        self.assertIs(partitioner.dataset, fds.load_split("train"))
        self.assertEqual(
            [set(partition["natural_id"]) for partition in partitions],
            [{"a"}, {"b"}],
        )

    def test_dict_of_partitioners_passes_partitioners(self) -> None:
        """Test if partitioners are passed directly (no recreation)."""
        num_train_partitions = 100
        num_test_partitions = 100
        partitioners: dict[str, Partitioner | int] = {
            "train": IidPartitioner(num_partitions=num_train_partitions),
            "test": IidPartitioner(num_partitions=num_test_partitions),
        }
        fds = FederatedDataset(
            dataset=self.dataset_name,
            partitioners=partitioners,
        )

        self.assertTrue(
            all(fds._partitioners[key] == partitioners[key] for key in partitioners)
        )

    def test_dict_str_int_produces_correct_partitioners(self) -> None:
        """Test if dict partitioners have the same keys."""
        num_train_partitions = 100
        num_test_partitions = 100
        fds = FederatedDataset(
            dataset=self.dataset_name,
            partitioners={
                "train": num_train_partitions,
                "test": num_test_partitions,
            },
        )
        self.assertTrue(
            len(fds._partitioners) == 2
            and "train" in fds._partitioners
            and "test" in fds._partitioners
        )

    def test_mixed_type_partitioners_passes_instantiated_partitioners(self) -> None:
        """Test if an instantiated partitioner is passed directly."""
        num_train_partitions = 100
        num_test_partitions = 100
        partitioners: dict[str, Partitioner | int] = {
            "train": IidPartitioner(num_partitions=num_train_partitions),
            "test": num_test_partitions,
        }
        fds = FederatedDataset(
            dataset=self.dataset_name,
            partitioners=partitioners,
        )
        self.assertIs(fds._partitioners["train"], partitioners["train"])

    def test_mixed_type_partitioners_creates_from_int(self) -> None:
        """Test if an IidPartitioner partitioner is created."""
        num_train_partitions = 100
        num_test_partitions = 100
        partitioners: dict[str, Partitioner | int] = {
            "train": IidPartitioner(num_partitions=num_train_partitions),
            "test": num_test_partitions,
        }
        fds = FederatedDataset(
            dataset=self.dataset_name,
            partitioners=partitioners,
        )
        self.assertTrue(
            isinstance(fds._partitioners["test"], IidPartitioner)
            and fds._partitioners["test"]._num_partitions == num_test_partitions
        )


@parameterized_class(
    ("dataset_name", "test_split", "subset", "partition_by"),
    [
        ("flwrlabs/femnist", "", "", "writer_id"),
        ("flwrlabs/ucf101", "test", None, "video_id"),
        ("flwrlabs/ambient-acoustic-context", "", None, "speaker_id"),
    ],
)
class NaturalIdPartitionerIntegrationTest(unittest.TestCase):
    """General FederatedDataset tests with NaturalIdPartitioner."""

    pytestmark = pytest.mark.external
    dataset_name = ""
    test_split = ""
    subset = ""
    partition_by = ""

    def setUp(self) -> None:
        """Download and patch subsets of selected Natural ID datasets."""
        if self.dataset_name in mocked_natural_id_datasets:
            mock_return_value = _load_mocked_dataset_dict_by_partial_download(
                dataset_name=self.dataset_name,
                split_names=["train"],
                skip_take_lists=[[(0, 30), (1000, 30), (2000, 40)]],
                subset_name=self.subset,
            )
            self.patcher = patch("datasets.load_dataset")
            self.mock_load_dataset = self.patcher.start()
            self.mock_load_dataset.return_value = mock_return_value

    def tearDown(self) -> None:
        """Clean up after the dataset mocking."""
        if self.dataset_name in mocked_natural_id_datasets:
            patch.stopall()

    def test_if_the_partitions_have_unique_values(self) -> None:
        """Test if each partition has a single unique id value."""
        fds = FederatedDataset(
            dataset=self.dataset_name,
            partitioners={
                "train": NaturalIdPartitioner(partition_by=self.partition_by)
            },
        )
        for partition_id in range(fds.partitioners["train"].num_partitions):
            partition = fds.load_partition(partition_id)
            unique_ids_in_partition = list(set(partition[self.partition_by]))
            self.assertEqual(len(unique_ids_in_partition), 1)

    def tests_if_the_columns_are_unchanged(self) -> None:
        """Test if the columns are unchanged after partitioning."""
        fds = FederatedDataset(
            dataset=self.dataset_name,
            partitioners={
                "train": NaturalIdPartitioner(partition_by=self.partition_by)
            },
        )
        dataset = fds.load_split("train")
        columns_in_dataset = set(dataset.column_names)

        for partition_id in range(fds.partitioners["train"].num_partitions):
            partition = fds.load_partition(partition_id)
            columns_in_partition = set(partition.column_names)
            self.assertEqual(columns_in_partition, columns_in_dataset)


class IncorrectUsageFederatedDatasets(unittest.TestCase):
    """Test incorrect usages in FederatedDatasets."""

    @patch("datasets.load_dataset")
    def test_rejects_partitioner_bound_to_another_dataset(
        self, mock_load_dataset: Mock
    ) -> None:
        """Reject a partitioner whose dataset differs from the FDS split."""
        old_dataset = Dataset.from_dict({"id": ["old-0", "old-1"]})
        new_dataset = Dataset.from_dict({"id": ["new-0", "new-1"]})
        mock_load_dataset.return_value = DatasetDict({"train": new_dataset})
        partitioner = IidPartitioner(num_partitions=2)
        partitioner.dataset = old_dataset
        fds = FederatedDataset(
            dataset="does-not-matter",
            partitioners={"train": partitioner},
            shuffle=False,
        )

        with self.assertRaisesRegex(
            ValueError, "already assigned to a different dataset"
        ):
            fds.load_partition(0)

    @patch("flwr_datasets.federated_dataset.datasets.load_dataset")
    def test_no_partitioner_for_split(self, mock_load_dataset: Mock) -> None:
        """Reject a present split that has no partitioner."""
        mock_load_dataset.return_value = _create_artificial_dataset_dict()
        dataset_fds = FederatedDataset(
            dataset="does-not-matter",
            partitioners={"train": 2},
            shuffle=False,
        )

        with pytest.raises(ValueError, match="does not have a partitioner"):
            dataset_fds.load_partition(0, "test")

    @patch("flwr_datasets.federated_dataset.datasets.load_dataset")
    def test_no_split_in_the_dataset(self, mock_load_dataset: Mock) -> None:
        """Reject a partitioner configured for an absent split."""
        mock_load_dataset.return_value = _create_artificial_dataset_dict()
        dataset_fds = FederatedDataset(
            dataset="does-not-matter",
            partitioners={"non-existent-split": 2},
            shuffle=False,
        )

        with pytest.raises(ValueError, match="is not present"):
            dataset_fds.load_partition(0, "non-existent-split")

    @patch("flwr_datasets.federated_dataset.datasets.load_dataset")
    def test_cannot_use_the_old_split_names(self, mock_load_dataset: Mock) -> None:
        """Reject an original split name after preprocessing replaces it."""
        mock_load_dataset.return_value = _create_artificial_dataset_dict()
        fds = FederatedDataset(
            dataset="does-not-matter",
            partitioners={"full": 2},
            preprocessor={"full": ("train", "test")},
            shuffle=False,
        )
        with self.assertRaisesRegex(ValueError, "is not present"):
            fds.load_partition(0, "train")

    @patch("flwr_datasets.federated_dataset.datasets.load_dataset")
    def test_use_load_dataset_kwargs(self, mock_load_dataset: Mock) -> None:
        """Test if the FederatedDataset raises with incorrect load_dataset_kwargs.

        The FederatedDataset should throw an error when the load_dataset_kwargs make the
        return type different from a DatasetDict.

        Use split which makes the load_dataset return a Dataset.
        """
        mock_load_dataset.return_value = _create_artificial_dataset_dict()["train"]
        fds = FederatedDataset(
            dataset="does-not-matter",
            shuffle=False,
            partitioners={"train": 2},
            split="train",
        )
        with self.assertRaisesRegex(ValueError, "return type is currently"):
            _ = fds.load_partition(0)
        mock_load_dataset.assert_called_once_with(
            path="does-not-matter",
            name=None,
            split="train",
        )

    def test_incorrect_two_partitioners(self) -> None:
        """Test if the method raises ValueError with incorrect partitioners."""
        partitioner = IidPartitioner(num_partitions=10)
        partitioners: dict[str, Partitioner | int] = {
            "train": partitioner,
            "test": partitioner,
        }
        first_split = "train"
        second_split = "test"
        with self.assertRaises(ValueError) as context:
            FederatedDataset(
                dataset="mnist",
                partitioners=partitioners,
            )
        self.assertIn(
            f"The same partitioner object is used for multiple splits: "
            f"('{first_split}', '{second_split}'). "
            "Each partitioner should be a separate object.",
            str(context.exception),
        )

    def test_incorrect_three_partitioners(self) -> None:
        """Test if the method raises ValueError with incorrect partitioners."""
        partitioner = IidPartitioner(num_partitions=10)
        partitioners: dict[str, int | Partitioner] = {
            "train1": partitioner,
            "train2": 10,
            "test": partitioner,
        }
        divider = Divider(
            divide_config={
                "train1": 0.5,
                "train2": 0.5,
            },
            divide_split="train",
        )

        with self.assertRaises(
            ValueError,
        ) as context:

            FederatedDataset(
                dataset="mnist", partitioners=partitioners, preprocessor=divider
            )

        self.assertIn(
            "The same partitioner object is used for multiple splits: "
            "('train1', 'test'). Each partitioner should be a separate object.",
            str(context.exception),
        )


# pylint: disable=too-many-return-statements
def datasets_are_equal(ds1: Dataset, ds2: Dataset) -> bool:
    """Check if two Datasets have the same values."""
    # Check if both datasets have the same length
    if len(ds1) != len(ds2):
        return False

    # Iterate over each row and check for equality
    for row1, row2 in zip(ds1, ds2, strict=False):
        # Ensure all keys are the same in both rows
        if set(row1.keys()) != set(row2.keys()):
            return False

        # Compare values for each key
        for key in row1:
            if key == "audio":
                # Special handling for 'audio' key
                # Check array and sampling_rate
                if not np.array_equal(row1[key]["array"], row2[key]["array"]):
                    return False
                if row1[key]["sampling_rate"] != row2[key]["sampling_rate"]:
                    return False

                # Check path if available (AudioDecoder raises TypeError)
                try:
                    if row1[key]["path"] != row2[key]["path"]:
                        return False
                except TypeError:
                    pass
            elif row1[key] != row2[key]:
                # Direct comparison for other keys
                return False

    return True


if __name__ == "__main__":
    unittest.main()

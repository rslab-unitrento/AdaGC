import csv
import logging
import os
import pathlib
import pickle
import shutil
import textwrap
import typing

import cv2
import lmdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from torch.nn import functional as F
from torch.utils import data
from torchgeo import datasets
from tqdm import tqdm

from ._bigearthnet import BigEarthNetTAR, BigEarthNetV2, BigEarthNetV2Raw

# data statistics and preprocessing functions
### band statistics: mean & std estimated from SSL4EO-S12 dataset
S1_MEAN = [-12.54847273, -20.19237134]
S1_STD = [5.25697717, 5.91150917]

# Channel First
S1_MEAN_CF = np.array(S1_MEAN, dtype=np.float32).reshape(-1, 1, 1)
S1_STD_CF = np.array(S1_STD, dtype=np.float32).reshape(-1, 1, 1)

# Channel Last
S1_MEAN_CL = np.array(S1_MEAN, dtype=np.float32).reshape(1, 1, -1)
S1_STD_CL = np.array(S1_STD, dtype=np.float32).reshape(1, 1, -1)

S2A_MEAN = [
    752.40087073,
    884.29673756,
    1144.16202635,
    1297.47289228,
    1624.90992062,
    2194.6423161,
    2422.21248945,
    2517.76053101,
    2581.64687018,
    2645.51888987,
    2368.51236873,
    1805.06846033,
]
S2A_STD = [
    1108.02887453,
    1155.15170768,
    1183.6292542,
    1368.11351514,
    1370.265037,
    1355.55390699,
    1416.51487101,
    1474.78900051,
    1439.3086061,
    1582.28010962,
    1455.52084939,
    1343.48379601,
]

# Channel First
S2A_MEAN_CF = np.array(S2A_MEAN, dtype=np.float32).reshape(-1, 1, 1)
S2A_STD_CF = np.array(S2A_STD, dtype=np.float32).reshape(-1, 1, 1)

# Channel Last
S2A_MEAN_CL = np.array(S2A_MEAN, dtype=np.float32).reshape(1, 1, -1)
S2A_STD_CL = np.array(S2A_STD, dtype=np.float32).reshape(1, 1, -1)


T_co = typing.TypeVar("T_co", covariant=True)


class PairedDatasets(data.Dataset):
    """Simple wrapper class to allow iterating multiple coupled datasets.
    The behaviour is equivalent to `torch.utils.data.TensorDataset`.
    """

    def __init__(self, *datasets):
        super().__init__()
        assert all(
            hasattr(ds, "__len__") and hasattr(ds, "__getitem__") for ds in datasets
        ), "The provided datasets does not seem valid sequence objects"
        assert all(
            len(datasets[0]) == len(ds) for ds in datasets
        ), "The provided datasets must all have the size length"
        self.datasets = datasets

    def __getitem__(self, index: int) -> tuple[dict[str, torch.Tensor], ...]:
        return tuple([ds[index] for ds in self.datasets])

    def __len__(self) -> int:
        return len(self.datasets[0])


# band-wise data clip using mean ± scale * std
def _img_clip(
    img: np.ndarray[tuple[int, ...], np.dtype[np.float32]],
    mean: float | np.ndarray[tuple[int, int, int], np.dtype[np.float32]],
    std: float | np.ndarray[tuple[int, int, int], np.dtype[np.float32]],
    scale: int = 2,
) -> np.ndarray[tuple[int, ...], np.dtype[np.float32]]:
    min_value = mean - scale * std
    max_value = mean + scale * std
    img = (img - min_value) / (max_value - min_value)
    img = np.clip(img, 0, 1, dtype=np.float32)
    return img


# discard outliers (first and last 1% values)
def _exclude_outliers(
    img: np.ndarray[tuple[int, int, int], np.dtype[np.float32]],
    head_rate: int = 1,
    tail_rate: int = 99,
    channel_first: bool = True,
) -> np.ndarray[tuple[int, int, int], np.dtype[np.float32]]:
    head = np.percentile(img, head_rate, axis=(1, 2) if channel_first else (0, 1), keepdims=True)
    tail = np.percentile(img, tail_rate, axis=(1, 2) if channel_first else (0, 1), keepdims=True)
    img = np.clip(img, head, tail, dtype=np.float32)
    return img


def _plot(
    dataset: datasets.BigEarthNet,
    sample: dict[str, torch.Tensor | np.ndarray],
    show_titles: bool = True,
    suptitle: str | None = None,
) -> Figure:
    """Plot a sample from the dataset.

    Args:
        sample: a sample returned by :meth:`__getitem__`
        show_titles: flag indicating whether to show titles above each panel
        suptitle: optional string to use as a suptitle

    Returns:
        a matplotlib Figure with the rendered sample

    .. versionadded:: 0.2
    """
    if not isinstance(sample["image"], torch.Tensor):
        sample["image"] = torch.as_tensor(sample["image"])
    if not isinstance(sample["label"], torch.Tensor):
        sample["label"] = torch.as_tensor(sample["label"])
    if not isinstance(sample["image"], torch.Tensor):
        sample["prediction"] = torch.as_tensor(sample["prediction"])

    if dataset.bands == "s2":
        image = np.rollaxis(sample["image"][[3, 2, 1]].numpy(), 0, 3)
        image = np.clip(image / 0.2, 0, 1)
    elif dataset.bands == "all":
        image = np.rollaxis(sample["image"][[5, 4, 3]].numpy(), 0, 3)
        image = np.clip(image / 0.2, 0, 1)
    elif dataset.bands == "s1":
        image = sample["image"][0].numpy()
    # if "s1" not in dataset.bands:
    #     image = np.rollaxis(sample["image"][[3, 2, 1]].numpy(), 0, 3)
    #     image = np.clip(image / 0.2, 0, 1)
    # elif "s2" not in dataset.bands:
    #     image = sample["image"][0].numpy()
    # else:
    #     image = np.rollaxis(sample["image"][[5, 4, 3]].numpy(), 0, 3)
    #     image = np.clip(image / 0.2, 0, 1)

    label_mask = sample["label"].numpy().astype(np.bool_)
    labels = dataset._onehot_labels_to_names(label_mask)

    showing_predictions = "prediction" in sample
    if showing_predictions:
        prediction_mask = sample["prediction"].numpy().astype(np.bool_)  # type: ignore
        predictions = dataset._onehot_labels_to_names(prediction_mask)

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(image)
    ax.axis("off")
    if show_titles:
        title = f"Labels: {', '.join(labels)}"
        if showing_predictions:
            title += f"\nPredictions: {', '.join(predictions)}"
        ax.set_title(title)

    if suptitle is not None:
        plt.suptitle(suptitle)
    return fig


def make_lmdb_from_tar(
    tar_path: str | pathlib.Path,
    lmdb_file_path: str | pathlib.Path,
    num_workers: int = 6,
    buffer: int = 10000,
) -> None:
    if isinstance(lmdb_file_path, pathlib.Path):
        lmdb_file_path = str(lmdb_file_path)
    if isinstance(tar_path, pathlib.Path):
        tar_path = str(tar_path)

    is_s2 = "-S2-" in os.path.basename(tar_path)

    dataset = BigEarthNetTAR(tar_path, is_s2=is_s2)

    loader = data.DataLoader(
        dataset=dataset,
        batch_size=1,
        num_workers=num_workers,
        prefetch_factor=4,
        collate_fn=lambda x: x[0],  # yield samples without the unary batch dimension
    )
    env = lmdb.open(lmdb_file_path, map_size=500 * 2**30)  # Max size is 500GB

    txn = env.begin(write=True)
    for index, sample in tqdm(
        enumerate(loader),
        total=len(dataset),
        desc="[Creating LMDB]",
    ):
        obj = dict(
            image=(  # the cast is probably useless, but this ensures that everything is going as expected
                sample["image"].astype(np.uint16 if is_s2 else np.float32).tobytes(),
                tuple(sample["image"].shape),
            ),
            label=sample["label"],
        )

        txn.put(sample["folder"].encode(), pickle.dumps(obj))

        if index % buffer == 0:
            txn.commit()
            txn = env.begin(write=True)
    dataset.close()
    txn.commit()

    env.sync()
    env.close()


def multi2single(row: pd.Series, rng: np.random.Generator = np.random.default_rng()) -> np.ndarray:
    return rng.choice(row.labels, size=1)


def make_lmdb_from_BENv2(
    ben_path: str | pathlib.Path,
    lmdb_path: str | pathlib.Path,
    num_workers: int = 6,
    buffer: int = 10000,
    seed: int = 42,
) -> None:
    if isinstance(lmdb_path, pathlib.Path):
        lmdb_path = str(lmdb_path)
    if isinstance(ben_path, pathlib.Path):
        ben_path = str(ben_path)

    os.makedirs(lmdb_path, exist_ok=True)

    for split in "train", "val", "test":
        dataset = BigEarthNetV2Raw(ben_path, split=split)
        if split == "train":
            if not os.path.exists(os.path.join(lmdb_path, dataset.dir_file_names["metadata"])):
                md_df = pd.read_parquet(os.path.join(ben_path, "metadata.parquet"))
                rng = np.random.default_rng(seed=seed)
                md_df["singlelabel"] = md_df.apply(multi2single, axis=1, rng=rng)
                md_df.to_parquet(os.path.join(lmdb_path, dataset.dir_file_names["metadata"]))
            else:
                print("metadata.parquet already exists.")

        if not os.path.exists(lmdb_split_path := os.path.join(lmdb_path, f"{split}_BENv2.lmdb")):
            loader = data.DataLoader(
                dataset=dataset,
                batch_size=1,
                num_workers=num_workers,
                prefetch_factor=4,
                collate_fn=lambda x: x[0],  # yield samples without the unary batch dimension
            )
            env = lmdb.open(lmdb_split_path, map_size=200 * 2**30)  # Max size is 300GB

            txn = env.begin(write=True)
            for index, sample in tqdm(
                enumerate(loader),
                total=len(dataset),
                desc=f"[Creating {split} LMDB]",
            ):
                obj = {
                    key: dict(
                        data=tensor.tobytes(),
                        shape=tensor.shape,
                        dtype=tensor.dtype,
                    )
                    for key, tensor in sample.items()
                }

                txn.put(str(index).encode(), pickle.dumps(obj))

                if index % buffer == 0:
                    txn.commit()
                    txn = env.begin(write=True)
            txn.commit()

            env.sync()
            env.close()
        else:
            print(f"{split}_BENv2.lmdb already exists.")


# get subset of given dataset
class Subset(data.Dataset[T_co]):
    def __init__(self, dataset: data.Dataset, indices: list[int]):
        self.dataset = dataset
        self.indices = indices

    def __getitem__(self, idx: int) -> T_co:
        return self.dataset[self.indices[idx]]

    def __len__(self) -> int:
        return len(self.indices)

    def __getattr__(self, name: str) -> typing.Any:
        return getattr(self.dataset, name)


class BigEarthNetLMDB_SSL4EO(datasets.BigEarthNet):

    splits_metadata = dict(
        train="bigearthnet-train.csv",
        val="bigearthnet-val.csv",
        test="bigearthnet-test.csv",
    )
    metadata = dict(
        train="train_B12_B2.lmdb",
        val="val_B12_B2.lmdb",
        test="test_B12_B2.lmdb",
    )

    def __init__(
        self,
        root: str = "data",
        split: str = "train",
        bands: str = "all",
        readahead: bool = False,
        transforms: (
            typing.Callable[
                [dict[str, torch.Tensor | np.ndarray]],
                dict[str, torch.Tensor | np.ndarray],
            ]
            | None
        ) = None,
    ) -> None:
        super().__init__(
            root=root,
            split=split,
            bands=bands,
            num_classes=19,  # LMDB has only 19 class labels encoded
            transforms=None,
            download=False,
            checksum=False,
        )
        self.transforms = transforms
        self.readahead = readahead
        self.env = lmdb.open(
            os.path.join(self.root, self.metadata[self.split]),
            max_readers=os.cpu_count() or 1,
            readonly=True,
            lock=False,
            readahead=self.readahead,
            meminit=False,
        )

        match self.split:
            case "train":
                self.length = 269695
            case "val":
                self.length = 123723
            case "test":
                self.length = 125866
            case _:
                raise NotImplementedError

    def _open_lmdb(self):
        self.env = lmdb.open(
            os.path.join(self.root, self.metadata[self.split]),
            max_readers=os.cpu_count() or 1,
            readonly=True,
            lock=False,
            readahead=self.readahead,
            meminit=False,
        )
        self.txn = self.env.begin(write=False, buffers=True)

    def _getsample(self, index: int) -> dict[str, torch.Tensor | np.ndarray]:
        if not hasattr(self, "txn"):
            self._open_lmdb()
        # with self.env.begin(write=False) as txn:
        #     data_bytes = txn.get(str(index).encode())
        data_bytes = self.txn.get(str(index).encode())

        (
            sample_s2_bytes,
            sample_s2_shape,
            sample_s1_bytes,
            sample_s1_shape,
            target_bytes,
        ) = pickle.loads(data_bytes)
        del data_bytes
        data_bytes = None

        # load and preprocess the image data
        img = []
        if self.bands in ["s1", "all"]:
            s1 = np.frombuffer(sample_s1_bytes, dtype=np.float32).reshape(sample_s1_shape)
            del sample_s1_bytes
            sample_s1_bytes = None
            s1 = _exclude_outliers(s1, channel_first=False)
            s1 = _img_clip(s1, S1_MEAN_CL, S1_STD_CL)
            # img.append(np.moveaxis(s1, -1, 0))
            img.append(s1)

        if self.bands in ["s2", "all"]:
            s2 = np.frombuffer(sample_s2_bytes, dtype=np.uint16).reshape(sample_s2_shape)
            del sample_s2_bytes
            sample_s2_bytes = None
            s2 = s2.astype(np.float32) / 10000.0
            s2 = np.clip(s2, 0, 1)
            # img.append(np.moveaxis(s2, -1, 0))
            img.append(s2)

        # concatenate
        image = np.concatenate(img, axis=-1)
        del img
        img = None

        # GT multi-label
        target = np.frombuffer(target_bytes, dtype=np.float32)  # one-hot encoded target (19 classes)
        del target_bytes
        target_bytes = None
        multi_lbl = torch.from_numpy(np.array(target)).long()

        sample = dict(image=image, label=multi_lbl, id=torch.as_tensor(index))

        return sample

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | np.ndarray]:
        sample = self._getsample(index)

        if self.transforms is not None:
            sample = self.transforms(sample)

        return sample

    def __len__(self) -> int:
        return self.length

    def _load_folders(self) -> list[dict[str, str]]:
        """Not used as the data is in the LMDB. However let's keep it to avoid
        rewriting the __init__ method."""
        return []

    def _verify(self) -> None:
        """Verify the integrity of the dataset.

        Raises:
            RuntimeError: if data is missing
        """
        filenames = [self.metadata[split] for split in self.splits_metadata]
        filenames_splits = [self.splits_metadata[split] for split in self.splits_metadata]
        filenames.extend(filenames_splits)

        # Check if the split and lmdb files already exist
        exists = []
        for filename in filenames:
            exists.append(os.path.exists(os.path.join(self.root, filename)))

        if all(exists):
            return

        raise RuntimeError("LMDB folders and/or csv files not found")

    def plot(
        self,
        sample: dict[str, torch.Tensor | np.ndarray],
        show_titles: bool = True,
        suptitle: str | None = None,
    ) -> Figure:
        if not isinstance(sample["image"], torch.Tensor):
            sample["image"] = torch.as_tensor(sample["image"])
        sample["image"] = torch.moveaxis(sample["image"], -1, 0)
        return _plot(self, sample, show_titles, suptitle)


class BigEarthNetLMDB(datasets.BigEarthNet):

    splits_metadata = dict(
        train="bigearthnet-train.csv",
        val="bigearthnet-val.csv",
        test="bigearthnet-test.csv",
    )
    metadata = dict(
        s1="BigEarthNet-S1-v1.0.lmdb",
        s2="BigEarthNet-S2-v1.0.lmdb",
    )

    def __init__(
        self,
        root: str = "data",
        split: str = "train",
        bands: str = "all",
        num_classes: int = 19,
        readahead: bool = False,
        transforms: (
            typing.Callable[
                [dict[str, torch.Tensor | np.ndarray]],
                dict[str, torch.Tensor | np.ndarray],
            ]
            | None
        ) = None,
    ) -> None:
        super().__init__(
            root=root,
            split=split,
            bands=bands,
            num_classes=num_classes,
            transforms=None,
            download=False,
            checksum=False,
        )
        self.transforms = transforms
        self.envs = {
            band: lmdb.open(
                os.path.join(self.root, self.metadata[band]),
                max_readers=1,
                readonly=True,
                lock=False,
                readahead=readahead,
                meminit=False,
            )
            for band in self.bands
        }

        match self.split:
            case "train":
                self.length = 269695
            case "val":
                self.length = 123723
            case "test":
                self.length = 125866
            case _:
                raise NotImplementedError

    def _getsample(self, index: int) -> dict[str, torch.Tensor | np.ndarray]:
        band_folder = self.folders[index]

        band_data = dict()
        for band, env in self.envs.items():
            with env.begin(write=False) as txn:
                band_data[band] = txn.get(band_folder[band].encode())

        band_obj = {band: pickle.loads(data) for band, data in band_data.items()}

        numpy_sample = dict(
            image=[
                # NOTE: this is to reproduce SSL4EO-S12 processing for having
                #       exact matching data with the exception of S2 20-60m
                #       bands, which were already interpolated up to 10m in a
                #       different way in the LMDB used here. Anyway, 10m bands
                #       are perfectly reconstructed here and match SSL4EO-S12's.
                # np.moveaxis(
                #     cv2.resize(
                #         np.moveaxis(
                #             np.frombuffer(
                #                 buffer=band_obj[band]["image"][0],
                #                 dtype=np.uint16 if band == "s2" else np.float32,
                #             ).reshape(band_obj[band]["image"][1]),
                #             0,
                #             -1,
                #         ),
                #         dsize=(128, 128),
                #         interpolation=(cv2.INTER_CUBIC),
                #     ),
                #     -1,
                #     0,
                # )
                np.frombuffer(
                    buffer=band_obj[band]["image"][0],
                    dtype=np.uint16 if band == "s2" else np.float32,
                )
                .reshape(band_obj[band]["image"][1])
                .astype(np.float32)
                for band in self.bands
            ],
            label=band_obj[self.bands[-1]]["label"],
        )
        if "s1" in self.bands:
            # Flip (i.e., [::-1]) the s1 bands axis to match the s1 bands order
            # of BigEarthNet in SSL4EO-S12
            numpy_sample["image"][0] = numpy_sample["image"][0][::-1]
            numpy_sample["image"][0] = _exclude_outliers(numpy_sample["image"][0])
            numpy_sample["image"][0] = _img_clip(numpy_sample["image"][0], S1_MEAN_CF, S1_STD_CF)
        if "s2" in self.bands:
            # Convert to reflectance in the range [0, 1]
            numpy_sample["image"][-1] = np.clip(numpy_sample["image"][-1] / 10000.0, 0, 1)
        img = np.concatenate(numpy_sample["image"], axis=0)

        sample = dict(
            image=img,
            label=self._load_target(numpy_sample["label"]),  # type: ignore
            id=torch.as_tensor(index),
        )

        return sample

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | np.ndarray]:
        sample = self._getsample(index)

        if self.transforms is not None:
            sample = self.transforms(sample)

        return sample

    def __len__(self) -> int:
        """Return the number of data points in the dataset.

        Returns:
            length of the dataset
        """
        return len(self.folders)

    def _load_folders(self) -> list[dict[str, str]]:
        """Load folder paths.

        Returns:
            list of dicts of s1 and s2 folder paths
        """
        filename = self.splits_metadata[self.split]

        with open(os.path.join(self.root, filename)) as f:
            lines = f.read().strip().splitlines()
            pairs = [line.split(",") for line in lines]

        folders = [dict(s1=pair[1], s2=pair[0]) for pair in pairs]
        return folders

    def _load_target(self, labels: list[str]) -> torch.Tensor:
        """Load the target mask for a single image.

        Args:
            index: index to return

        Returns:
            the target label
        """

        # labels -> indices
        indices = [self.class2idx[label] for label in labels]

        # Map 43 to 19 class labels
        if self.num_classes == 19:
            indices_optional = [self.label_converter.get(idx) for idx in indices]
            indices = [idx for idx in indices_optional if idx is not None]

        target = torch.zeros(self.num_classes, dtype=torch.long)
        target[indices] = 1
        return target

    def _verify(self) -> None:
        """Verify the integrity of the dataset.

        Raises:
            RuntimeError: if data is missing
        """
        if self.bands == "all":
            self.bands = ["s1", "s2"]
        filenames = [self.metadata[band] for band in self.bands]
        filenames_splits = [self.splits_metadata[split] for split in self.splits_metadata]
        filenames.extend(filenames_splits)

        # Check if the split and lmdb files already exist
        exists = []
        for filename in filenames:
            exists.append(os.path.exists(os.path.join(self.root, filename)))

        if all(exists):
            return

        raise RuntimeError("LMDB folders and/or csv files not found")

    def plot(
        self,
        sample: dict[str, torch.Tensor | np.ndarray],
        show_titles: bool = True,
        suptitle: str | None = None,
    ) -> Figure:
        return _plot(self, sample, show_titles, suptitle)


def _load_folders(dataset: datasets.BigEarthNet) -> list[dict[str, str]]:
    """Load folder paths and the single label.

    Returns
    -------
    list[dict[str, str]]
        list of dicts of s1 and s2 folder paths and singlelabel label
    """
    filename = dataset.splits_metadata[dataset.split]

    with open(os.path.join(dataset.root, filename)) as f:  # type: ignore
        triplets = [row for row in csv.reader(f) if len(row) == 3]

    folders = [dict(s1=triplet[1], s2=triplet[0], singlelabel=triplet[-1]) for triplet in triplets]
    return folders


def _load_singlelabel(dataset: datasets.BigEarthNet, index: int) -> torch.Tensor:
    single_index = dataset.class2idx[dataset.folders[index]["singlelabel"]]
    if dataset.num_classes == 19:
        single_index = dataset.label_converter.get(single_index)
        assert single_index is not None
    single_target = F.one_hot(torch.as_tensor(single_index, dtype=torch.long), dataset.num_classes)
    return single_target


class BigEarthNetSingleLabelLMDB(BigEarthNetLMDB):
    splits_metadata = dict(
        train="bigearthnet-train-singlelabels.csv",
        val="bigearthnet-val-singlelabels.csv",
        test="bigearthnet-test-singlelabels.csv",
    )

    def _getsample(self, index: int) -> dict[str, torch.Tensor | np.ndarray]:
        """Return an index within the dataset.

        Parameters
        ----------
        index : int
            index to return

        Returns
        -------
        dict[str, torch.Tensor]
            data, label and single label at that index
        """
        sample = super()._getsample(index)
        sample.update(singlelabel=self._load_singlelabel(index))

        return sample

    def _load_folders(self) -> list[dict[str, str]]:
        """Load folder paths and the single label.

        Returns
        -------
        list[dict[str, str]]
            list of dicts of s1 and s2 folder paths and singlelabel label
        """
        return _load_folders(self)

    def _load_singlelabel(self, index: int) -> torch.Tensor:
        return _load_singlelabel(self, index)

    def plot(
        self,
        sample: dict[str, torch.Tensor | np.ndarray],
        show_titles: bool = True,
        suptitle: str | None = None,
    ) -> Figure:
        fig = super().plot(sample, show_titles, suptitle)
        if not isinstance(sample["singlelabel"], torch.Tensor):
            sample["singlelabel"] = torch.as_tensor(sample["singlelabel"])
        label_mask = sample["singlelabel"].numpy().astype(np.bool_)
        label = self._onehot_labels_to_names(label_mask)[0]
        if show_titles:
            label_text = f"Single label: {label}"
            fig.text(0.5, 0.0001, label_text, ha="center")
        return fig


class BigEarthNetSingleLabelLMDB_SSL4EO(BigEarthNetLMDB_SSL4EO):
    splits_metadata = dict(
        train="bigearthnet-train-singlelabels.csv",
        val="bigearthnet-val-singlelabels.csv",
        test="bigearthnet-test-singlelabels.csv",
    )

    def __init__(
        self,
        root: str = "data",
        split: str = "train",
        bands: str = "all",
        readahead: bool = False,
        use_dominant_labels: bool = False,
        transforms: (
            typing.Callable[
                [dict[str, torch.Tensor | np.ndarray]],
                dict[str, torch.Tensor | np.ndarray],
            ]
            | None
        ) = None,
        **kwargs,
    ) -> None:
        super().__init__(
            root=root,
            split=split,
            bands=bands,
            readahead=readahead,  # LMDB has only 19 class labels encoded
            transforms=transforms,
        )
        assert not use_dominant_labels, "Dominant Labels not available in BENv1"

    def _getsample(self, index: int) -> dict[str, torch.Tensor | np.ndarray]:
        """Return an index within the dataset.

        Parameters
        ----------
        index : int
            index to return

        Returns
        -------
        dict[str, torch.Tensor]
            data, label and single label at that index
        """
        sample = super()._getsample(index)
        sample.update(singlelabel=self._load_singlelabel(index))

        return sample

    def _load_folders(self) -> list[dict[str, str]]:
        """Load folder paths and the single label.

        Returns
        -------
        list[dict[str, str]]
            list of dicts of s1 and s2 folder paths and singlelabel label
        """
        return _load_folders(self)

    def _load_singlelabel(self, index: int) -> torch.Tensor:
        return _load_singlelabel(self, index)

    def plot(
        self,
        sample: dict[str, torch.Tensor | np.ndarray],
        show_titles: bool = True,
        suptitle: str | None = None,
    ) -> Figure:
        fig = super().plot(sample, show_titles, suptitle)
        label_mask = sample["singlelabel"].numpy().astype(np.bool_)  # type: ignore
        label = self._onehot_labels_to_names(label_mask)[0]
        if show_titles:
            label_text = f"Single label: {label}"
            fig.text(0.5, 0.0001, label_text, ha="center")
        return fig


if __name__ == "__main__":
    from ._custom_transform import MultiBandRandAugment

    train_transform = MultiBandRandAugment(num_ops=2)

    data_root = "/data/BigEarthNet/BigEarthNet_LMDB_raw"
    dataset_tr = BigEarthNetSingleLabelLMDB_SSL4EO(
        root=data_root,
        split="train",
        bands="all",
        transforms=train_transform,
    )

    dataset_tr_org = BigEarthNetSingleLabelLMDB_SSL4EO(
        root=data_root,
        split="train",
        bands="all",
    )

    i = 1000
    sample1 = dataset_tr[i]
    sample2 = dataset_tr_org[i]
    img1 = sample1["image"].numpy().transpose(1, 2, 0)  # type: ignore
    img2 = sample2["image"]
    # for k in img1.keys():
    #     print(k)
    print(img1.shape, type(img1), img1.dtype, img1.min(), img1.max())
    print(img2.shape, type(img2), img2.dtype, img2.min(), img2.max())

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(img1[:, :, [5, 4, 3]])
    plt.subplot(1, 2, 2)
    plt.imshow(img2[:, :, [5, 4, 3]])
    plt.savefig("test.png")


class BigEarthNetV2LMDB(BigEarthNetV2Raw):

    dir_file_names: typing.ClassVar[dict[str, str]] = dict(
        train="train_BENv2.lmdb",
        val="val_BENv2.lmdb",
        test="test_BENv2.lmdb",
        metadata="metadata.parquet",
    )

    def __init__(
        self,
        root: str = "data",
        split: str = "train",
        bands: str = "all",
        readahead: bool = False,
        use_dominant_labels: bool = False,
        transforms: (
            typing.Callable[
                [dict[str, torch.Tensor | np.ndarray]],
                dict[str, torch.Tensor | np.ndarray],
            ]
            | None
        ) = None,
        **kwargs,
    ) -> None:
        super().__init__(
            root=root,
            split=split,
            bands=bands,
            download=False,
            checksum=False,
        )
        assert "singlelabel" in self.metadata_df.columns, "Metadata DataFrame does not cotain the random single labels"
        self.use_dominant_labels = use_dominant_labels
        self.transforms = transforms
        self.readahead = readahead
        self.env = lmdb.open(
            os.path.join(self.root, self.dir_file_names[self.split]),
            max_readers=os.cpu_count() or 1,
            readonly=True,
            lock=False,
            readahead=self.readahead,
            meminit=False,
        )

    def _open_lmdb(self):
        self.env = lmdb.open(
            os.path.join(self.root, self.dir_file_names[self.split]),
            max_readers=os.cpu_count() or 1,
            readonly=True,
            lock=False,
            readahead=self.readahead,
            meminit=False,
        )
        self.txn = self.env.begin(write=False, buffers=True)

    def _getsample(self, index: int) -> dict[str, torch.Tensor | np.ndarray]:
        if not hasattr(self, "txn"):
            self._open_lmdb()
        data_bytes = self.txn.get(str(index).encode())

        sample: dict[str, np.ndarray] = {
            key: np.frombuffer(
                tensor_info["data"],
                dtype=tensor_info["dtype"],
            ).reshape(tensor_info["shape"])
            for key, tensor_info in pickle.loads(data_bytes).items()
        }
        del data_bytes
        data_bytes = None

        # load and preprocess the image data
        img = []
        if self.bands in ["s1", "all"]:
            s1 = sample["image_s1"][..., ::-1]  # fix for using the correct stats from SSL4EO
            s1 = _exclude_outliers(s1, channel_first=False)  # type: ignore
            s1 = _img_clip(s1, S1_MEAN_CL, S1_STD_CL)
            img.append(s1)

        if self.bands in ["s2", "all"]:
            s2 = sample["image_s2"] / 10000.0
            s2 = np.clip(s2, 0, 1)
            img.append(s2)

        # concatenate
        image = np.concatenate(img, axis=-1)
        del img
        img = None

        if self.use_dominant_labels:
            single_label = np.bincount(sample["mask"][sample["mask"] < 255]).argmax()
        else:
            label_name = self.metadata_df.iloc[index]["singlelabel"][0]
            single_label = self.class2idx[label_name]

        singlelabel = np.zeros_like(sample["label"])
        singlelabel[single_label] = 1

        return dict(
            image=image.astype(np.float32),
            mask=sample["mask"].astype(np.int64),
            label=sample["label"].astype(np.int64),
            singlelabel=singlelabel.astype(np.int64),
            id=np.array(index),
        )

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | np.ndarray]:
        sample = self._getsample(index)

        if self.transforms is not None:
            sample = self.transforms(sample)

        return sample

    def _load_folders(self) -> list[dict[str, str]]:
        """Not used as the data is in the LMDB. However let's keep it to avoid
        rewriting the __init__ method."""
        return []

    def _verify(self) -> None:
        """Verify the integrity of the dataset.

        Raises:
            RuntimeError: if data is missing
        """
        """Verify the integrity of the dataset."""
        exists = []
        for filename in self.dir_file_names.values():
            exists.append(os.path.exists(os.path.join(self.root, filename)))

        if all(exists):
            return

        raise RuntimeError("LMDB folders and/or metadata files not found")

    def plot(
        self,
        sample_data: dict[str, torch.Tensor | np.ndarray],
        show_titles: bool = True,
        suptitle: str | None = None,
    ) -> Figure:
        """Plot a sample from the dataset.

        Args:
            sample: a sample returned by :meth:`__getitem__`
            show_titles: flag indicating whether to show titles above each panel
            suptitle: optional string to use as a suptitle

        Returns:
            a matplotlib Figure with the rendered sample
        """

        sample = {
            key: tensor if isinstance(tensor, np.ndarray) else tensor.numpy() for key, tensor in sample_data.items()
        }

        sample["mask"][sample["mask"] == 255] = 19  # to show Unlabeled pixels
        fig, axes = plt.subplots(1, 2 if self.bands != "all" else 3, figsize=(12, 4))

        if self.bands in ["s2", "all"]:
            s2_img = sample["image"][..., 2:] if self.bands == "all" else sample["image"]
            rgb = s2_img[..., [3, 2, 1]]
            axes[0].imshow(np.clip(rgb / 0.2, 0, 1))
            if show_titles:
                axes[0].set_title("Sentinel-2 RGB")
            axes[0].axis("off")

        if self.bands in ["s1", "all"]:
            idx = 0 if self.bands == "s1" else 1
            s1_img = sample["image"][..., :2]
            axes[idx].imshow(s1_img[..., 0])
            if show_titles:
                axes[idx].set_title("Sentinel-1 VV")
            axes[idx].axis("off")

        # Handle mask plotting
        mask_idx = 1 if self.bands != "all" else 2
        mask = sample["mask"][..., 0]

        # Get unique ordinal labels from mask
        unique_labels = sorted(np.unique(mask))

        # Map ordinal labels to class names and colors directly
        colors = []
        class_names = []
        for label in unique_labels:
            name = self.class_set[label]  # Get class name from ordinal index
            colors.append(self.clc_colors[name])  # Get color for class name
            class_names.append(name)

        # Create custom colormap
        cmap = ListedColormap(colors)
        bounds = [*unique_labels, unique_labels[-1] + 1]
        norm = BoundaryNorm(bounds, len(colors))

        axes[mask_idx].imshow(mask, cmap=cmap, norm=norm, interpolation="nearest")

        # Add legend with class names
        legend_elements = [Rectangle((0, 0), 1, 1, facecolor=color) for color in colors]
        wrapped_names = [textwrap.fill(name, width=25) for name in class_names]
        axes[mask_idx].legend(
            legend_elements,
            wrapped_names,
            loc="center left",
            bbox_to_anchor=(1, 0.5),
            fontsize="x-small",
        )
        axes[mask_idx].axis("off")

        if show_titles:
            axes[mask_idx].set_title("Land Cover Map")

        if "label" in sample:
            label_indices = torch.tensor(sample["label"]).nonzero().squeeze(1).tolist()
            label_names = [self.class_set[idx] for idx in label_indices]
            single_label_index = torch.tensor(sample["singlelabel"]).nonzero().squeeze(1).tolist()[0]
            single_label_name = self.class_set[single_label_index]

            if self.use_dominant_labels:
                single_kind = "Dominant"
            else:
                single_kind = "Random"
            if suptitle:
                suptitle = f'{suptitle}\nLabels: {", ".join(label_names)}\n{single_kind}: {single_label_name}'
            else:
                suptitle = f'Labels: {", ".join(label_names)}\n{single_kind}: {single_label_name}'

        if suptitle:
            plt.suptitle(suptitle)

        # Adjust layout to prevent overlap
        plt.tight_layout()

        return fig

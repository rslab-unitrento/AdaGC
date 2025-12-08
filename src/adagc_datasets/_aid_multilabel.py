import glob
import os
import sys
import random
import typing

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from sklearn import model_selection
from torch.utils import data
from torchvision.io import read_image
from contextlib import contextmanager


@contextmanager
def suppress_stderr():
    original_stderr = os.dup(sys.stderr.fileno())
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, sys.stderr.fileno())
    try:
        yield
    finally:
        os.dup2(original_stderr, sys.stderr.fileno())
        os.close(devnull)
        os.close(original_stderr)


class AID_multilabel(data.Dataset):
    dir_file_names: typing.ClassVar[dict[str, str]] = {
        "train": "images_tr",
        "test": "images_test",
        "labels": "multilabel_correct_final.csv",
        "manual_single_labels": "single_positive_labels_manual.csv",
    }
    valid_splits = ("train", "val", "test")

    class_names = [
        "airplane",
        "bare-soil",
        "buildings",
        "cars",
        "chaparral",
        "court",
        "dock",
        "field",
        "grass",
        "pavement",
        "sand",
        "sea",
        "ship",
        "tanks",
        "trees",
        "water",
    ]

    folders = {
        "airport": "Airport",
        "bareland": "BareLand",
        "baseballfield": "BaseballField",
        "beach": "Beach",
        "bridge": "Bridge",
        "center": "Center",
        "church": "Church",
        "commercial": "Commercial",
        "denseresidential": "DenseResidential",
        "desert": "Desert",
        "farmland": "Farmland",
        "forest": "Forest",
        "industrial": "Industrial",
        "meadow": "Meadow",
        "mediumresidential": "MediumResidential",
        "mountain": "Mountain",
        "park": "Park",
        "parking": "Parking",
        "playground": "Playground",
        "pond": "Pond",
        "port": "Port",
        "railwaystation": "RailwayStation",
        "resort": "Resort",
        "river": "River",
        "school": "School",
        "sparseresidential": "SparseResidential",
        "square": "Square",
        "stadium": "Stadium",
        "storagetanks": "StorageTanks",
        "viaduct": "Viaduct",
    }

    def __init__(
        self,
        root: str = "data",
        split: str = "train",
        seed: int = 42,
        transforms: (
            typing.Callable[[dict[str, torch.Tensor | np.ndarray]], dict[str, torch.Tensor | np.ndarray]] | None
        ) = None,
    ):
        self.num_classes = len(self.class_names)
        assert split in self.valid_splits, f"split must be one of {self.valid_splits}"
        self.root = root
        self.split = split
        self.transforms = transforms
        self._verify()

        self.annotations_file = os.path.join(self.root, self.dir_file_names["labels"])
        self.img_labels = pd.read_csv(self.annotations_file)
        if "mobile-home" in self.img_labels.columns:
            self.img_labels = self.img_labels.drop(columns="mobile-home")
        self.img_dir = os.path.join(self.root, self.dir_file_names["train" if split in ["train", "val"] else "test"])
        
        # read image labels
        image_basenames = [
                os.path.basename(path)[:-4]
                for path in sorted(glob.glob(os.path.join(self.img_dir, "*", "*.jpg")))
            ]
        self.img_labels = self.img_labels.loc[
            self.img_labels[r"IMAGE\LABEL"].isin(image_basenames)
            ].reset_index(drop=True)
        self.img_labels = self.img_labels[
            self.img_labels.apply(lambda row: (row[1:].to_numpy() == 1).any(), axis=1)
            ].reset_index(drop=True)

        if split != "test":
            train, val = model_selection.train_test_split(
                self.img_labels,
                test_size=0.25,
                random_state=seed,
                stratify=self.img_labels[r"IMAGE\LABEL"].str.split("_").apply(lambda x: x[0]),
            )

            self.img_labels = train if split == "train" else val

    def __len__(self) -> int:
        return len(self.img_labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | np.ndarray]:
        image_name: str = self.img_labels.iloc[idx, 0]  # type: ignore
        folder = self.folders[image_name.split("_")[0]]
        # folder = image_name.split("_")[0].capitalize()
        img_path = os.path.join(self.img_dir, folder, image_name + ".jpg")
        with suppress_stderr(): 
            image = read_image(img_path)
        if image is None: print(f"Failed to load: {img_path}")
        label = self.img_labels.iloc[idx, 1:].to_numpy()
        sample = dict(
            image=image.numpy().astype(np.float32).transpose(1, 2, 0) / 255,
            label=label.astype(np.int64),
            id=np.array(idx, dtype=np.int64),
        )
        if self.transforms is not None:
            image = self.transforms(sample)
        return sample

    def _verify(self) -> None:
        """Verify the integrity of the dataset."""
        exists = []
        for metadata in self.dir_file_names.values():
            exists.append(os.path.exists(os.path.join(self.root, metadata)))

        if all(exists):
            return

        raise ValueError(f"Data not found in the given root folder {self.root}!")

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
        if isinstance(sample_data["image"], np.ndarray):
            sample_data["image"] = sample_data["image"].transpose(2, 1, 0)
        sample: dict[str, np.ndarray] = {
            key: tensor if isinstance(tensor, np.ndarray) else tensor.numpy() for key, tensor in sample_data.items()
        }
        fig = Figure((12, 4))
        plt.imshow(sample["image"].transpose(1, 2, 0))
        plt.axis("off")
        if "label" in sample:
            label_indices = np.where(sample["label"])[0]
            label_names = [self.class_names[idx] for idx in label_indices]
            if suptitle:
                suptitle = f'{suptitle}\nLabels: {", ".join(label_names)}'
            else:
                suptitle = f'Labels: {", ".join(label_names)}'

        if suptitle:
            plt.suptitle(suptitle)

        if show_titles:
            plt.title(self.img_labels.iloc[sample["id"].item(), 0])  # type: ignore

        # Adjust layout to prevent overlap
        plt.tight_layout()

        return fig


def multi2single(row: pd.Series, rng: np.random.Generator = np.random.default_rng()) -> pd.Series:
    np_row = row[1:].to_numpy()
    sl = rng.choice(np.where(np_row == 1)[0], size=1)
    np_row[:] = 0
    np_row[sl] = 1
    row[1:] = np_row
    return row


class AID_singlelabel(AID_multilabel):
    def __init__(
        self,
        root: str = "data",
        split: str = "train",
        use_manual_single_labels: bool = False,
        seed: int = 42,
        transforms: (
            typing.Callable[[dict[str, torch.Tensor | np.ndarray]], dict[str, torch.Tensor | np.ndarray]] | None
        ) = None,
        **kwargs,
    ):
        super().__init__(root, split, seed, transforms)
        rng = np.random.default_rng(seed)

        if use_manual_single_labels:
            assert split != "test", "Manual single labels are not available for test split."
            self.manual_single_labels_file = os.path.join(self.root, self.dir_file_names["manual_single_labels"])
            self.manual_single_labels = pd.read_csv(self.manual_single_labels_file)

            # check each label vector to make sure they only have one positive label
            self.manual_single_labels = self.manual_single_labels[
                self.manual_single_labels.apply(lambda row: (row[1:].to_numpy() == 1).sum() == 1, axis=1)
            ].reset_index(drop=True)

            # --- 关键步骤：根据 img_labels 的顺序对齐 manual 标签 ---

            # 1. 建一个字典或 DataFrame 索引，用 IMAGE\LABEL 查找标签
            manual_map = self.manual_single_labels.set_index(r"IMAGE\LABEL")

            # 2. 按 img_labels 的顺序取对应标签行（DataFrame）
            selected_rows = []
            for _, row in self.img_labels.iterrows():
                filename = row[r"IMAGE\LABEL"]
                selected_rows.append(manual_map.loc[filename])

            # 3. 合并为 DataFrame（保持 DataFrame 类型）
            self.single_labels = pd.DataFrame(selected_rows).reset_index()
            self.single_labels = self.single_labels.rename(columns={'index': r"IMAGE\LABEL"})

        else:
            self.single_labels = self.img_labels.apply(multi2single, axis=1, rng=rng)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | np.ndarray]:
        sample = super().__getitem__(idx)
        singlelabel = self.single_labels.iloc[idx, 1:].to_numpy(dtype=np.int64)
        sample.update(singlelabel=singlelabel)
        return sample

    def plot(
        self,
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
        fig = super().plot(sample, show_titles, suptitle)
        if "singlelabel" in sample:
            label_idx = np.where(sample["singlelabel"] == 1)[0][0]
            label_name = self.class_names[label_idx]
            if suptitle:
                suptitle = f"{suptitle}\nSingle label: {label_name}"
            else:
                suptitle = f"Single label: {label_name}"

        if suptitle:
            plt.suptitle(suptitle)
        return fig


if __name__ == "__main__":
    dataset = AID_singlelabel(root="/home/chenying/data/AID", split="train", use_manual_single_labels=False)
    print(f"Dataset size: {len(dataset)}")
    sample = dataset[0]
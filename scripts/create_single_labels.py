#!/usr/bin/env python3
"""
Create the list of single labels for the BigEarthNet dataset

@authors: Liu, Chenying; Perantoni, Gianmarco
"""
import argparse
import csv
import datetime
import glob
import json
import logging
import os
import pathlib
import random
import sys
import typing

import yaml
from torchgeo import datasets
from tqdm.autonotebook import tqdm

import adagc_datasets


def is_valid_file(path: str) -> str:
    """Identity function (i.e., the input is passed through and is not modified)
    that checks whether the given path is a valid file or not, raising an
    argparse.ArgumentTypeError if not valid.
    """
    file = pathlib.Path(path)
    if not file.is_file:
        raise argparse.ArgumentTypeError(f"{path} does not exist")
    return path


def get_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--conf",
        "-c",
        dest="config_file_path",
        required=True,
        metavar="FILE",
        type=lambda x: is_valid_file(x),  # type: ignore
        help="The YAML configuration file.",
    )
    return parser


def logged_main(description: str, main_fn: typing.Callable) -> None:
    """Function that wraps around your main function adding logging capabilities
    and basic configuration with a yaml file passed with `-c <config_file_path>`

    Parameters
    ----------
    description : str
        Text description to include in the help message of the script.
    main_fn : typing.Callable
        Main function to execute
    """
    start_time = datetime.datetime.now()

    # ---- Parsing
    parser = get_parser(description)
    args = parser.parse_args()

    # ---- Loading configuration file
    config_file = args.config_file_path
    with open(config_file) as yaml_file:
        config = yaml.full_load(yaml_file)

    # ---- Config

    # Log folder
    log_folder = config["log_dir"]
    log_folder = pathlib.Path(log_folder)
    log_folder.mkdir(exist_ok=True, parents=True)
    # Log level
    log_level = config["log_level"]

    # ---- Logging

    # Change root logger level from WARNING (default) to NOTSET in order for all
    # messages to be delegated.
    logging.getLogger().setLevel(logging.NOTSET)
    log_filename = (
        log_folder
        / f"{main_fn.__name__}_{datetime.datetime.now().strftime('%Y-%m-%d-%H-%M')}.log"
    )

    # Add stdout handler, with level defined by the config file (i.e., print log
    # messages to screen).
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.getLevelName(log_level.upper()))
    frmttr_console = logging.Formatter(
        "%(asctime)s [%(name)s-%(levelname)s]: %(message)s"
    )
    console_handler.setFormatter(frmttr_console)
    logging.getLogger().addHandler(console_handler)

    # Add file rotating handler, with level DEBUG (i.e., all DEBUG, WARNING and
    # INFO log messages are printed in the log file, regardless of the
    # configuration).
    logfile_handler = logging.FileHandler(filename=log_filename)
    logfile_handler.setLevel(logging.DEBUG)
    frmttr_logfile = logging.Formatter(
        "%(asctime)s [%(name)s-%(levelname)s]: %(message)s"
    )
    logfile_handler.setFormatter(frmttr_logfile)
    logging.getLogger().addHandler(logfile_handler)

    logging.info("Configuration Complete.")

    # ---- Run tuning
    main_fn(**config)

    # ---- Close Log

    logging.info(f"Close all. Execution time: {datetime.datetime.now()-start_time}")
    logging.getLogger().handlers.clear()
    logging.shutdown()


def create_single_labels(
    dataset_path: str,
    split: typing.Literal["train", "val", "test"],
    seed: int,
    verify: bool,
    **kwargs,
) -> None:
    """Create the csv file containing the list of scenes together with the
    selected single labels. Labels are randomly selected among the available
    ones. The csv file is saved inside the dataset folder.

    Parameters
    ----------
    dataset_path : str
        Path of the root folder of the dataset
    split : typing.Literal[&quot;train&quot;, &quot;val&quot;, &quot;test&quot;]
        Split for which the single labels will be selected
    seed : int
        Seed for the `random` package RNG.
    verify : bool
        Whether to verify if the selected label is contained in the multilabels.
    """
    logger = logging.getLogger("create_single_labels")
    logger.info("Instantiate BigEarthNet dataset (download if necessary)")
    dataset = datasets.BigEarthNet(
        root=dataset_path,
        download=True,
        checksum=False,
        split=split,
    )

    filename_old = dataset.splits_metadata[dataset.split]["filename"]
    filename_new = filename_old[:-4] + "-singlelabels.csv"
    if not os.path.isfile(os.path.join(dataset.root, filename_new)):
        logger.info(f"Collecting {split} scenes list")
        with open(os.path.join(dataset.root, filename_old), "r") as old_csv:
            csv_reader = csv.reader(old_csv)
            data = [row for row in csv_reader]

        # These are the original CLC classes that are not considered in the
        # BigEarthNet 19-classes reduced legend. They are discarded from the
        # random selection
        to_avoid = [
            dataset.class_sets[43][idx]
            for idx in range(43)
            if idx not in dataset.label_converter.keys()
        ]

        logger.info(f"Random selection of single labels for each scene with {seed=}")
        dir_s2 = dataset.metadata["s2"]["directory"]
        random.seed(seed)
        with open(os.path.join(dataset.root, filename_new), "w") as new_csv:
            csv_writer = csv.writer(new_csv)
            for index in tqdm(range(len(data)), desc="[Selecting labels]"):
                pair = data[index]
                folder = os.path.join(dataset.root, dir_s2, pair[0])

                # Path of the json with the multi labels
                path = glob.glob(os.path.join(folder, "*.json"))[0]
                with open(path) as f:
                    labels = json.load(f)["labels"]
                # Remove labels to avoid (we assume 19 classes dataset is given)
                for label in to_avoid:
                    if label in labels:
                        labels.remove(label)
                # random label selection
                triplet = pair + [labels[random.randrange(len(labels))]]
                csv_writer.writerow(triplet)

        logger.info("Single labels selected, assessing absence of None labels")
        with open(os.path.join(dataset.root, filename_new), "r") as old_csv:
            csv_reader = csv.reader(old_csv)
            for row in csv_reader:
                index = dataset.label_converter.get(dataset.class2idx[row[-1]])
                assert index is not None, row[-1]
    else:
        logger.info(f"{os.path.join(dataset.root, filename_new)} already exists")

    if verify:
        logger.info(f"Veryfing the selected labels using the custom dataset class")
        dataset = adagc_datasets.BigEarthNetSingleLabel(
            root=dataset_path,
            download=True,
            checksum=False,
            split=split,
            only_labels=True,
        )

        for idx in tqdm(range(len(dataset)), desc="[Check labels]"):
            sample = dataset[idx]
            assert (
                sample["label"][sample["singlelabel"].max(dim=0).indices] == 1
            ), "Selected labels is not among the multilabels"


if __name__ == "__main__":
    logged_main(
        "Create the list of single labels for the BigEarthNet dataset",
        create_single_labels,
    )

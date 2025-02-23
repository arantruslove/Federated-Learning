import os
import torch
from torch.utils.data import Subset
from datasets import load_dataset


def fetch_dataset(out_dir):
    """Download the MNIST dataset."""
    # Make the directory or throw an error if it already exists
    os.makedirs(out_dir)

    # Load data from Hugging Face
    HF_PATH = "ylecun/mnist"
    dataset = load_dataset(HF_PATH)
    dataset.set_format(type="torch")

    # Split data into train and test
    train_images = dataset["train"]["image"]
    train_labels = dataset["train"]["label"]

    test_images = dataset["test"]["image"]
    test_labels = dataset["test"]["label"]

    # Save data to a directory
    torch.save((train_images, train_labels), f"{out_dir}/train_data.pt")
    torch.save((test_images, test_labels), f"{out_dir}/test_data.pt")


def filter_by_class(dataset, target_class):
    """Extracts a subset of the dataset where labels match target_class."""
    indices = [i for i, (_, label) in enumerate(dataset) if label == target_class]
    return Subset(dataset, indices)


def split_by_class(dataset, n_classes):
    """Splits a dataset into a list of subsets by class."""
    subsets = []
    for i in range(n_classes):
        subset = filter_by_class(dataset, i)
        subsets.append(subset)
    return subsets

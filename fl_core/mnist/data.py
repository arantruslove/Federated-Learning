"""
data.py

This module provides utility functions for downloading, saving, and splitting the MNIST dataset.
It includes functions to fetch the dataset from Hugging Face and split it into class-specific subsets.

Functions:
    - fetch_dataset: Download and save the MNIST dataset as PyTorch tensors.
    - split_by_class: Split a dataset into subsets by class.

Typical usage example:
    fetch_dataset("./mnist_data")
    class_subsets = split_by_class(dataset, 10)
"""

import os
import torch
from torch.utils.data import Subset
from datasets import load_dataset


def fetch_dataset(out_dir):
    """
    Downloads the MNIST dataset from Hugging Face and saves it as PyTorch tensors.

    Args:
        out_dir (str): Directory where the dataset will be saved.

    Returns:
        None

    Raises:
        FileExistsError: If the output directory already exists.
    """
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


def split_by_class(dataset, n_classes):
    """
    Splits a dataset into subsets, one for each class.

    Args:
        dataset (torch.utils.data.Dataset): The dataset to split. Each sample should be a tuple (image, label).
        n_classes (int): Number of classes.

    Returns:
        list: List of torch.utils.data.Subset, one per class.
    """
    indices_per_class = [[] for _ in range(n_classes)]
    for j in range(len(dataset)):
        label = dataset[j][1]
        indices_per_class[label].append(j)
    return [Subset(dataset, indices) for indices in indices_per_class]

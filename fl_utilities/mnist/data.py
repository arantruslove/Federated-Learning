import os
import torch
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

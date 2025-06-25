"""
data.py

This module provides utility functions for preprocessing and splitting the ChestX-ray14 dataset
for federated learning experiments. It includes functions to map patient IDs to dataset indices,
save subsets of the dataset as PyTorch tensors, split the dataset into training, validation, and
test sets, and create class-specific subsets for federated learning clients.

Functions:
    - patient_id_to_indices: Map patient ID ranges to dataset indices.
    - save_as_tensor: Save a dataset subset as tensors to disk.
    - preprocess_dataset: Split dataset by patient and save splits as tensors.
    - get_indices: Get indices of samples with a positive label for a class.
    - split_by_class: Create class-specific dataset subsets.

Typical usage example:
    preprocess_dataset(dataset, n_train=8000, n_validate=1000, out_dir="./output")
"""

from tqdm import tqdm
import torch
from torch.utils.data import Subset


def patient_id_to_indices(dataset, patient_min, patient_max):
    """
    Return the minimum and maximum indices in the dataset for a given patient ID range.

    Args:
        dataset: The dataset object with a 'csv' attribute containing patient metadata.
        patient_min (int): The minimum patient ID (inclusive).
        patient_max (int): The maximum patient ID (exclusive).

    Returns:
        tuple: (min_index, max_index) corresponding to the sample indices for the patient range.
    """
    df = dataset.csv
    indices = df.loc[
        df["Patient ID"].isin(range(patient_min, patient_max)), "index"
    ].tolist()
    return (min(indices), max(indices))


def save_as_tensor(dataset, min_index, max_index, file_path):
    """
    Save a subset of a dataset as PyTorch tensors to a file.

    Args:
        dataset: The dataset object supporting indexing and returning samples as dictionaries with "img" and "lab" keys.
        min_index (int): The starting index (inclusive) of the subset to save.
        max_index (int): The ending index (exclusive) of the subset to save.
        file_path (str): The file path where the tensors will be saved.

    Returns:
        None
    """
    images = []
    labels = []

    for i in tqdm(range(min_index, max_index)):
        sample = dataset[i]
        img = torch.tensor(sample["img"], dtype=torch.float32)
        lab = torch.tensor(sample["lab"], dtype=torch.float32)
        images.append(img)
        labels.append(lab)

    # Convert lists to tensors
    images_tensor = torch.stack(images)
    labels_tensor = torch.stack(labels)

    torch.save((images_tensor, labels_tensor), file_path)


def preprocess_dataset(dataset, n_train, n_validate, out_dir):
    """
    Split the dataset into train, validation, and test sets by patient ID and saves them as tensors.

    Args:
        dataset: The dataset object with patient metadata.
        n_train (int): Number of patients for the training set.
        n_validate (int): Number of patients for the validation set.
        out_dir (str): Output directory to save the tensor files.

    Returns:
        None
    """
    # Determining the patient id bounds
    ptnt_train_indices = (1, 1 + n_train)
    ptnt_validate_indices = (1 + n_train, 1 + n_train + n_validate)
    ptnt_test_indices = (1 + n_train + n_validate, len(dataset) + 1)

    # Converting patient id to raw sample indices
    train_indices = patient_id_to_indices(dataset, *ptnt_train_indices)
    validate_indices = patient_id_to_indices(dataset, *ptnt_validate_indices)
    test_indices = patient_id_to_indices(dataset, *ptnt_test_indices)

    # Setting output file paths
    train_path = f"{out_dir}/train.pt"
    validate_path = f"{out_dir}/validate.pt"
    test_path = f"{out_dir}/test.pt"

    # Performing the preprocessing
    print("Train dataset:")
    save_as_tensor(dataset, *train_indices, train_path)

    print("Validate dataset:")
    save_as_tensor(dataset, *validate_indices, validate_path)

    print("Test dataset:")
    save_as_tensor(dataset, *test_indices, test_path)


def get_indices(labels, label_index):
    """
    Return the indices of samples with a positive label for a given class index.

    Args:
        labels (Tensor or list): Labels for all samples.
        label_index (int): The class index to check for a positive label.

    Returns:
        list: Indices where the label at label_index is 1.
    """
    indices = []
    for i, label in enumerate(labels):
        if label[label_index] == 1:
            indices.append(i)
    return indices


def split_by_class(dataset, n_classes):
    """
    Split the dataset into subsets, one for each class, containing samples with a positive label for that class.

    Args:
        dataset: The dataset object supporting slicing and returning (images, labels).
        n_classes (int): Number of classes.

    Returns:
        list: List of torch.utils.data.Subset, one per class.
    """
    _, labels = dataset[:]
    existing_indices = set()
    subsets = []
    for i in range(n_classes):
        indices = set(get_indices(labels, i))
        new_indices = indices - existing_indices
        subset = Subset(dataset, list(new_indices))
        existing_indices.update(new_indices)
        subsets.append(subset)
    return subsets

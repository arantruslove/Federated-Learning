from tqdm import tqdm
import torch
from torch.utils.data import Subset


def patient_id_to_indices(dataset, patient_min, patient_max):
    """
    Return the tuple defining the range of image indices corresponding to the
    patient ID min and patient ID max.
    """
    df = dataset.csv
    indices = df.loc[
        df["Patient ID"].isin(range(patient_min, patient_max)), "index"
    ].tolist()
    return (min(indices), max(indices))


def save_as_tensor(dataset, min_index, max_index, file_path):
    """
    Save a torchxrayvision datset object as a tensor. min_index and max_index
    determine the range of samples to be saved.
    """
    images = []
    labels = []

    for i in tqdm(range(min_index, max_index)):
        sample = dataset[i]
        img = torch.tensor(sample["img"], dtype=torch.float32)
        lab = torch.tensor(sample["lab"], dtype=torch.float32)
        images.append(img)
        labels.append(lab)

    # Convert lists to tenros
    images_tensor = torch.stack(images)
    labels_tensor = torch.stack(labels)

    torch.save((images_tensor, labels_tensor), file_path)


def preprocess_dataset(dataset, n_train, n_validate, out_dir):
    """
    Saves the torchxrayvision dataset object as three tensors for training, validation,
    and testing. n_train, and n_validate specify the number of samples in thje
    """
    # Determing the patient id bounds
    ptnt_train_indices = (1, 1 + n_train)
    ptnt_validate_indices = (1 + n_train, 1 + n_train + n_validate)
    ptnt_test_indices = (1 + n_train + n_validate, len(dataset) + 1)

    # Converting patiend id to raw sample indices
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
    """Get all the indices that contain a 1 at label_index."""
    indices = []
    for i, label in enumerate(labels):
        if label[label_index] == 1:
            indices.append(i)
    return indices


def split_by_class(dataset, n_classes):
    """Splits a dataset into a list of subsets by class."""
    _, labels = dataset[:]
    # print(labels.shape)
    existing_indices = set()
    subsets = []
    for i in range(n_classes):
        indices = set(get_indices(labels, i))
        new_indices = indices - existing_indices
        subset = Subset(dataset, list(new_indices))
        existing_indices.update(new_indices)
        subsets.append(subset)
    return subsets

from tqdm import tqdm
import torch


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


def fmt_model_outputs(model_outputs):
    """
    Formats the model outputs to the 14 classes in the same order as the data
    labels:

    [
    "Atelectasis": 0,
    "Cardiomegaly": 10,
    "Consolidation": 1,
    "Edema": 4,
    "Effusion": 7,
    "Emphysema": 5,
    "Fibrosis": 6,
    "Hernia": 13,
    "Infiltration": 2,
    "Mass": 12,
    "Nodule": 11,
    "Pleural_Thickening": 9,
    "Pneumonia": 8,
    "Pneumothorax": 3,
    ]

    """
    INDICES = [0, 10, 1, 4, 7, 5, 6, 13, 2, 12, 11, 9, 8, 3]  # Mapping
    x_transformed = model_outputs[:, INDICES]
    return x_transformed

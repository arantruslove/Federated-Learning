from tqdm import tqdm
import torch


def save_as_tensor(dataset, file_path, n_samples=-1):
    """Save a torchxrayvision datset object as a tensor."""
    images = []
    labels = []
    n = len(dataset) if n_samples == -1 or n_samples > len(dataset) else n_samples

    for i in tqdm(range(n)):
        sample = dataset[i]
        img = torch.tensor(sample["img"], dtype=torch.float32)
        lab = torch.tensor(sample["lab"], dtype=torch.float32)
        images.append(img)
        labels.append(lab)

    # Convert lists to tenros
    images_tensor = torch.stack(images)
    labels_tensor = torch.stack(labels)

    torch.save((images_tensor, labels_tensor), file_path)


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

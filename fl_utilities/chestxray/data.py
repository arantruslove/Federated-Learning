from tqdm import tqdm
import torch


def save_as_tensor(dataset, n_samples, file_path):
    """Save a torchxrayvision datset object as a tensor."""
    images = []
    labels = []
    n = min(n_samples, len(dataset))  # Prevent list index out of range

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

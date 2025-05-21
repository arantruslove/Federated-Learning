import torch
from torch.utils.data import TensorDataset, random_split
import torch.nn as nn
import torch.optim as optim

from fl_core.models import densenet121
from fl_core.train import fed_avg


# Move model to the GPU
model = densenet121()

# Load and preprocess the dataset
train_images, train_labels = torch.load("data/processed/chestxray/train.pt")
val_images, val_labels = torch.load("data/processed/chestxray/validate.pt")

# Convert dataset to tensors and move them to GPU
train_images = train_images.to(dtype=torch.float32)
train_labels = train_labels.to(dtype=torch.float32)
val_images = val_images.to(dtype=torch.float32)
val_labels = val_labels.to(dtype=torch.float32)

# Set data loaders
train_dataset = TensorDataset(train_images, train_labels)
val_dataset = TensorDataset(val_images, val_labels)

# Split into multiple datasets
def split_evenly(target, parts):
    base = target // parts
    remainder = target % parts
    result = [base + 1 if i < remainder else base for i in range(parts)]
    return result

N_CLIENTS = 10
lengths = split_evenly(len(train_dataset), N_CLIENTS)
train_dsets = random_split(train_dataset, lengths)


fed_avg(model, train_dsets, val_dataset, n_rounds=20, local_epochs=1, client_frac=0.1,
        local_batch_size=256)
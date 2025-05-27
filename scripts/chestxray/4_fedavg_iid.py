import torch
from torch.utils.data import TensorDataset, random_split
import wandb

from fl_core.models import densenet121
from fl_core.fl.train import fed_avg
from fl_core.chestxray.train import train_prox, validate


# Move model to the GPU
model = densenet121()

# Load and preprocess the dataset
train_images, train_labels = torch.load("data/processed/chestxray/train.pt")
val_images, val_labels = torch.load("data/processed/chestxray/validate.pt")

print(train_images.shape)
print(val_images.shape)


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


N_CLIENTS = 14
lengths = split_evenly(len(train_dataset), N_CLIENTS)
train_dsets = random_split(train_dataset, lengths)

wandb.init(project="FL Chestxray", group="4_fedavg_iid")
fed_avg(
    model,
    train_prox,
    validate,
    train_dsets,
    val_dataset,
    n_rounds=20,
    local_epochs=1,
    n_clients=10,
    local_batch_size=256,
    wandb=wandb
)

torch.save(model.state_dict(), "models/chestxray/fedavg_iid.pt")
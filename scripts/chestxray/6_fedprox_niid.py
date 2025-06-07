import torch
from torch.utils.data import TensorDataset
import wandb

from fl_core.models import densenet121
from fl_core.fl.train import fed_prox
from fl_core.chestxray.train import train_prox, validate
from fl_core.chestxray.data import split_by_class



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
train_dsets = split_by_class(train_dataset, train_labels.shape[1])

wandb.init(project="FL Chestxray", group="6_fedprox_niid")
fed_prox(
    model,
    train_prox,
    validate,
    train_dsets,
    val_dataset,
    n_rounds=20,
    local_epochs=1,
    n_clients=10,
    local_batch_size=256,
    mu=0.1,
    wandb=wandb,
)

torch.save(model.state_dict(), "models/chestxray/fedprox_niid_mu_0_1.pt")
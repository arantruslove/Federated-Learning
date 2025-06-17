"""Implementing FedAvg with no class imbalances (MLP)."""

import torch
from torch.utils.data import TensorDataset, random_split
import wandb
from fl_core.models import FedAvgMLP
from fl_core.fl.train import fed_avg
from fl_core.mnist.train import train_prox, validate

model = FedAvgMLP()

# Fetching the data
train_images, train_labels = torch.load("data/processed/mnist/train_data.pt")
val_images, val_labels = torch.load("data/processed/mnist/test_data.pt")

# Convert to appropriate types
train_images = train_images.to(dtype=torch.float32)
train_labels = train_labels.to(dtype=torch.long)
val_images = val_images.to(dtype=torch.float32)
val_labels = val_labels.to(dtype=torch.long)

train_dataset = TensorDataset(train_images, train_labels)
val_dataset = TensorDataset(val_images, val_labels)

# Splitting into multiple datasets
weights = [600] * 100
train_dsets = random_split(train_dataset, weights)

# Simulated federated learning
model = FedAvgMLP()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
wandb.init(project="FL MNIST", group="3_fedavg_mlp")
fed_avg(
    model,
    train_prox,
    validate,
    train_dsets,
    val_dataset,
    n_rounds=90,
    local_epochs=1,
    n_clients=10,
    local_batch_size=10,
    wandb=wandb,
)

torch.save(model.state_dict(), "models/mnist/fedavg_mlp.pt")

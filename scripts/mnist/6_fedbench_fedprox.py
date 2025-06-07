import torch
from torch.utils.data import TensorDataset
import wandb
from fl_core.models import FedBenchCNN
from fl_core.fl.train import fed_prox
from fl_core.mnist.train import train_prox, validate
from fl_core.mnist.data import split_by_class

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


# Split the data so that there is one class per client
N_CLASSES = 10
niid_subsets = split_by_class(train_dataset, N_CLASSES)

# Train the CNN
model = FedBenchCNN()
wandb.init(project="FL MNIST", group="6_fedbench_fedprox")
fed_prox(
    model,
    train_prox,
    validate,
    niid_subsets,
    val_dataset,
    n_rounds=50,
    local_epochs=10,
    n_clients=10,
    local_batch_size=64,
    lr=0.01,
    momentum=0.9,
    mu=0.01,
    wandb=wandb,
)

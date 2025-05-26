import torch
from torch.utils.data import TensorDataset, Subset
import wandb
from fl_core.models import FedBenchCNN
from fl_core.fl.train import fed_avg
from fl_core.mnist.train import train_prox, validate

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
def split_by_class(dataset, n_classes):
    indices_per_class = [[] for _ in range(n_classes)]
    for j in range(len(dataset)):
        label = dataset[j][1]
        indices_per_class[label].append(j)
    return [Subset(dataset, indices) for indices in indices_per_class]


N_CLASSES = 10
niid_subsets = split_by_class(train_dataset, N_CLASSES)

# Train the CNN
model = FedBenchCNN()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
wandb.init(project="FL MNIST", group="5_fedbench_fedavg")
fed_avg(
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
    wandb=wandb,
)

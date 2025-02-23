import random
from copy import deepcopy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.nn.functional as F

from fl_core.fl import FedClient, weighted_avg


class MLP(nn.Module):
    """Simple MLP for training on the MNIST dataset (FedAvg paper)."""

    def __init__(self, input_size=784, hidden_size=200, output_size=10):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = x.view(-1, 28 * 28)  # Flatten input
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        x = F.relu(x)
        x = self.fc3(x)
        return x


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels=1, out_channels=32, kernel_size=5, stride=1, padding=2
        )
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.conv2 = nn.Conv2d(
            in_channels=32, out_channels=64, kernel_size=5, stride=1, padding=2
        )
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.fc1 = nn.Linear(7 * 7 * 64, 512)
        self.fc2 = nn.Linear(512, 10)

    def forward(self, inputs):
        tensor = inputs.view(-1, 1, 28, 28)
        tensor = F.relu(self.conv1(tensor))
        tensor = self.pool1(tensor)
        tensor = F.relu(self.conv2(tensor))
        tensor = self.pool2(tensor)
        tensor = tensor.view(-1, 7 * 7 * 64)
        tensor = F.relu(self.fc1(tensor))
        tensor = self.fc2(tensor)
        return tensor


def train(model, train_loader, epochs, device):
    """Trains a model with Binary Cross-Entropy loss and Adam optimiser."""
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.001)

    for _ in range(epochs):
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)  # Forward pass
            loss = criterion(outputs, labels)  # Compute loss
            loss.backward()  # Backpropagation
            optimizer.step()  # Update weights


def fed_train(
    model,
    train_fn,
    train_dsets,
    val_dset,
    n_rounds,
    local_epochs,
    client_frac,
    local_batch_size=256,
):

    # Initialising data loaders and unpacking validation dataset
    train_loaders = [
        DataLoader(dset, batch_size=local_batch_size, shuffle=True)
        for dset in train_dsets
    ]
    val_images, val_labels = zip(*val_dset)
    val_images = torch.stack(val_images)
    val_labels = torch.stack(val_labels)

    # Initialising clients
    clients = [FedClient(model, loader, train_fn) for loader in train_loaders]

    # Device (GPU or CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    global_state = deepcopy(model.state_dict())
    for epoch in range(n_rounds):
        client_subset = random.sample(clients, int(len(clients) * client_frac))
        # Training on each client
        state_dicts = []
        for client in client_subset:
            local_state = client.fit(global_state, local_epochs)
            state_dicts.append(local_state)

        # Updating global model parameters and model
        weights = [len(client.train_loader.dataset) for client in client_subset]
        global_state = weighted_avg(state_dicts, weights)
        model.load_state_dict(global_state)

        # Calculate validation loss
        correct = total = 0
        with torch.no_grad():
            model.eval()
            val_images.to(device)
            val_outputs = model(val_images)
            _, predicted = torch.max(val_outputs, 1)
            correct += (predicted == val_labels).sum().item()
            total += val_labels.size(0)
            accuracy = 100 * correct / total

        print(f"Round {epoch + 1} val. accuracy: {accuracy:.1f}%")

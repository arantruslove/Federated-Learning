import torch
import torch.nn as nn
import torch.optim as optim
from fl_core.fl.utils import compute_proximal_term


def train_prox(model, train_loader, global_state, epochs, device, lr, momentum, mu):
    """
    Local FedProx train function with Cross-Entropy loss and SGD optimiser.
    """
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum)

    for _ in range(epochs):
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)  # Forward pass

            prox_term = compute_proximal_term(model, global_state, mu)
            loss = criterion(outputs, labels) + prox_term  # Compute loss
            loss.backward()  # Backpropagation
            optimizer.step()  # Update weights


def validate(model, round, val_dset, device, wandb=None):
    """Validation accuracy."""
    model.eval()
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        images, labels = val_dset[:]
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        correct = (predicted == labels).sum().item()
        total = labels.size(0)

        loss = criterion(outputs, labels)
        accuracy = correct / total
        print(f"Round {round + 1} val. accuracy: {100*accuracy:.1f}%")

        # Track metrics
        if wandb:
            wandb.log(
                {
                    "Validation Loss": loss,
                    "Validation Accuracy": accuracy,
                }
            )
    return loss

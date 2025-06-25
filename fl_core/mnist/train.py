"""
train.py

This module provides training and validation utilities for federated learning experiments
on the MNIST dataset. It includes a local FedProx training function and a validation
function that computes accuracy and logs results.

Functions:
    - train_prox: Local FedProx training with proximal regularization.
    - validate: Model validation with accuracy computation and optional logging.

Typical usage example:
    train_prox(model, train_loader, global_state, epochs, device, lr, momentum, mu)
    val_loss = validate(model, round, val_dset, device, wandb)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from fl_core.fl.utils import compute_proximal_term


def train_prox(model, train_loader, global_state, epochs, device, lr, momentum, mu):
    """
    Trains a model locally using the FedProx algorithm with Cross-Entropy loss and SGD optimizer.

    Args:
        model (torch.nn.Module): The local model to train.
        train_loader (torch.utils.data.DataLoader): DataLoader for the local training data.
        global_state (torch.nn.Module): The global model state for FedProx regularization.
        epochs (int): Number of local training epochs.
        device (torch.device): Device to run training on.
        lr (float): Learning rate for the optimizer.
        momentum (float): Momentum parameter for SGD.
        mu (float): FedProx proximal term coefficient.

    Returns:
        None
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
    """
    Evaluates the model on a validation dataset and logs accuracy and loss.

    Args:
        model (torch.nn.Module): The model to evaluate.
        round (int): Current federated learning round (for logging).
        val_dset (torch.utils.data.Dataset): Validation dataset.
        device (torch.device): Device to run evaluation on.
        wandb (wandb.Run, optional): Weights & Biases run object for logging. Defaults to None.

    Returns:
        torch.Tensor: Validation loss.
    """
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

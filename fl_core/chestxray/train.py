"""
train.py

This module provides training and validation utilities for federated learning experiments
on the ChestX-ray14 dataset. It includes a local FedProx training function and a validation
function that computes AUROC metrics and logs results.

Functions:
    - train_prox: Local FedProx training with proximal regularization.
    - validate: Model validation with AUROC computation and optional logging.

Typical usage example:
    train_prox(model, train_loader, global_state, epochs, device, lr, momentum, mu)
    val_loss = validate(model, round, val_dset, device, wandb)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from fl_core.fl.utils import compute_proximal_term
from fl_core.chestxray.metrics import compute_aurocs
from fl_core.chestxray.metrics import fmt_to_dict


def train_prox(model, train_loader, global_state, epochs, device, lr, momentum, mu):
    """
    Train a model locally using the FedProx algorithm with BCEWithLogitsLoss and Adam optimizer.

    Args:
        model (torch.nn.Module): The local model to train.
        train_loader (torch.utils.data.DataLoader): DataLoader for the local training data.
        global_state (torch.nn.Module): The global model state for FedProx regularization.
        epochs (int): Number of local training epochs.
        device (torch.device): Device to run training on.
        lr (float): Learning rate for the optimizer.
        momentum (float): Momentum parameter (unused for Adam).
        mu (float): FedProx proximal term coefficient.

    Returns:
        None
    """
    model.train()
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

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
    Evaluate the model on a validation dataset and logs AUROC scores and loss.

    Args:
        model (torch.nn.Module): The model to evaluate.
        round (int): Current federated learning round (for logging).
        val_dset (torch.utils.data.Dataset): Validation dataset.
        device (torch.device): Device to run evaluation on.
        wandb (wandb.Run, optional): Weights & Biases run object for logging. Defaults to None.

    Returns:
        float: Average validation loss.
    """
    model.eval()

    criterion = nn.BCEWithLogitsLoss()
    val_loader = DataLoader(val_dset, batch_size=256, pin_memory=True)
    tot_loss = 0.0
    with torch.no_grad():
        all_outputs, all_labels = [], []
        for images, labels in val_loader:
            images = images.to(device)

            outputs = model(images)
            outputs = outputs.to("cpu")

            # Calc loss
            tot_loss += criterion(outputs, labels)

            all_outputs.append(outputs)
            all_labels.append(labels)

        all_outputs = torch.cat(all_outputs, dim=0)
        all_labels = torch.cat(all_labels, dim=0)

        # Average validation loss
        val_loss = tot_loss / len(val_loader)

        # Calculate AUROC scores
        auc_scores = compute_aurocs(all_labels, all_outputs, inc_normal=True)
        auroc_dict = fmt_to_dict(auc_scores)

        # Log to wandb
        if wandb:
            wandb.log(
                {
                    "Validation Loss": val_loss,
                    **auroc_dict,
                }
            )

        # Display AUROC scores
        print(f"Round {round + 1} AUROC Scores: {auroc_dict}")
    return val_loss

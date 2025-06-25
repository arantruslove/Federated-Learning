"""
Federated Learning Training Functions.

This module provides implementations for federated learning algorithms such as FedProx and FedAvg.
It supports distributed training across multiple clients, aggregation of model weights, and validation.

Functions:
    fed_prox: Federated Proximal algorithm for robust federated optimization.
    fed_avg: Federated Averaging algorithm (special case of FedProx with mu=0).
"""

import random
from copy import deepcopy
import torch
from torch.utils.data import DataLoader

from fl_core.fl.utils import (
    FedClient,
    weighted_avg,
    get_learnable_param_names,
)


def fed_prox(
    model,
    train_fn,
    validate_fn,
    train_dsets,
    val_dset,
    n_rounds,
    local_epochs,
    n_clients,
    local_batch_size,
    lr=0.001,
    momentum=0,
    mu=1,
    restore_best_weights=False,
    wandb=None,
):
    """Federated Proximal (FedProx) training loop.

    Args:
        model (torch.nn.Module): The global model to be trained.
        train_fn (callable): Function to train the model on a client.
        validate_fn (callable): Function to validate the model.
        train_dsets (list): List of training datasets, one per client.
        val_dset (Dataset): Validation dataset.
        n_rounds (int): Number of federated rounds.
        local_epochs (int): Number of local epochs per client.
        n_clients (int): Number of clients to sample per round.
        local_batch_size (int): Batch size for local training.
        lr (float, optional): Learning rate. Defaults to 0.001.
        momentum (float, optional): Momentum for optimizer. Defaults to 0.
        mu (float, optional): Proximal term coefficient. Defaults to 1.
        restore_best_weights (bool, optional): Whether to restore best model weights. Defaults to False.
        wandb (object, optional): Weights & Biases logger. Defaults to None.

    Returns:
        None
    """
    # Device (GPU or CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Log untrained validation metrics
    validate_fn(model, -1, val_dset, device, wandb)

    # Get the learnable parameter names
    learnable_names = get_learnable_param_names(model)

    # Initialise data loaders and unpacking validation dataset
    train_loaders = [
        DataLoader(dset, batch_size=local_batch_size, shuffle=True, pin_memory=True)
        for dset in train_dsets
    ]

    # Initialise clients
    clients = [FedClient(model, loader, train_fn) for loader in train_loaders]

    best_state = deepcopy(model.state_dict())
    best_val_loss = float("inf")
    global_state = deepcopy(model.state_dict())
    for round in range(n_rounds):
        client_subset = random.sample(clients, n_clients)
        # Train on each client
        state_dicts = []
        for client in client_subset:
            local_state = client.fit(global_state, local_epochs, lr, momentum, mu)
            state_dicts.append(local_state)

        # Update global model parameters and model
        weights = [len(client.train_loader.dataset) for client in client_subset]
        global_state = weighted_avg(state_dicts, learnable_names, weights)
        model.load_state_dict(global_state)

        # Calculate and print validation metrics
        val_loss = validate_fn(model, round, val_dset, device, wandb)

        # Update best model state if validation loss is lowest
        if val_loss < best_val_loss:
            best_state = deepcopy(global_state)
            best_val_loss = val_loss

    if restore_best_weights:
        print("Restoring best model weights")
        model.load_state_dict(best_state)


def fed_avg(
    model,
    train_fn,
    validate_fn,
    train_dsets,
    val_dset,
    n_rounds,
    local_epochs,
    n_clients,
    local_batch_size,
    lr=0.001,
    momentum=0,
    restore_best_weights=False,
    wandb=None,
):
    """Federated Averaging (FedAvg) training loop.

    FedAvg is a special case of FedProx with mu=0.

    Args:
        model (torch.nn.Module): The global model to be trained.
        train_fn (callable): Function to train the model on a client.
        validate_fn (callable): Function to validate the model.
        train_dsets (list): List of training datasets, one per client.
        val_dset (Dataset): Validation dataset.
        n_rounds (int): Number of federated rounds.
        local_epochs (int): Number of local epochs per client.
        n_clients (int): Number of clients to sample per round.
        local_batch_size (int): Batch size for local training.
        lr (float, optional): Learning rate. Defaults to 0.001.
        momentum (float, optional): Momentum for optimizer. Defaults to 0.
        restore_best_weights (bool, optional): Whether to restore best model weights. Defaults to False.
        wandb (object, optional): Weights & Biases logger. Defaults to None.

    Returns:
        None
    """
    MU = 0
    return fed_prox(
        model,
        train_fn,
        validate_fn,
        train_dsets,
        val_dset,
        n_rounds,
        local_epochs,
        n_clients,
        local_batch_size,
        lr=lr,
        momentum=momentum,
        mu=MU,
        restore_best_weights=restore_best_weights,
        wandb=wandb,
    )

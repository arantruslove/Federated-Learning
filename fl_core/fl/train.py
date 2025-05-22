import random
from copy import deepcopy
import torch
from torch.utils.data import DataLoader

from fl_core.fl.utils import (
    FedClient,
    weighted_avg,
    get_learnable_param_names,
)


# Federated learning training functions
def fed_prox(
    model,
    train_fn,
    validate_fn,
    train_dsets,
    val_dset,
    n_rounds,
    local_epochs,
    client_frac,
    local_batch_size,
    lr=0.001,
    momentum=0,
    mu=1,
):
    # Device (GPU or CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Get the learnable parameter names
    learnable_names = get_learnable_param_names(model)

    # Initialise data loaders and unpacking validation dataset
    train_loaders = [
        DataLoader(dset, batch_size=local_batch_size, shuffle=True, pin_memory=True)
        for dset in train_dsets
    ]
    val_images, val_labels = zip(*val_dset)
    val_images, val_labels = torch.stack(val_images), torch.stack(val_labels)
    val_images, val_labels = val_images.to(device), val_labels.to(device)

    # Initialise clients
    clients = [FedClient(model, loader, train_fn) for loader in train_loaders]

    global_state = deepcopy(model.state_dict())
    for epoch in range(n_rounds):
        client_subset = random.sample(clients, int(len(clients) * client_frac))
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
        validate_fn(model, epoch, val_images, val_labels)


def fed_avg(
    model,
    train_fn,
    validate_fn,
    train_dsets,
    val_dset,
    n_rounds,
    local_epochs,
    client_frac,
    local_batch_size,
    lr=0.001,
    momentum=0,
):
    """Train with FedAvg which is a special case of FedProx with mu = 0."""
    MU = 0
    return fed_prox(
        model,
        train_fn,
        validate_fn,
        train_dsets,
        val_dset,
        n_rounds,
        local_epochs,
        client_frac,
        local_batch_size,
        lr=lr,
        momentum=momentum,
        mu=MU,
    )

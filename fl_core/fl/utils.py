"""
Federated Learning Utility Functions and Classes.

This module provides utility classes and functions for federated learning,
including client abstraction, parameter aggregation, and proximal term computation.

Classes:
    FedClient: Federated learning client abstraction.

Functions:
    get_learnable_param_names: Get names of learnable parameters in a model.
    set_params: Set specified parameters in a state_dict to a given value.
    weighted_avg: Compute weighted average of model state_dicts.
    compute_proximal_term: Compute the FedProx proximal term.
"""

from copy import deepcopy
import torch


class FedClient:
    """Federated learning client.

    Attributes:
        model (torch.nn.Module): Local copy of the model.
        train_loader (DataLoader): DataLoader for the client's local data.
        train_fn (callable): Training function for the client.
        device (torch.device): Device to run computations on.
    """

    def __init__(self, model, train_loader, train_fn):
        """
        Initialize a federated learning client.

        Args:
            model (torch.nn.Module): The model to be trained locally.
            train_loader (DataLoader): DataLoader for the client's data.
            train_fn (callable): Training function for the client.
        """
        self.model = deepcopy(model)
        self.train_loader = train_loader
        self.train_fn = train_fn
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def fit(self, state_dict, epochs, lr, momentum, mu):
        """
        Train the client's model using the provided training function.

        Args:
            state_dict (dict): State dict of the global model.
            epochs (int): Number of local training epochs.
            lr (float): Learning rate.
            momentum (float): Momentum for optimizer.
            mu (float): Proximal term coefficient.

        Returns:
            dict: Updated state dict after local training.
        """
        self.model.load_state_dict(deepcopy(state_dict))
        self.train_fn(
            self.model,
            self.train_loader,
            deepcopy(state_dict),  # Global state,
            epochs,
            self.device,
            lr,
            momentum,
            mu,
        )
        return deepcopy(self.model.state_dict())


def get_learnable_param_names(model):
    """Get the names of all learnable parameters in a model.

    Args:
        model (torch.nn.Module): The model to inspect.

    Returns:
        list: List of parameter names that require gradients.
    """
    learnable_names = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            learnable_names.append(name)
    return learnable_names


def set_params(state_dict, learnable_names, val):
    """
    Return a copy of the input state_dict but with the learnable parameters set to val.

    Args:
        state_dict (dict): Model state dict.
        learnable_names (list): Names of parameters to set.
        val (float): Value to set the parameters to.

    Returns:
        dict: Modified state dict with specified parameters set to val.
    """
    state_dict_set = deepcopy(state_dict)
    for param_name in learnable_names:
        state_dict_set[param_name].fill_(val)
    return state_dict_set


def weighted_avg(state_dicts, learnable_names, weights):
    """Takes a weighted average of state_dicts and returns the parameters.

    Args:
        state_dicts (list): List of model state dicts.
        learnable_names (list): Names of parameters to average.
        weights (list): Weights for each state dict.

    Returns:
        dict: State dict with weighted averaged parameters.

    Raises:
        ValueError: If the number of state_dicts and weights do not match.
    """

    if len(state_dicts) != len(weights):
        raise ValueError(
            f"state_dicts and weights must have the same size "
            f"but have size {len(state_dicts)} and {len(weights)}"
        )

    # Normalise the weights to sum to 1
    weights = torch.tensor(weights)
    weights = weights / sum(weights)

    # Creating a base state_dict with the parameters set to zero
    state_dict_avg = set_params(state_dicts[0], learnable_names, 0.0)

    for state_dict, weight in zip(state_dicts, weights):
        for param_name in learnable_names:
            state_dict_avg[param_name].add_(weight * state_dict[param_name])

    return state_dict_avg


def compute_proximal_term(model, global_state, mu):
    """Compute the FedProx proximal term for a model.

    Args:
        model (torch.nn.Module): The local model.
        global_state (dict): State dict of the global model.
        mu (float): Proximal term coefficient.

    Returns:
        torch.Tensor: The computed proximal term.
    """
    prox = 0.0
    for name, param in model.named_parameters():
        global_param = global_state[name].to(param.device)
        prox += ((param - global_param) ** 2).sum()
    return (mu / 2) * prox

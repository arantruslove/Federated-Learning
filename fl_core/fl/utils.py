from copy import deepcopy
import torch


class FedClient:
    """Federated learning client."""

    def __init__(self, model, train_loader, train_fn):
        self.model = deepcopy(model)
        self.train_loader = train_loader
        self.train_fn = train_fn
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def fit(self, state_dict, epochs, lr, momentum, mu):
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


# Federated learning utility functions
def get_learnable_param_names(model):
    learnable_names = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            learnable_names.append(name)
    return learnable_names


def set_params(state_dict, learnable_names, val):
    """
    Return a copy of the input state_dict but with the learnable parameters set to val.
    """
    state_dict_set = deepcopy(state_dict)
    for param_name in learnable_names:
        state_dict_set[param_name].fill_(val)
    return state_dict_set


def weighted_avg(state_dicts, learnable_names, weights):
    """Takes a weighted average of state_dicts and returns the parameters."""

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
    prox = 0.0
    for name, param in model.named_parameters():
        global_param = global_state[name].to(param.device)
        prox += ((param - global_param) ** 2).sum()
    return (mu / 2) * prox

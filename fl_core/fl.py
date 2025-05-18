from copy import deepcopy
import torch


class FedClient:
    """Federated learning client."""

    def __init__(self, model, train_loader, train_fn):
        self.model = deepcopy(model)
        self.train_loader = train_loader
        self.train_fn = train_fn
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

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


def set_params(state_dict, val):
    """Return a copy of the input state_dict but with"""
    state_dict_zero = deepcopy(state_dict)
    for key in state_dict_zero.keys():
        params = state_dict_zero[key]
        for i in range(len(params)):
            params[i] = val
    return state_dict_zero


def weighted_avg(state_dicts, weights):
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
    state_dict_avg = set_params(state_dicts[0], 0.0)

    for state_dict, weight in zip(state_dicts, weights):
        for key in state_dict.keys():
            state_dict_avg[key].add_(weight * state_dict[key])

    return state_dict_avg


def compute_proximal_term(model, global_state, mu):
    prox = 0.0
    for name, param in model.named_parameters():
        global_param = global_state[name].to(param.device)
        prox += ((param - global_param) ** 2).sum()
    return (mu / 2) * prox

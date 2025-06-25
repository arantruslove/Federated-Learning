"""
Run federated learning experiments on the MNIST dataset.

Args:
    type (str): Type of experiment to run. One of: fedavg_mlp, fedavg_cnn, fedbench_iid, fedbench_fedavg, fedbench_fedprox.
    --seed (int, optional): Random seed for reproducibility. Default is 1.
    --wandb (flag, optional): If set, enables Weights & Biases logging.

Usage:
    python run_mnist.py fedavg_mlp
    python run_mnist.py fedbench_fedprox --seed 1 --wandb

Outputs:
    Trains and evaluates a model according to the selected experiment configuration.
    Optionally logs results to Weights & Biases if --wandb is set.
"""

import argparse
import torch
from torch.utils.data import TensorDataset, random_split
from fl_core.models import FedAvgMLP, FedAvgCNN, FedBenchCNN
from fl_core.fl.train import fed_prox
from fl_core.mnist.train import train_prox, validate
from fl_core.utils import set_seed
from fl_core.mnist.data import split_by_class

# Experiment configuration
EXPERIMENT_CONFIG = {
    "fedavg_mlp": {
        "model": FedAvgMLP,
        "split": "iid",
        "clients_round": 10,
        "clients_total": 100,
        "rounds": 90,
        "local_epochs": 1,
        "batch_size": 10,
        "lr": 0.001,
        "momentum": 0.0,
        "mu": 0.0,  # FedAvg
    },
    "fedavg_cnn": {
        "model": FedAvgCNN,
        "split": "iid",
        "clients_round": 10,
        "clients_total": 100,
        "rounds": 30,
        "local_epochs": 5,
        "batch_size": 10,
        "lr": 0.001,
        "momentum": 0.0,
        "mu": 0.0,  # FedAvg
    },
    "fedbench_iid": {
        "model": FedBenchCNN,
        "split": "iid",
        "clients_round": 10,
        "clients_total": 10,
        "rounds": 50,
        "local_epochs": 10,
        "batch_size": 64,
        "lr": 0.01,
        "momentum": 0.9,
        "mu": 0.0,  # FedAvg
    },
    "fedbench_fedavg": {
        "model": FedBenchCNN,
        "split": "non_iid",
        "clients_round": 10,
        "clients_total": 10,
        "rounds": 50,
        "local_epochs": 10,
        "batch_size": 64,
        "lr": 0.01,
        "momentum": 0.9,
        "mu": 0.0,  # FedAvg
    },
    "fedbench_fedprox": {
        "model": FedBenchCNN,
        "split": "non_iid",
        "clients_round": 10,
        "clients_total": 10,
        "rounds": 50,
        "local_epochs": 10,
        "batch_size": 64,
        "lr": 0.01,
        "momentum": 0.9,
        "mu": 0.01,
    },
}


def main():
    # Parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("type", choices=EXPERIMENT_CONFIG.keys())
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Initialise wandb if it is selected
    if args.wandb:
        import wandb

        wandb.init(project="FL MNIST", group=args.type, config={"seed": args.seed})
    else:
        wandb = None

    # Load and prepare data
    train_data = torch.load("data/processed/mnist/train_data.pt")
    test_data = torch.load("data/processed/mnist/test_data.pt")

    train_dataset = TensorDataset(
        train_data[0].to(dtype=torch.float32), train_data[1].to(dtype=torch.long)
    )
    val_dataset = TensorDataset(
        test_data[0].to(dtype=torch.float32), test_data[1].to(dtype=torch.long)
    )

    # Get experiment config
    config = EXPERIMENT_CONFIG[args.type]

    # Create data splits
    if config["split"] == "iid":
        local_dset_size = int(len(train_dataset) / config["clients_total"])
        weights = [local_dset_size] * config["clients_total"]
        train_dsets = random_split(train_dataset, weights)
    else:  # non_iid
        train_dsets = split_by_class(train_dataset, config["clients_total"])

    # Initialize model
    model = config["model"]().to(device)

    # Execute training
    fed_prox(
        model,
        train_prox,
        validate,
        train_dsets,
        val_dataset,
        config["rounds"],
        config["local_epochs"],
        config["clients_round"],
        config["batch_size"],
        config["lr"],
        config["momentum"],
        config["mu"],
        wandb=wandb,
    )


if __name__ == "__main__":
    main()

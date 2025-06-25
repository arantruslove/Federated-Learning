"""
Run federated learning or standard training experiments on the ChestX-ray14 dataset.

Args:
    type (str): Type of experiment to run. One of: std_train, iid_fedavg, niid_fedavg, niid_fedprox.
    --seed (int, optional): Random seed for reproducibility. Default is 1.
    --wandb (flag, optional): If set, enables Weights & Biases logging.

Usage:
    python run_chestxray.py std_train
    python run_chestxray.py iid_fedavg --seed 1 --wandb

Outputs:
    Trains and evaluates a model according to the selected experiment configuration.
    Optionally logs results to Weights & Biases if --wandb is set.
"""

import argparse
import torch
from torch.utils.data import TensorDataset, DataLoader, ConcatDataset, random_split
from fl_core.models import densenet121
from fl_core.utils import set_seed
from fl_core.chestxray.ml import train
from fl_core.fl.train import fed_prox
from fl_core.chestxray.train import train_prox, validate
from fl_core.chestxray.data import split_by_class


# Experiment configuration
EXPERIMENT_CONFIG = {
    "std_train": {
        "epochs": 15,
        "batch_size": 256,
    },
    "iid_fedavg": {
        "split": "iid",
        "clients_round": 10,
        "clients_total": 14,
        "rounds": 20,
        "local_epochs": 1,
        "batch_size": 256,
        "lr": 0.001,
        "momentum": 0.0,
        "mu": 0.0,  # FedAvg
    },
    "niid_fedavg": {
        "split": "non_iid",
        "clients_round": 10,
        "clients_total": 14,
        "rounds": 20,
        "local_epochs": 1,
        "batch_size": 256,
        "lr": 0.001,
        "momentum": 0.0,
        "mu": 0.0,  # FedAvg
    },
    "niid_fedprox": {
        "split": "non_iid",
        "clients_round": 10,
        "clients_total": 14,
        "rounds": 20,
        "local_epochs": 1,
        "batch_size": 256,
        "lr": 0.001,
        "momentum": 0.0,
        "mu": 0.1,
    },
}


def load_datasets():
    """
    Load and preprocess the ChestX-ray14 dataset from disk.

    Returns:
        tuple: (train_dataset, val_dataset, test_dataset), each a torch.utils.data.TensorDataset.
    """
    # Load and preprocess dataset
    train_images, train_labels = torch.load("data/processed/chestxray/train.pt")
    val_images, val_labels = torch.load("data/processed/chestxray/validate.pt")
    test_images, test_labels = torch.load("data/processed/chestxray/test.pt")

    # Convert dataset to tensors
    train_images = train_images.to(dtype=torch.float32)
    train_labels = train_labels.to(dtype=torch.float32)
    val_images = val_images.to(dtype=torch.float32)
    val_labels = val_labels.to(dtype=torch.float32)
    test_images = test_images.to(dtype=torch.float32)
    test_labels = test_labels.to(dtype=torch.float32)

    # Setting data loaders
    train_dataset = TensorDataset(train_images, train_labels)
    val_dataset = TensorDataset(val_images, val_labels)
    test_dataset = TensorDataset(test_images, test_labels)

    return train_dataset, val_dataset, test_dataset


def split_evenly(target, parts):
    """
    Evenly split an integer target into a specified number of parts.

    Args:
        target (int): The total number to split.
        parts (int): The number of parts to split into.

    Returns:
        list: A list of integers representing the sizes of each part.
    """
    base = target // parts
    remainder = target % parts
    result = [base + 1 if i < remainder else base for i in range(parts)]
    return result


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

        wandb.init(
            project="FL Chestxray",
            group=args.type,
            config={"seed": args.seed},
        )
    else:
        wandb = None

    # Load data
    train_dataset, val_dataset, test_dataset = load_datasets()

    # Load model
    model = densenet121()

    # Get experiment config
    config = EXPERIMENT_CONFIG[args.type]

    # Standard training
    if args.type == "std_train":
        train_loader = DataLoader(
            train_dataset, batch_size=config["batch_size"], shuffle=True
        )
        val_loader = DataLoader(
            val_dataset, batch_size=config["batch_size"], shuffle=False
        )

        # Execute training
        train(model, train_loader, val_loader, config["epochs"])

        # Evaulate model performance on test set
        validate(model, -1, test_dataset, device, wandb=wandb)

    # Federated learning
    else:
        # Combine val and test datasets since best model parameters are not restored
        val_dataset = ConcatDataset([val_dataset, test_dataset])

        if config["split"] == "iid":

            weights = split_evenly(len(train_dataset), config["clients_total"])
            train_dsets = random_split(train_dataset, weights)
        else:
            train_dsets = split_by_class(train_dataset, config["clients_total"])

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

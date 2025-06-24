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
        "local_epochs": 5,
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


def main():
    # Parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("type", choices=EXPERIMENT_CONFIG.keys())
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--mu", type=float, default=0.1)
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
        validate(model, config["rounds"] + 10, test_dataset, device, wandb=wandb)

    # Federated learning
    else:
        # Combine val and test datasets since best model parameters are not restored
        val_dataset = ConcatDataset([val_dataset, test_dataset])

        if config["split"] == "iid":

            def split_evenly(target, parts):
                base = target // parts
                remainder = target % parts
                result = [base + 1 if i < remainder else base for i in range(parts)]
                return result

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

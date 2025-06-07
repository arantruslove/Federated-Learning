import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from fl_core.fl.utils import compute_proximal_term
from fl_core.chestxray.metrics import compute_aurocs
from fl_core.chestxray.metrics import fmt_to_dict


def train_prox(model, train_loader, global_state, epochs, device, lr, momentum, mu):
    """
    Local FedProx train function with Cross-Entropy loss and SGD optimiser.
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
    """Validation accuracy."""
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

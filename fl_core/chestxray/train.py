import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from fl_core.fl.utils import compute_proximal_term
from fl_core.chestxray.metrics import compute_aurocs



def train_prox(model, train_loader, global_state, epochs, device, lr, momentum, mu):
    """
    Local FedProx train function with Cross-Entropy loss and SGD optimiser.
    """
    model.train()
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum)

    for _ in range(epochs):
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)  # Forward pass

            prox_term = compute_proximal_term(model, global_state, mu)
            loss = criterion(outputs, labels) + prox_term  # Compute loss
            loss.backward()  # Backpropagation
            optimizer.step()  # Update weights


def validate(model, round, val_dset, device):
    """Validation accuracy."""
    model.eval()

    val_loader = DataLoader(val_dset, batch_size=256, pin_memory=True)
    with torch.no_grad():
        all_outputs, all_labels = [], []
        for images, labels in val_loader:
            images = images.to(device)

            outputs = model(images)
            outputs = outputs.to("cpu")
            
            all_outputs.append(outputs)
            all_labels.append(labels)

        all_outputs = torch.cat(all_outputs, dim=0)
        all_labels = torch.cat(all_labels, dim=0)

        # Calculate AUROC scores
        auc_scores = compute_aurocs(all_labels, all_outputs)
        print(f"Round {round + 1} AUROC Scores: {auc_scores.tolist()}")

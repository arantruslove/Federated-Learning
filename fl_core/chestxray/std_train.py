"""Standard (non-federated) training function."""

import copy
import torch
import torch.nn as nn
import torch.optim as optim
from fl_core.chestxray.metrics import compute_aurocs


def train(model, train_loader, test_loader, epochs, learning_rate=0.001):
    """
    Train a model using Binary Cross-Entropy loss and the Adam optimizer.

    This function trains the given model on the provided training data, evaluates on the test data
    after each epoch, and restores the best model weights based on the lowest test loss.

    Args:
        model (torch.nn.Module): The neural network model to train.
        train_loader (torch.utils.data.DataLoader): DataLoader for the training data.
        test_loader (torch.utils.data.DataLoader): DataLoader for the test/validation data.
        epochs (int): Number of training epochs.
        learning_rate (float, optional): Learning rate for the Adam optimizer. Defaults to 0.001.

    Returns:
        None
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Data using device: {device}")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    best_test_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            # Move data to GPU if available
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        running_loss /= len(train_loader)

        # Validation phase
        model.eval()
        all_outputs, all_labels = [], []
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)  # Move batch to GPU if available

                outputs = model(images)
                outputs = outputs.to(
                    "cpu"
                )  # Move outputs back to CPU for AUROC calculation

                all_outputs.append(outputs)
                all_labels.append(labels)

        # Calculating test loss and AUROC scores
        all_outputs = torch.cat(all_outputs, dim=0)
        all_labels = torch.cat(all_labels, dim=0)

        test_loss = criterion(all_outputs, all_labels)
        auc_scores = compute_aurocs(all_labels, all_outputs)

        # Print epoch summary
        print("")
        print(f"Epoch {epoch+1}/{epochs}")
        print(f"Train Loss: {running_loss:.4f}")
        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test AUROCs: {auc_scores.tolist()}")

        # Updating model weights if test loss is lowest
        if test_loss < best_test_loss:
            best_weights = copy.deepcopy(model.state_dict())
            best_test_loss = test_loss

    print("Restoring best model weights")
    model.load_state_dict(best_weights)

import copy
import torch
import torch.nn as nn
import torchvision.models as models
import torch.optim as optim
from fl_core.chestxray.metrics import compute_aurocs


def train(model, train_loader, test_loader, epochs, learning_rate=0.001):
    """Trains a model with Binary Cross-Entropy loss and Adam optimiser."""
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
            outputs = model(images)  # Forward pass
            loss = criterion(outputs, labels)  # Compute loss
            loss.backward()  # Backpropagation
            optimizer.step()  # Update weights

            running_loss += loss.item()
        
        running_loss /= len(train_loader)

        # Validation phase
        model.eval()
        all_outputs, all_labels = [], []
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)  # Move batch to GPU if available

                outputs = model(images)
                outputs = outputs.to("cpu")  # Move outputs back to CPU for AUROC calculation
                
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
        
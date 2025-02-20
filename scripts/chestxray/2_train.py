import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import torchvision.models as models
from fl_core.chestxray.metrics import compute_aurocs

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Move model to the GPU
model = models.densenet121()

# Modify input
model.features.conv0 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

# Modify output
num_classes = 14
model.classifier = nn.Linear(model.classifier.in_features, num_classes)

# Move model to GPU
model = model.to(device)

# Defining loss and optimizer
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Loading and preprocessing the dataset
train_images, train_labels = torch.load("data/processed/chestxray/train.pt")
test_images, test_labels = torch.load("data/processed/chestxray/validate.pt")

# Convert dataset to tensors and move them to GPU
train_images = torch.tensor(train_images, dtype=torch.float32).to(device)
train_labels = torch.tensor(train_labels, dtype=torch.float32).to(device)
test_images = torch.tensor(test_images, dtype=torch.float32).to(device)
test_labels = torch.tensor(test_labels, dtype=torch.float32)

# Setting data loaders
train_dataset = TensorDataset(train_images, train_labels)
train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

test_dataset = TensorDataset(test_images, test_labels)
test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

# Training the model
num_epochs = 30
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)  # Move data to GPU

        optimizer.zero_grad()
        outputs = model(images)  # Forward pass
        loss = criterion(outputs, labels)  # Compute loss
        loss.backward()  # Backpropagation
        optimizer.step()  # Update weights

        running_loss += loss.item()

    # Calculating Test AUROC
    model.eval()
    all_outputs = []
    all_labels = []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)  # Move batch to GPU if available

            outputs = model(images)
            outputs = outputs.to("cpu")  # Move outputs back to CPU for AUROC calculation
            
            all_outputs.append(outputs)
            all_labels.append(labels)

    # Calculating AUROC scores
    all_outputs = torch.cat(all_outputs, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    auc_scores = compute_aurocs(all_labels, all_outputs)

    print(
        f"Epoch {epoch+1}/{num_epochs}, Loss: {running_loss/len(train_loader):.4f} Test AUROC: {auc_scores}"
    )

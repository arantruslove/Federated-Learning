import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from fl_core.mnist.ml import MLP, train

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Move model to the GPU
model = MLP().to(device)

# Loading and preprocessing the dataset
train_images, train_labels = torch.load("data/processed/mnist/train_data.pt")
test_images, test_labels = torch.load("data/processed/mnist/test_data.pt")

# Convert dataset to tensors and move them to GPU
train_images = train_images.to(dtype=torch.float32)
train_labels = train_labels.to(dtype=torch.long)
test_images = test_images.to(dtype=torch.float32)
test_labels = test_labels.to(dtype=torch.long)

train_dataset = TensorDataset(train_images, train_labels)
train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

# Training the model
criterion = nn.CrossEntropyLoss()
num_epochs = 20
for epoch in range(num_epochs):
    train(model, train_loader, 1, device)

    # Calculate validation loss
    correct = total = 0
    with torch.no_grad():
        model.eval()
        test_images, test_labels = test_images.to(device), test_labels.to(device)
        test_outputs = model(test_images)
        loss = criterion(test_outputs, test_labels)
        _, predicted = torch.max(test_outputs, 1)
        correct += (predicted == test_labels).sum().item()
        total += test_labels.size(0)
        accuracy = 100 * correct / total

    print(f"Epoch {epoch + 1} test accuracy: {accuracy:.1f}%")

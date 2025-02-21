import pickle
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# Defining the model architecture
class SimpleNN(nn.Module):
    def __init__(self, input_size=784, hidden_size=1024, output_size=10):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = x.view(-1, 28 * 28)  # Flatten input
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


# Move model to the GPU
model = SimpleNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Loading and preprocessing the dataset
train_images, train_labels = torch.load("data/processed/mnist/train_data.pt")
test_images, test_labels = torch.load("data/processed/mnist/test_data.pt")

# Convert dataset to tensors and move them to GPU
train_images = torch.tensor(train_images, dtype=torch.float32).to(device)
train_labels = torch.tensor(train_labels, dtype=torch.long).to(device)
test_images = torch.tensor(test_images, dtype=torch.float32).to(device)
test_labels = torch.tensor(test_labels, dtype=torch.long).to(device)
print(train_images.shape)
print(train_labels.shape)

dataset = TensorDataset(train_images, train_labels)
train_loader = DataLoader(dataset, batch_size=256, shuffle=True)

# Training the model
num_epochs = 20
for epoch in range(num_epochs):
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)  # Move data to GPU

        optimizer.zero_grad()
        outputs = model(images)  # Forward pass
        loss = criterion(outputs, labels)  # Compute loss
        loss.backward()  # Backpropagation
        optimizer.step()  # Update weights

        running_loss += loss.item()

    # Compute test accuracy
    test_outputs = model(test_images)
    _, predicted = torch.max(test_outputs, 1)
    correct += (predicted == test_labels).sum().item()
    total += test_labels.size(0)
    accuracy = 100 * correct / total
    print(
        f"Epoch {epoch+1}/{num_epochs}, Loss: {running_loss/len(train_loader):.4f}, Test Accuracy: {accuracy:.2f}%"
    )

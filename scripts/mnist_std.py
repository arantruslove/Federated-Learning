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
with open("../data/mnist_images.pkl", "rb") as f:
    images = pickle.load(f)

with open("../data/mnist_labels.pkl", "rb") as f:
    labels = pickle.load(f)

N_TRAIN = 60000

# Convert dataset to tensors and move them to GPU
train_images = torch.tensor(images[:N_TRAIN], dtype=torch.float32).to(device)
train_labels = torch.tensor(labels[:N_TRAIN], dtype=torch.long).to(device)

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

        # Compute accuracy
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    accuracy = 100 * correct / total
    print(
        f"Epoch {epoch+1}/{num_epochs}, Loss: {running_loss/len(train_loader):.4f}, Accuracy: {accuracy:.2f}%"
    )

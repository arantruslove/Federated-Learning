"""
Model architectures for Federated Learning experiments.

This module provides neural network models used in federated learning experiments,
including adaptations of DenseNet-121 for ChestX-ray14 and simple MLP/CNNs for MNIST.

Functions:
    densenet121: Returns a DenseNet-121 model adapted for single-channel input and 14 output classes.

Classes:
    FedAvgMLP: Simple MLP for MNIST (as in FedAvg paper).
    FedAvgCNN: Simple CNN for MNIST (as in FedAvg paper).
    FedBenchCNN: Simple CNN for benchmarking federated learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


def densenet121():
    """
    Return a DenseNet-121 model adapted for the ChestX-ray14 dataset.

    The following modifications are made to the original DenseNet-121 model:
        1) The first convolutional layer is replaced to accept 1 input channel (greyscale images)
           instead of 3 (RGB).
        2) The output layer is modified to produce 14 logits instead of 1000.

    The model is moved to the GPU if available.

    Returns:
        torch.nn.Module: Modified DenseNet-121 model.
    """
    # Get the base DenseNet-121 model
    model = models.densenet121()

    # Modify the first hidden layer
    model.features.conv0 = nn.Conv2d(
        1, 64, kernel_size=7, stride=2, padding=3, bias=False
    )

    # Modify the output layer
    num_classes = 14
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)

    # Move model to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Model using device: {device}")
    model = model.to(device)

    return model


class FedAvgMLP(nn.Module):
    """Simple MLP for training on the MNIST dataset (FedAvg paper).

    Args:
        input_size (int, optional): Size of input layer. Defaults to 784.
        hidden_size (int, optional): Size of hidden layers. Defaults to 200.
        output_size (int, optional): Size of output layer. Defaults to 10.
    """

    def __init__(self, input_size=784, hidden_size=200, output_size=10):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        """
        Forward pass of the MLP.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, 28, 28) or (batch_size, 784).

        Returns:
            torch.Tensor: Output logits of shape (batch_size, output_size).
        """
        x = x.view(-1, 28 * 28)  # Flatten input
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        x = F.relu(x)
        x = self.fc3(x)
        return x


class FedAvgCNN(nn.Module):
    """Simple CNN for training on MNIST dataset (FedAvg paper)."""

    def __init__(self):
        """
        Initialize the FedAvgCNN model.
        """
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels=1, out_channels=32, kernel_size=5, stride=1, padding=2
        )
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.conv2 = nn.Conv2d(
            in_channels=32, out_channels=64, kernel_size=5, stride=1, padding=2
        )
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.fc1 = nn.Linear(7 * 7 * 64, 512)
        self.fc2 = nn.Linear(512, 10)

    def forward(self, inputs):
        """
        Forward pass of the CNN.

        Args:
            inputs (torch.Tensor): Input tensor of shape (batch_size, 28, 28).

        Returns:
            torch.Tensor: Output logits of shape (batch_size, 10).
        """
        tensor = inputs.view(-1, 1, 28, 28)
        tensor = F.relu(self.conv1(tensor))
        tensor = self.pool1(tensor)
        tensor = F.relu(self.conv2(tensor))
        tensor = self.pool2(tensor)
        tensor = tensor.view(-1, 7 * 7 * 64)
        tensor = F.relu(self.fc1(tensor))
        tensor = self.fc2(tensor)
        return tensor


class FedBenchCNN(nn.Module):
    """Simple CNN for benchmarking federated learning.

    This network consists of two convolutional layers followed by three fully connected layers.
    Designed for small image datasets (e.g., MNIST).

    Args:
        None
    """

    def __init__(self):
        """
        Initialize the FedBenchCNN model.
        """
        super(FedBenchCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)

        # for now, we hard coded this network
        # i.e. we fix the number of hidden layers i.e. 2 layers
        self.fc1 = nn.Linear(16 * 4 * 4, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        """
        Forward pass of the CNN.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, 1, 28, 28).

        Returns:
            torch.Tensor: Output logits of shape (batch_size, 10).
        """
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 16 * 4 * 4)

        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

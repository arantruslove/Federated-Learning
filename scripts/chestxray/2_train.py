import torch
from torch.utils.data import TensorDataset, DataLoader
from fl_core.models import densenet121
from fl_core.chestxray.ml import train


# Move model to the GPU
model = densenet121()

# Loading and preprocessing the dataset
train_images, train_labels = torch.load("data/processed/chestxray/train.pt")
test_images, test_labels = torch.load("data/processed/chestxray/validate.pt")

# Convert dataset to tensors and move them to GPU
train_images = train_images.to(dtype=torch.float32)
train_labels = train_labels.to(dtype=torch.float32)
test_images = test_images.to(dtype=torch.float32)
test_labels = test_labels.to(dtype=torch.float32)

# Setting data loaders
train_dataset = TensorDataset(train_images, train_labels)
train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

test_dataset = TensorDataset(test_images, test_labels)
test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

# Training the model
epochs = 20
train(model, train_loader, test_loader, epochs)

torch.save(model.state_dict(), "models/chestxray/std_model_weights.pt")

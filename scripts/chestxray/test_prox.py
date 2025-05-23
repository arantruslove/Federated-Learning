import torch
from torch.utils.data import TensorDataset, DataLoader
from fl_core.models import densenet121
from fl_core.chestxray.train import train_prox, validate

# Move model to the GPU
model = densenet121()

# Loading and preprocessing the dataset
train_images, train_labels = torch.load("data/processed/chestxray/train.pt")
test_images, test_labels = torch.load("data/processed/chestxray/validate.pt")
train_images, train_labels = train_images[:5000], train_labels[:5000]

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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
for epoch in range(epochs):
    train_prox(model, train_loader, model.state_dict(), epochs=1, device=device, lr=0.001, momentum=0, mu=0)
    validate(model, epoch, test_dataset, device)

# torch.save(model.state_dict(), "models/chestxray/std_model_weights.pt")

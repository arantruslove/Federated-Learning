import torch
from torch.utils.data import TensorDataset, DataLoader
from fl_core.chestxray.ml import densenet121
from fl_core.chestxray.metrics import compute_aurocs

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Loading model
model = densenet121()
model.load_state_dict(torch.load("models/chestxray/std_model_weights.pt"))

# Loading data
images, labels = torch.load("data/processed/chestxray/test.pt")
test_dataset = TensorDataset(images, labels)
test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

# Performing model evaluation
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

auc_scores = compute_aurocs(all_labels, all_outputs)
formatted_auc_scores = [format(score, ".2f") for score in auc_scores.tolist()]

print(formatted_auc_scores)
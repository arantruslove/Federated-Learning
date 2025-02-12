import torch
import torchxrayvision as xrv
from fl_utilities.chestxray.data import fmt_model_outputs
from fl_utilities.chestxray.metrics import compute_aurocs

DATA_LABELS = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "Emphysema",
    "Fibrosis",
    "Hernia",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pleural_Thickening",
    "Pneumonia",
    "Pneumothorax",
]

IND = 0
images, labels = torch.load("data/NIH/chestxray.pt")

images = images[:100]
labels = labels[:100]

model = xrv.models.DenseNet(weights="densenet121-res224-all")

raw_outputs = model(images)
outputs = fmt_model_outputs(raw_outputs)

auc_scores = compute_aurocs(labels, outputs)
print(auc_scores)

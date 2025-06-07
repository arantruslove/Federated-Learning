import torch
from sklearn.metrics import roc_auc_score


def compute_aurocs(true_labels, predicted_labels, inc_normal=False):
    """Computes the AUROC scores for each of the classes."""
    predicted_labels = torch.sigmoid(predicted_labels)
    auc_scores = []
    for i in range(len(true_labels[0])):
        y_true = true_labels[:, i]
        y_predicted = predicted_labels[:, i]

        score = roc_auc_score(y_true.detach().numpy(), y_predicted.detach().numpy())
        auc_scores.append(score)

    if inc_normal:
        y_true = 1 - torch.any(true_labels != 0, dim=1).int()
        y_predicted = (1 - predicted_labels).prod(dim=1)

        score = roc_auc_score(y_true.detach().numpy(), y_predicted.detach().numpy())
        auc_scores.append(score)

    return torch.tensor(auc_scores)


def fmt_to_dict(array):
    """
    Format the array to a dictionary with the associated keys:

    [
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

    """
    KEYS = [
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
    if len(array) == 15:
        KEYS.append("Normal")
    dictionary = {key: float(value) for key, value in zip(KEYS, array)}
    return dictionary

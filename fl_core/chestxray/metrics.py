import torch
from sklearn.metrics import roc_auc_score


def compute_aurocs(true_labels, predicted_labels):
    """Computes the AUROC scores for each of the classes."""

    auc_scores = []
    for i in range(len(true_labels[0])):
        y_true = true_labels[:, i]
        y_predicted = predicted_labels[:, i]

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
    KEYS = ["Atelectasis", "Cardiomegaly", "Consolidatioin", "Edema", "Effusion",
            "Emphysema", "Fibrosis", "Hernia", "Infiltration", "Mass", "Nodule",
            "Pleural_Thickening", "Pneumonia", "Pneumothorax"]
    dictionary = {key: format(value, ".2f") for key, value in zip(KEYS, array)}
    return dictionary

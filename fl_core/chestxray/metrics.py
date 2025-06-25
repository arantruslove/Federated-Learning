"""Metrics for evaluating ChestX-ray14 classification models."""

import torch
from sklearn.metrics import roc_auc_score


def compute_aurocs(true_labels, predicted_labels, inc_normal=False):
    """
    Compute the AUROC (Area Under the Receiver Operating Characteristic) scores for each class.

    Args:
        true_labels (torch.Tensor): Ground truth binary labels of shape (N, C), where N is the number of samples and C is the number of classes.
        predicted_labels (torch.Tensor): Raw model outputs (logits) of shape (N, C).
        inc_normal (bool, optional): If True, also computes AUROC for the "Normal" class (no abnormal findings). Defaults to False.

    Returns:
        torch.Tensor: Tensor of AUROC scores for each class (and "Normal" if inc_normal is True).
    """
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
    Format an array of AUROC scores to a dictionary with class names as keys.

    Args:
        array (array-like): List or array of AUROC scores, length 14 (or 15 if including "Normal").

    Returns:
        dict: Dictionary mapping class names to AUROC scores as floats.

    Example:
        >>> fmt_to_dict([0.9, 0.8, ..., 0.7])
        {'Atelectasis': 0.9, 'Cardiomegaly': 0.8, ..., 'Pneumothorax': 0.7}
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

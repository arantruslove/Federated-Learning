"""
Script for preprocessing the ChestX-ray14 dataset for federated learning experiments.

This script loads the ChestX-ray14 dataset using torchxrayvision, splits it into training and validation sets,
and saves the processed data to disk.
"""

import torchxrayvision as xrv
from fl_core.chestxray.data import preprocess_dataset

IMG_PATH = "data/raw/chestxray/images-224"
dataset = xrv.datasets.NIH_Dataset(
    imgpath=IMG_PATH, views=["PA", "AP"], unique_patients=False
)

N_TRAIN = 22300
N_VALIDATE = 4600
OUT_DIR = "data/processed/chestxray"
preprocess_dataset(dataset, N_TRAIN, N_VALIDATE, OUT_DIR)

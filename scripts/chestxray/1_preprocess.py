import torchxrayvision as xrv
from fl_core.chestxray.data import save_as_tensor

IMG_PATH = "data/raw/chestxray/images-224/images-224"
dataset = xrv.datasets.NIH_Dataset(
    imgpath=IMG_PATH, views=["PA", "AP"], unique_patients=False
)

save_as_tensor(dataset, "data/processed/chestxray/data_10000.pt", n_samples=10000)

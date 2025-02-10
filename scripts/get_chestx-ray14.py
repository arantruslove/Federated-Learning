import torchxrayvision as xrv
from fl_utilities.chestxray.data import save_as_tensor

IMG_PATH = "data/NIH/images-224/images-224"
dataset = xrv.datasets.NIH_Dataset(
    imgpath=IMG_PATH, views=["PA", "AP"], unique_patients=False
)

save_as_tensor(dataset, 120000, "data/NIH/chestxray.pt")

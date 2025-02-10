import torch
import torchxrayvision as xrv

IND = 0
images, labels = torch.load("data/NIH/chestxray.pt")

image = images[IND]
label = labels[IND]

print(label)

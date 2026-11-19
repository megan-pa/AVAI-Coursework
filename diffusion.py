import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision.utils import save_image, make_grid
from torchvision.datasets import MNIST
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import math
import time

print(torch.__version__, torch.version.cuda, torch.cuda.is_available())
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

class DIV2KDataset(Dataset):
    def __init__(self, image_ids):
        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]

        lr_path = Path(f"data/DIV2K_train_LR_x8/{image_id}x8.png")
        hr_path = Path(
            f"data/DIV2K_train_HR/{image_id}.png"
        )

train_dataset = DIV2KDataset(
    "data/DIV2K_train_HR",
    "data/DIV2K_train_LR_x8",
    crop_size=128,
    scale=8
)

val_dataset = DIV2KDataset(
    
)

train_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=4,
    shuffle=False
)
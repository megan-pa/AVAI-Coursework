
import random
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from models.vdsr import VDSR

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print("Device:", device)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CHECKPOINT_PATH = ROOT / "checkpoints" / "vdsr_best.pth"

torch.manual_seed(42)
random.seed(42)
np.random.seed(42)

class DIV2KDataset(Dataset):
    def __init__(
        self,
        image_ids,
        crop_size=12,
        scales=(8, 16),
        training=True,
        patches_per_image=2
    ):
        self.image_ids = image_ids
        self.crop_size = crop_size
        self.scales = scales
        self.training = training
        self.patches_per_image = patches_per_image

        assert crop_size % 2 == 0

        self.lr_dir = DATA_DIR / "DIV2K_train_LR_x8"
        self.hr_dir = DATA_DIR / "DIV2K_train_HR"

    def __len__(self):
        if self.training:
            return len(self.image_ids) * self.patches_per_image

        return len(self.image_ids) * len(self.scales)

    def __getitem__(self, idx):

        if self.training:
            image_id = self.image_ids[
                idx // self.patches_per_image
            ]
            scale = random.choice(self.scales)
        else:
            image_id = self.image_ids[
                idx // len(self.scales)
            ]
            scale = self.scales[idx % len(self.scales)]

        # Load corresponding LR and HR images
        lr_path = self.lr_dir / f"{image_id}x8.png"
        hr_path = self.hr_dir / f"{image_id}.png"

        with Image.open(lr_path) as img:
            lr_img = img.convert("RGB")

        with Image.open(hr_path) as img:
            hr_img = img.convert("RGB")

        crop = self.crop_size

        w = min(lr_img.width, hr_img.width // 8)
        h = min(lr_img.height, hr_img.height // 8)

        if w < crop or h < crop:
            raise ValueError(f"Image {image_id} is too small")

        # Random crop for training
        if self.training:
            x = random.randint(0, w - crop)
            y = random.randint(0, h - crop)

        # Fixed centre crop for validation
        else:
            x = (w - crop) // 2
            y = (h - crop) // 2

        # Corresponding LR and HR crops
        lr_img = lr_img.crop(
            (x, y, x + crop, y + crop)
        )

        hr_img = hr_img.crop(
            (
                x * 8,
                y * 8,
                (x + crop) * 8,
                (y + crop) * 8
            )
        )

        # Convert PIL images to tensors in [0, 1]
        lr = torch.from_numpy(
            np.array(lr_img, dtype=np.float32)
        ).permute(2, 0, 1) / 255.0

        hr = torch.from_numpy(
            np.array(hr_img, dtype=np.float32)
        ).permute(2, 0, 1) / 255.0

        # Task 2.3: Additional downscaling for x16
        if scale == 16:
            lr = F.interpolate(
                lr.unsqueeze(0),
                scale_factor=0.5,
                mode="bicubic",
                align_corners=False,
                antialias=True
            ).squeeze(0).clamp(0, 1)

        # VDSR requires an HR-sized input
        bicubic = F.interpolate(
            lr.unsqueeze(0),
            size=hr.shape[-2:],
            mode="bicubic",
            align_corners=False
        ).squeeze(0).clamp(0, 1)

        # Data augmentation
        if self.training:

            if random.random() < 0.5:
                bicubic = torch.flip(bicubic, dims=[2])
                hr = torch.flip(hr, dims=[2])

            if random.random() < 0.5:
                bicubic = torch.flip(bicubic, dims=[1])
                hr = torch.flip(hr, dims=[1])

        return bicubic, hr


# --- Validation ---

@torch.no_grad()
def validate(model, val_loader, criterion):

    model.eval()

    total_loss = 0.0

    for lr, hr in val_loader:

        lr = lr.to(device)
        hr = hr.to(device)

        output = model(lr)
        loss = criterion(output, hr)

        total_loss += loss.item() * lr.size(0)

    return total_loss / len(val_loader.dataset)


# --- Training ---

def train_vdsr(
    epochs=20,
    lr=1e-4,
    batch_size=8,
    crop_size=12
):

    lr_dir = DATA_DIR / "DIV2K_train_LR_x8"
    hr_dir = DATA_DIR / "DIV2K_train_HR"

    # Identify available LR/HR image pairs
    image_ids = sorted([
        path.stem[:-2]
        for path in lr_dir.glob("*x8.png")
        if (hr_dir / f"{path.stem[:-2]}.png").exists()
    ])

    random.Random(42).shuffle(image_ids)

    if len(image_ids) < 2:
        raise RuntimeError("Not enough DIV2K image pairs")

    # Hold out part of the training dataset for checkpoint selection
    n_val = max(1, int(len(image_ids) * 0.05))

    train_ids = image_ids[:-n_val]
    val_ids = image_ids[-n_val:]

    print("Training images:", len(train_ids))
    print("Held-out images:", len(val_ids))

    train_dataset = DIV2KDataset(
        image_ids=train_ids,
        crop_size=crop_size,
        scales=(8, 16),
        training=True
    )

    val_dataset = DIV2KDataset(
        image_ids=val_ids,
        crop_size=crop_size,
        scales=(8, 16),
        training=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda")
    )

    # Initialise model
    model = VDSR().to(device)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=10,
        gamma=0.5
    )

    CHECKPOINT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    best_val_loss = float("inf")

    for epoch in range(epochs):

        model.train()

        total_loss = 0.0

        for batch_idx, (lr_img, hr_img) in enumerate(train_loader):
            lr_img = lr_img.to(device)
            hr_img = hr_img.to(device)

            optimizer.zero_grad()

            output = model(lr_img)

            loss = criterion(output, hr_img)

            loss.backward()

            optimizer.step()

            total_loss += loss.item() * lr_img.size(0)

            if (batch_idx + 1) % 10 == 0:
                print(
                    f"Epoch [{epoch + 1}/{epochs}] "
                    f"Batch [{batch_idx + 1}/{len(train_loader)}] "
                    f"Loss: {loss.item():.6f}",
                    flush=True
                )

        train_loss = total_loss / len(train_dataset)

        val_loss = validate(
            model,
            val_loader,
            criterion
        )

        scheduler.step()

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Train Loss: {train_loss:.6f} "
            f"Val Loss: {val_loss:.6f}",
            flush=True
        )

        # Save best model
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                model.state_dict(),
                CHECKPOINT_PATH
            )

            print("Saved best model", flush=True)

    print("Training complete.")
    print("Best validation loss:", best_val_loss)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--crop_size", type=int, default=12)

    args = parser.parse_args()

    train_vdsr(
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        crop_size=args.crop_size
    )

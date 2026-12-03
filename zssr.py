import argparse
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from pathlib import Path
import lpips
import matplotlib.pyplot as plt
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

HR_DIR = Path("data/DIV2K_valid_HR")
LR_DIR = Path("data/DIV2K_valid_LR_x8")

eval_ids = [f"{i:04d}" for i in range(806, 856)]

# --- HELPERS ---
def add_noise(image, noise_std=0.05, seed=42):
    ''' Helper for task 2.2, adding noise degradation ''' 
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=noise_std, size=image.shape)
    noisy_image = np.clip(image+noise, 0.0, 1.0)
    return noisy_image.astype(np.float32)

# --- Task 2.3: Downscaling Function ---
def downscale_image(image, factor=2):
    ''' Helper for task 2.3, performing x16 super-resolution ''' 
    image_t = torch.from_numpy(image).float().unsqueeze(0)

    with torch.no_grad():
        downscaled = F.interpolate(
            image_t,
            scale_factor= 1 / factor,
            mode="bicubic",
            align_corners=False,
            antialias=True
        )

    return downscaled[0].clamp(0, 1).numpy()


# --- DATA LOADING --- 
def load_images(image_id, crop=32):
    ''' Loading images and centre crops ''' 
    hr_path = HR_DIR / f"{image_id}.png"
    lr_path = LR_DIR / f"{image_id}x8.png"

    hr = Image.open(hr_path).convert("RGB")
    lr = Image.open(lr_path).convert("RGB")

    lr = np.array(lr, dtype=np.float32) / 255.0
    hr = np.array(hr, dtype=np.float32) / 255.0

    h, w = lr.shape[:2]

    top = (h - crop) // 2
    left = (w - crop) // 2

    lr = lr[
        top:top + crop,
        left:left + crop
    ]

    hr = hr[
        top * 8:(top + crop) * 8,
        left * 8:(left + crop) * 8
    ]

    lr = torch.from_numpy(lr).permute(2, 0, 1).unsqueeze(0)
    hr = torch.from_numpy(hr).permute(2, 0, 1).unsqueeze(0)

    return lr, hr


# --- IMAGE RECONSTRUCTION ---
class ZSSR(nn.Module):
    def __init__(self, channels=64, depth=8):
        super().__init__()

        layers = [
            nn.Conv2d(3, channels, kernel_size=3, padding=1),
            nn.ReLU()
        ]

        for _ in range(depth - 2):
            layers.extend([
                nn.Conv2d(channels, channels, 3, padding=1),
                nn.ReLU()
            ])

        layers.append(nn.Conv2d(channels, 3, kernel_size=3, padding=1))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.network(x)

def resize_image(img, size):
    downsampling = (
        size[0] < img.shape[-2]
        or size[1] < img.shape[-1]
    )

    return F.interpolate(
        img,
        size=size,
        mode='bicubic',
        align_corners=False,
        antialias=downsampling
    ).clamp(0, 1)

def make_training_pairs(images, scale=2):
    pairs = []

    for image in images:
        h, w = image.shape[-2:]

        for factor in [1.0, 0.8, 0.6, 0.5]:
            new_h = max(1, int(h * factor))
            new_w = max(1, int(w * factor))

            if min(new_h, new_w) < 8:
                continue

            father = resize_image(image, (new_h, new_w))
            son = resize_image(father, (new_h // scale, new_w // scale))

            pairs.append((son, father))

    return pairs 

def sample_pair(pairs, patch_size=32, son_noise_std=0.0):
    son, father = random.choice(pairs)

    if son_noise_std > 0:
        son = (son + torch.randn_like(son) * son_noise_std).clamp(0, 1)

    x = resize_image(son, father.shape[-2:])
    y = father

    h, w = y.shape[-2:]
    p = min(patch_size, h, w)

    top = random.randint(0, h-p)
    left = random.randint(0, w-p)

    x = x[:, :, top:top+p, left:left+p]
    y = y[:, :, top:top+p, left:left+p]

    k = random.randint(0, 3)
    x = torch.rot90(x, k, dims=(-2, -1))
    y = torch.rot90(y, k, dims=(-2, -1))

    if random.random() < 0.5:
        x = torch.flip(x, dims=(-1,))
        y = torch.flip(y, dims=(-1,))

    return x.contiguous(), y.contiguous()

@torch.no_grad()
def back_projection(sr, lr, iterations=5):
    for _ in range(iterations):

        downsampled = resize_image(
            sr,
            lr.shape[-2:]
        )

        error = lr - downsampled

        correction = F.interpolate(
            error,
            size=sr.shape[-2:],
            mode="bicubic",
            align_corners=False
        )

        sr = (sr + correction).clamp(0, 1)

    return sr

@torch.no_grad()
def self_ensemble(model, lr_img, scale=2):
    model.eval()
    outputs = []

    for k in range(4):
        for flip in [False, True]:

            x = torch.rot90(
                lr_img, k, dims=(-2, -1)
            )

            if flip:
                x = torch.flip(x, dims=(-1,))

            h, w = x.shape[-2:]

            x = resize_image(
                x, (h * scale, w * scale)
            ).to(DEVICE)

            sr = model(x).clamp(0, 1).cpu()

            # reversing the transformations - geometric augmentation
            if flip:
                sr = torch.flip(sr, dims=(-1,))

            sr = torch.rot90(
                sr, -k, dims=(-2, -1)
            )

            sr = back_projection(sr, lr_img, iterations=5)
            outputs.append(sr)

    median_sr = torch.quantile(
        torch.stack(outputs), 0.5, dim=0
    )

    return  back_projection(
        median_sr,
        lr_img,
        iterations=5
    )

def run_zssr(lr_img, lr=0.001, iters=500, scale=8, patch_size=32, son_noise_std=0.0):
    if scale not in [2, 4, 8, 16]:
        raise ValueError("Unsupported scale factor")

    current = lr_img.detach().float().cpu()
    model = ZSSR().to(DEVICE)
    criterion = nn.L1Loss()

    image_history = [current]

    current_scale = 1

    while current_scale < scale:
        print(f"\nTraining stage x{current_scale * 2}")

        pairs = make_training_pairs(
            image_history,
            scale=2
        )

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=lr
        )

        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=[
                int(iters * 0.6),
                int(iters * 0.85)
            ],
            gamma=0.1
        )

        model.train()

        for i in range(iters):
            x, y = sample_pair(
                pairs,
                patch_size=patch_size,
                son_noise_std=son_noise_std
            )

            x = x.to(DEVICE)
            y = y.to(DEVICE)

            optimizer.zero_grad()

            prediction = model(x)
            loss = criterion(prediction, y)

            loss.backward()
            optimizer.step()
            scheduler.step()

            if i % 100 == 0:
                print(
                    f"Iter {i}/{iters} | "
                    f"Loss: {loss.item():.6f}"
                )

        # apply trained CNN to current LR image
        current = self_ensemble(
            model,
            current,
            scale=2
        )

        # use generated SR as additional internal training data
        image_history.append(current)

        current_scale *= 2

        print(
            f"Completed x{current_scale} | "
            f"Output shape: {current.shape}"
        )

    current = back_projection(
        current, 
        lr_img.detach().float().cpu(),
        iterations=5
    )

    return current

lpips_model = lpips.LPIPS(net="alex").to(DEVICE).eval()


# --- MODEL EVALUATION --- 
def evaluate(sr, hr):
    sr_np = sr.detach().cpu().squeeze(0).permute(1, 2, 0).numpy()
    hr_np = hr.detach().cpu().squeeze(0).permute(1, 2, 0).numpy()

    psnr = peak_signal_noise_ratio(
        hr_np, sr_np, data_range=1.0
    )

    ssim = structural_similarity(
        hr_np, sr_np,
        channel_axis=-1,
        data_range=1.0
    )

    with torch.no_grad():
        lpips_score = lpips_model(
            sr.to(DEVICE) * 2 - 1,
            hr.to(DEVICE) * 2 - 1
        ).item()

    return psnr, ssim, lpips_score


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", type=int, default=8, choices=[8, 16])
    parser.add_argument("--iters", type=int, default=500)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--noise_std", type=float, default=0.0)
    args = parser.parse_args()

    image_ids = eval_ids

    results_dir = Path("results/zssr")
    figures_dir = results_dir / "figures"
    
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    experiment_name = (
        f"x{args.scale}_noise{args.noise_std}"
        f"_lr{args.lr}_iters{args.iters}"
    )

    csv_path = results_dir / f"zssr_{experiment_name}.csv"

    if csv_path.exists():
        df = pd.read_csv(csv_path, dtype={"image_id": str})
        results = df.to_dict("records")
        completed = set(df["image_id"])
        print(f"Resuming: {len(completed)} images completed")
    else:
        results = []
        completed = set()

    for i, image_id in enumerate(image_ids, start=1):

        if image_id in completed:
            print(f"Skipping {image_id}: already completed")
            continue

        print(f"\nImage {i}/{len(image_ids)}: {image_id}")

        # load corresponding centre crops
        lr_img, hr_img = load_images(
            image_id,
            crop=32
        )

        # -- TASK 2.2 --
        if args.noise_std > 0: 
            lr_np = lr_img.squeeze(0).numpy()

            lr_np = add_noise(
                lr_np, 
                noise_std=args.noise_std,
                seed=42
            )

            lr_img = torch.from_numpy(lr_np).unsqueeze(0)

        # -- TASK 2.3 --
        if args.scale == 16:
            lr_np = lr_img.squeeze(0).numpy()

            lr_np = downscale_image(
                lr_np,
                factor=2
            )

            lr_img = torch.from_numpy(lr_np).unsqueeze(0)

        print(f"LR shape: {lr_img.shape}")
        print(f"HR shape: {hr_img.shape}")

        # checking scaling factors
        assert hr_img.shape[-2] == (
            lr_img.shape[-2] * args.scale
        )

        assert hr_img.shape[-1] == (
            lr_img.shape[-1] * args.scale
        )

        sr_img = run_zssr(
            lr_img,
            lr=args.lr,
            iters=args.iters,
            scale=args.scale,
            patch_size=32,
            son_noise_std=0.0
        )

        # bicubic baseline
        bicubic_img = resize_image(
            lr_img.to(DEVICE),
            hr_img.shape[-2:]
        ).cpu()

        assert sr_img.shape == hr_img.shape

        # evaluation metrics
        psnr, ssim, lpips_score = evaluate(
            sr_img, hr_img
        )

        bic_psnr, bic_ssim, bic_lpips = evaluate(
            bicubic_img, hr_img
        )

        result = {
            "image_id": image_id,
            "learning_rate": args.lr,
            "iterations": args.iters,
            "noise_std": args.noise_std,

            "psnr": psnr,
            "ssim": ssim,
            "lpips": lpips_score,

            "bicubic_psnr": bic_psnr,
            "bicubic_ssim": bic_ssim,
            "bicubic_lpips": bic_lpips,

            "scale": args.scale
        }

        results.append(result)

        # save metrics immediately after each image
        results_dir.mkdir(parents=True, exist_ok=True)

        df = pd.DataFrame(results)
        df.to_csv(csv_path, index=False)

        print(f"PSNR: {psnr:.2f}")
        print(f"SSIM: {ssim:.4f}")
        print(f"LPIPS: {lpips_score:.4f}")
        print(f"Results saved: {csv_path}")

        # save qualitative comparison
        fig, axes = plt.subplots(1, 4, figsize=(14, 4))

        panels = [
            ("LR input", lr_img),
            ("Bicubic", bicubic_img),
            ("ZSSR", sr_img),
            ("Ground Truth", hr_img)
        ]

        for ax, (title, img) in zip(axes, panels):
            ax.imshow(
                img.detach().cpu()
                .squeeze(0)
                .permute(1, 2, 0)
                .numpy()
            )

            ax.set_title(title)
            ax.axis("off")

        plt.tight_layout()

        figures_dir.mkdir(parents=True, exist_ok=True)

        plt.savefig(
            figures_dir / f"{image_id}_{experiment_name}.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

    df = pd.DataFrame(results)

    print("\nFinal Mean Results:")

    print(df[[
        "psnr",
        "ssim",
        "lpips",
        "bicubic_psnr",
        "bicubic_ssim",
        "bicubic_lpips"
    ]].mean())
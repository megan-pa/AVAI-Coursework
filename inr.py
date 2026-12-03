import torch
from pathlib import Path
import pandas as pd
import lpips
import argparse
import numpy as np
from PIL import Image
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')
print('Device:', device)

lpips_fn = lpips.LPIPS(net='alex').to(device)
eval_ids = [f"{i:04d}" for i in range(806, 856)]

# --- HELPERS --- 
def evaluate_image(hr_np, pred_np):
    ''' Calculatons for PSNR, SSIM and LPIPS metrics '''
    psnr = peak_signal_noise_ratio(
        hr_np,
        pred_np,
        data_range=1.0
    )

    ssim = structural_similarity(
        hr_np,
        pred_np,
        data_range=1.0,
        channel_axis=0
    )

    # tensors created to perform LPIPS calculation
    a = torch.from_numpy(hr_np).float().unsqueeze(0)
    b = torch.from_numpy(pred_np).float().unsqueeze(0)

    a = a.to(device) * 2 - 1
    b = b.to(device) * 2 - 1

    with torch.no_grad():
        lp = lpips_fn(a, b).item()

    return {
        "psnr": psnr,
        "ssim": ssim,
        "lpips": lp
    }

def add_noise(image, noise_std=0.00, seed=42):
    ''' Helper for task 2.2, adding noise degradation '''
    # generating Gaussian noise with zero-mean
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=noise_std, size=image.shape)
    noisy_image = np.clip(image+noise, 0.0, 1.0)        # return image after noise is added 
    return noisy_image.astype(np.float32)

def downscale_image(image, factor=2):
    ''' Helper for task 2.3, performing x16 super-resolution '''
    image_t = torch.from_numpy(image).float().unsqueeze(0)

    # applying further bicubic sampling for experiment 
    with torch.no_grad():
        downscaled = F.interpolate(
            image_t,
            scale_factor= 1 / factor,
            mode="bicubic",
            align_corners=False,
            antialias=True
        )

    return downscaled[0].clamp(0, 1).numpy()


# --- SIREN LAYERS ---
class SineLayer(nn.Module):
    def __init__(self, in_features, out_features, bias=True, is_first=False, omega_0=30.0):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.in_features = in_features
        self.linear = nn.Linear(in_features, out_features, bias)
        self.init_weights()

    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.in_features,
                                            1 / self.in_features)
            else:
                self.linear.weight.uniform_(-np.sqrt(6 / self.in_features) / self.omega_0,
                                             np.sqrt(6 / self.in_features) / self.omega_0)

    def forward(self, coords):
        return torch.sin(self.omega_0 * self.linear(coords))

class Siren(nn.Module):
    def __init__(self, in_features, out_features, hidden_features=256, hidden_layers=3, outermost_linear=True, first_omega_0=30, hidden_omega_0=30):
        super().__init__()

        self.net = []
        self.net.append(SineLayer(in_features, hidden_features, is_first=True, omega_0=first_omega_0))

        for i in range(hidden_layers):
            self.net.append(SineLayer(hidden_features, hidden_features, is_first=False, omega_0=hidden_omega_0))

        if outermost_linear:
            final_linear = nn.Linear(hidden_features, out_features)

            with torch.no_grad():
                final_linear.weight.uniform_(-np.sqrt(6 / hidden_features) / hidden_omega_0,
                                              np.sqrt(6 / hidden_features) / hidden_omega_0)

            self.net.append(final_linear)
        else:
            self.net.append(SineLayer(hidden_features, out_features, is_first=True, omega_0=hidden_omega_0))

        self.net = nn.Sequential(*self.net)

    def forward(self, coords):
        return self.net(coords)


# --- DATA LOADING ---
def get_mgrid(h, w):
    ys, xs = torch.linspace(-1, 1, h), torch.linspace(-1, 1, w)
    return torch.stack(torch.meshgrid(ys, xs, indexing='ij'), -1).reshape(-1, 2)

def load_images(image_id, crop=32):
    split = 'train' if int(image_id) <= 800 else 'valid'

    lr = Image.open(
        f'data/DIV2K_{split}_LR_x8/{image_id}x8.png'
    ).convert('RGB')

    hr = Image.open(
        f'data/DIV2K_{split}_HR/{image_id}.png'
    ).convert('RGB')

    # calculating centre crop for low-resolution image
    w, h = lr.size

    left = (w - crop) // 2
    top = (h - crop) // 2
    
    lr = lr.crop((
        left,
        top,
        left + crop,
        top + crop
    ))

    # extract the corresponding HR region
    hr = hr.crop((
        left * 8,
        top * 8,
        (left + crop) * 8,
        (top + crop) * 8
    ))

    # convert to NumPy arrays (C, H, W)
    lr_np = np.asarray(lr, dtype=np.float32).transpose(2, 0, 1) / 255.0
    hr_np = np.asarray(hr, dtype=np.float32).transpose(2, 0, 1) / 255.0

    return lr_np, hr_np

def save_comparison(lr_np, out_np, hr_np, path):
    ''' Saving qualitative comparison between bicubic interpolation, INR and ground truth'''
    lr_t = torch.from_numpy(lr_np).unsqueeze(0)
    bicubic = F.interpolate(lr_t, size=hr_np.shape[1:], mode='bicubic', align_corners=False).clamp(0, 1)[0].numpy()

    lr_h, lr_w = lr_np.shape[1:]
    hr_h, hr_w = hr_np.shape[1:]
    
    panels = [(f"Bicubic ({lr_w} x {lr_h} -> {hr_w} x {hr_h})", bicubic), ("INR (SIREN)", out_np), ("HR ground truth", hr_np)]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(img.transpose(1, 2, 0))
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


# --- IMAGE RECONSTRUCTION/EVALUATION --- 
def run_inr(image_id, lr=1e-4, iters=500, scale=8, crop=32, noise_std=0.00):
    assert scale in (8, 16), f"scale must be 8 or 16, got {scale}"
    
    lr_np, hr_np = load_images(image_id, crop=crop)

    if scale == 16: 
        lr_np = downscale_image(lr_np, factor=2)

    lr_noisy_np = add_noise(lr_np, noise_std=noise_std, seed=42)
    lr_t = torch.from_numpy(lr_noisy_np).unsqueeze(0).to(device)

    # bicubic interpolation baseline
    with torch.no_grad():
        bicubic = F.interpolate(
            lr_t,
            size=hr_np.shape[-2:],
            mode="bicubic",
            align_corners=False
        )

    bicubic_np = bicubic.clamp(0, 1)[0].cpu().numpy()

    H, W = hr_np.shape[1:]
    coords = get_mgrid(H, W).to(device)

    model = Siren(in_features=2, out_features=3).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    def render():
        out = model(coords).reshape(H, W, 3).permute(2, 0, 1).unsqueeze(0)
        return (out + 1) / 2

    for i in range(iters):
        opt.zero_grad()
        out = render()
        out_lr = F.interpolate(out, size=lr_t.shape[-2:], mode='bicubic',
                               align_corners=False, antialias=True)
        loss = F.mse_loss(out_lr, lr_t)
        loss.backward()
        opt.step()

        if i % 50 == 0:
            print(
                f"Iter {i}/{iters} | Loss: {loss.item():.6f}",
                flush=True
            )

    with torch.no_grad():
        out_np = np.clip(render()[0].cpu().numpy(), 0, 1)

    inr_metrics = evaluate_image(hr_np, out_np)
    bicubic_metrics = evaluate_image(hr_np, bicubic_np) 

    return {
        "image_id": image_id,
        "learning_rate": lr,
        "iterations": iters,
        "noise_std": noise_std,
        "scale": scale, 

        "psnr": inr_metrics["psnr"],
        "ssim": inr_metrics["ssim"],
        "lpips": inr_metrics["lpips"],

        "bicubic_psnr": bicubic_metrics["psnr"],
        "bicubic_ssim": bicubic_metrics["ssim"],
        "bicubic_lpips": bicubic_metrics["lpips"],

        "_lr_np": lr_np,
        "_lr_noisy_np": lr_noisy_np,
        "_hr_np": hr_np,
        "_out_np": out_np,
        "_bicubic_np": bicubic_np
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", type=int, default=8, choices=[8, 16])
    parser.add_argument("--iters", type=int, default=500)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--noise_std", type=float, default=0.0)
    args = parser.parse_args()

    image_ids = eval_ids

    results_dir = Path("results/inr")
    figures_dir = results_dir / "figures"

    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    experiment_name = (
        f"x{args.scale}_noise{args.noise_std}"
        f"_lr{args.lr}_iters{args.iters}"
    )

    csv_path = results_dir / f"inr_{experiment_name}.csv"

    # resuming from previously completed experiments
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

        result = run_inr(
            image_id=image_id,
            lr=args.lr,
            iters=args.iters,
            scale=args.scale,
            noise_std=args.noise_std,
            crop=32
        )

        # save qualitative comparison
        fig, axes = plt.subplots(1, 4, figsize=(14, 4))

        panels = [
            ("LR input", result["_lr_noisy_np"]),
            ("Bicubic", result["_bicubic_np"]),
            ("INR (SIREN)", result["_out_np"]),
            ("Ground Truth", result["_hr_np"])
        ]

        for ax, (title, img) in zip(axes, panels):
            ax.imshow(img.transpose(1, 2, 0))
            ax.set_title(title)
            ax.axis("off")

        plt.tight_layout()

        plt.savefig(
            figures_dir / f"{image_id}_{experiment_name}.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        # exclude image arrays from CSV
        metrics = {
            k: v for k, v in result.items()
            if not k.startswith("_")
        }

        results.append(metrics)

        # save after every image
        df = pd.DataFrame(results)
        df.to_csv(csv_path, index=False)

        print(f"PSNR: {metrics['psnr']:.2f}")
        print(f"SSIM: {metrics['ssim']:.4f}")
        print(f"LPIPS: {metrics['lpips']:.4f}")
        print(f"Results saved: {csv_path}")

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
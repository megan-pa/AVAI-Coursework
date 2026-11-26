
from pathlib import Path
import argparse
import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np

from models.vdsr import VDSR

# Reusing functions from existing INR implementation
from inr import (
    add_noise,
    downscale_image,
    evaluate_image,
    load,
    device
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CHECKPOINT_PATH = ROOT / "checkpoints" / "vdsr_best.pth"


# --- Load trained VDSR model ---
def load_model(checkpoint_path=CHECKPOINT_PATH):
    model = VDSR().to(device)

    model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True
        )
    )

    model.eval()
    return model

# --- Super-resolution ---
def run_vdsr(
    image_id,
    model=None,
    scale=8,
    crop=32,
    noise_std=0.0
):

    assert scale in (8, 16)

    if model is None:
        model = load_model()

    model.eval()

    # --- Data preparation ---

    split = "train" if int(image_id) <= 800 else "valid"

    lr_np = load(
        DATA_DIR / f"DIV2K_{split}_LR_x8/{image_id}x8.png",
        crop
    )

    hr_np = load(
        DATA_DIR / f"DIV2K_{split}_HR/{image_id}.png",
        crop * 8
    )

    # --- Task 2.3: Impact of downscaling ---

    if scale == 16:
        lr_np = downscale_image(
            lr_np,
            factor=2
        )

    # --- Task 2.2: Impact of noise ---

    lr_noisy_np = add_noise(
        lr_np,
        noise_std=noise_std,
        seed=42
    )

    lr_t = torch.from_numpy(
        lr_noisy_np
    ).unsqueeze(0).to(device)

    # --- Bicubic interpolation baseline ---

    with torch.no_grad():

        bicubic = F.interpolate(
            lr_t,
            size=hr_np.shape[-2:],
            mode="bicubic",
            align_corners=False
        ).clamp(0, 1)

    bicubic_np = bicubic[0].cpu().numpy()

    # --- VDSR super-resolution ---

    with torch.no_grad():

        output = model(bicubic)

        out_np = output[0].clamp(
            0, 1
        ).cpu().numpy()

    # --- Evaluation ---

    vdsr_metrics = evaluate_image(
        hr_np,
        out_np
    )

    bicubic_metrics = evaluate_image(
        hr_np,
        bicubic_np
    )

    print(
        f"Image: {image_id} | "
        f"Scale: x{scale} | "
        f"Noise: {noise_std} | "
        f"PSNR: {vdsr_metrics['psnr']:.2f} | "
        f"SSIM: {vdsr_metrics['ssim']:.4f} | "
        f"LPIPS: {vdsr_metrics['lpips']:.4f}",
        flush=True
    )

    return {
        "image_id": image_id,
        "scale": scale,
        "noise_std": noise_std,

        "psnr": vdsr_metrics["psnr"],
        "ssim": vdsr_metrics["ssim"],
        "lpips": vdsr_metrics["lpips"],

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

    parser.add_argument(
        "--scale", type=int,
        default=8, choices=[8, 16]
    )

    parser.add_argument(
        "--noise_std", type=float, default=0.0
    )

    args = parser.parse_args()

    model = load_model()

    val_ids = ["0801", "0802", "0803", "0804", "0805"]

    results = []

    for image_id in val_ids:

        result = run_vdsr(
            image_id=image_id,
            model=model,
            scale=args.scale,
            crop=32,
            noise_std=args.noise_std
        )

        results.append({
            k: v for k, v in result.items()
            if not k.startswith("_")
        })

    df = pd.DataFrame(results)

    print("\nResults:")
    print(df)

    print("\nMean PSNR:", df["psnr"].mean())
    print("Mean SSIM:", df["ssim"].mean())
    print("Mean LPIPS:", df["lpips"].mean())

    df.to_csv(
        f"vdsr_results_x{args.scale}_noise{args.noise_std}.csv",
        index=False
    )

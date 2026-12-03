from __future__ import print_function
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from models import *
import lpips
import argparse
import torch
import torch.optim
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from pathlib import Path
from utils.denoising_utils import *

if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')
print('Device:', device)

imsize = -1
lpips_fn = lpips.LPIPS(net='alex').to(device)
PLOT = True

eval_ids = [f"{i:04d}" for i in range(806, 856)]

# --- HELPERS --- 
def evaluate_image(hr_np, pred_np):
    ''' Calculations for PSNR, SSIM and LPIPS metrics '''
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
    
    # tensors created to perform LPIPS calculation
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
    # generating Gaussian noise with zero-mean
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=noise_std, size=image.shape)
    noisy_image = np.clip(image + noise, 0.0, 1.0)          # return image after noise is added 
    return noisy_image.astype(np.float32)

def downscale_image(image, factor=2):
    ''' Helper for task 2.3, performing x16 super-resolution '''
    image_t = torch.from_numpy(image).float().unsqueeze(0)

    # applying further bicubic sampling for experiment 
    with torch.no_grad():
        downscaled = F.interpolate(
            image_t,
            scale_factor= 1 / factor,
            mode="bicubic",
            align_corners=False,
            antialias=True
        )

    return downscaled[0].clamp(0, 1).numpy()


# --- DATA LOADING --- 
def load_images(image_id, crop=32):
    ''' Runs DIP evaluation on selected validation images ''' 
    split = 'train' if int(image_id) <= 800 else 'valid'
    fname_lr = f'data/DIV2K_{split}_LR_x8/{image_id}x8.png'
    fname_hr = f'data/DIV2K_{split}_HR/{image_id}.png'
    
    img_lr_pil = get_image(fname_lr, imsize)[0]
    img_hr_pil = get_image(fname_hr, imsize)[0]
    
    # Centre crop the LR image
    w, h = img_lr_pil.size
    
    left = (w - crop) // 2
    top = (h - crop) // 2
    
    img_lr_pil = img_lr_pil.crop((
        left,
        top,
        left + crop,
        top + crop
    ))
    
    # Extract the corresponding HR region
    img_hr_pil = img_hr_pil.crop((
        left * 8,
        top * 8,
        (left + crop) * 8,
        (top + crop) * 8
    ))
    
    img_lr_np = pil_to_np(img_lr_pil)
    img_hr_np = pil_to_np(img_hr_pil)

    return img_lr_np, img_hr_np
    

# --- IMAGE RECONSTRUCTION/EVALUATION ---
def run_dip(image_id, learning_rate=0.01, num_iterations=2000, return_images=True, noise_std=0.0, scale=8):
    ''' Runs DIP evaluation on selected validation images ''' 
    # checking that image is only ever going under x8 or x16 super resolution 
    assert scale in (8, 16), f"scale must be 8 or 16, got {scale}"
    img_lr_np, img_hr_np = load_images(image_id, crop=32)

    # perform x16 super-resolution depending on scale factor
    if scale == 16:
        img_lr_np = downscale_image(img_lr_np, factor=2)

    # adding Gaussian noise when sigma is greater than 0
    img_lr_noisy_np = add_noise(
        img_lr_np,
        noise_std=noise_std
    )

    img_lr_torch = np_to_torch(img_lr_noisy_np).to(device)

    # bicubic interpolation baseline 
    with torch.no_grad():
        bicubic = F.interpolate(
            img_lr_torch,
            size=img_hr_np.shape[-2:],
            mode="bicubic",
            align_corners=False
        )

    bicubic_np = np.clip(torch_to_np(bicubic), 0.0, 1.0)   

    print('LR shape:', img_lr_np.shape)
    print('HR shape:', img_hr_np.shape)

    # displaying plots during reconstruction
    if PLOT:
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))

        axes[0].imshow(img_lr_np.transpose(1, 2, 0))
        axes[0].set_title(f"Low Resolution ({img_lr_np.shape[2]} x {img_lr_np.shape[1]})")
        axes[0].axis("off")

        axes[1].imshow(img_hr_np.transpose(1, 2, 0))
        axes[1].set_title(f"High Resolution ({img_hr_np.shape[2]} x {img_hr_np.shape[1]})")
        axes[1].axis("off")

        plt.tight_layout()
        plt.show()

    # parameters for optimisation 
    INPUT = 'noise'
    pad = 'reflection'
    OPT_OVER = 'net'
    reg_noise_std = 1. / 30.
    LR = learning_rate
    OPTIMIZER = 'adam'
    exp_weight = 0.99
    num_iter = num_iterations
    input_depth = 32

    ''' Network Architecture: 
    - 128 feature channels in encoder (downsampling) and decoder (upsampling) 
    - 4 feature channels in skip connections
    - 5 spatial scales 
    - Bilinear upsampling '''
    net = get_net(
        input_depth, 'skip', pad,
        skip_n33d=128,
        skip_n33u=128,
        skip_n11=4,
        num_scales=5,
        upsample_mode='bilinear').to(device)


    net_input = get_noise(
        input_depth,
        INPUT,
        img_hr_np.shape[-2:]
    ).to(device).detach()

    s = sum(np.prod(list(p.size())) for p in net.parameters())
    print('Number of params: %d' % s)

    mse = torch.nn.MSELoss().to(device)

    # original random input is kept for final reconstruction of the image
    net_input_saved = net_input.detach().clone()
    noise = net_input.detach().clone()
    out_avg = None

    i = 0
    def closure():
        ''' Optimisation for a single training iteration.
        HR reconstruction is downsampled to LR dimensions and calculates gradients  ''' 
        nonlocal i, out_avg, net_input

        # adding random noise to output
        # this is NOT the same as task 2.2 
        if reg_noise_std > 0:
            net_input = net_input_saved + (
                noise.normal_() * reg_noise_std
            )

        out = net(net_input)

        out_lr = F.interpolate(
            out,
            size=img_lr_torch.shape[-2:],
            mode='bicubic',
            align_corners=False,
            antialias=True
        )

        total_loss = mse(out_lr, img_lr_torch)
        total_loss.backward()

        if out_avg is None:
            out_avg = out.detach().clone()
        else:
            out_avg = (
                out_avg * exp_weight
                + out.detach() * (1 - exp_weight)
            )

        if i % 50 == 0:
            print('Iteration:', i, 'Loss:', total_loss.item(), flush=True)

        i += 1
        return total_loss

    p = get_params(OPT_OVER, net, net_input)
    optimize(OPTIMIZER, p, closure, LR, num_iter)

    with torch.no_grad():
        out_np = np.clip(
            torch_to_np(net(net_input_saved)),
            0,
            1
        )

    dip_metrics = evaluate_image(img_hr_np, out_np)
    bicubic_metrics = evaluate_image(img_hr_np, bicubic_np)

    if PLOT:
        plot_image_grid(
            [img_hr_np, out_np],
            factor=6,
            nrow=2
        )

        plt.show()

    result = {
        "image_id": image_id,
        "learning_rate": learning_rate,
        "iterations": num_iterations,
        "noise_std": noise_std, 

        "psnr": dip_metrics["psnr"],
        "ssim": dip_metrics["ssim"],
        "lpips": dip_metrics["lpips"],

        "bicubic_psnr": bicubic_metrics["psnr"],
        "bicubic_ssim": bicubic_metrics["ssim"],
        "bicubic_lpips": bicubic_metrics["lpips"],
        "scale": scale
    }

    if return_images:
        result.update({
            "_lr_np": img_lr_np,
            "_lr_noisy_np": img_lr_noisy_np,
            "_hr_np": img_hr_np,
            "_out_np": out_np,
            "_bicubic_np": bicubic_np
        })

    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", type=int, default=8, choices=[8, 16])
    parser.add_argument("--iters", type=int, default=500)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--noise_std", type=float, default=0.0)
    args = parser.parse_args()

    PLOT = False
    
    image_ids = eval_ids 

    results_dir = Path("results/dip")
    figures_dir = results_dir / "figures"

    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    experiment_name = (
        f"x{args.scale}_noise{args.noise_std}"
        f"_lr{args.lr}_iters{args.iters}"
    )

    csv_path = results_dir / f"dip_{experiment_name}.csv"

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

        result = run_dip(
            image_id=image_id,
            learning_rate=args.lr,
            num_iterations=args.iters,
            return_images=True,
            noise_std=args.noise_std,
            scale=args.scale
        )

        # save qualitative comparison
        fig, axes = plt.subplots(1, 4, figsize=(14, 4))

        panels = [
            ("LR input", result["_lr_noisy_np"]),
            ("Bicubic", result["_bicubic_np"]),
            ("DIP", result["_out_np"]),
            ("Ground Truth", result["_hr_np"])
        ]

        for ax, (title, img) in zip(axes, panels):
            ax.imshow(img.transpose(1, 2, 0))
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

        metrics = {
            k: v for k, v in result.items()
            if not k.startswith("_")
        }

        results.append(metrics)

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

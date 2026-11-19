from __future__ import print_function
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from models import *
import lpips
import torch
import torch.optim
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from utils.denoising_utils import *

if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')
print('Device:', device)

imsize = -1
lpips_fn = lpips.LPIPS(net='alex').to(device)
PLOT = True


def run_dip(image_id, learning_rate=0.01, num_iterations=2000):
    scale = 8
    crop_size = 32

    split = 'train' if int(image_id) <= 800 else 'valid'
    fname_lr = f'data/DIV2K_{split}_LR_x8/{image_id}x8.png'
    fname_hr = f'data/DIV2K_{split}_HR/{image_id}.png'

    img_lr_pil = get_image(fname_lr, imsize)[0]
    img_hr_pil = get_image(fname_hr, imsize)[0]

    img_lr_pil = img_lr_pil.crop(
        (0, 0, crop_size, crop_size)
    )

    img_hr_pil = img_hr_pil.crop(
        (0, 0, crop_size * scale, crop_size * scale)
    )

    img_lr_np = pil_to_np(img_lr_pil)
    img_hr_np = pil_to_np(img_hr_pil)

    img_lr_torch = np_to_torch(img_lr_np).to(device)

    print('LR shape:', img_lr_np.shape)
    print('HR shape:', img_hr_np.shape)

    assert img_lr_np.shape[-2:] == (32, 32)
    assert img_hr_np.shape[-2:] == (256, 256)

    if PLOT:
        ig, axes = plt.subplots(1, 2, figsize=(10, 5))

        axes[0].imshow(img_lr_np.transpose(1, 2, 0))
        axes[0].set_title("Low Resolution (32x32)")
        axes[0].axis("off")

        axes[1].imshow(img_hr_np.transpose(1, 2, 0))
        axes[1].set_title("High Resolution (256x256)")
        axes[1].axis("off")

        plt.tight_layout()
        plt.show()

    # Setting up training parameters
    INPUT = 'noise'
    pad = 'reflection'
    OPT_OVER = 'net'
    reg_noise_std = 1. / 30.
    LR = learning_rate
    OPTIMIZER = 'adam'
    show_every = 100
    exp_weight = 0.99
    num_iter = num_iterations
    input_depth = 32
    figsize = 4

    # Network structure (same lab skip network).
    net = get_net(input_depth, 'skip', pad,
                skip_n33d=128,
                skip_n33u=128,
                skip_n11=4,
                num_scales=5,
                upsample_mode='bilinear').to(device)


    net_input = get_noise(
        input_depth,
        INPUT,
        (img_hr_pil.size[1], img_hr_pil.size[0])
    ).to(device).detach()

    s = sum(np.prod(list(p.size())) for p in net.parameters())
    print('Number of params: %d' % s)

    mse = torch.nn.MSELoss().to(device)

    net_input_saved = net_input.detach().clone()
    noise = net_input.detach().clone()
    out_avg = None

    i = 0

    def closure():
        nonlocal i, out_avg, net_input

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

        out_np = np.clip(
            torch_to_np(out),
            0,
            1
        )

        psnr_gt = peak_signal_noise_ratio(
            img_hr_np,
            out_np,
            data_range=1.0
        )

        if PLOT and i % 10 == 0:
            out_np = np.clip(
                torch_to_np(out),
                0,
                1
            )
            
            psnr_gt = peak_signal_noise_ratio(
                img_hr_np,
                out_np,
                data_range=1.0
            )
            
            print(
                'Iteration:', i,
                'Loss:', total_loss.item(),
                'PSNR_gt:', psnr_gt
            )

        # adding 
        ''' if PLOT and i % show_every == 0:
            plot_image_grid(
                [
                    np.clip(img_hr_np, 0, 1),
                    np.clip(torch_to_np(out_avg), 0, 1)
                ],
                factor=figsize,
                nrow=2
            ) '''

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

    final_psnr = peak_signal_noise_ratio(
        img_hr_np,
        out_np,
        data_range=1.0
    )

    final_ssim = structural_similarity(
        img_hr_np,
        out_np,
        data_range=1.0,
        channel_axis=0
    )

    a = torch.from_numpy(img_hr_np).float().unsqueeze(0).to(device) * 2 - 1
    b = torch.from_numpy(out_np).float().unsqueeze(0).to(device) * 2 - 1
    with torch.no_grad():
        final_lpips = lpips_fn(a, b).item()
    
    print('Final PSNR:', final_psnr)
    print('Final SSIM:', final_ssim)
    print('Final LPIPS:', final_lpips)

    if PLOT:
        plot_image_grid(
            [img_hr_np, out_np],
            factor=6,
            nrow=2
        )

        plt.show()

    return {
        "image_id": image_id,
        "learning_rate": learning_rate,
        "iterations": num_iterations,
        "psnr": final_psnr,
        "ssim": final_ssim,
        "lpips": final_lpips
    }

if __name__ == "__main__":
    image_ids = [f"{i:04d}" for i in range(1, 11)]  

    results = []

    for image_id in image_ids:
        print(f"\nRunning DIP on image {image_id}")

        result = run_dip(
            image_id=image_id,
            learning_rate=0.01,
            num_iterations=500
        )

        results.append(result)

    df = pd.DataFrame(results)

    print("\nResults:")
    print(df)

    print("\nMean PSNR:", df["psnr"].mean())
    print("\nMean SSIM:", df["ssim"].mean())
    print("\nMean LPIPS:", df["lpips"].mean())

    df.to_csv("dip_results.csv", index=False)

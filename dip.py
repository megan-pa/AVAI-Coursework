from __future__ import print_function
import matplotlib.pyplot as plt
import numpy as np
from models import *
import torch
import torch.optim
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio
from utils.denoising_utils import *

# Set up device (the original lab used CUDA in Colab).
if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')
print('Device:', device)

imsize = -1
PLOT = True

scale = 8
crop_size = 32

# Choose an image from DIV2K (change this to your image path).
fname_lr = 'data/DIV2K_train_LR_x8/0003x8.png'
fname_hr = 'data/DIV2K_train_HR/0003.png'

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
    plot_image_grid(
        [img_lr_np, img_hr_np], 
        factor=4, 
        nrow=2
    )

# Set up training parameters (same as lab).
INPUT = 'noise'
pad = 'reflection'
OPT_OVER = 'net'
reg_noise_std = 1. / 30.
LR = 0.01
OPTIMIZER = 'adam'
show_every = 100
exp_weight = 0.99
num_iter = 500
input_depth = 3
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

# Train the network (original lab closure/optimize pattern).
net_input_saved = net_input.detach().clone()
noise = net_input.detach().clone()
out_avg = None

i = 0

def closure():
    global i, out_avg, net_input

    if reg_noise_std > 0:
        net_input = net_input_saved + (
            noise.normal_() * reg_noise_std
        )

    # Generate high-resolution reconstruction
    out = net(net_input)

    # Downscale reconstruction to low resolution
    out_lr = F.interpolate(
        out,
        size=img_lr_torch.shape[-2:],
        mode='bicubic',
        align_corners=False,
        antialias=True
    )

    # Compare against the actual low-resolution image
    total_loss = mse(out_lr, img_lr_torch)
    total_loss.backward()

    # Exponential moving average
    if out_avg is None:
        out_avg = out.detach().clone()
    else:
        out_avg = (
            out_avg * exp_weight
            + out.detach() * (1 - exp_weight)
        )

    # Evaluate against original high-resolution image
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
        print(
            'Iteration:', i,
            'Loss:', total_loss.item(),
            'PSNR_gt:', psnr_gt
        )

    if PLOT and i % show_every == 0:
        plot_image_grid(
            [
                np.clip(img_hr_np, 0, 1),
                np.clip(torch_to_np(out_avg), 0, 1)
            ],
            factor=figsize,
            nrow=2
        )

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

print('Final PSNR:', final_psnr)

plot_image_grid(
    [img_hr_np, out_np],
    factor=6,
    nrow=2
)

plt.show()
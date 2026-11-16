from __future__ import print_function
import matplotlib.pyplot as plt
import numpy as np
from models import *
import torch
import torch.optim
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
sigma = 25
sigma_ = sigma / 255.

# Choose an image from DIV2K (change this to your image path).
fname = 'data/DIV2K_valid_HR/0001x8.png'


def get_noisy_image(img_np, sigma):
    img_noisy_np = np.clip(
        img_np + np.random.normal(scale=sigma, size=img_np.shape), 0, 1
    ).astype(np.float32)
    img_noisy_pil = np_to_pil(img_noisy_np)
    return img_noisy_pil, img_noisy_np


# Load the original image and add Gaussian noise.
img_pil = crop_image(get_image(fname, imsize)[0], d=32)
img_np = pil_to_np(img_pil)
img_noisy_pil, img_noisy_np = get_noisy_image(img_np, sigma_)

if PLOT:
    plot_image_grid([img_np, img_noisy_np], 4, 6)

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
random_noise = True  # Standard DIP: fixed random input rather than noisy image input.

# Network structure (same lab skip network).
net = get_net(input_depth, 'skip', pad,
              skip_n33d=128,
              skip_n33u=128,
              skip_n11=4,
              num_scales=5,
              upsample_mode='bilinear').to(device)

if random_noise:
    net_input = get_noise(input_depth, INPUT,
                          (img_pil.size[1], img_pil.size[0])).to(device).detach()
else:
    net_input = np_to_torch(img_noisy_np).to(device)

s = sum(np.prod(list(p.size())) for p in net.parameters())
print('Number of params: %d' % s)

mse = torch.nn.MSELoss().to(device)
img_noisy_torch = np_to_torch(img_noisy_np).to(device)
img_torch = np_to_torch(img_np).to(device)

# Train the network (original lab closure/optimize pattern).
net_input_saved = net_input.detach().clone()
noise = net_input.detach().clone()
out_avg = None

i = 0

def closure():
    global i, out_avg, net_input

    if reg_noise_std > 0:
        net_input = net_input_saved + (noise.normal_() * reg_noise_std)

    out = net(net_input)

    # Exponential moving average of output, as in the lab.
    if out_avg is None:
        out_avg = out.detach()
    else:
        out_avg = out_avg * exp_weight + out.detach() * (1 - exp_weight)

    # DIP denoising must fit the noisy observation, not the clean target.
    total_loss = mse(out, img_noisy_torch)
    total_loss.backward()

    out_np = out.detach().cpu().numpy()[0]
    psnr_noisy = peak_signal_noise_ratio(img_noisy_np, out_np, data_range=1.0)
    psnr_gt = peak_signal_noise_ratio(img_np, out_np, data_range=1.0)
    psnr_gt_sm = peak_signal_noise_ratio(
        img_np, out_avg.detach().cpu().numpy()[0], data_range=1.0
    )

    if PLOT and i % 10 == 0:
        print('Iteration:', i, 'Loss:', total_loss.item(),
              'PSNR_gt:', psnr_gt, 'PSNR_gt_sm:', psnr_gt_sm)

    if PLOT and i % show_every == 0:
        plot_image_grid([np.clip(img_np, 0, 1),
                         np.clip(torch_to_np(out_avg), 0, 1)],
                        factor=figsize, nrow=2)

    i += 1
    return total_loss


p = get_params(OPT_OVER, net, net_input)
optimize(OPTIMIZER, p, closure, LR, num_iter)

# Show result (same as final lab cell).
with torch.no_grad():
    out_np = torch_to_np(net(net_input_saved))
plot_image_grid([np.clip(out_np, 0, 1), img_np], factor=13)
plt.show()
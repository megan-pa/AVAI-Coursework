import torch
from pathlib import Path
import pandas as pd
import lpips

import numpy as np
from PIL import Image
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
lpips_fn = lpips.LPIPS(net='alex').to(device)

# --- Initialisation of SIREN Layers ---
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

# --- Data Preparation ---
def get_mgrid(h, w):
    ys, xs = torch.linspace(-1, 1, h), torch.linspace(-1, 1, w)
    return torch.stack(torch.meshgrid(ys, xs, indexing='ij'), -1).reshape(-1, 2)

def load(path, size):
    img = Image.open(path).convert('RGB').crop((0, 0, size, size))
    return np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0 

def save_comparison(lr_np, out_np, hr_np, path):
    lr_t = torch.from_numpy(lr_np).unsqueeze(0)
    bicubic = F.interpolate(lr_t, size=hr_np.shape[1:], mode='bicubic', align_corners=False).clamp(0, 1)[0].numpy()
    panels = [("Bicubic (32x32 -> 256x256)", bicubic), ("INR (SIREN)", out_np), ("HR ground truth", hr_np)]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(img.transpose(1, 2, 0))
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)

def run_inr(image_id, lr=1e-4, iters=500, scale=8, crop=32):
    split = 'train' if int(image_id) <= 800 else 'valid'
    lr_np = load(f'data/DIV2K_{split}_LR_x8/{image_id}x8.png', crop)
    hr_np = load(f'data/DIV2K_{split}_HR/{image_id}.png', crop * scale)
    lr_t = torch.from_numpy(lr_np).unsqueeze(0).to(device)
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
            with torch.no_grad():
                p = peak_signal_noise_ratio(hr_np, np.clip(render()[0].cpu().numpy(), 0, 1), data_range=1.0)
                s = structural_similarity(hr_np, np.clip(render()[0].cpu().numpy(), 0, 1), data_range=1.0, channel_axis=0)
            print(f'Iter {i} loss {loss.item():.6f} PSNR {p:.2f}', flush=True)

    with torch.no_grad():
        out_np = np.clip(render()[0].cpu().numpy(), 0, 1)
        a = torch.from_numpy(hr_np).unsqueeze(0).to(device) * 2 - 1
        b = torch.from_numpy(out_np).unsqueeze(0).to(device) * 2 - 1
        lp = lpips_fn(a, b).item()

    return dict(image_id=image_id, lr=lr, iters=iters,
                psnr=peak_signal_noise_ratio(hr_np, out_np, data_range=1.0),
                ssim=structural_similarity(hr_np, out_np, data_range=1.0, channel_axis=0),
                lpips=lp,
                _lr_np=lr_np, _hr_np=hr_np, _out_np=out_np)

if __name__ == "__main__":
    results = [run_inr(f"{i:04d}") for i in range(1, 11)]

    r = results[0]
    save_comparison(r["_lr_np"], r["_out_np"], r["_hr_np"], "inr_example.png")
    print("Saved inr_example.png")
    
    for r in results:
        for k in ("_lr_np", "_hr_np", "_out_np"):
            r.pop(k)

    df = pd.DataFrame(results)
    print(df)
    print(df[['psnr', 'ssim', 'lpips']].mean())
    df.to_csv("inr_results.csv", index=False)
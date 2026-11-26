"""
EDSR (Lim et al., CVPRW 2017) for the DIV2K super-resolution coursework.
 
Covers: x8 and x16 SR, optional Gaussian noise on the LR input, training,
and evaluation (PSNR/SSIM vs. a bicubic baseline) over several noise levels.
 
Train x8 clean:
  python edsr_sr.py --mode train --scale 8 --train_dir DIV2K_train_HR \
      --val_dir DIV2K_valid_HR --out runs/x8_clean
Train x8 with noise sigma drawn from [0, 25] (on a 0-255 scale):
  python edsr_sr.py --mode train --scale 8 --sigma 0-25 --out runs/x8_noisy ...
Fine-tune x16 from the x8 weights (body is reused, new upsampler stage is random):
  python edsr_sr.py --mode train --scale 16 --init runs/x8_clean/best.pt --out runs/x16_clean ...
Evaluate over several noise levels:
  python edsr_sr.py --mode eval --ckpt runs/x8_clean/best.pt --val_dir DIV2K_valid_HR \
      --test_sigmas 0,10,25,50
"""
import argparse
import glob
import math
import os
import random
import lpips
 
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset


if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')
print('Device:', device)

lpips_fn = lpips.LPIPS(net='alex').to(device)
 
# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
 
 
class ResBlock(nn.Module):
    """conv-ReLU-conv with a (scaled) skip connection. No batch norm (EDSR)."""
 
    def __init__(self, n, res_scale):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n, n, 3, padding=1), nn.ReLU(True), nn.Conv2d(n, n, 3, padding=1)
        )
        self.res_scale = res_scale
 
    def forward(self, x):
        return x + self.body(x) * self.res_scale
 
 
class Upsampler(nn.Sequential):
    """Sub-pixel upsampling. Powers of two are built from stacked x2 stages."""
 
    def __init__(self, scale, n):
        layers = []
        if scale & (scale - 1) == 0:  # 2, 4, 8, 16 -> log2(scale) stages
            for _ in range(int(math.log2(scale))):
                layers += [nn.Conv2d(n, 4 * n, 3, padding=1), nn.PixelShuffle(2)]
        elif scale == 3:
            layers += [nn.Conv2d(n, 9 * n, 3, padding=1), nn.PixelShuffle(3)]
        else:
            raise ValueError(f"unsupported scale {scale}")
        super().__init__(*layers)
 
 
class EDSR(nn.Module):
    MEAN = (114.4, 111.5, 103.5)  # DIV2K RGB mean on a 0-255 scale
 
    def __init__(self, scale, n_blocks=16, n_feats=64, res_scale=1.0):
        super().__init__()
        self.register_buffer("mean", torch.tensor(self.MEAN).view(1, 3, 1, 1))
        self.head = nn.Conv2d(3, n_feats, 3, padding=1)
        self.body = nn.Sequential(
            *[ResBlock(n_feats, res_scale) for _ in range(n_blocks)],
            nn.Conv2d(n_feats, n_feats, 3, padding=1),
        )
        self.tail = nn.Sequential(Upsampler(scale, n_feats), nn.Conv2d(n_feats, 3, 3, padding=1))
 
    def forward(self, x):  # x: (B,3,H,W) in [0,1] -> (B,3,sH,sW) in [0,1]
        x = x * 255 - self.mean
        x = self.head(x)
        x = x + self.body(x)  # global skip over all residual blocks
        x = self.tail(x) + self.mean
        return x / 255
 
 
def load_partial(model, path):
    """Load only the tensors whose name and shape match (used for x8 -> x16)."""
    sd = torch.load(path, map_location="cpu")["model"]
    own = model.state_dict()
    ok = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    model.load_state_dict(ok, strict=False)
    print(f"initialised {len(ok)}/{len(own)} tensors from {path}")
 
 
# ----------------------------------------------------------------------------
# Degradation pipeline  (reuse these exact functions for ALL methods you compare)
# ----------------------------------------------------------------------------
 
 
def down(x, f):
    """Bicubic (anti-aliased) downscale by integer factor f. x: (B,3,H,W) in [0,1]."""
    return F.interpolate(x, scale_factor=1 / f, mode="bicubic", antialias=True).clamp(0, 1)
 
 
def quantise(x):
    return (x * 255).round() / 255  # mimic saving the LR image as an 8-bit PNG
 
 
def make_lr(hr, scale):
    if scale == 16:  # brief: take the x8 image and downscale it by 2 again
        return quantise(down(quantise(down(hr, 8)), 2))
    return quantise(down(hr, scale))
 
 
def add_noise(lr, sigma, gen=None):
    """Additive white Gaussian noise; sigma is on the 0-255 scale."""
    if sigma <= 0:
        return lr
    noise = torch.randn(lr.shape, generator=gen) * (sigma / 255)
    return (lr + noise).clamp(0, 1)
 
 
def degrade(hr, scale, sigma, seed=None):
    """Deterministic when seed is given, so every method sees identical noisy inputs."""
    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    return add_noise(make_lr(hr, scale), sigma, gen)
 
 
# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
 
 
def load_img(path):
    return torch.from_numpy(np.array(Image.open(path).convert("RGB"))).permute(2, 0, 1).float() / 255
 
 
class TrainSet(Dataset):
    """Random HR crops; LR (+ noise) is generated on the fly."""
 
    def __init__(self, folder, scale, lr_patch, sigma_range, reps=20):
        self.files = sorted(glob.glob(os.path.join(folder, "*.png")))
        assert self.files, f"no PNGs found in {folder}"
        self.scale, self.lr_patch, self.sigma_range, self.reps = scale, lr_patch, sigma_range, reps
 
    def __len__(self):
        return len(self.files) * self.reps  # each image yields `reps` random crops per epoch
 
    def __getitem__(self, i):
        hr = load_img(self.files[i % len(self.files)])
        p = self.lr_patch * self.scale
        _, h, w = hr.shape
        assert min(h, w) >= p, f"HR patch {p}px larger than image; lower --lr_patch"
        y, x = random.randint(0, h - p), random.randint(0, w - p)
        hr = hr[:, y : y + p, x : x + p]
        if random.random() < 0.5:
            hr = hr.flip(2)
        if random.random() < 0.5:
            hr = hr.flip(1)
        if random.random() < 0.5:
            hr = hr.transpose(1, 2)
        sigma = random.uniform(*self.sigma_range)
        lr = add_noise(make_lr(hr[None], self.scale), sigma)[0]
        return lr, hr.contiguous()
 
 
class ValSet(Dataset):
    def __init__(self, folder, n=None):
        self.files = sorted(glob.glob(os.path.join(folder, "*.png")))[:n]
        assert self.files, f"no PNGs found in {folder}"
 
    def __len__(self):
        return len(self.files)
 
    def __getitem__(self, i):
        hr = load_img(self.files[i])
        h, w = hr.shape[1:]
        return hr[:, : h // 16 * 16, : w // 16 * 16], i  # crop to a multiple of 16 (same HR for x8/x16)
 
 
# ----------------------------------------------------------------------------
# Metrics / evaluation
# ----------------------------------------------------------------------------
 
 
def rgb2y(x):  # BT.601 luma as used by most SR papers; x: (B,3,H,W) in [0,1]
    return (65.481 * x[:, 0] + 128.553 * x[:, 1] + 24.966 * x[:, 2] + 16) / 255
 
 
def _prep(a, b, shave, y):
    if y:
        a, b = rgb2y(a), rgb2y(b)
    return a[..., shave:-shave, shave:-shave], b[..., shave:-shave, shave:-shave]
 
 
def psnr(a, b, shave, y=False):
    a, b = _prep(a, b, shave, y)
    return 10 * math.log10(1 / max(((a - b) ** 2).mean().item(), 1e-10))
 
 
def ssim(a, b, shave, y=False):
    if ssim_fn is None:
        return float("nan")
    a, b = _prep(a, b, shave, y)
    a, b = a[0].cpu().numpy(), b[0].cpu().numpy()
    if y:
        return ssim_fn(a, b, data_range=1.0)
    return ssim_fn(a.transpose(1, 2, 0), b.transpose(1, 2, 0), channel_axis=2, data_range=1.0)
 
 
@torch.no_grad()
def evaluate(model, ds, scale, sigma, device, y=False, bicubic=False):
    """Returns mean (PSNR, SSIM). Noise is seeded per image, so it is reproducible."""
    model.eval()
    ps, ss = [], []
    for hr, i in ds:
        hr = hr[None]
        lr = degrade(hr, scale, sigma, seed=1000 + i).to(device)
        if bicubic:
            sr = F.interpolate(lr, scale_factor=scale, mode="bicubic")
        else:
            sr = model(lr)
        sr = quantise(sr.clamp(0, 1)).cpu()
        ps.append(psnr(sr, hr, scale, y))
        ss.append(ssim(sr, hr, scale, y))
    return float(np.mean(ps)), float(np.mean(ss))
 
 
# ----------------------------------------------------------------------------
# Train / eval entry points
# ----------------------------------------------------------------------------
 
 
def parse_sigma(s):  # "25" -> (25, 25);  "0-50" -> (0, 50)
    a, _, b = s.partition("-")
    return float(a), float(b or a)
 
 
def train(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    model = EDSR(args.scale, args.blocks, args.feats, args.res_scale).to(dev)
    if args.init:
        load_partial(model, args.init)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"EDSR x{args.scale}: {n_params / 1e6:.2f}M parameters on {dev}")
 
    sigma_range = parse_sigma(args.sigma)
    train_set = TrainSet(args.train_dir, args.scale, args.lr_patch, sigma_range)
    loader = DataLoader(
        train_set, batch_size=args.batch, shuffle=True, drop_last=True,
        num_workers=args.workers, persistent_workers=args.workers > 0,
    )
    val_set = ValSet(args.val_dir, args.n_val)
    val_sigma = sum(sigma_range) / 2
 
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=args.lr_step, gamma=0.5)
    step, best = 0, -1.0
    while step < args.iters:
        for lr_img, hr in loader:
            model.train()
            loss = F.l1_loss(model(lr_img.to(dev)), hr.to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if step % 100 == 0:
                print(f"step {step}/{args.iters}  L1 {loss.item():.4f}")
            if step % args.val_every == 0 or step == args.iters:
                p, s = evaluate(model, val_set, args.scale, val_sigma, dev, args.y_channel)
                print(f"  val (sigma={val_sigma:g}) PSNR {p:.2f}  SSIM {s:.4f}")
                state = {"model": model.state_dict(), "args": vars(args), "step": step}
                torch.save(state, os.path.join(args.out, "last.pt"))
                if p > best:
                    best = p
                    torch.save(state, os.path.join(args.out, "best.pt"))
            if step >= args.iters:
                break
 
 
def run_eval(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu")
    a = ck["args"]
    model = EDSR(a["scale"], a["blocks"], a["feats"], a["res_scale"]).to(dev)
    model.load_state_dict(ck["model"])
    ds = ValSet(args.val_dir)
    print(f"x{a['scale']} model, trained sigma={a['sigma']}, {'Y' if args.y_channel else 'RGB'} metrics")
    print("test sigma |  EDSR PSNR/SSIM   | bicubic PSNR/SSIM")
    for s in [float(v) for v in args.test_sigmas.split(",")]:
        p, q = evaluate(model, ds, a["scale"], s, dev, args.y_channel)
        bp, bq = evaluate(model, ds, a["scale"], s, dev, args.y_channel, bicubic=True)
        print(f"{s:>10g} | {p:6.2f} / {q:.4f} | {bp:6.2f} / {bq:.4f}")
 
 
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "eval"], required=True)
    ap.add_argument("--scale", type=int, default=8)
    ap.add_argument("--train_dir", default="DIV2K_train_HR")
    ap.add_argument("--val_dir", default="DIV2K_valid_HR")
    ap.add_argument("--out", default="runs/edsr")
    ap.add_argument("--init", default=None, help="checkpoint to initialise from (fine-tuning)")
    ap.add_argument("--ckpt", default=None, help="checkpoint to evaluate")
    ap.add_argument("--sigma", default="0", help="train noise, e.g. 0, 25 or 0-50 (0-255 scale)")
    ap.add_argument("--test_sigmas", default="0,10,25,50")
    ap.add_argument("--blocks", type=int, default=16)
    ap.add_argument("--feats", type=int, default=64)
    ap.add_argument("--res_scale", type=float, default=1.0)  # use 0.1 for the 256-feature model
    ap.add_argument("--lr_patch", type=int, default=32)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--iters", type=int, default=100_000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr_step", type=int, default=50_000)
    ap.add_argument("--val_every", type=int, default=5_000)
    ap.add_argument("--n_val", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--y_channel", action="store_true", help="PSNR/SSIM on the Y channel")
    args = ap.parse_args()
    train(args) if args.mode == "train" else run_eval(args)


        
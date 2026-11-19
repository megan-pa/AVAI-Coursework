import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision.utils import save_image, make_grid
from torchvision.datasets import MNIST
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import numpy as np
import math
import time
import random
from pathlib import Path
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import lpips

print(torch.__version__, torch.version.cuda, torch.cuda.is_available())
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

lpips_model = lpips.LPIPS(net="alex").to(DEVICE)
lpips_model.eval()

class DIV2KDataset(Dataset):
    def __init__(self, hr_dir, lr_dir, crop_size=128, scale=8, train=True):
        self.hr_dir = Path(hr_dir)
        self.lr_dir = Path(lr_dir)
        self.crop_size = crop_size
        self.scale = scale
        self.to_tensor = transforms.ToTensor()
        self.train = train

        self.image_ids = sorted(
            path.stem for path in self.hr_dir.glob("*.png")
        )

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]

        lr_path = self.lr_dir / f"{image_id}x8.png"
        hr_path = self.hr_dir / f"{image_id}.png"

        lr_image = Image.open(lr_path).convert("RGB")
        hr_image = Image.open(hr_path).convert("RGB")

        lr_crop_size = self.crop_size // self.scale

        if self.train:
            left = random.randint(0, lr_image.width - lr_crop_size)
            top = random.randint(0, lr_image.height - lr_crop_size)
        else:
            left = (lr_image.width - lr_crop_size) // 2
            right = (lr_image.height - lr_crop_size) // 2

        lr_image = lr_image.crop((
            left,
            top,
            left + lr_crop_size,
            top + lr_crop_size
        ))

        hr_image = hr_image.crop((
            left * self.scale,
            top * self.scale,
            (left + lr_crop_size) * self.scale,
            (top + lr_crop_size) * self.scale
        ))

        lr_image = self.to_tensor(lr_image)
        hr_image = self.to_tensor(hr_image)

        lr_image = F.interpolate(
            lr_image.unsqueeze(0),
            size=(self.crop_size, self.crop_size),
            mode="bicubic",
            align_corners=False
        ).squeeze(0).clamp(0, 1)

        return lr_image, hr_image

train_dataset = DIV2KDataset(
    "data/DIV2K_train_HR",
    "data/DIV2K_train_LR_x8",
    crop_size=128,
    scale=8
)

val_dataset = DIV2KDataset(
    "data/DIV2K_val_HR",
    "data/DIV2K_val_LR_x8",
    crop_size=128,
    scale=8,
    train=False
)

train_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=4,
    shuffle=False
)

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb

class ConvBlock(nn.Conv2d):
    def __init__(self, in_channels, out_channels, kernel_size, activation_fn=None, drop_rate=0.,
                    stride=1, padding='same', dilation=1, groups=1, bias=True, gn=False, gn_groups=8):
        
        if padding == 'same':
            padding = kernel_size // 2 * dilation

        super(ConvBlock, self).__init__(in_channels, out_channels, kernel_size,
                                            stride=stride, padding=padding, dilation=dilation,
                                            groups=groups, bias=bias)

        self.activation_fn = nn.SiLU() if activation_fn else None
        self.group_norm = nn.GroupNorm(gn_groups, out_channels) if gn else None
        
    def forward(self, x, time_embedding=None, residual=False):
        if residual:
            x = x + time_embedding
            y = x
            x = super(ConvBlock, self).forward(x)
            y = y + x
        else:
            y = super(ConvBlock, self).forward(x)
        y = self.group_norm(y) if self.group_norm is not None else y
        y = self.activation_fn(y) if self.activation_fn is not None else y
        return y

class Denoiser(nn.Module):
    def __init__(self, image_resolution, hidden_dims=[256, 256], diffusion_time_embedding_dim = 256, n_times=1000):
        super(Denoiser, self).__init__()
        _, _, img_C = image_resolution
        self.time_embedding = SinusoidalPosEmb(diffusion_time_embedding_dim)
        self.in_project = ConvBlock(img_C * 2, hidden_dims[0], kernel_size=7)
        self.time_project = nn.Sequential(
                                 ConvBlock(diffusion_time_embedding_dim, hidden_dims[0], kernel_size=1, activation_fn=True),
                                 ConvBlock(hidden_dims[0], hidden_dims[0], kernel_size=1))
        self.convs = nn.ModuleList([ConvBlock(in_channels=hidden_dims[0], out_channels=hidden_dims[0], kernel_size=3)])
        for idx in range(1, len(hidden_dims)):
            self.convs.append(ConvBlock(hidden_dims[idx-1], hidden_dims[idx], kernel_size=3, dilation=3**((idx-1)//2),
                                                    activation_fn=True, gn=True, gn_groups=8))                                                     
        self.out_project = ConvBlock(hidden_dims[-1], out_channels=img_C, kernel_size=3)    
        
    def forward(self, perturbed_x, diffusion_timestep, lr_images):
        y = torch.cat([perturbed_x, lr_images], dim=1)
        diffusion_embedding = self.time_embedding(diffusion_timestep)
        diffusion_embedding = self.time_project(diffusion_embedding.unsqueeze(-1).unsqueeze(-2)) 
        y = self.in_project(y)
        for i in range(len(self.convs)):
            y = self.convs[i](y, diffusion_embedding, residual = True) 
        y = self.out_project(y)   
        return y

class Diffusion(nn.Module):
    def __init__(self, model, image_resolution=[28, 28, 1], n_times=1000, beta_minmax=[1e-4, 2e-2], device='cuda'):
        super(Diffusion, self).__init__()
        self.n_times = n_times
        self.img_H, self.img_W, self.img_C = image_resolution
        self.model = model
        # Define linear variance schedule (betas)
        beta_1, beta_T = beta_minmax
        betas = torch.linspace(start=beta_1, end=beta_T, steps=n_times).to(device) # follows DDPM paper: cosine function instead of linear?
        self.sqrt_betas = torch.sqrt(betas)                             
        # Define alphas for forward diffusion process
        self.alphas = 1 - betas
        self.sqrt_alphas = torch.sqrt(self.alphas)
        alpha_bars = torch.cumprod(self.alphas, dim=0)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1-alpha_bars)
        self.sqrt_alpha_bars = torch.sqrt(alpha_bars)
        self.device = device
    
    def extract(self, a, t, x_shape):
        # Extract the specific values for the batch of time-steps `t`
        b, *_ = t.shape
        out = a.gather(-1, t)
        return out.reshape(b, *((1,) * (len(x_shape) - 1)))
    
    def scale_to_minus_one_to_one(self, x):
        # Scale input `x` from [0, 1] to [-1, 1]
        return x * 2 - 1
    
    def reverse_scale_to_zero_to_one(self, x):
        # Scale input `x` from [-1, 1] back to [0, 1]
        return (x + 1) * 0.5
    
    def make_noisy(self, x_zeros, t): 
        # Perturb `x_0` into `x_t` (forward diffusion process)
        epsilon = torch.randn_like(x_zeros).to(self.device)
        sqrt_alpha_bar = self.extract(self.sqrt_alpha_bars, t, x_zeros.shape)
        sqrt_one_minus_alpha_bar = self.extract(self.sqrt_one_minus_alpha_bars, t, x_zeros.shape)
        # Let's make noisy sample!: i.e., Forward process with fixed variance schedule
        #      i.e., sqrt(alpha_bar_t) * x_zero + sqrt(1-alpha_bar_t) * epsilon
        noisy_sample = x_zeros * sqrt_alpha_bar + epsilon * sqrt_one_minus_alpha_bar
        return noisy_sample.detach(), epsilon
    
    def forward(self, x_zeros, lr_images):
        x_zeros = self.scale_to_minus_one_to_one(x_zeros)
        lr_images = self.scale_to_minus_one_to_one(lr_images)
        B, _, _, _ = x_zeros.shape
        # 1. Randomly select a diffusion time-step `t`
        t = torch.randint(low=0, high=self.n_times, size=(B,)).long().to(self.device)
        # 2. Forward diffusion: perturb `x_zeros` using the fixed variance schedule
        perturbed_images, epsilon = self.make_noisy(x_zeros, t)
        # 3. Predict the noise (`epsilon`) given the perturbed image at time-step `t`
        pred_epsilon = self.model(perturbed_images, t, lr_images)
        return perturbed_images, epsilon, pred_epsilon
    
    def denoise_at_t(self, x_t, timestep, t, lr_images):
        B, _, _, _ = x_t.shape
        # Generate random noise `z` for sampling, except for the final step (`t=0`)
        if t > 0:
            z = torch.randn_like(x_t).to(self.device)
        else:
            z = torch.zeros_like(x_t).to(self.device)
        # at inference, we use predicted noise(epsilon) to restore perturbed data sample.
        # Use the model to predict noise (`epsilon_pred`) given `x_t` at `timestep`
        epsilon_pred = self.model(x_t, timestep, lr_images)
        alpha = self.extract(self.alphas, timestep, x_t.shape)
        sqrt_alpha = self.extract(self.sqrt_alphas, timestep, x_t.shape)
        sqrt_one_minus_alpha_bar = self.extract(self.sqrt_one_minus_alpha_bars, timestep, x_t.shape)
        sqrt_beta = self.extract(self.sqrt_betas, timestep, x_t.shape)
        # denoise at time t, denoise `x_t` to estimate `x_{t-1}`
        x_t_minus_1 = 1 / sqrt_alpha * (x_t - (1-alpha)/sqrt_one_minus_alpha_bar*epsilon_pred) + sqrt_beta*z
        return x_t_minus_1

    @torch.no_grad()      
    def sample(self, lr_images):
        N = lr_images.shape[0]
        lr_images = self.scale_to_minus_one_to_one(lr_images)
        # Start from random noise vector `x_T`, x_0 (for simplicity, x_T declared as x_t instead of x_T)
        x_t = torch.randn(
            (N, self.img_C, self.img_H, self.img_W),
            device=lr_images.device
        )

        # Autoregressively denoise from `x_T` to `x_0`
        #     i.e., generate image from noise, x_T
        for t in range(self.n_times-1, -1, -1):
            timestep = torch.full(
                (N,), t, device=lr_images.device, dtype=torch.long
            )

            x_t = self.denoise_at_t(x_t, timestep, t, lr_images)

        x_0 = self.reverse_scale_to_zero_to_one(x_t)
        return x_0.clamp(0, 1)


# --- Model Configuration ---
# TODO potentially change the n_times to 1000 when running the full DDPM model 
config = {
    "image_resolution": [128, 128, 3],
    "hidden_dims": [64, 64],
    "diffusion_time_embedding_dim": 256,
    "n_times": 100,
    "beta_minmax": [1e-4, 2e-2],
    "learning_rate": 1e-4,
    "epochs": 10
}

model = Denoiser(
    image_resolution=config["image_resolution"],
    hidden_dims=config["hidden_dims"],
    diffusion_time_embedding_dim=config["diffusion_time_embedding_dim"],
    n_times=config["n_times"]
).to(DEVICE)

diffusion = Diffusion(
    model=model,
    image_resolution=config["image_resolution"],
    n_times=config["n_times"],
    beta_minmax=config["beta_minmax"],
    device=DEVICE
).to(DEVICE)

optimizer = optim.Adam(
    diffusion.parameters(),
    lr=config["learning_rate"]
)


# --- Training Model Loop --- 
def train(diffusion, train_loader, optimizer, epochs, device):
    diffusion.train()
    denoising_loss = nn.MSELoss()
    total_train_time = 0

    for epoch in range(epochs): 
        start_time = time.time()
        total_loss = 0.0

        for batch_idx, (lr_images, hr_images) in enumerate(train_loader):
            optimizer.zero_grad()

            lr_images = lr_images.to(device)
            hr_images = hr_images.to(device)

            noisy_input, epsilon, pred_epsilon = diffusion(
                hr_images,
                lr_images
            )

            loss = denoising_loss(pred_epsilon, epsilon)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)

        epoch_time = time.time() - start_time
        total_train_time += epoch_time

        print(
            f"Epoch [{epoch+1}/{epochs}], "
            f"Loss: {avg_loss:.6f}, "
            f"Time: {epoch_time:.2f}s"
        )

    print("Training finished!")
    print(f"Total training time: {total_train_time:.2f} seconds")

def visualise_super_resolution(lr_images, generated_images, hr_images, idx=0):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    images = [
        lr_images[idx],
        generated_images[idx],
        hr_images[idx]
    ]

    titles = [
        "LR Image",
        "Diffusion Super-Resolution",
        "HR Ground Truth"
    ]

    for ax, image, title in zip(axes, images, titles):
        image = image.detach().cpu().permute(1, 2, 0).numpy()
        ax.imshow(np.clip(image, 0, 1))
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.show()

@torch.no_grad()
def evaluate_super_resolution(generated_images, hr_images):
    psnr_scores = []
    ssim_scores = []
    lpips_scores = []

    for generated, hr in zip(generated_images, hr_images):
        generated_np = generated.detach().cpu().permute(1, 2, 0).numpy()
        hr_np = hr.detach().cpu().permute(1, 2, 0).numpy()

        generated_np = np.clip(generated_np, 0, 1)
        hr_np = np.clip(hr_np, 0, 1)

        psnr = peak_signal_noise_ratio(hr_np, generated_np, data_range=1.0)
        ssim = structural_similarity(hr_np, generated_np, channel_axis=-1, data_range=1.0)

        generated_lpips = generated.unsqueeze(0).clamp(0, 1) * 2 - 1
        hr_lpips = hr.unsqueeze(0).clamp(0, 1) * 2 - 1

        lpips_score = lpips_model(generated_lpips, hr_lpips).item()

        psnr_scores.append(psnr)
        ssim_scores.append(ssim)
        lpips_scores.append(lpips_score)

    print(f"Average PSNR:  {np.mean(psnr_scores):.2f} dB")
    print(f"Average SSIM:  {np.mean(ssim_scores):.4f}")
    print(f"Average LPIPS: {np.mean(lpips_scores):.4f}")

    return {
        "psnr": np.mean(psnr_scores),
        "ssim": np.mean(ssim_scores),
        "lpips": np.mean(lpips_scores)
    }


print("Start training DDPM...")
train(diffusion, train_loader, optimizer, config["epochs"], DEVICE)

diffusion.eval()
lr_images, hr_images = next(iter(val_loader))
lr_images = lr_images.to(DEVICE)
hr_images = hr_images.to(DEVICE)

start_time = time.time()

with torch.no_grad():
    generated_images = diffusion.sample(lr_images)

inference_time = time.time() - start_time
print(f"Inference time: {inference_time:.2f}s")

visualise_super_resolution(lr_images, generated_images, hr_images)
evaluate_super_resolution(generated_images, hr_images)

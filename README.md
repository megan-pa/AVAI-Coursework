# Single-Image Super-Resolution 
This project looks into three differing image super-resolution techniques including Deep Image Prior (DIP), Implicit Neural Representations (INR) and Zero-Shot Super-Resolution (ZSSR). These methods are evaluated against bicubic interpolations with PSNR, SSIM and LPIPS.

### Experiment Overview
- x8 image super-resolution
- Noise degradation (zero-mean Gaussian)
- Impact of downscaling (x16)

## Installation
Clone the repository: 
```bash
git clone https://github.com/megan-pa/AVAI-Coursework.git
cd AVAI-Coursework
```

## Dataset 
The DIV2K Track 1 bicubic x8 dataset was used for all evaluation. The dataset can downloaded at the following: https://data.vision.ee.ethz.ch/cvl/DIV2K/

Validation images should be placed in the 'data/' directory such that:
```
data/
├── DIV2K_valid_HR/
└── DIV2K_valid_LR_x8/
```

Images 0801-0805 are for hyperparameter tuning while 0806-0855 are used for final model observations. 32x32 low-resolution crops and 256x256 high-resolution centre crops are extracted from each image. For x16 super-resolution, LR images are downsamples further to be 16x16. 

## Running Experiments 
Experiment parameters can be changed using the following command-line arguments: 
| Argument | Description |
|---|---|
| `--scale` | Super-resolution factor (8 or 16) |
| `--lr` | Learning rate |
| `--iters` | Number of optimisation iterations |
| `--noise_std` | Standard deviation of Gaussian noise |

### Task 2.1 - x8 Super-Resolution
For DIP, INR and ZSSR respectively:
```bash
python dip.py --scale 8 --lr 0.01 --iters 500 --noise_std 0.0
python inr.py --scale 8 --lr 0.0001 --iters 500 --noise_std 0.0
python zssr.py --scale 8 --lr 0.001 --iters 500 --noise_std 0.0
```

### Task 2.2 - Noise Degradation
Noise is evaluated at three different standard deviations of 0.05, 0.10, and 0.20. For example, to evaluate DIP at noise standard deviation of 0.05: 

```bash
python dip.py --scale 8 --lr 0.01 --iters 500 --noise_std 0.05
```

### Task 2.3 - x16 Super-Resolution 
For DIP, INR and ZSSR respectively:
```bash
python dip.py --scale 16 --lr 0.01 --iters 500 --noise_std 0.0
python inr.py --scale 16 --lr 0.0001 --iters 500 --noise_std 0.0
python zssr.py --scale 16 --lr 0.001 --iters 500 --noise_std 0.0
```

## Results & Notebooks
Quantitative results are saved within CSV files and qualitative comparisons are saved as PNG images. Results are organised into method-specific directories:

```
results/
├── dip/
│   └── figures/
├── inr/
│   └── figures/
└── zssr/
    └── figures/
```

Notebooksare used for hyperparameter selection and visualisation of selected experiment results. A summary is depicted in the table below: 

| Notebook | Description |
|---|---|
| `dip_analysis.ipynb` | DIP tuning and performance analysis |
| `inr_analysis.ipynb` | INR tuning and performance analysis |
| `zssr_analysis.ipynb` | ZSSR tuning and outlier analysis |
| `models.ipynb` | Comparative analysis of all methods |

## Acknowledgements 
The DIP and INR implementations are based on code provided by the AVAI lab sessions, including the model and utils directories with supporting helper functions and architecture structure: https://github.com/UoB-CS-AVAI

ZSSR was based on the implementation by Shocher et al.: https://github.com/assafshocher/ZSSR

Full project references can be found in the coursework report. 
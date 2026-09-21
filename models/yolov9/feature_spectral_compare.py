"""
Feature-map frequency-spectrum comparison: gelan-s (CNN baseline) vs
structinit (Hyena, best), at each detection scale (P3/P4/P5).

This is the "fair" spectral comparison companion to kernel_spectral_analysis.py.
That script only looks at Hyena's own learned kernel (no baseline possible --
GELAN-S has no equivalent implicit kernel, and comparing kernel-to-kernel
would mean comparing a 3x3 conv weight's spectrum to a 160x160 implicit
kernel's spectrum, which is trivially different by construction, not a
meaningful architectural comparison).

Here we instead compare the ACTUAL FEATURE MAPS each model produces, at
matching stages, on real images -- both models produce a (C,H,W) activation
tensor at P3/P4/P5 regardless of internal mechanism, so this is a genuine
apples-to-apples comparison. Same idea as Park & Kim, "How Do Vision
Transformers Work?" (2022), which compares ViT vs CNN feature-map Fourier
spectra to show ViTs behave more like low-pass filters.

Method: forward pass only (no backward/gradients needed, much cheaper than
erf_compare.py). For each image, at each scale, take the 2D FFT of each
channel's feature map, average |FFT|^2 over channels (same convention as
kernel_spectral_analysis.py), then average that PSD over all images.
Produces both 2D PSD heatmaps and radially-averaged 1D PSD curves with
BOTH models overlaid per scale, for direct visual comparison.

Run from models/yolov9/:
    python feature_spectral_compare.py --n-images 1000 --img-size 640 --output-dir erf_results
"""
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument('--n-images', type=int, default=1000)
parser.add_argument('--img-size', type=int, default=640)
parser.add_argument('--output-dir', type=str, default='erf_results')
parser.add_argument('--cpu-threads', type=int, default=8)
args = parser.parse_args()

os.environ.setdefault('OMP_NUM_THREADS', str(args.cpu_threads))
os.environ.setdefault('OPENBLAS_NUM_THREADS', str(args.cpu_threads))
os.environ.setdefault('MKL_NUM_THREADS', str(args.cpu_threads))

import sys
sys.path.insert(0, os.path.dirname(__file__))

import cv2
import numpy as np
import torch
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from models.yolo import Model

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
if DEVICE == 'cpu':
    torch.set_num_threads(args.cpu_threads)
print(f'Using device: {DEVICE}')

SCALES = [(15, 'P3'), (18, 'P4'), (21, 'P5')]
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
YOLO_ROOT = os.path.dirname(os.path.abspath(__file__))

MODELS = {
    'gelan-s (CNN baseline)': (
        f'{YOLO_ROOT}/models/detect/gelan-s.yaml',
        f'{YOLO_ROOT}/train/gelan-s-baseline-100ep-cocosmall-seed1/weights/best.pt',
    ),
    'structinit (Hyena, best)': (
        f'{YOLO_ROOT}/models/detect/gelan-s-hyena-full-simple-concat-gate-fusegate-structinit.yaml',
        f'{YOLO_ROOT}/train/gelan-s-hyena-full-simple-concat-gate-fusegate-structinit-100ep-cocosmall/weights/best.pt',
    ),
}

COCO_ROOT = f'{REPO_ROOT}/data/coco'
with open(f'{COCO_ROOT}/val2017_small.txt') as f:
    img_rel_paths = [l.strip().lstrip('./') for l in f.readlines()[:args.n_images]]

os.makedirs(args.output_dir, exist_ok=True)
RESULTS_PATH = os.path.join(args.output_dir, 'feature_spectral_results.npy')


def load_model(cfg, ckpt_path):
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    m = Model(cfg, ch=3, nc=80)
    sd = ckpt['model'].float().state_dict() if hasattr(ckpt['model'], 'state_dict') else ckpt['model']
    m.load_state_dict(sd, strict=False)
    m.eval()
    return m.to(DEVICE)


def load_image(rel):
    im = cv2.imread(f'{COCO_ROOT}/{rel}')
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    im = cv2.resize(im, (args.img_size, args.img_size))
    t = torch.from_numpy(im.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).contiguous()
    return t


def radial_average(psd_2d):
    H, W = psd_2d.shape
    cy, cx = H // 2, W // 2
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2).astype(np.int32)
    r_max = r.max()
    profile = np.zeros(r_max + 1)
    counts = np.zeros(r_max + 1)
    np.add.at(profile, r.flatten(), psd_2d.flatten())
    np.add.at(counts, r.flatten(), 1)
    return profile / np.maximum(counts, 1)


@torch.no_grad()
def compute_feature_psd(model, layer_idx, rel_paths):
    # forward-pass only -- no gradients needed, much cheaper than ERF
    psd_sum = None
    H = W = None
    for rel in tqdm(rel_paths, desc='  images', unit='img'):
        x = load_image(rel).to(DEVICE)
        captured = {}
        def hook(mod, inp, out):
            captured['feat'] = out
        handle = model.model[layer_idx].register_forward_hook(hook)
        _ = model(x)
        handle.remove()
        feat = captured['feat'][0].cpu().numpy()  # (C, H, W)
        C, H, W = feat.shape
        img_psd = np.zeros((H, W))
        for c in range(C):
            F = np.fft.fftshift(np.fft.fft2(feat[c]))
            img_psd += np.abs(F) ** 2
        img_psd /= C
        psd_sum = img_psd if psd_sum is None else psd_sum + img_psd
    return psd_sum / len(rel_paths), (H, W)


def main():
    print(f'Using {len(img_rel_paths)} images at {args.img_size}x{args.img_size}')

    results = {}
    if os.path.exists(RESULTS_PATH):
        results = np.load(RESULTS_PATH, allow_pickle=True).item()
        print(f'Resuming, {len(results)}/6 combos already done')

    for name, (cfg, ckpt) in MODELS.items():
        remaining = [s for s in SCALES if (name, s[1]) not in results]
        if not remaining:
            print(f'{name}: already done, skipping')
            continue
        print(f'Loading {name}...')
        model = load_model(cfg, ckpt)
        for layer_idx, scale_name in remaining:
            print(f'  computing {scale_name}...')
            psd, (H, W) = compute_feature_psd(model, layer_idx, img_rel_paths)
            radial = radial_average(psd)
            results[(name, scale_name)] = dict(psd=psd, feat_hw=(H, W), radial=radial)
            np.save(RESULTS_PATH, results, allow_pickle=True)
        del model

    models_list = list(MODELS.keys())
    scales_list = [s[1] for s in SCALES]

    # --- 2D PSD heatmap grid ---
    fig, axes = plt.subplots(2, 3, figsize=(13, 9))
    im = None
    for row, name in enumerate(models_list):
        for col, scale in enumerate(scales_list):
            d = results[(name, scale)]
            psd_log = np.log10(d['psd'] / d['psd'].max() + 1e-8)
            ax = axes[row, col]
            im = ax.imshow(psd_log, cmap='inferno', vmin=-6, vmax=0)
            ax.set_title(f'{name}\n{scale} (feat {d["feat_hw"][0]}x{d["feat_hw"][1]})', fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axes, shrink=0.6, label='log10(normalized power)')
    fig.suptitle(f'Feature-map 2D PSD: gelan-s (CNN) vs structinit (Hyena)\n(averaged over {args.n_images} real COCO images)', fontsize=12)
    plt.savefig(os.path.join(args.output_dir, 'feature_spectral_2d.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # --- 1D radial PSD, both models overlaid per scale -- the key comparison plot ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    colors = {'gelan-s (CNN baseline)': '#4C72B0', 'structinit (Hyena, best)': '#DD8452'}
    for col, scale in enumerate(scales_list):
        ax = axes[col]
        for name in models_list:
            radial = results[(name, scale)]['radial']
            radial_log = np.log10(radial / radial.max() + 1e-8)
            ax.plot(radial_log, label=name, color=colors[name])
        ax.set_title(scale)
        ax.set_xlabel('spatial frequency (px from DC)')
        ax.set_ylabel('log10(normalized power)')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle('Radially-averaged feature-map PSD: gelan-s vs structinit', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'feature_spectral_1d_compare.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f'Done. Outputs in {args.output_dir}/: feature_spectral_2d.png, feature_spectral_1d_compare.png, feature_spectral_results.npy')


if __name__ == '__main__':
    main()

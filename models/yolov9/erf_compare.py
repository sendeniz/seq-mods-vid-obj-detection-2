"""
Effective Receptive Field (ERF) comparison: gelan-s (CNN baseline) vs the best
Hyena config (structinit), at each detection scale (P3/P4/P5).

Method (Luo et al. 2016, same convention as RepLKNet/HyenaPixel-style papers):
for each image, take the gradient of the CENTER spatial location of a chosen
feature map w.r.t. the input pixels -- that gradient magnitude map IS the
empirical receptive field. Averaged (not just single-image) over N real images
to wash out content-specific noise, per standard practice.

Precedent for image count: RepLKNet (the original, most-cited convention)
uses 1000 images @ 1024px^2 from ImageNet val; some lighter follow-ups use
50. Default here matches RepLKNet's original 1000 -- override with
--n-images for a quicker sanity check.

Produces:
  - erf_heatmaps.png       -- log-scale heatmap grid, gelan-s vs structinit, P3/P4/P5
  - erf_radius_compare.png -- bar chart of r50/r90 (px) per scale per model
  - results.npy            -- raw per-scale gradient maps + radius metrics (resumable)

Run from models/yolov9/:
    python erf_compare.py --n-images 1000 --img-size 640 --output-dir erf_results
"""
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument('--n-images', type=int, default=1000)
parser.add_argument('--img-size', type=int, default=640)
parser.add_argument('--output-dir', type=str, default='erf_results')
parser.add_argument('--cpu-threads', type=int, default=8, help='only used if no GPU available')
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
RESULTS_PATH = os.path.join(args.output_dir, 'results.npy')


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


def compute_erf(model, layer_idx, rel_paths):
    # one image at a time, loaded lazily from disk -- keeps peak memory low even at
    # n-images=1000 (a preloaded 1000x1024x1024x3 float32 batch alone would be ~12.6GB)
    n = len(rel_paths)
    acc = None
    H = W = None
    for rel in tqdm(rel_paths, desc='  images', unit='img'):
        x = load_image(rel).to(DEVICE).requires_grad_(True)
        captured = {}
        def hook(mod, inp, out):
            captured['feat'] = out
        handle = model.model[layer_idx].register_forward_hook(hook)
        model.zero_grad(set_to_none=True)
        _ = model(x)
        handle.remove()
        feat = captured['feat']
        _, C, H, W = feat.shape
        ch, cw = H // 2, W // 2
        target = feat[:, :, ch, cw].sum()
        target.backward()
        grad = x.grad.detach().abs().sum(dim=1)[0].cpu().numpy()
        acc = grad if acc is None else acc + grad
        del x, feat, target, captured
    return acc / n, (H, W)


def radius_containing_fraction(erf_map, frac=0.5):
    H, W = erf_map.shape
    cy, cx = H / 2, W / 2
    yy, xx = np.mgrid[0:H, 0:W]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    order = np.argsort(dist.flatten())
    d_sorted = dist.flatten()[order]
    v_sorted = erf_map.flatten()[order]
    cum = np.cumsum(v_sorted)
    total = cum[-1]
    if total <= 0:
        return float('nan')
    idx = min(np.searchsorted(cum, frac * total), len(d_sorted) - 1)
    return d_sorted[idx]


def main():
    print(f'Using {len(img_rel_paths)} images at {args.img_size}x{args.img_size} (loaded lazily per-image)')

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
            erf, (H, W) = compute_erf(model, layer_idx, img_rel_paths)
            r50 = radius_containing_fraction(erf, 0.5)
            r90 = radius_containing_fraction(erf, 0.9)
            results[(name, scale_name)] = dict(erf=erf, feat_hw=(H, W), r50=r50, r90=r90, img_size=args.img_size)
            print(f'  {scale_name} (feat {H}x{W}): r50={r50:.1f}px  r90={r90:.1f}px')
            np.save(RESULTS_PATH, results, allow_pickle=True)
        del model

    # --- heatmap grid ---
    models_list = list(MODELS.keys())
    scales_list = [s[1] for s in SCALES]
    fig, axes = plt.subplots(2, 3, figsize=(13, 9))
    im = None
    for row, name in enumerate(models_list):
        for col, scale in enumerate(scales_list):
            d = results[(name, scale)]
            erf_norm = d['erf'] / d['erf'].max()
            erf_log = np.log10(erf_norm + 1e-6)
            ax = axes[row, col]
            im = ax.imshow(erf_log, cmap='inferno', vmin=-4, vmax=0)
            ax.set_title(f'{name}\n{scale} (feat {d["feat_hw"][0]}x{d["feat_hw"][1]})  r50={d["r50"]:.0f}px r90={d["r90"]:.0f}px', fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axes, shrink=0.6, label='log10(normalized gradient magnitude)')
    fig.suptitle(f'Effective Receptive Field: gelan-s (CNN) vs structinit (Hyena)\n(averaged over {args.n_images} real COCO images, {args.img_size}px, log-scale)', fontsize=12)
    plt.savefig(os.path.join(args.output_dir, 'erf_heatmaps.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # --- quantitative bar chart: r50/r90 per scale per model ---
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.arange(len(scales_list))
    width = 0.35
    colors = {'gelan-s (CNN baseline)': '#4C72B0', 'structinit (Hyena, best)': '#DD8452'}
    for metric_idx, metric in enumerate(['r50', 'r90']):
        for m_idx, name in enumerate(models_list):
            vals = [results[(name, s)][metric] for s in scales_list]
            offset = (m_idx - 0.5) * width
            ax[metric_idx].bar(x + offset, vals, width, label=name, color=colors[name])
        ax[metric_idx].set_xticks(x); ax[metric_idx].set_xticklabels(scales_list)
        ax[metric_idx].set_ylabel(f'{metric} (px, out of {args.img_size}px image)')
        ax[metric_idx].set_title(f'{metric.upper()}: radius containing {"50" if metric == "r50" else "90"}% of gradient mass')
        ax[metric_idx].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'erf_radius_compare.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f'Done. Outputs in {args.output_dir}/: erf_heatmaps.png, erf_radius_compare.png, results.npy')


if __name__ == '__main__':
    main()

"""
Single-example Effective Receptive Field (ERF), overlaid on the actual input
photo -- the intuitive/illustrative companion to erf_compare.py's averaged,
content-agnostic heatmaps. NOT a substitute for the averaged version: a
single image's ERF is biased by that image's own content, this is for
showing a reader what the pattern looks like relative to real object scale.

Same gradient-based method as erf_compare.py, just for one (or a few)
specific images, with the result alpha-blended on top of the photo.

Run from models/yolov9/:
    python erf_single_example.py --img-size 640 --n-examples 2 --output-dir erf_results
"""
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument('--img-size', type=int, default=640)
parser.add_argument('--n-examples', type=int, default=2)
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
import matplotlib.cm as cm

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
    all_paths = [l.strip().lstrip('./') for l in f.readlines()]
EXAMPLE_PATHS = all_paths[:args.n_examples]

os.makedirs(args.output_dir, exist_ok=True)


def load_model(cfg, ckpt_path):
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    m = Model(cfg, ch=3, nc=80)
    sd = ckpt['model'].float().state_dict() if hasattr(ckpt['model'], 'state_dict') else ckpt['model']
    m.load_state_dict(sd, strict=False)
    m.eval()
    return m.to(DEVICE)


def load_image(rel_path):
    im = cv2.imread(f'{COCO_ROOT}/{rel_path}')
    im_rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    im_resized = cv2.resize(im_rgb, (args.img_size, args.img_size))
    t = torch.from_numpy(im_resized.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).contiguous()
    return t, im_resized


def compute_erf_single(model, layer_idx, img_tensor):
    x = img_tensor.clone().to(DEVICE).requires_grad_(True)
    captured = {}
    def hook(mod, inp, out):
        captured['feat'] = out
    handle = model.model[layer_idx].register_forward_hook(hook)
    model.zero_grad(set_to_none=True)
    _ = model(x)
    handle.remove()
    feat = captured['feat']
    B, C, H, W = feat.shape
    ch, cw = H // 2, W // 2
    target = feat[:, :, ch, cw].sum()
    target.backward()
    return x.grad.detach().abs().sum(dim=1)[0].cpu().numpy()


def overlay_heatmap(display_img, erf_map, alpha=0.55):
    norm = erf_map / (erf_map.max() + 1e-12)
    norm = np.log10(norm + 1e-4)
    norm = (norm - norm.min()) / (norm.max() - norm.min() + 1e-12)
    heat = (cm.inferno(norm)[..., :3] * 255).astype(np.uint8)
    base = display_img.astype(np.float32)
    blended = (1 - alpha) * base + alpha * heat.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def main():
    models_list = list(MODELS.keys())
    scales_list = [s[1] for s in SCALES]

    for ex_idx, rel_path in enumerate(tqdm(EXAMPLE_PATHS, desc='examples', unit='img')):
        img_tensor, display_img = load_image(rel_path)
        fig, axes = plt.subplots(2, 3, figsize=(13, 9))
        for row, name in enumerate(tqdm(models_list, desc='  models', leave=False)):
            cfg, ckpt = MODELS[name]
            model = load_model(cfg, ckpt)
            for col, (layer_idx, scale_name) in enumerate(SCALES):
                erf = compute_erf_single(model, layer_idx, img_tensor)
                overlay = overlay_heatmap(display_img, erf)
                ax = axes[row, col]
                ax.imshow(overlay)
                ax.set_title(f'{name}\n{scale_name}', fontsize=9)
                ax.set_xticks([]); ax.set_yticks([])
            del model
        fig.suptitle(f'Single-example ERF overlay -- {rel_path}', fontsize=12)
        plt.tight_layout()
        out_path = os.path.join(args.output_dir, f'erf_single_example_{ex_idx}.png')
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f'Saved {out_path}')


if __name__ == '__main__':
    main()

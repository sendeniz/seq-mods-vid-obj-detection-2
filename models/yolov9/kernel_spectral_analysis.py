"""
Frequency-spectrum (PSD) analysis of the learned Hyena kernels in the best
config (structinit). Hyena-only, no CNN baseline needed -- GELAN-S has no
equivalent implicit kernel to compare against (see conversation notes: a
3x3 conv kernel's spectrum is trivially support-limited and not a fair
comparison; GELAN-S achieves receptive field through depth/stacking, not
through any single learned spatial kernel).

This is the "native" analysis for this model family -- the original Hyena
paper and the Hazy Research "Safari" writeup visualize learned kernels'
frequency spectra (FFT, normalized PSD) directly as their primary evidence
for what the kernel learned, at init vs after training.

For each of the 8 Hyena modules (4 backbone HyenaBlock P2-P5, 4 neck
HyenaRepNCSPELAN4 FPN-P4/P3, PAN-P4/P5), this calls Hyena2DFilter.forward()
directly to get the REAL final kernel (post-FFN, post-decay -- exactly what
fftconv2d actually uses), then computes:
  - the kernel itself (one representative channel, spatial domain)
  - the 2D power spectral density (|FFT|^2, averaged over all channels)
  - a radially-averaged 1D PSD curve (frequency vs power, azimuthal average)

Run from models/yolov9/:
    python kernel_spectral_analysis.py --output-dir erf_results
"""
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument('--output-dir', type=str, default='erf_results')
args = parser.parse_args()

import sys
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from models.yolo import Model

YOLO_ROOT = os.path.dirname(os.path.abspath(__file__))
CFG = f'{YOLO_ROOT}/models/detect/gelan-s-hyena-full-simple-concat-gate-fusegate-structinit.yaml'
CKPT = f'{YOLO_ROOT}/train/gelan-s-hyena-full-simple-concat-gate-fusegate-structinit-100ep-cocosmall/weights/best.pt'

os.makedirs(args.output_dir, exist_ok=True)

MODULES = [
    ('backbone P2', lambda m: m.model[2].hyena_filters_fwd[0]),
    ('backbone P3', lambda m: m.model[4].hyena_filters_fwd[0]),
    ('backbone P4', lambda m: m.model[6].hyena_filters_fwd[0]),
    ('backbone P5', lambda m: m.model[8].hyena_filters_fwd[0]),
    ('neck FPN-P4', lambda m: m.model[12].cv_hyena.hyena_filters_fwd[0]),
    ('neck FPN-P3', lambda m: m.model[15].cv_hyena.hyena_filters_fwd[0]),
    ('neck PAN-P4', lambda m: m.model[18].cv_hyena.hyena_filters_fwd[0]),
    ('neck PAN-P5', lambda m: m.model[21].cv_hyena.hyena_filters_fwd[0]),
]


def load_model(cfg, ckpt_path):
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    m = Model(cfg, ch=3, nc=80)
    sd = ckpt['model'].float().state_dict() if hasattr(ckpt['model'], 'state_dict') else ckpt['model']
    m.load_state_dict(sd, strict=False)
    m.eval()
    return m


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


def main():
    model = load_model(CFG, CKPT)

    fig, axes = plt.subplots(len(MODULES), 3, figsize=(12, 3.2 * len(MODULES)))

    for row, (name, getter) in enumerate(MODULES):
        filt = getter(model)
        with torch.no_grad():
            h = filt.forward(filt.img_size, filt.img_size)  # (d_model, H, W) -- real final kernel
        h_np = h.detach().numpy()
        d_model, H, W = h_np.shape

        # representative channel: the one with the largest spatial std (most "active")
        stds = h_np.reshape(d_model, -1).std(axis=1)
        rep_ch = int(np.argmax(stds))
        kernel_2d = h_np[rep_ch]

        # 2D PSD, averaged over ALL channels for a representative, non-cherry-picked spectrum
        psd_sum = np.zeros((H, W))
        for c in range(d_model):
            F = np.fft.fftshift(np.fft.fft2(h_np[c]))
            psd_sum += np.abs(F) ** 2
        psd_avg = psd_sum / d_model
        psd_log = np.log10(psd_avg / psd_avg.max() + 1e-8)

        radial = radial_average(psd_avg)
        radial_log = np.log10(radial / radial.max() + 1e-8)

        ax0, ax1, ax2 = axes[row]
        im0 = ax0.imshow(kernel_2d, cmap='RdBu_r')
        ax0.set_title(f'{name}\nkernel (ch {rep_ch}, {H}x{W})', fontsize=9)
        ax0.set_xticks([]); ax0.set_yticks([])
        plt.colorbar(im0, ax=ax0, fraction=0.046)

        im1 = ax1.imshow(psd_log, cmap='inferno', vmin=-6, vmax=0)
        ax1.set_title(f'2D PSD (log, avg over {d_model} ch)', fontsize=9)
        ax1.set_xticks([]); ax1.set_yticks([])
        plt.colorbar(im1, ax=ax1, fraction=0.046)

        ax2.plot(radial_log)
        ax2.set_title('radially-averaged 1D PSD', fontsize=9)
        ax2.set_xlabel('spatial frequency (px from DC)')
        ax2.set_ylabel('log10(normalized power)')
        ax2.grid(alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(args.output_dir, 'kernel_spectral_analysis.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'Saved {out_path}')


if __name__ == '__main__':
    main()

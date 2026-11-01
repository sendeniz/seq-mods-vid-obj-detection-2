"""
Export several REAL channels of the same real trained kernel (filter[0], same as
kernel_surface_h.npy / kernel_bg_wide.png) as one stacked .npy array, for a "stacked
hats" 3D visualization -- multiple channels of the kernel drawn as offset, translucent
mesh surfaces, each one a real, different learned 2D pattern (same operator, different
output channel), not synthetic variation.

Channel selection matches export_kernel_bg.py's own heuristic: largest dynamic range
first, i.e. the most visually "alive" channels, not an arbitrary first-n slice.

Usage:
    python scripts/export_kernel_stack.py \
        --ckpt train/gelan-ts-hyena-hybrid-concat-500ep-cocofull-amp-b64/weights/best.pt \
        --filter-idx 0 --n-channels 5 --res 60 --out-dir ../../manim/assets
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.yolo import Model   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--filter-idx", type=int, default=0)
    ap.add_argument("--n-channels", type=int, default=5)
    ap.add_argument("--res", type=int, default=60)
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["opt"]["cfg"] if isinstance(ckpt["opt"], dict) else ckpt["opt"].cfg
    model = Model(cfg, ch=3, nc=80)
    model.load_state_dict(ckpt["model"], strict=False)
    model = model.float().eval()

    filters = [m for m in model.modules() if type(m).__name__ == "Hyena2DFilter"]
    filt = filters[args.filter_idx]
    with torch.no_grad():
        h_full = filt(args.res, args.res)   # (d_model, H, W)
    h_full = h_full.numpy().astype(np.float32)

    scores = np.abs(h_full).max(axis=(1, 2))
    order = np.argsort(-scores)[: args.n_channels]
    stack = h_full[order]   # (n_channels, H, W)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "kernel_stack.npy", stack)
    print(f"saved kernel_stack.npy, shape {stack.shape}, channels {order.tolist()}")
    for i, ch in enumerate(order):
        print(f"  layer {i}: channel {ch}, range [{stack[i].min():.4f}, {stack[i].max():.4f}]")


if __name__ == "__main__":
    main()

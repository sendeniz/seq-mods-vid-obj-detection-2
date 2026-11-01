"""
Export raw h(i,j) values (channel 0, filter[0], same kernel used everywhere else in
this deck) as a plain .npy grid, for a literal 3D height-map render in Manim. Unlike
every other export in this project, this one is deliberately NOT colored/rendered into
a PNG -- the whole point is to hand Manim the raw numbers so IT maps them to elevation
(and, separately, to color) as a real 3D surface, not a flat image.

Resolution is moderate (60x60) on purpose: a 3D mesh in Manim gets expensive fast, and
a smoothly-varying, sine-generated kernel doesn't lose real structure at this density
the way a sharp-edged signal would.

Usage:
    python scripts/export_kernel_surface.py \
        --ckpt train/gelan-ts-hyena-hybrid-concat-500ep-cocofull-amp-b64/weights/best.pt \
        --filter-idx 0 --channel 0 --res 60 --out-dir ../../manim/assets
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
    ap.add_argument("--channel", type=int, default=0)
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
        h_full = filt(args.res, args.res)          # (d_model, H, W)
    h = h_full[args.channel].numpy().astype(np.float32)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "kernel_surface_h.npy", h)
    print(f"saved kernel_surface_h.npy, shape {h.shape}, "
          f"range [{h.min():.4f}, {h.max():.4f}] to {out_dir}")


if __name__ == "__main__":
    main()

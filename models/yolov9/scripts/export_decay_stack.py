"""
Export the decay window itself (BEFORE it's multiplied onto the FFN output) for the
SAME 4 channels used in kernel_stack.npy / ffn_raw_stack.npy (same channel-selection
heuristic, same order) -- for a third stacked 3D visualization completing the
Kernel = FFN * decay identity, channel-for-channel against the other two.

decay(i,j) = exp(-exp(log_decay) * dist(i,j)) -- a smooth, radially-symmetric,
monotonically-decreasing dome per channel (log_decay is a learnable per-channel rate),
unlike the FFN's oscillating surface -- no data-dependent structure, just distance.

Usage:
    python scripts/export_decay_stack.py \
        --ckpt train/gelan-ts-hyena-hybrid-concat-500ep-cocofull-amp-b64/weights/best.pt \
        --filter-idx 0 --res 60 --out-dir ../../manim/assets
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.yolo import Model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--filter-idx", type=int, default=0)
    ap.add_argument("--res", type=int, default=60)
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["opt"]["cfg"] if isinstance(ckpt["opt"], dict) else ckpt["opt"].cfg
    model = Model(cfg, ch=3, nc=80)
    model.load_state_dict(ckpt["model"], strict=False)
    model = model.float().eval()

    filt = [m for m in model.modules() if type(m).__name__ == "Hyena2DFilter"][args.filter_idx]

    with torch.no_grad():
        z, grid_i, grid_j, dist = filt._analytic_features(args.res, args.res)
        decay = torch.exp(-filt.log_decay.exp() * dist.unsqueeze(-1))   # (H, W, d_model)
        decay = decay.permute(2, 0, 1).numpy()                          # (d_model, H, W)
        final = (filt.ffn(z) * torch.exp(-filt.log_decay.exp() * dist.unsqueeze(-1)))
        final = final.permute(2, 0, 1).numpy()

    # SAME channel-selection heuristic AND order as export_kernel_stack.py /
    # export_ffn_raw.py, so this stack's layer i is the decay window for exactly the
    # same channel as kernel_stack.npy's / ffn_raw_stack.npy's layer i
    scores = np.abs(final).max(axis=(1, 2))
    order = np.argsort(-scores)[:4]
    decay_stack = decay[order]   # (4, H, W)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "decay_stack.npy", decay_stack.astype(np.float32))
    print(f"saved decay_stack.npy, channels {order.tolist()}, shape {decay_stack.shape}")
    for i, ch in enumerate(order):
        print(f"  layer {i}: channel {ch}, range [{decay_stack[i].min():.4f}, {decay_stack[i].max():.4f}]")


if __name__ == "__main__":
    main()

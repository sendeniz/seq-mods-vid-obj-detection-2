"""
Export the FFN's raw output (BEFORE decay is applied) for the SAME 4 channels used in
kernel_stack.npy (same channel-selection heuristic, same order) -- for a side-by-side
3D stack comparison against the final (post-decay) kernel landscape, channel-for-channel.

Usage:
    python scripts/export_ffn_raw.py \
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
        raw = filt.ffn(z).permute(2, 0, 1).numpy()      # (d_model, H, W), BEFORE decay
        decay = torch.exp(-filt.log_decay.exp() * dist.unsqueeze(-1))
        final = (filt.ffn(z) * decay).permute(2, 0, 1).numpy()

    # same channel-selection heuristic AND order as export_kernel_stack.py, so this
    # stack's layer i is the raw (pre-decay) version of kernel_stack.npy's layer i, exactly
    scores = np.abs(final).max(axis=(1, 2))
    order = np.argsort(-scores)[:4]
    raw_stack = raw[order]   # (4, H, W)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "ffn_raw_stack.npy", raw_stack.astype(np.float32))
    print(f"saved ffn_raw_stack.npy, channels {order.tolist()}, shape {raw_stack.shape}")
    for i, ch in enumerate(order):
        print(f"  layer {i}: channel {ch}, range [{raw_stack[i].min():.4f}, {raw_stack[i].max():.4f}]")


if __name__ == "__main__":
    main()

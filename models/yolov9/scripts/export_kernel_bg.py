"""
Export the real, trained IGLO kernel as a high-res background image for the title slide.

Loads a checkpoint, finds every Hyena2DFilter in the model, evaluates it at a chosen
resolution, and tiles a grid of channels into one PNG with the blue/black/yellow
palette used throughout the deck (see rank_of_the_lift.py in the scratchpad). This is
real data -- the actual kernel your trained model learned -- not an illustration.

Usage:
    python scripts/export_kernel_bg.py \
        --ckpt train/gelan-ts-hyena-hybrid-concat-500ep-cocofull-amp-b64/weights/best.pt \
        --filter-idx 0 --grid 6 6 --res 96 --out ../../slides_assets/kernel_bg.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so `models.*` imports resolve
from models.yolo import Model   # noqa: E402

YELLOW = np.array([255, 211, 66])
BLUE = np.array([60, 140, 255])
BG = np.array([13, 13, 16])


def heat(K):
    """(H, W) float array -> (H, W, 3) uint8, diverging blue/bg/yellow."""
    a = np.abs(K).max()
    A = K / (a + 1e-12) if a > 0 else K
    pos = np.clip(A, 0, 1)[..., None]
    neg = np.clip(-A, 0, 1)[..., None]
    base = BG.astype(np.float32)
    out = base * (1 - pos - neg) + pos * YELLOW + neg * BLUE
    return np.clip(out, 0, 255).astype(np.uint8)


def find_filters(model):
    return [m for m in model.modules() if type(m).__name__ == "Hyena2DFilter"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--filter-idx", type=int, default=0, help="which Hyena2DFilter to use, in module discovery order")
    ap.add_argument("--res", type=int, default=400, help="evaluate the kernel at this HxW (independent of training img_size -- exercises the resample path)")
    ap.add_argument("--grid", type=int, nargs=2, default=[1, 1], help="rows cols of channels to tile -- default 1x1: one kernel filling the frame, which is what actually shows how the operator works. Pass e.g. --grid 6 6 for the old channel-diversity mosaic instead.")
    ap.add_argument("--pad", type=int, default=4, help="pixels of background between tiles")
    ap.add_argument("--out", default="kernel_bg.png")
    ap.add_argument("--channel", type=int, default=None, help="pick this channel explicitly instead of the largest-dynamic-range heuristic -- the heuristic favours fast-decaying channels, which look like a single blob; a slow-decaying channel (small log_decay.exp()) shows the joint sine structure spread across the frame instead")
    ap.add_argument("--list", action="store_true", help="just list available filters and exit")
    ap.add_argument("--list-decay", action="store_true", help="list this filter's per-channel decay rates, slowest (widest reach) first, and exit")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    # this repo's train_backup.py checkpoints store a state_dict under 'model', not a
    # pickled nn.Module -- rebuild the architecture from the cfg path recorded in opt
    # and load the weights into it.
    cfg = ckpt["opt"]["cfg"] if isinstance(ckpt["opt"], dict) else ckpt["opt"].cfg
    model = Model(cfg, ch=3, nc=80)
    model.load_state_dict(ckpt["model"], strict=False)
    model = model.float().eval()

    filters = find_filters(model)
    if not filters:
        raise SystemExit("no Hyena2DFilter modules found in this checkpoint")

    if args.list:
        for i, f in enumerate(filters):
            print(f"[{i}] d_model={f.d_model}  img_size={f.img_size}  causal={f.causal_kernel}  decay_type={f.decay_type}")
        return

    filt = filters[args.filter_idx]

    if args.list_decay:
        if not hasattr(filt, "log_decay"):
            raise SystemExit(f"filter[{args.filter_idx}] has decay_type={filt.decay_type!r}, not isotropic -- no single log_decay to list")
        rates = filt.log_decay.exp().detach()
        for i in rates.argsort().tolist():
            print(f"  ch{i:2d}  rate={rates[i]:.4f}")
        return

    with torch.no_grad():
        h = filt(args.res, args.res)          # (d_model, H, W) -- Hyena2DFilter._forward returns channel-first
    h = h.permute(1, 2, 0).numpy()            # -> (H, W, d_model)
    H, W, C = h.shape

    rows, cols = args.grid
    n = min(rows * cols, C)
    if args.channel is not None:
        order = [args.channel]
        n = 1
    else:
        # pick the n channels with the largest dynamic range -- the most visually "alive" ones,
        # not an arbitrary first-n slice. Note: this favours fast-decaying channels (see --channel).
        scores = np.abs(h).max(axis=(0, 1))
        order = np.argsort(-scores)[:n]

    pad = args.pad
    tile_h, tile_w = H, W
    canvas = np.tile(BG, (rows * tile_h + (rows + 1) * pad, cols * tile_w + (cols + 1) * pad, 1)).astype(np.uint8)

    for k, ch in enumerate(order):
        r, c = divmod(k, cols)
        y0 = pad + r * (tile_h + pad)
        x0 = pad + c * (tile_w + pad)
        canvas[y0:y0 + tile_h, x0:x0 + tile_w] = heat(h[..., ch])

    img = Image.fromarray(canvas, mode="RGB")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    img.save(args.out)
    print(f"saved {args.out}  ({img.width}x{img.height}, {n} channels of {C}, filter[{args.filter_idx}] img_size={filt.img_size})")


if __name__ == "__main__":
    main()

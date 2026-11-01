"""
Export HyenaND's (Zimerman & Wolf, AISTATS 2024) own REAL trained kernel, from our
checkpoint of their reference HyenaOperator2d wrapped as-is (HyenaNDBlock, see
hyena_model.py) -- same treatment export_kernel_bg.py gives our own kernel, for a
real-vs-real comparison instead of an abstract illustration.

Kernel access differs from our own Hyena2DFilter: HyenaND's PositionalEmbedding
precomputes fixed-size (z, t) buffers at init, sized to l_max (=img_size=160 for the
first HyenaNDELAN1 block -- confirmed by mapping the backbone yaml's positional args
onto HyenaNDELAN1.__init__). filter2d(L) only slices those buffers ([:, :L]), it does
NOT resample like our Hyena2DFilter -- so L is capped at 160, the model's own native
resolution. We evaluate at native L=160 (the real, honest resolution) and upscale the
saved image afterward for visual parity with kernel_bg_wide.png's canvas size; the
kernel VALUES themselves are exact, not resampled/extrapolated.

filter_fn.filter2d(L) returns (1, L, L, C) with C = d_model*(order-1) = d_model (since
this checkpoint's HyenaNDBlock uses order=2, see its docstring) -- channel-last,
unlike our own Hyena2DFilter's channel-first (d_model, H, W). Channel 0 is used, to
match "channel 0" everywhere else in the deck (mechanism.py's caption, our own
kernel_bg_wide.png).

Usage:
    python scripts/export_hyenand_kernel.py \
        --ckpt train/gelan-ts-hyenandop-seq-2dfilter-hybrid-concat-500ep-cocofull-amp-b64/weights/last.pt \
        --out ../../manim/assets/hyenand_kernel_wide.png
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
    """(H, W) float array -> (H, W, 3) uint8, diverging blue/bg/yellow -- same palette
    as export_kernel_bg.py / export_cnn_kernel.py, for a direct visual comparison."""
    a = np.abs(K).max()
    A = K / (a + 1e-12) if a > 0 else K
    pos = np.clip(A, 0, 1)[..., None]
    neg = np.clip(-A, 0, 1)[..., None]
    base = BG.astype(np.float32)
    out = base * (1 - pos - neg) + pos * YELLOW + neg * BLUE
    return np.clip(out, 0, 255).astype(np.uint8)


def find_hyenand_blocks(model):
    return [m for m in model.modules() if type(m).__name__ == "HyenaNDBlock"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--block-idx", type=int, default=0, help="which HyenaNDBlock, in module discovery order -- 0 is the first HyenaNDELAN1 (P2 stage, img_size=160), the direct HyenaND-operator counterpart of filter[0] in export_kernel_bg.py")
    ap.add_argument("--channel", type=int, default=0, help="d_model channel to visualise -- 0 to match 'channel 0' used everywhere else in the deck")
    ap.add_argument("--res", type=int, default=500, help="output canvas size (post-hoc upscale of the native LxL kernel -- see module docstring, filter2d cannot be evaluated above the model's own img_size)")
    ap.add_argument("--pad", type=int, default=4)
    ap.add_argument("--out", default="hyenand_kernel_wide.png")
    ap.add_argument("--list", action="store_true", help="list available HyenaNDBlocks and exit")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["opt"]["cfg"] if isinstance(ckpt["opt"], dict) else ckpt["opt"].cfg
    model = Model(cfg, ch=3, nc=80)
    model.load_state_dict(ckpt["model"], strict=False)
    model = model.float().eval()

    blocks = find_hyenand_blocks(model)
    if not blocks:
        raise SystemExit("no HyenaNDBlock modules found in this checkpoint")

    if args.list:
        for i, b in enumerate(blocks):
            print(f"[{i}] img_size={b.img_size}  d_model={b.op.d_model}  order={b.op.order}  "
                  f"directional_mode={b.op.directional_mode}  hyena2d_filter={b.op.filter_fn.hyena2d_filter}")
        return

    block = blocks[args.block_idx]
    L = block.img_size

    with torch.no_grad():
        h = block.op.filter_fn.filter2d(L)   # (1, L, L, C) -- fp32-wrapped at class level, autocast-safe
    h = h[0].detach().numpy()                 # (L, L, C)
    print(f"filter2d output shape: {h.shape}  (block[{args.block_idx}] img_size={L})")

    k = h[..., args.channel]   # (L, L) -- one real trained HyenaND kernel, channel 0

    canvas_inner = args.res
    tile = np.array(Image.fromarray(heat(k)).resize((canvas_inner, canvas_inner), Image.NEAREST))

    pad = args.pad
    canvas = np.tile(BG, (canvas_inner + 2 * pad, canvas_inner + 2 * pad, 1)).astype(np.uint8)
    canvas[pad:pad + canvas_inner, pad:pad + canvas_inner] = tile

    img = Image.fromarray(canvas, mode="RGB")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    print(f"saved {out_path}  ({img.width}x{img.height}, native kernel {L}x{L}, channel {args.channel})")


if __name__ == "__main__":
    main()

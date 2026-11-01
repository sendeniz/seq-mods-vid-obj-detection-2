"""
Export the real 3x3 CNN kernel that sits at the SAME depth, in the SAME block, as
filter[0]'s Hyena kernel -- not a generic example. In HyenaELAN1 (see hyena_model.py):
    y = cv1(x).chunk(2, 1)          # y[0], y[1]
    y.append(cv2(y[1]))             # cv2 reads y[1] directly
    h = cv_hyena(y[1])              # so does the Hyena branch -- same input, same block
cv2 is the literal dual-path CNN counterpart: same block, same input tensor.

Produces two things:
  - cnn_kernel_zoomed.png: the real 3x3 weights, magnified so the individual cells are
    visible (nearest-neighbor upscale -- honestly blocky, not smoothed to look nicer)
  - cnn_kernel_truescale.png: the existing large Hyena kernel image with the CNN
    kernel's actual relative size marked as a small box, so the size ratio is honest
    (3x3 out of a 160x160 feature map) instead of both being shown at matched canvas
    size, which would misrepresent how large IGLO's kernel actually is by comparison.

Usage:
    python scripts/export_cnn_kernel.py \
        --ckpt train/gelan-ts-hyena-hybrid-concat-500ep-cocofull-amp-b64/weights/best.pt \
        --out-dir ../../manim/assets
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.yolo import Model   # noqa: E402

YELLOW = np.array([255, 211, 66])
BLUE = np.array([60, 140, 255])
BG = np.array([13, 13, 16])


def heat(K):
    a = np.abs(K).max()
    A = K / (a + 1e-12) if a > 0 else K
    pos, neg = np.clip(A, 0, 1)[..., None], np.clip(-A, 0, 1)[..., None]
    base = BG.astype(np.float32)
    out = base * (1 - pos - neg) + pos * YELLOW + neg * BLUE
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-ch", type=int, default=0)
    ap.add_argument("--in-ch", type=int, default=0)
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["opt"]["cfg"] if isinstance(ckpt["opt"], dict) else ckpt["opt"].cfg
    model = Model(cfg, ch=3, nc=80)
    model.load_state_dict(ckpt["model"], strict=False)
    model = model.float().eval()

    # model.model[2] is the first HyenaELAN1 -- same block hyena_filters_fwd[0] (filter-idx 0
    # in export_kernel_bg.py) belongs to, confirmed against the printed model summary.
    hyena_elan1 = model.model[2]
    assert type(hyena_elan1).__name__ == "HyenaELAN1", type(hyena_elan1).__name__
    cv2_weight = hyena_elan1.cv2.conv.weight.detach().numpy()   # (out_ch, in_ch, 3, 3)
    print(f"cv2 weight shape: {cv2_weight.shape}")
    k = cv2_weight[args.out_ch, args.in_ch]   # (3, 3) -- one real trained 3x3 kernel

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # zoomed: the real 3x3, magnified with NEAREST so the blockiness is honest, not smoothed
    zoomed = Image.fromarray(heat(k)).resize((300, 300), Image.NEAREST)
    zoomed.save(out_dir / "cnn_kernel_zoomed.png")

    # true-scale composite: the existing Hyena kernel image, with a marked box showing
    # the CNN kernel's real relative size (3px out of the 160px feature map this whole
    # block operates at)
    hyena_path = out_dir / "kernel_bg_wide.png"
    if hyena_path.exists():
        base = Image.open(hyena_path).convert("RGB")
        bw, bh = base.size
        feature_map_size = 160   # this block's resolution, see hyena_model.py summary
        box_px = max(1, round(3 / feature_map_size * bw))
        composite = base.copy()
        draw = ImageDraw.Draw(composite)
        cx, cy = bw // 2, bh // 2
        draw.rectangle(
            [cx - box_px // 2, cy - box_px // 2, cx + box_px // 2, cy + box_px // 2],
            outline=(255, 255, 255), width=2,
        )
        # small legend swatch + label area left plain (labels added in Manim, not baked in)
        composite.save(out_dir / "cnn_kernel_truescale.png")
        print(f"CNN kernel true-scale box: {box_px}px out of {bw}px "
              f"({3}/{feature_map_size} = {3/feature_map_size:.4f} of the feature map)")
    else:
        print(f"WARNING: {hyena_path} not found, skipped true-scale composite")

    print(f"saved cnn_kernel_zoomed.png{' and cnn_kernel_truescale.png' if hyena_path.exists() else ''} to {out_dir}")
    print(f"kernel values:\n{k}")


if __name__ == "__main__":
    main()

"""
Export the REAL activation tensor arriving at the first HyenaELAN1 block's kernel --
the actual `u` argument fftconv2d receives, from a real COCO image run through the
real trained model -- as a replacement for mechanism.py's synthetic random grid.

Same channel-0 convention as export_kernel_bg.py (filter-idx 0 in module discovery
order): this exports the INPUT that channel's kernel actually convolves, not the
kernel itself. Captured via a forward hook on the exact HyenaBlock instance owning
that filter, with fftconv2d monkey-patched only for the duration of that block's
forward pass -- so we intercept the true, gated/projected/short-conv'd signal right
before it hits the FFT conv, not the raw pre-block input.

Usage:
    python scripts/export_real_input.py \
        --ckpt train/gelan-ts-hyena-hybrid-concat-500ep-cocofull-amp-b64/weights/best.pt \
        --image ../../data/coco/images/val2017/000000000139.jpg \
        --filter-idx 0 --imgsz 640 --out-dir ../../manim/assets
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.yolo import Model   # noqa: E402
from utils.augmentations import letterbox   # noqa: E402
import models.hyena_model as hm   # noqa: E402


def find_filters(model):
    return [m for m in model.modules() if type(m).__name__ == "Hyena2DFilter"]


def find_owning_block(model, target_filter):
    """The HyenaBlock instance whose hyena_filters_fwd[0] IS target_filter (identity)."""
    for m in model.modules():
        if hasattr(m, "hyena_filters_fwd") and len(m.hyena_filters_fwd) > 0:
            if m.hyena_filters_fwd[0] is target_filter:
                return m
    raise RuntimeError("could not find the HyenaBlock owning this filter")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image", required=True, help="path to a real image (e.g. a COCO val2017 .jpg)")
    ap.add_argument("--filter-idx", type=int, default=0)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["opt"]["cfg"] if isinstance(ckpt["opt"], dict) else ckpt["opt"].cfg
    model = Model(cfg, ch=3, nc=80)
    model.load_state_dict(ckpt["model"], strict=False)
    model = model.float().eval()

    filters = find_filters(model)
    target_filter = filters[args.filter_idx]
    block = find_owning_block(model, target_filter)
    print(f"target block: {type(block).__name__}, filter-idx {args.filter_idx}")

    # ---- real image, real preprocessing (matches detect.py / LoadImages exactly) ----
    im0 = cv2.imread(args.image)
    assert im0 is not None, f"could not read {args.image}"
    im = letterbox(im0, args.imgsz, stride=32, auto=False)[0]
    im = im.transpose((2, 0, 1))[::-1]   # HWC->CHW, BGR->RGB
    im = np.ascontiguousarray(im)
    tensor = torch.from_numpy(im).float() / 255.0
    tensor = tensor.unsqueeze(0)   # (1, 3, H, W)

    # ---- capture the real `u` argument fftconv2d receives, inside this block only ----
    captured = {}
    original_fftconv2d = hm.fftconv2d

    def spy_fftconv2d(u, h, D=None, causal=True):
        if "u" not in captured:
            captured["u"] = u.detach().clone()
        return original_fftconv2d(u, h, D, causal)

    def pre_hook(module, inputs):
        hm.fftconv2d = spy_fftconv2d

    def post_hook(module, inputs, output):
        hm.fftconv2d = original_fftconv2d

    h1 = block.register_forward_pre_hook(pre_hook)
    h2 = block.register_forward_hook(post_hook)

    with torch.no_grad():
        model(tensor)

    h1.remove()
    h2.remove()
    hm.fftconv2d = original_fftconv2d   # safety net in case of an exception mid-forward

    assert "u" in captured, "fftconv2d was never called inside the target block"
    u = captured["u"][0, 0].numpy()   # channel 0, drop batch dim -> (H, W)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "real_input_ch0.npy", u.astype(np.float32))
    print(f"saved real_input_ch0.npy, shape {u.shape}, range [{u.min():.4f}, {u.max():.4f}] to {out_dir}")

    # quick preview PNG for sanity-checking before wiring into Manim
    from PIL import Image
    a = np.abs(u).max()
    norm = (u / (a + 1e-12) + 1) / 2  # -1..1 -> 0..1
    preview = (norm * 255).clip(0, 255).astype(np.uint8)
    Image.fromarray(preview).save(out_dir / "real_input_ch0_preview.png")
    print(f"saved real_input_ch0_preview.png to {out_dir}")


if __name__ == "__main__":
    main()

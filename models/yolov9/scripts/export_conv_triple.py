"""
Export the REAL (u, K, y) triple from one actual fftconv2d call inside the first
HyenaELAN1 block -- the real input it received, the real evaluated kernel it used, and
the real output it produced, all from the SAME forward pass on a real COCO image
through the real trained checkpoint. Extends export_real_input.py's hook (which only
captured u) to also capture the kernel tensor and the return value, so the three are
guaranteed to be an exact, literal (u, K, y=K*u) triple -- not independently
reconstructed pieces that might not correspond -- for the S4ND-style 3-panel
"Kernel * Input -> Output" 3D visualization.

Usage:
    python scripts/export_conv_triple.py \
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
    for m in model.modules():
        if hasattr(m, "hyena_filters_fwd") and len(m.hyena_filters_fwd) > 0:
            if m.hyena_filters_fwd[0] is target_filter:
                return m
    raise RuntimeError("could not find the HyenaBlock owning this filter")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image", required=True)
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

    im0 = cv2.imread(args.image)
    assert im0 is not None, f"could not read {args.image}"
    im = letterbox(im0, args.imgsz, stride=32, auto=False)[0]
    im = im.transpose((2, 0, 1))[::-1]
    im = np.ascontiguousarray(im)
    tensor = torch.from_numpy(im).float() / 255.0
    tensor = tensor.unsqueeze(0)

    # ---- capture u, K (as actually evaluated), and y=fftconv2d(u,K) from ONE real call
    captured = {}
    original_fftconv2d = hm.fftconv2d

    def spy_fftconv2d(u, h, D=None, causal=True):
        result = original_fftconv2d(u, h, D, causal)
        if "u" not in captured:
            captured["u"] = u.detach().clone()
            captured["k"] = h.detach().clone()
            captured["y"] = result.detach().clone()
        return result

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
    hm.fftconv2d = original_fftconv2d

    assert "u" in captured, "fftconv2d was never called inside the target block"
    u = captured["u"][0, 0].numpy()     # (B,C,H,W) -> channel 0 -> (H,W)
    k = captured["k"][0].numpy()        # (C,H,W) -> channel 0 -> (H,W), no batch dim
    y = captured["y"][0, 0].numpy()

    print(f"u shape={u.shape} range=[{u.min():.4f},{u.max():.4f}]")
    print(f"K shape={k.shape} range=[{k.min():.4f},{k.max():.4f}]")
    print(f"y shape={y.shape} range=[{y.min():.4f},{y.max():.4f}]")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "conv_triple_u.npy", u.astype(np.float32))
    np.save(out_dir / "conv_triple_k.npy", k.astype(np.float32))
    np.save(out_dir / "conv_triple_y.npy", y.astype(np.float32))
    print(f"saved conv_triple_{{u,k,y}}.npy to {out_dir}")

    from PIL import Image
    for name, arr in [("u", u), ("k", k), ("y", y)]:
        a = np.abs(arr).max()
        norm = (arr / (a + 1e-12) + 1) / 2
        preview = (norm * 255).clip(0, 255).astype(np.uint8)
        Image.fromarray(preview).save(out_dir / f"conv_triple_{name}_preview.png")
    print("saved preview PNGs")


if __name__ == "__main__":
    main()

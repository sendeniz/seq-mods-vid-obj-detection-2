"""
Treat the real trained kernel h(i,j) as a scalar field and derive its perpendicular
gradient, u = grad_perp(h) = (dh/dj, -dh/di) -- the same construction the "hidden
scalar" reference uses (u = grad_perp(psi)). This is a genuine, standard operation on
any scalar field (it's how a stream function induces a divergence-free flow in fluid
dynamics) -- it is NOT a claim that the kernel literally is a flow; it's a chosen lens
for visualization, applied to real data (h is the actual trained channel-0 kernel, not
synthetic).

streamplot (matplotlib) is used ONLY to integrate streamlines from that vector field --
its own rendering/colors are discarded. Path coordinates are extracted and saved so a
separate Manim scene can draw them with our own styling, matching the reference's
look (thin pale contour lines, orange arrows along the flow) without depending on
matplotlib's own look.

Streamlines are integrated ourselves (RK4 over a bilinearly-interpolated vector field),
not extracted from matplotlib's streamplot -- its returned line segments are not
reliably ordered/chainable into continuous paths (verified: an earlier version tried
to chain them by shared endpoints and every "streamline" came back as a single 2-point
dash, not a curve). Doing our own integration removes that fragility and the
matplotlib dependency entirely.

Usage:
    python scripts/export_kernel_flow.py \
        --ckpt train/gelan-ts-hyena-hybrid-concat-500ep-cocofull-amp-b64/weights/best.pt \
        --filter-idx 0 --channel 0 --res 220 --out-dir ../../manim/assets
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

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


def bilinear_interp(field, x, y):
    """field: (H, W). Sample at continuous (x, y) = (col, row) via bilinear interp.
    Returns 0 if out of bounds."""
    H, W = field.shape
    if x < 0 or x > W - 1 or y < 0 or y > H - 1:
        return 0.0
    x0, y0 = int(np.floor(x)), int(np.floor(y))
    x1, y1 = min(x0 + 1, W - 1), min(y0 + 1, H - 1)
    tx, ty = x - x0, y - y0
    v00, v10 = field[y0, x0], field[y0, x1]
    v01, v11 = field[y1, x0], field[y1, x1]
    return (v00 * (1 - tx) * (1 - ty) + v10 * tx * (1 - ty)
            + v01 * (1 - tx) * ty + v11 * tx * ty)


def integrate_streamline(u, v, x0, y0, step, max_steps, min_speed):
    """RK4 integration of a single streamline from (x0, y0), one direction. Stops at
    the field boundary or where the flow speed drops below min_speed (near a critical
    point, where direction becomes numerically meaningless and integration can stall
    or spiral)."""
    H, W = u.shape
    path = [(x0, y0)]
    x, y = x0, y0
    for _ in range(max_steps):
        def vec(px, py):
            return np.array([bilinear_interp(u, px, py), bilinear_interp(v, px, py)])
        k1 = vec(x, y)
        if np.hypot(*k1) < min_speed:
            break
        k2 = vec(x + step / 2 * k1[0], y + step / 2 * k1[1])
        k3 = vec(x + step / 2 * k2[0], y + step / 2 * k2[1])
        k4 = vec(x + step * k3[0], y + step * k3[1])
        d = (k1 + 2 * k2 + 2 * k3 + k4) / 6
        speed = np.hypot(*d)
        if speed < min_speed:
            break
        x, y = x + step * d[0] / speed, y + step * d[1] / speed   # unit step, fixed length
        if x < 0 or x > W - 1 or y < 0 or y > H - 1:
            break
        path.append((float(x), float(y)))
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--filter-idx", type=int, default=0)
    ap.add_argument("--channel", type=int, default=0)
    ap.add_argument("--res", type=int, default=220)
    ap.add_argument("--n-seeds", type=int, default=60, help="streamline seed points, on a jittered grid")
    ap.add_argument("--step", type=float, default=1.4, help="RK4 step size in pixels")
    ap.add_argument("--max-steps", type=int, default=90, help="per direction (path is up to 2x this, forward+backward)")
    ap.add_argument("--min-speed", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--mode", choices=["topology", "reach"], default="topology",
                    help="topology: streamlines of grad_perp(h) -- closed loops around "
                         "peaks/troughs, i.e. the kernel's shape as a landscape. "
                         "reach: streamlines of the TRUE gradient grad(h), no rotation -- "
                         "paths flow outward from the peak toward lower values, i.e. how "
                         "far and in which directions the kernel's influence extends "
                         "before it fades. These are genuinely different claims about the "
                         "same data; don't conflate them (see the conversation this was "
                         "built in for why 'topology' doesn't support a reach argument).")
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
    h = h_full[args.channel].numpy()                # (H, W) -- real trained kernel, our "scalar"

    dh_di, dh_dj = np.gradient(h)   # np.gradient returns d/d(axis0)=di, d/d(axis1)=dj
    if args.mode == "topology":
        # grad_perp(psi) = (d psi/dy, -d psi/dx) -- the reference's own convention
        # (verified against its formula panel). Streamlines of this trace LEVEL CURVES
        # of h -- closed loops around local peaks/troughs. This is the kernel's shape
        # as a landscape, not a claim about reach (see the conversation this was built
        # in: an earlier version used (dh/dj,-dh/di), a REFLECTION not a 90-degree
        # rotation -- wrong, even though it still produced smooth streamlines, since
        # any smooth field integrates fine regardless of whether it's a genuine grad_perp).
        u = dh_di
        v = -dh_dj
    else:
        # TRUE gradient, no rotation -- streamlines flow from the peak outward toward
        # lower values, tracing how far and in which directions the kernel's influence
        # extends before it fades. This is the "reach" claim; topology mode is not.
        # NOT tied to the reference's swapped-component formula (that was specific to
        # grad_perp) -- standard convention here: x-component = d/dx = dh_dj (j is the
        # x-like axis), y-component = d/dy = dh_di (i is the y-like axis).
        u = dh_dj
        v = dh_di

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.mode == "topology" else "_reach"   # keeps both modes' output side by side

    # backdrop: the real kernel itself, our usual palette
    Image.fromarray(heat(h)).resize((600, 600), Image.NEAREST).save(out_dir / f"flowfield_kernel{suffix}.png")

    # raw vector field, for Manim's native StreamLines (no torch needed at render time --
    # the manim conda env doesn't have the model-loading stack, so we save the field once
    # here and the Manim scene just interpolates these arrays)
    np.save(out_dir / f"flowfield_u{suffix}.npy", u.astype(np.float32))
    np.save(out_dir / f"flowfield_v{suffix}.npy", v.astype(np.float32))

    # our own RK4 streamline integration (see module docstring for why, not matplotlib's)
    rng = np.random.default_rng(args.seed)
    margin = args.res * 0.08
    seeds = rng.uniform(margin, args.res - 1 - margin, size=(args.n_seeds, 2))

    polylines = []
    for sx, sy in seeds:
        fwd = integrate_streamline(u, v, sx, sy, args.step, args.max_steps, args.min_speed)
        bwd = integrate_streamline(-u, -v, sx, sy, args.step, args.max_steps, args.min_speed)
        full = list(reversed(bwd[1:])) + fwd   # bwd and fwd both start at the seed; stitch once
        if len(full) >= 4:                      # drop degenerate near-zero-length paths
            polylines.append(full)

    with open(out_dir / f"flowfield_streamlines{suffix}.json", "w") as f:
        json.dump({"res": args.res, "polylines": polylines}, f)

    print(f"[{args.mode}] saved flowfield_kernel{suffix}.png, flowfield_streamlines{suffix}.json "
          f"({len(polylines)} streamlines, {sum(len(p) for p in polylines)} points total) to {out_dir}")


if __name__ == "__main__":
    main()

"""
Render the new "How Do We Look Far Into the Past?" overview slide's NEW equations
via matplotlib mathtext (same pattern/reason as the other export_*_eqs.py scripts:
Manim's own MathTex needs dvisvgm, not available in this conda env).

lti_state.png, lti_unroll_explicit.png, lti_kernel_eq.png are NOT re-rendered here --
they already exist byte-identical in manim/assets/derivations/lti_ltv_overview/ and
manim/assets/derivations/ssm_convolution_criterion/, and are reused directly by the
new slide.

Usage (seq-obj env, matplotlib available) -- pass an ABSOLUTE --out-dir to avoid the
relative-path mistake made the first time around (models/yolov9/scripts/ is 3 levels
below the repo root, not 2):
    conda activate seq-obj
    python export_long_range_overview_eqs.py --out-dir /home/denis93/seq-mods-vid-obj-detection/manim/assets/derivations/long_range_overview
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GREY_B = "#BBBBBB"
WHITE_ = "#EEEEEE"
YELLOW_ = "#E9B333"
BLUE_ = "#3C8CFF"

EQS = {
    # (tex, color, bold)
    "key_idea_conv": (r"$y_t = h_0u_t + h_1u_{t-1} + h_2u_{t-2} + \cdots$", WHITE_, True),
    "u_tk_label": (r"$u_{t-k}$", GREY_B, False),
    "hk_utk_label": (r"$h_ku_{t-k}$", GREY_B, False),
    "ak_label": (r"$A^k$", WHITE_, True),
}


def render(name, tex, color, bold, out_dir, fontsize=28):
    weight = "bold" if bold else "normal"
    fig = plt.figure(figsize=(0.1, 0.1))
    t = fig.text(0, 0, tex, fontsize=fontsize, color=color, fontweight=weight)
    fig.canvas.draw()
    bbox = t.get_window_extent()
    pad = 4
    w = (bbox.width + 2 * pad) / fig.dpi
    h = (bbox.height + 2 * pad) / fig.dpi
    plt.close(fig)

    fig = plt.figure(figsize=(w, h))
    fig.text(0.5, 0.5, tex, fontsize=fontsize, color=color, fontweight=weight,
              ha="center", va="center")
    out_path = out_dir / f"{name}.png"
    fig.savefig(out_path, dpi=300, transparent=True)
    plt.close(fig)
    print(f"saved {out_path}  ({w:.2f}x{h:.2f} in)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, (tex, color, bold) in EQS.items():
        render(name, tex, color, bold, out_dir)


if __name__ == "__main__":
    main()

"""
Render the new "When does an SSM become a Convolution?" slide's equations via
matplotlib mathtext -- same pattern as export_lti_ltv_overview_eqs.py (Manim's own
MathTex needs dvisvgm, not available in this conda env). lti_state/ltv_state are
NOT re-rendered here: they already exist byte-identical in
manim/assets/derivations/lti_ltv_overview/ and are reused directly by the new slide.

Usage (seq-obj env, matplotlib available, from models/yolov9/scripts/ -- three levels
up to reach the repo root's manim/ dir, not two):
    conda activate seq-obj
    python export_ssm_convolution_criterion_eqs.py --out-dir ../../../manim/assets/derivations/ssm_convolution_criterion
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GREY_B = "#BBBBBB"
WHITE_ = "#EEEEEE"
BLUE_ = "#3C8CFF"
ORANGE_ = "#FF6B4A"

EQS = {
    # (tex, color, bold)
    "criterion": (r"$y_t = \sum_{k=0}^{\infty} h_k u_{t-k}$", WHITE_, True),

    "lti_unroll_explicit": (r"$y_t = CBu_t + CABu_{t-1} + CA^2Bu_{t-2} + \cdots$", GREY_B, False),
    "lti_kernel_eq": (r"$h_k = CA^kB$", BLUE_, True),
    "lti_conv_form": (r"$y_t = \sum_{k=0}^{\infty} h_k u_{t-k}$", BLUE_, True),

    "ltv_unroll_explicit": (r"$y_t = C_tB_tu_t + C_tA_tB_{t-1}u_{t-1} + C_tA_tA_{t-1}B_{t-2}u_{t-2} + \cdots$", GREY_B, False),
    "ltv_kernel_eq": (r"$h_{t,k} = C_tA_t \cdots A_{t-k+1}B_{t-k}$", ORANGE_, True),
    "ltv_conv_form": (r"$y_t = \sum_{k=0}^{\infty} h_{t,k} u_{t-k}$", ORANGE_, True),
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
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, (tex, color, bold) in EQS.items():
        render(name, tex, color, bold, out_dir)


if __name__ == "__main__":
    main()

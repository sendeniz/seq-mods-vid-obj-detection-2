"""
Render the "LTI vs. LTV" overview slide's (lti_ltv_overview.py) equations via
matplotlib mathtext, same reason and same pattern as export_lti_ltv_eqs.py: Manim's
own MathTex pipeline is broken in the manim conda env (dvisvgm not distributed on
conda-forge at all -- confirmed directly, not just cited -- and not bundled in the
installed texlive-core). mathtext needs no external LaTeX/dvisvgm at all, just
matplotlib itself, so this sidesteps the dependency entirely.

Each entry renders as ONE image (label text + math mixed in one mathtext string,
mathtext only typesets what's inside $...$), so it's a drop-in replacement for the
single Text(...) call it corresponds to in lti_ltv_overview.py's column() function --
no restructuring of that file's layout/animation code needed, just swap Text(...) for
ImageMobject(png_path).

Usage (matplotlib lives in the seq-obj env, not manim):
    conda activate seq-obj
    python export_lti_ltv_overview_eqs.py --out-dir ../../manim/assets/derivations/lti_ltv_overview
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GREY_B = "#BBBBBB"
BLUE_ = "#3C8CFF"
ORANGE_ = "#FF6B4A"

EQS = {
    # (tex, color, bold)
    "lti_state": (r"$x_t = Ax_{t-1} + Bu_t,\quad y_t = Cx_t$", GREY_B, False),
    "lti_unroll": (r"unroll:  $x_t = \sum_k A^kBu_{t-k}$", GREY_B, False),
    "lti_kernel": (r"$h_k := CA^kB$", BLUE_, True),

    "ltv_state": (r"$x_t = A_tx_{t-1} + B_tu_t,\quad y_t = C_tx_t$", GREY_B, False),
    "ltv_unroll": (r"unroll:  $x_t = \sum_k (A_tA_{t-1}\cdots A_{t-k+1})B_{t-k}u_{t-k}$", GREY_B, False),
    "ltv_kernel": (r"$h(t,k) := C_t(A_t\cdots A_{t-k+1})B_{t-k}$", ORANGE_, True),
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

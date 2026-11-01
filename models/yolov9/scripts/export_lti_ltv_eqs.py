"""
Render the LTI/LTV Constraints slide's equations via matplotlib mathtext (Manim's own
MathTex pipeline is broken -- dvisvgm missing from the manim conda env, established
earlier this project). mathtext doesn't support \\underbrace, so the unroll equations
are rendered plain, with a separate small "where K_{t,k} := ..." defining line instead
of a literal brace glyph -- same content, no unsupported command.

Usage (matplotlib lives in the seq-obj env, not manim):
    conda activate seq-obj
    python export_lti_ltv_eqs.py --out-dir ../../manim/assets/derivations
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EQS = {
    "lti_dynamics": r"$x_{t+1} = Ax_t + Bu_t, \quad y_t = Cx_t$",
    "lti_unroll": r"$y_t = \sum_{k=0}^{t-1} CA^{t-1-k}Bu_k$",
    "lti_kernel_def": r"$K_{t,k} := CA^{t-1-k}B$",
    "k_label": r"$K_{t,k}$",
    "lti_shift_inv": r"$K_{t,k} = K_{t-k}$",
    "lti_conv": r"$y_t = \sum_k K_{t-k}u_k = (K*u)_t$",

    "ltv_dynamics": r"$x_{t+1} = A_tx_t + B_tu_t, \quad y_t = C_tx_t$",
    "ltv_unroll": r"$y_t = \sum_{k=0}^{t-1} C_tA_{t-1}\cdots A_{k+1}B_k\,u_k$",
    "ltv_kernel_def": r"$K_{t,k} := C_tA_{t-1}\cdots A_{k+1}B_k$",
    "ltv_shift_inv": r"$K_{t,k} \neq K_{t-k}$",
    "ltv_operator": r"$y_t = \sum_k K_{t,k}u_k$",
}


def render(name, tex, out_dir, fontsize=22, color="white"):
    fig = plt.figure(figsize=(0.1, 0.1))
    t = fig.text(0, 0, tex, fontsize=fontsize, color=color)
    fig.canvas.draw()
    bbox = t.get_window_extent()
    # pad slightly so descenders/superscripts aren't clipped
    pad = 4
    w = (bbox.width + 2 * pad) / fig.dpi
    h = (bbox.height + 2 * pad) / fig.dpi
    plt.close(fig)

    fig = plt.figure(figsize=(w, h))
    fig.text(0.5, 0.5, tex, fontsize=fontsize, color=color, ha="center", va="center")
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
    for name, tex in EQS.items():
        render(name, tex, out_dir)


if __name__ == "__main__":
    main()

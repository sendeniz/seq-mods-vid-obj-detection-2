"""
Measure the exact horizontal pixel span (as a fraction of the full equation's width)
of each labeled term (A, B, u_t, C / A_t, B_t, u_t, C_t) within the lti_state / ltv_state
mathtext strings already rendered by export_lti_ltv_overview_eqs.py -- so the Manim
Brace placed under each term in lti_ltv_overview.py is measured, not guessed, same
discipline as lti_ltv_constraints.py's own underbrace placement.

Technique: render the FULL string once to get total width. Then, for each target
term, render the string with everything BEFORE the term's opening boundary marked by
a zero-width split point, using matplotlib's own per-character layout via two partial
renders (prefix-up-to-start, prefix-up-to-end) and taking the difference in rendered
width as the term's own span. All partial renders use the exact same fontsize/figure
setup as the real export so font metrics match exactly.

Usage (seq-obj env, matplotlib available):
    conda activate seq-obj
    python measure_state_eq_terms.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FONTSIZE = 28


def render_width(tex):
    fig = plt.figure(figsize=(0.1, 0.1))
    t = fig.text(0, 0, tex, fontsize=FONTSIZE)
    fig.canvas.draw()
    bbox = t.get_window_extent()
    w = bbox.width
    plt.close(fig)
    return w


def span_fraction(full_tex, prefix_before, prefix_through):
    """Return (start_frac, end_frac) of the term that sits between prefix_before
    and prefix_through, as a fraction of full_tex's total rendered width."""
    full_w = render_width(full_tex)
    start_w = render_width(prefix_before) if prefix_before else 0.0
    end_w = render_width(prefix_through)
    return start_w / full_w, end_w / full_w


# ---- LTI: x_t = Ax_{t-1} + Bu_t,\quad y_t = Cx_t ----
lti_full = r"$x_t = Ax_{t-1} + Bu_t,\quad y_t = Cx_t$"
lti_terms = {
    "A": (r"$x_t = $", r"$x_t = A$"),
    "B": (r"$x_t = Ax_{t-1} + $", r"$x_t = Ax_{t-1} + B$"),
    "u_t": (r"$x_t = Ax_{t-1} + B$", r"$x_t = Ax_{t-1} + Bu_t$"),
    "C": (r"$x_t = Ax_{t-1} + Bu_t,\quad y_t = $", r"$x_t = Ax_{t-1} + Bu_t,\quad y_t = C$"),
}

# ---- LTV: x_t = A_tx_{t-1} + B_tu_t,\quad y_t = C_tx_t ----
ltv_full = r"$x_t = A_tx_{t-1} + B_tu_t,\quad y_t = C_tx_t$"
ltv_terms = {
    "A_t": (r"$x_t = $", r"$x_t = A_t$"),
    "B_t": (r"$x_t = A_tx_{t-1} + $", r"$x_t = A_tx_{t-1} + B_t$"),
    "u_t": (r"$x_t = A_tx_{t-1} + B_t$", r"$x_t = A_tx_{t-1} + B_tu_t$"),
    "C_t": (r"$x_t = A_tx_{t-1} + B_tu_t,\quad y_t = $", r"$x_t = A_tx_{t-1} + B_tu_t,\quad y_t = C_t$"),
}

print("=== LTI state eq ===")
for name, (before, through) in lti_terms.items():
    s, e = span_fraction(lti_full, before, through)
    print(f"  {name}: start={s:.4f} end={e:.4f} center={(s+e)/2:.4f} width={e-s:.4f}")

print("=== LTV state eq ===")
for name, (before, through) in ltv_terms.items():
    s, e = span_fraction(ltv_full, before, through)
    print(f"  {name}: start={s:.4f} end={e:.4f} center={(s+e)/2:.4f} width={e-s:.4f}")

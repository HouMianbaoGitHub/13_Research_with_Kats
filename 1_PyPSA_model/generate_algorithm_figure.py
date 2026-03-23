"""
generate_algorithm_figure.py
----------------------------
Generates the bidirectional transport-power coupled equilibrium algorithm
figure (fig09_algorithm.pdf) for the paper.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np
import os

# ── Output path ──────────────────────────────────────────────────────────────
OUT_DIR  = os.path.join(os.path.dirname(__file__), "..", "0_Paper", "1_Figures")
OUT_FILE = os.path.join(OUT_DIR, "fig09_algorithm.pdf")

# ── Color palette (colorblind-safe) ──────────────────────────────────────────
C_INPUT  = "#D6EAF8"   # light blue  -- exogenous input
C_POWER  = "#D5F5E3"   # light green -- power-layer computation
C_TRANS  = "#FDEBD0"   # light orange-- transport-layer computation
C_MERGE  = "#F9EBEA"   # light red   -- averaging / convergence
C_OUTPUT = "#E8DAEF"   # light purple-- equilibrium output
C_ARROW  = "#2C3E50"   # dark grey   -- arrows
C_BORDER = "#2C3E50"

FONT_BOLD  = 8.5
FONT_MATH  = 7.5
FONT_SMALL = 7.0
FONT_LABEL = 6.0


def draw_box(ax, xc, yc, w, h, color, title=None, subtitle=None,
             radius=0.018, lw=0.9):
    """Draw a rounded rectangle. Title in bold plain text, subtitle in math."""
    box = FancyBboxPatch(
        (xc - w/2, yc - h/2), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        linewidth=lw, edgecolor=C_BORDER, facecolor=color, zorder=3,
    )
    ax.add_patch(box)
    if title and subtitle:
        ax.text(xc, yc + h*0.14, title,
                ha="center", va="center", fontsize=FONT_BOLD,
                fontweight="bold", zorder=4)
        ax.text(xc, yc - h*0.18, subtitle,
                ha="center", va="center", fontsize=FONT_MATH, zorder=4)
    elif title:
        ax.text(xc, yc, title,
                ha="center", va="center", fontsize=FONT_BOLD,
                fontweight="bold", zorder=4)
    elif subtitle:
        ax.text(xc, yc, subtitle,
                ha="center", va="center", fontsize=FONT_MATH, zorder=4)


def draw_diamond(ax, xc, yc, w, h, color, label):
    dx, dy = w/2, h/2
    pts = np.array([[xc, yc+dy], [xc+dx, yc], [xc, yc-dy], [xc-dx, yc]])
    patch = plt.Polygon(pts, closed=True, linewidth=0.9,
                        edgecolor=C_BORDER, facecolor=color, zorder=3)
    ax.add_patch(patch)
    ax.text(xc, yc, label, ha="center", va="center",
            fontsize=FONT_MATH, zorder=4)


def arrow_down(ax, x, y1, y2, label="", label_side="right"):
    ax.annotate("", xy=(x, y2), xytext=(x, y1),
                arrowprops=dict(arrowstyle="-|>", color=C_ARROW,
                                lw=0.9, mutation_scale=10), zorder=2)
    if label:
        dx = 0.04 if label_side == "right" else -0.04
        ax.text(x + dx, (y1+y2)/2, label, ha="center", va="center",
                fontsize=FONT_SMALL, color="#444444", style="italic")


def side_label(ax, y, text):
    ax.text(0.015, y, text, ha="left", va="center",
            fontsize=FONT_LABEL, color="#999999", style="italic")


# ── Figure canvas ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6.5, 9.2))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

# ── Geometry constants ────────────────────────────────────────────────────────
XC  = 0.505    # horizontal centre
BW  = 0.58     # standard box width
BH  = 0.075    # standard box height
DW  = 0.62     # diamond width
DH  = 0.075    # diamond height

# Vertical positions (top-down)
Y = dict(
    INPUT  = 0.930,
    INIT   = 0.840,
    EVDYN  = 0.740,
    POWER  = 0.640,
    KKT    = 0.533,
    LOGIT  = 0.420,
    MSA    = 0.315,
    CONV   = 0.210,
    OUTPUT = 0.090,
)

# ── 1. INPUT ──────────────────────────────────────────────────────────────────
draw_box(ax, XC, Y["INPUT"], BW, BH*0.85, C_INPUT,
         title=r"Exogenous Base OD Matrix  $\mathbf{Q}^{0}(t)$",
         subtitle="(calibrated from travel surveys / GPS data)")
side_label(ax, Y["INPUT"], "INPUT")
arrow_down(ax, XC, Y["INPUT"] - BH*0.85/2, Y["INIT"] + BH*0.75/2)

# ── 2. INITIALISE ─────────────────────────────────────────────────────────────
draw_box(ax, XC, Y["INIT"], BW, BH*0.75, C_INPUT,
         subtitle=r"Initialise:  $\mathbf{Q}^{(1)} \leftarrow \mathbf{Q}^{0}$,"
                  r"  iteration $k = 1$")
side_label(ax, Y["INIT"], "INIT")
arrow_down(ax, XC, Y["INIT"] - BH*0.75/2, Y["EVDYN"] + BH/2)

# ── Loop bracket (right side) ─────────────────────────────────────────────────
LOOP_X  = XC + BW/2 + 0.035
LOOP_T  = Y["EVDYN"] + BH/2 + 0.005
LOOP_B  = Y["MSA"]   - BH/2 - 0.005
ax.annotate("", xy=(LOOP_X, LOOP_B), xytext=(LOOP_X, LOOP_T),
            arrowprops=dict(arrowstyle="-", color="#BBBBBB", lw=0.7))
ax.text(LOOP_X + 0.012, (LOOP_T + LOOP_B)/2,
        "MSA\nloop\n$k=1,2,\\ldots$",
        ha="left", va="center", fontsize=FONT_LABEL, color="#999999",
        multialignment="center", style="italic", linespacing=1.35)

# ── 3. TRANSPORT — EV dynamics ────────────────────────────────────────────────
draw_box(ax, XC, Y["EVDYN"], BW, BH, C_TRANS,
         title="Transport layer  \u2014  derive EV availability from OD",
         subtitle=r"$x_{n,t}^{(k)},\;\lambda^{d\,(k)}_{n,t}$"
                  r"$\;\leftarrow\;$"
                  r"od_to_ev_dynamics$(\mathbf{Q}^{(k)})$")
side_label(ax, Y["EVDYN"], "STEP 1")
arrow_down(ax, XC, Y["EVDYN"] - BH/2, Y["POWER"] + BH/2)

# ── 4. POWER — LP solve ───────────────────────────────────────────────────────
draw_box(ax, XC, Y["POWER"], BW, BH, C_POWER,
         title="Power layer  \u2014  solve co-optimisation LP (PyPSA / HiGHS)",
         subtitle=r"$\min\;\sum_{n,t} c_n\,g_{n,t}$"
                  r"$\quad$s.t. DC-OPF, SoC, mobility constraints")
side_label(ax, Y["POWER"], "STEP 2")
arrow_down(ax, XC, Y["POWER"] - BH/2, Y["KKT"] + BH/2)

# ── 5. KKT — incentive signal ─────────────────────────────────────────────────
draw_box(ax, XC, Y["KKT"], BW, BH, C_POWER,
         title="KKT duals  \u2014  composite incentive signal",
         subtitle=r"$\pi^{(k)}_{n,t} = \lambda^{LMP}_{n,t}"
                  r"\bar{P}^{dis}\Delta t"
                  r" - \mu_{n,t}E^{min}_{trip}"
                  r" + \alpha\lambda^d_{n,t}|\partial W/\partial x|$")
side_label(ax, Y["KKT"], "STEP 3")
arrow_down(ax, XC, Y["KKT"] - BH/2, Y["LOGIT"] + BH/2)

# ── 6. LOGIT ──────────────────────────────────────────────────────────────────
draw_box(ax, XC, Y["LOGIT"], BW, BH, C_TRANS,
         title="Incremental logit  \u2014  EV users update destination",
         subtitle=r"$q^{new}_{ij}(t) = O_i(t)\cdot"
                  r"\frac{q^{0}_{ij}\,e^{\gamma\pi^{(k)}_j}}"
                  r"{\sum_{k\neq i}q^{0}_{ik}\,e^{\gamma\pi^{(k)}_k}}$")
side_label(ax, Y["LOGIT"], "STEP 4")
arrow_down(ax, XC, Y["LOGIT"] - BH/2, Y["MSA"] + BH*0.78/2)

# ── 7. MSA averaging ──────────────────────────────────────────────────────────
draw_box(ax, XC, Y["MSA"], BW, BH*0.78, C_MERGE,
         subtitle=r"$\mathbf{Q}^{(k+1)} = (1 - \frac{1}{k})\,\mathbf{Q}^{(k)}"
                  r"+ \frac{1}{k}\,\mathbf{Q}^{new}$"
                  r"$\quad$(MSA step,  $k \leftarrow k+1$)")
side_label(ax, Y["MSA"], "STEP 5")
arrow_down(ax, XC, Y["MSA"] - BH*0.78/2, Y["CONV"] + DH/2)

# ── 8. CONVERGENCE DIAMOND ───────────────────────────────────────────────────
draw_diamond(ax, XC, Y["CONV"], DW, DH, C_MERGE,
             r"$\|\mathbf{Q}^{(k+1)}\!-\!\mathbf{Q}^{(k)}\|_F"
             r"\;/\;\|\mathbf{Q}^{0}\|_F \;<\; \varepsilon$  ?")
side_label(ax, Y["CONV"], "CHECK")

# Yes arrow -- down
arrow_down(ax, XC, Y["CONV"] - DH/2, Y["OUTPUT"] + BH/2,
           label="Yes", label_side="right")

# No arrow -- right, up, back to STEP 1 (left side)
X_BACK = XC - BW/2 - 0.035
Y_CONV_L = Y["CONV"]
Y_BACK_T = Y["EVDYN"] + BH/2 + 0.005

# segment: left from diamond
ax.annotate("", xy=(X_BACK, Y_CONV_L), xytext=(XC - DW/2, Y_CONV_L),
            arrowprops=dict(arrowstyle="-", color=C_ARROW, lw=0.9))
# segment: up
ax.annotate("", xy=(X_BACK, Y_BACK_T), xytext=(X_BACK, Y_CONV_L),
            arrowprops=dict(arrowstyle="-", color=C_ARROW, lw=0.9))
# segment: right (arrowhead into box)
ax.annotate("", xy=(XC - BW/2, Y_BACK_T), xytext=(X_BACK, Y_BACK_T),
            arrowprops=dict(arrowstyle="-|>", color=C_ARROW,
                            lw=0.9, mutation_scale=10))

ax.text(X_BACK - 0.012, (Y_CONV_L + Y_BACK_T)/2,
        "No", ha="right", va="center",
        fontsize=FONT_SMALL, color="#444444", style="italic")

# ── 9. OUTPUT ────────────────────────────────────────────────────────────────
draw_box(ax, XC, Y["OUTPUT"], BW, BH, C_OUTPUT,
         title=r"Equilibrium output  $(\mathbf{Q}^{*},\;\boldsymbol{\pi}^{*})$",
         subtitle="Wardrop fixed point: no user can improve by switching destination")
side_label(ax, Y["OUTPUT"], "OUTPUT")

# ── Legend ────────────────────────────────────────────────────────────────────
legend_items = [
    (C_INPUT,  "Exogenous / initialisation"),
    (C_TRANS,  "Transport layer"),
    (C_POWER,  "Power layer"),
    (C_MERGE,  "MSA / convergence"),
    (C_OUTPUT, "Equilibrium output"),
]
patches = [
    mpatches.Patch(facecolor=c, edgecolor=C_BORDER, linewidth=0.6, label=lbl)
    for c, lbl in legend_items
]
ax.legend(handles=patches, loc="lower right",
          bbox_to_anchor=(0.995, 0.002),
          fontsize=FONT_LABEL, framealpha=0.92, edgecolor="#CCCCCC",
          handlelength=1.2, handleheight=0.85)

# ── Title ─────────────────────────────────────────────────────────────────────
ax.set_title(
    "Bidirectional Transport\u2013Power Coupled Equilibrium (MSA Algorithm)",
    fontsize=9.5, fontweight="bold", pad=5,
)

fig.savefig(OUT_FILE, bbox_inches="tight", dpi=300)
print(f"Saved: {OUT_FILE}")

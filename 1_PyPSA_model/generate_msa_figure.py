"""
generate_msa_figure.py
----------------------
Generates the MSA convergence figure (fig09_msa_convergence.pdf) for the
coupled transport-power equilibrium paper.

Three-panel layout:
  (a) Relative OD change per iteration  (log-scale y)
  (b) LP objective per iteration
  (c) Mean incentive signal per node per iteration

Run:
    /c/ProgramData/anaconda3/python.exe generate_msa_figure.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import os, sys

sys.path.insert(0, os.path.dirname(__file__))

from synthetic_data import make_snapshots, make_demand, get_default_params
from od_matrix      import make_od_matrices, od_to_ev_dynamics
from od_response    import run_msa_equilibrium, DEFAULT_TRAVEL_COST

OUT_DIR  = os.path.join(os.path.dirname(__file__), "..", "0_Paper", "1_Figures")
OUT_FILE = os.path.join(OUT_DIR, "fig09_msa_convergence.pdf")

# ── Run MSA ──────────────────────────────────────────────────────────────────
print("Running MSA equilibrium to collect convergence history ...")
snapshots = make_snapshots()
params    = get_default_params()
demand    = make_demand(snapshots)
od_base   = make_od_matrices(snapshots)

eq = run_msa_equilibrium(
    snapshots   = snapshots,
    demand      = demand,
    params      = params,
    od_base     = od_base,
    beta        = 0.02,
    travel_cost = DEFAULT_TRAVEL_COST,
    max_iter    = 30,
    tol         = 5e-4,
    verbose     = True,
)

hist = eq["history"]
iters = hist["iter"].values

# ── Style ─────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family"      : "serif",
    "font.size"        : 8,
    "axes.labelsize"   : 8,
    "axes.titlesize"   : 8.5,
    "xtick.labelsize"  : 7.5,
    "ytick.labelsize"  : 7.5,
    "legend.fontsize"  : 7,
    "lines.linewidth"  : 1.3,
    "lines.markersize" : 4.5,
})

C_A = "#2980B9"   # blue
C_B = "#E67E22"   # orange
C_C = "#27AE60"   # green
C_OBJ = "#8E44AD" # purple
TOL = 5e-4

fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.6))
fig.subplots_adjust(wspace=0.38, left=0.08, right=0.97, top=0.88, bottom=0.18)

# ── Panel (a): Relative OD change ────────────────────────────────────────────
ax = axes[0]
ax.semilogy(iters, hist["rel_change"].values, "o-", color="#2C3E50",
            label="$\\|\\Delta\\mathbf{Q}\\|_F / \\|\\mathbf{Q}^0\\|_F$")
ax.axhline(TOL, color="firebrick", linestyle="--", lw=0.9,
           label=f"$\\varepsilon = {TOL:.0e}$")
ax.set_xlabel("MSA iteration $k$")
ax.set_ylabel("Relative OD change")
ax.set_title("(a) Convergence criterion")
ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=6))
ax.legend(loc="upper right", framealpha=0.9)
ax.grid(True, which="both", linestyle=":", lw=0.4, color="#BBBBBB")

# ── Panel (b): LP objective ───────────────────────────────────────────────────
ax = axes[1]
ax.plot(iters, hist["obj"].values, "s-", color=C_OBJ)
obj_min = hist["obj"].min()
obj_max = hist["obj"].max()
margin  = max((obj_max - obj_min) * 3, 5)   # at least ±5 $ margin
ax.set_ylim(obj_min - margin, obj_max + margin)
ax.set_xlabel("MSA iteration $k$")
ax.set_ylabel("LP objective ($)")
ax.set_title("(b) Dispatch cost")
ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=6))
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
ax.grid(True, linestyle=":", lw=0.4, color="#BBBBBB")

# annotate open-loop vs equilibrium cost
ax.annotate(f"Open-loop\n{hist['obj'].iloc[0]:,.1f} $",
            xy=(iters[0], hist["obj"].iloc[0]),
            xytext=(iters[0] + 0.6, hist["obj"].iloc[0] + margin * 0.6),
            fontsize=6.5, ha="left",
            arrowprops=dict(arrowstyle="->", lw=0.7, color="#555555"))
ax.annotate(f"Equilibrium\n{hist['obj'].iloc[-1]:,.1f} $",
            xy=(iters[-1], hist["obj"].iloc[-1]),
            xytext=(iters[-1] - 0.6, hist["obj"].iloc[-1] - margin * 0.7),
            fontsize=6.5, ha="right",
            arrowprops=dict(arrowstyle="->", lw=0.7, color="#555555"))

# ── Panel (c): Mean incentive signal per node ─────────────────────────────────
ax = axes[2]
ax.plot(iters, hist["pi_A"].values, "o-", color=C_A, label="Node A")
ax.plot(iters, hist["pi_B"].values, "^-", color=C_B, label="Node B")
ax.plot(iters, hist["pi_C"].values, "s-", color=C_C, label="Node C")
ax.axhline(0, color="#AAAAAA", lw=0.6, linestyle="--")
ax.set_xlabel("MSA iteration $k$")
ax.set_ylabel("Mean $\\bar{\\pi}_n$ ($/vehicle)")
ax.set_title("(c) Incentive signal (mean)")
ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=6))
ax.legend(loc="upper right", framealpha=0.9)
ax.grid(True, linestyle=":", lw=0.4, color="#BBBBBB")

# ── Save ──────────────────────────────────────────────────────────────────────
fig.savefig(OUT_FILE, bbox_inches="tight", dpi=300)
print(f"Saved: {OUT_FILE}")

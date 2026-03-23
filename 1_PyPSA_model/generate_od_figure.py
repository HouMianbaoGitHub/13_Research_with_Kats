"""
generate_od_figure.py
---------------------
Generates Fig 10: OD matrix changes at equilibrium.

Two-panel figure:
  Left  (2×3 heatmaps): base OD and ΔOD at h=07, 12, 17
  Right (line plot)    : 24-h EV stock per node, base vs equilibrium

Run:
    python generate_od_figure.py
Output:
    ../0_Paper/1_Figures/fig10_od_shift.pdf
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec

sys.path.insert(0, os.path.dirname(__file__))

from synthetic_data import make_snapshots, make_demand, get_default_params
from od_matrix      import make_od_matrices, od_to_ev_dynamics
from od_response    import run_msa_equilibrium, DEFAULT_TRAVEL_COST
from ev_coopt_model import build_network, solve
from incentive      import compute_incentive_signal

# ── Output dir ────────────────────────────────────────────────────────────────
FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "0_Paper", "1_Figures")
os.makedirs(FIG_DIR, exist_ok=True)

BETA = 0.50

# ── Style (consistent with generate_paper_figures.py) ────────────────────────
plt.rcParams.update({
    "font.family":       "serif",
    "font.size":         11,
    "axes.titlesize":    12,
    "axes.labelsize":    11,
    "legend.fontsize":   9,
    "figure.dpi":        150,
    "lines.linewidth":   1.8,
    "axes.grid":         True,
    "grid.alpha":        0.3,
})

NODE_COLOR = {"A": "#1565C0", "B": "#E65100", "C": "#2E7D32"}
NODE_LABEL = {"A": "A (Residential)", "B": "B (Commercial)", "C": "C (Industrial)"}
NODES = ["A", "B", "C"]

# ── Run model ─────────────────────────────────────────────────────────────────
print("Running model ...")
snapshots = make_snapshots()
params    = get_default_params()
demand    = make_demand(snapshots)
od_base   = make_od_matrices(snapshots)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    eq = run_msa_equilibrium(
        snapshots   = snapshots,
        demand      = demand,
        params      = params,
        od_base     = od_base,
        beta        = BETA,
        travel_cost = DEFAULT_TRAVEL_COST,
        max_iter    = 30,
        tol         = 5e-4,
        verbose     = False,
    )

od_eq = eq["od_eq"]
ev_x_base, _ = od_to_ev_dynamics(od_base, snapshots, n_total=params["N_total"])
ev_x_eq      = eq["ev_x"]
hours         = [h for h in range(24)]

print("Model done. Generating figure ...")

# ── Helper: OD matrix → numpy (off-diagonal only) ────────────────────────────
def od_to_array(od_dict, snap):
    mat = od_dict[snap]
    return mat.values.astype(float)

# ── Figure layout ─────────────────────────────────────────────────────────────
# Outer: 1 row × 2 columns
# Left:  2 rows × 3 cols of heatmaps
# Right: single plot for EV stock 24-h time series

fig = plt.figure(figsize=(14, 6.5))
outer = gridspec.GridSpec(1, 2, width_ratios=[3, 2], hspace=0.0, wspace=0.10,
                          left=0.05, right=0.97, top=0.92, bottom=0.12)

# ── Left panel: heatmaps ─────────────────────────────────────────────────────
inner_left = gridspec.GridSpecFromSubplotSpec(
    2, 3, subplot_spec=outer[0], hspace=0.55, wspace=0.45
)

KEY_HOURS = [7, 12, 17]
HOUR_LABEL = {7: "07:00 (AM peak)", 12: "12:00 (Midday)", 17: "17:00 (PM peak)"}

# Color limits
base_max  = max(od_to_array(od_base, snapshots[h]).max() for h in KEY_HOURS)
delta_abs = max(
    abs(od_to_array(od_eq, snapshots[h]) - od_to_array(od_base, snapshots[h])).max()
    for h in KEY_HOURS
)

import matplotlib.colors as mcolors

cmap_base  = "Blues"
cmap_delta = "RdBu_r"   # diverging: blue=decrease, red=increase

axes_heat = {}
for col, h in enumerate(KEY_HOURS):
    snap = snapshots[h]
    base_mat  = od_to_array(od_base, snap)
    delta_mat = od_to_array(od_eq, snap) - base_mat

    # Row 0: base OD
    ax0 = fig.add_subplot(inner_left[0, col])
    im0 = ax0.imshow(base_mat, cmap=cmap_base,
                     vmin=0, vmax=base_max, aspect="auto")
    ax0.set_xticks([0, 1, 2]); ax0.set_yticks([0, 1, 2])
    ax0.set_xticklabels(NODES, fontsize=9)
    ax0.set_yticklabels(NODES, fontsize=9)
    if col == 0:
        ax0.set_ylabel("Origin", fontsize=9)
    ax0.set_title(HOUR_LABEL[h], fontsize=9, pad=3)
    ax0.grid(False)
    # Annotate values
    for r in range(3):
        for c2 in range(3):
            v = base_mat[r, c2]
            if v > 0.05:
                ax0.text(c2, r, f"{v:.1f}", ha="center", va="center",
                         fontsize=7.5, color="white" if v > base_max*0.6 else "black")

    # Row 1: ΔOD
    ax1 = fig.add_subplot(inner_left[1, col])
    im1 = ax1.imshow(delta_mat, cmap=cmap_delta,
                     vmin=-delta_abs, vmax=delta_abs, aspect="auto")
    ax1.set_xticks([0, 1, 2]); ax1.set_yticks([0, 1, 2])
    ax1.set_xticklabels(NODES, fontsize=9)
    ax1.set_yticklabels(NODES, fontsize=9)
    if col == 0:
        ax1.set_ylabel("Origin", fontsize=9)
    ax1.set_xlabel("Destination", fontsize=9)
    ax1.grid(False)
    for r in range(3):
        for c2 in range(3):
            v = delta_mat[r, c2]
            if abs(v) > 0.01:
                ax1.text(c2, r, f"{v:+.2f}", ha="center", va="center",
                         fontsize=7, color="black")

    axes_heat[(0, col)] = ax0
    axes_heat[(1, col)] = ax1

# Row labels (shared)
axes_heat[(0, 0)].annotate("Base OD\n[veh/h]", xy=(-0.55, 0.5),
    xycoords="axes fraction", ha="right", va="center", fontsize=9,
    fontweight="bold", rotation=0)
axes_heat[(1, 0)].annotate("\u0394OD\n(Equil.\u2212Base)", xy=(-0.55, 0.5),
    xycoords="axes fraction", ha="right", va="center", fontsize=9,
    fontweight="bold", color="#C00000", rotation=0)

# Colorbars
fig.colorbar(im0, ax=[axes_heat[(0, c)] for c in range(3)],
             orientation="vertical", fraction=0.03, pad=0.04,
             label="Flow [veh/h]")
cb1 = fig.colorbar(im1, ax=[axes_heat[(1, c)] for c in range(3)],
                   orientation="vertical", fraction=0.03, pad=0.04,
                   label="$\Delta$ Flow [veh/h]")

# ── Right panel: EV stock 24-h ─────────────────────────────────────────────
ax_ev = fig.add_subplot(outer[1])

h_arr = np.array(hours)
ls_base = dict(linestyle="--", alpha=0.7, linewidth=1.6)
ls_eq   = dict(linestyle="-",  alpha=0.95, linewidth=1.8)

for node in NODES:
    c = NODE_COLOR[node]
    ax_ev.plot(h_arr, ev_x_base[node].values,  color=c, **ls_base)
    ax_ev.plot(h_arr, ev_x_eq[node].values,    color=c, **ls_eq,
               label=f"Node {node}")

ax_ev.set_xlabel("Hour of day", fontsize=11)
ax_ev.set_ylabel("EV stock [vehicles]", fontsize=11)
ax_ev.set_title("(c) EV stock: base vs equilibrium", fontsize=11, pad=4)
ax_ev.set_xlim(0, 23)
ax_ev.set_xticks([0, 6, 12, 18, 23])

# Custom legend: node colours + linestyle explanation
handles = [mpatches.Patch(color=NODE_COLOR[n], label=f"Node {n} ({NODES.index(n)*'   '})") for n in NODES]
from matplotlib.lines import Line2D
h_dash  = Line2D([0],[0], color="gray", linestyle="--", lw=1.5, label="Base OD")
h_solid = Line2D([0],[0], color="gray", linestyle="-",  lw=1.8, label="Equilibrium")
handles_all = [
    mpatches.Patch(color=NODE_COLOR["A"], label="Node A"),
    mpatches.Patch(color=NODE_COLOR["B"], label="Node B"),
    mpatches.Patch(color=NODE_COLOR["C"], label="Node C"),
    h_dash, h_solid,
]
ax_ev.legend(handles=handles_all, fontsize=8.5, loc="upper right",
             ncol=1, framealpha=0.85)

# Panel labels
for ax, label in [(axes_heat[(0, 0)], "(a)"), (axes_heat[(1, 0)], "(b)"), (ax_ev, "")]:
    pass  # already set in titles

fig.text(0.01, 0.95, "(a) Base OD matrices at key hours", fontsize=10, fontweight="bold")
fig.text(0.01, 0.50, "(b) \u0394OD (Equilibrium \u2212 Base)", fontsize=10,
         fontweight="bold", color="#C00000")

# ── Save ──────────────────────────────────────────────────────────────────────
out_path = os.path.join(FIG_DIR, "fig10_od_shift.pdf")
fig.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"Saved: {out_path}")

# Also print a text table
print()
print("=" * 70)
print("OD Matrix Summary: Base vs Equilibrium")
print("=" * 70)

od_pairs = [(i, j) for i in NODES for j in NODES if i != j]

print(f"\n{'OD pair':>8}  " + "  ".join(f"h={h:02d}(base) h={h:02d}(eq) h={h:02d}(Δ)" for h in KEY_HOURS))
print("-" * 100)
for orig, dest in od_pairs:
    row = f"  {orig}->{dest}  "
    for h in KEY_HOURS:
        snap = snapshots[h]
        b = od_base[snap].loc[orig, dest]
        e = od_eq[snap].loc[orig, dest]
        row += f"  {b:6.2f}     {e:6.2f}   {e-b:+6.3f}    "
    print(row)

print()
print("EV stock daily average:")
print(f"  Node  Base   Equil.  Delta")
for n in NODES:
    b = ev_x_base[n].mean()
    e = ev_x_eq[n].mean()
    print(f"  {n}     {b:5.1f}  {e:5.1f}  {e-b:+5.1f}")
print()
print("Key OD shifts at equilibrium:")
shifts = []
for orig, dest in od_pairs:
    for h in KEY_HOURS:
        snap = snapshots[h]
        d = od_eq[snap].loc[orig, dest] - od_base[snap].loc[orig, dest]
        if abs(d) > 0.05:
            shifts.append((abs(d), orig, dest, h, d))
shifts.sort(reverse=True)
for _, orig, dest, h, d in shifts[:8]:
    print(f"  h={h:02d}  {orig}->{dest}  {d:+.3f} veh/h")
"""
generate_paper_figures.py
-------------------------
Generate all publication-quality figures for the LaTeX paper.
Saves to  ../0_Paper/1_Figures/

Style: Nature-journal conventions
  - Double column (183 mm) or single column (89 mm) widths
  - Arial / Helvetica / DejaVu Sans, 8 pt body
  - No top/right spines; inward ticks; no background grid
  - Colorblind-safe palette (Wong 2011)
  - Panel labels (a)(b)(c) in bold upper-left
  - DPI 300; PDF with embedded fonts

Run from 1_PyPSA_model/:
    python generate_paper_figures.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import warnings

from synthetic_data  import (make_snapshots, make_demand,
                              make_solar_cf, get_default_params)
from od_matrix       import make_od_matrices, od_to_ev_dynamics
from ev_coopt_model  import build_network, solve, extract_results
from incentive       import compute_incentive_signal
from queueing        import waiting_time_matrix, total_mobility_cost

# ── Output path ───────────────────────────────────────────────────────────────
FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "0_Paper", "1_Figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ── Nature-journal column widths ──────────────────────────────────────────────
COL1 = 89  / 25.4   # single column: 3.50 in
COL2 = 183 / 25.4   # double column: 7.20 in

# ── Colorblind-safe palette (Wong 2011) ───────────────────────────────────────
NODE_COLORS  = {"Res": "#2271B2", "Com": "#D55E00", "Ind": "#009E73"}
SOLAR_COLOR  = "#E69F00"
ZERO_COLOR   = "#555555"
ACTIVE_COLOR = "#CC3311"

# ── Global rcParams (Nature style) ────────────────────────────────────────────
matplotlib.rcParams.update({
    # ── Typography ──────────────────────────────────────────────────────────
    "font.family":          "sans-serif",
    "font.sans-serif":      ["Arial", "Helvetica Neue", "Helvetica",
                             "DejaVu Sans"],
    "font.size":            8,
    "axes.labelsize":       8,
    "axes.titlesize":       8,
    "xtick.labelsize":      7,
    "ytick.labelsize":      7,
    "legend.fontsize":      7,
    # ── Line / patch weights ────────────────────────────────────────────────
    "lines.linewidth":      1.0,
    "lines.markersize":     3.5,
    "patch.linewidth":      0.4,
    "axes.linewidth":       0.6,
    "hatch.linewidth":      0.4,
    # ── Ticks ───────────────────────────────────────────────────────────────
    "xtick.major.size":     3.0,
    "ytick.major.size":     3.0,
    "xtick.minor.size":     1.5,
    "ytick.minor.size":     1.5,
    "xtick.major.width":    0.6,
    "ytick.major.width":    0.6,
    "xtick.direction":      "in",
    "ytick.direction":      "in",
    "xtick.top":            False,
    "ytick.right":          False,
    # ── Spines ──────────────────────────────────────────────────────────────
    "axes.spines.top":      False,
    "axes.spines.right":    False,
    # ── Grid ────────────────────────────────────────────────────────────────
    "axes.grid":            False,
    # ── Legend ──────────────────────────────────────────────────────────────
    "legend.frameon":       False,
    "legend.handlelength":  1.2,
    "legend.handletextpad": 0.4,
    "legend.borderpad":     0.2,
    "legend.labelspacing":  0.25,
    "legend.columnspacing": 1.0,
    # ── Figure / save ───────────────────────────────────────────────────────
    "figure.dpi":           150,      # screen preview
    "savefig.dpi":          300,      # print quality
    "savefig.bbox":         "tight",
    "savefig.pad_inches":   0.03,
    # ── Fonts in PDF (editable in Illustrator / Inkscape) ───────────────────
    "pdf.fonttype":         42,
    "ps.fonttype":          42,
})

H = np.arange(24)   # hour axis 0–23


# ── Helper utilities ──────────────────────────────────────────────────────────

def save(fig, name):
    p = os.path.join(FIG_DIR, name)
    fig.savefig(p, dpi=300, bbox_inches="tight")
    print(f"  -> {p}")
    plt.close(fig)


def clean_ax(ax):
    """Remove redundant spines; ticks already set globally."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def panel_label(ax, text, x=-0.13, y=1.05):
    """Bold upper-left panel label, e.g. '(a)'."""
    ax.text(x, y, text, transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="top", ha="right",
            clip_on=False)


def hour_axis(ax):
    """Standard 0–23 hour x-axis."""
    ax.set_xlim(-0.5, 23.5)
    ax.set_xticks([0, 6, 12, 18, 23])
    ax.set_xlabel("Hour of day")


def node_tag(ax, node, loc="upper right"):
    """Coloured 'Node X' tag inside panel."""
    kw = dict(transform=ax.transAxes, fontsize=7,
              color=NODE_COLORS[node], fontweight="bold")
    if loc == "upper right":
        ax.text(0.97, 0.96, f"Node {node}", ha="right", va="top", **kw)
    else:
        ax.text(0.03, 0.96, f"Node {node}", ha="left",  va="top", **kw)


# ── 0. Solve model (once) ─────────────────────────────────────────────────────
print("Solving model …")
snapshots   = make_snapshots()
params      = get_default_params()
demand      = make_demand(snapshots)
od_base     = make_od_matrices(snapshots)
ev_x, lam_d = od_to_ev_dynamics(od_base, snapshots, n_total=params["N_total"])
c_plugs     = params["c_plugs"]          # {"Res": 12, "Com": 9, "Ind": 6}
mu          = params["mu"]               # 0.75 veh/h

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    net = build_network(snapshots, demand, ev_x, params)
    net = solve(net, ev_x, params, solver="highs")

results = extract_results(net)
pi, terms = compute_incentive_signal(net, ev_x, lam_d, params)
solar_cf  = make_solar_cf(snapshots)

lmp      = results["lmp"]
p_v2g    = results["p_v2g"]
p_charge = results["p_charge"]
soc      = results["soc"]
gen      = results["gen"]


# ── Fig 1: Network topology schematic ────────────────────────────────────────
def fig_topology():
    fig, ax = plt.subplots(figsize=(COL1 * 1.05, COL1 * 0.9))
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(-0.65, 2.15)
    ax.axis("off")

    # Node positions (equilateral-like triangle)
    pos = {"Res": (0.0, 0.0), "Com": (2.0, 0.0), "Ind": (1.0, 1.73)}
    lines_def = [
        ("Res", "Com", "1.5 MW\n(N-1 constrained)"),
        ("Com", "Ind", "2.0 MW"),
        ("Res", "Ind", "2.0 MW"),
    ]

    # Draw transmission lines
    for n1, n2, cap in lines_def:
        x0, y0 = pos[n1]; x1, y1 = pos[n2]
        ax.plot([x0, x1], [y0, y1], "-",
                color="#777777", lw=1.2, zorder=1)
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        # Perpendicular offset for label
        dx, dy = x1 - x0, y1 - y0
        norm    = (dx**2 + dy**2) ** 0.5
        ox, oy  = -dy / norm * 0.14, dx / norm * 0.14
        ax.text(mx + ox, my + oy, cap,
                ha="center", va="center", fontsize=6,
                color="#444444",
                bbox=dict(boxstyle="round,pad=0.18", fc="white",
                          ec="none", alpha=0.9))

    # Node info
    node_info = {
        "Res": "Residential\n5 MW grid · 4 MW solar\n210 EVs · 12 plugs",
        "Com": "Commercial\n4 MW (130 $/MWh)\n40 EVs · 9 plugs",
        "Ind": "Industrial\n3 MW (80 $/MWh)\n50 EVs · 6 plugs",
    }
    for node, (x, y) in pos.items():
        # Outer ring
        ring = plt.Circle((x, y), 0.255,
                           facecolor="white",
                           edgecolor=NODE_COLORS[node], linewidth=1.2,
                           zorder=2)
        ax.add_patch(ring)
        # Filled circle
        circ = plt.Circle((x, y), 0.23,
                           facecolor=NODE_COLORS[node],
                           edgecolor="none", zorder=3, alpha=0.92)
        ax.add_patch(circ)
        ax.text(x, y, node, ha="center", va="center",
                fontsize=14, fontweight="bold", color="white", zorder=4)
        # Info box below (or above for C)
        yoff = -0.44 if node != "Ind" else 0.44
        va   = "top"  if node != "Ind" else "bottom"
        ax.text(x, y + yoff, node_info[node],
                ha="center", va=va, fontsize=5.8, color="#222222",
                linespacing=1.4,
                bbox=dict(boxstyle="round,pad=0.22",
                          fc="#F8F8F8",
                          ec=NODE_COLORS[node], lw=0.7))

    # Footer
    ax.text(1.0, -0.60,
            "300 shared EVs  ·  11 kV triangular ring  ·  DC optimal power flow",
            ha="center", va="bottom", fontsize=6, color="#666666",
            style="italic")

    fig.tight_layout(pad=0.2)
    return fig

save(fig_topology(), "fig01_topology.pdf")


# ── Fig 2: Input profiles ─────────────────────────────────────────────────────
def fig_inputs():
    fig, axes = plt.subplots(3, 1, figsize=(COL2, COL2 * 0.80), sharex=True)
    fig.subplots_adjust(hspace=0.10)

    # (a) Non-EV demand
    ax = axes[0]
    for node in ["Res", "Com", "Ind"]:
        ax.plot(H, demand[node], color=NODE_COLORS[node],
                lw=1.0, label=f"Node {node}")
    ax.set_ylabel("Demand (MW)")
    ax.legend(loc="upper right", ncol=3)
    clean_ax(ax); panel_label(ax, "(a)")

    # (b) Solar capacity factor
    ax = axes[1]
    ax.fill_between(H, 0, solar_cf.values,
                    color=SOLAR_COLOR, alpha=0.70, lw=0)
    ax.plot(H, solar_cf.values, color=SOLAR_COLOR, lw=0.8,
            label="Solar PV (Node Res)")
    ax.set_ylabel("Capacity factor (–)")
    ax.set_ylim(0, 1.18)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.25))
    ax.legend(loc="upper right")
    clean_ax(ax); panel_label(ax, "(b)")

    # (c) EV demand arrival rate
    ax = axes[2]
    for node in ["Res", "Com", "Ind"]:
        ax.plot(H, lam_d[node], color=NODE_COLORS[node],
                lw=1.0, label=f"Node {node}")
    ax.set_ylabel(r"Arrival rate (veh h$^{-1}$)")
    ax.legend(loc="upper right", ncol=3)
    clean_ax(ax); panel_label(ax, "(c)")
    hour_axis(ax)

    return fig

save(fig_inputs(), "fig02_inputs.pdf")


# ── Fig 3: EV availability & queue utilisation ────────────────────────────────
def fig_ev_availability():
    fig, axes = plt.subplots(2, 1, figsize=(COL2, COL2 * 0.58), sharex=True)
    fig.subplots_adjust(hspace=0.10)

    # (a) EV stock
    ax = axes[0]
    for node in ["Res", "Com", "Ind"]:
        ax.plot(H, ev_x[node], color=NODE_COLORS[node],
                lw=1.0, label=f"Node {node}")
    ax.set_ylabel("EV stock (vehicles)")
    ax.legend(loc="lower right", ncol=3)
    clean_ax(ax); panel_label(ax, "(a)")

    # (b) Queue utilisation ρ = λ / (c_n · μ)
    ax = axes[1]
    for node in ["Res", "Com", "Ind"]:
        rho = lam_d[node] / (c_plugs[node] * mu)
        ax.plot(H, rho.clip(upper=1.45),
                color=NODE_COLORS[node], lw=1.0, label=f"Node {node}")
    ax.axhline(1.0, color=ACTIVE_COLOR, lw=0.75, ls="--",
               label=r"Stability limit $\rho = 1$")
    ax.set_ylabel(r"Utilisation $\rho_{n,t}$ (–)")
    ax.set_ylim(0, 1.50)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.25))
    ax.legend(loc="upper right", ncol=2)
    clean_ax(ax); panel_label(ax, "(b)")
    hour_axis(ax)

    return fig

save(fig_ev_availability(), "fig03_ev_availability.pdf")


# ── Fig 4: Locational marginal prices ─────────────────────────────────────────
def fig_lmp():
    fig, axes = plt.subplots(2, 1, figsize=(COL2, COL2 * 0.58), sharex=True)
    fig.subplots_adjust(hspace=0.10)

    # (a) Nodal LMP
    ax = axes[0]
    for node in ["Res", "Com", "Ind"]:
        ax.step(H, lmp[node], color=NODE_COLORS[node],
                lw=1.0, label=f"Node {node}", where="post")
    ax.set_ylabel(r"LMP (\$/MWh)")
    ax.legend(loc="upper right", ncol=3)
    clean_ax(ax); panel_label(ax, "(a)")

    # (b) Inter-nodal congestion rent
    ax = axes[1]
    spread_ResCom = (lmp["Com"] - lmp["Res"]).clip(lower=0)
    spread_ResInd = (lmp["Ind"] - lmp["Res"]).clip(lower=0)
    ax.fill_between(H, 0, spread_ResCom, alpha=0.60,
                    color=NODE_COLORS["Com"],
                    label=r"$\lambda_{\rm Com}^{\rm LMP} - \lambda_{\rm Res}^{\rm LMP}$")
    ax.fill_between(H, 0, spread_ResInd, alpha=0.60,
                    color=NODE_COLORS["Ind"],
                    label=r"$\lambda_{\rm Ind}^{\rm LMP} - \lambda_{\rm Res}^{\rm LMP}$")
    ax.set_ylabel(r"Congestion rent (\$/MWh)")
    ax.legend(loc="upper right")
    clean_ax(ax); panel_label(ax, "(b)")
    hour_axis(ax)

    return fig

save(fig_lmp(), "fig04_lmp.pdf")


# ── Fig 5: EV dispatch and state of charge ────────────────────────────────────
def fig_ev_dispatch():
    fig, axes = plt.subplots(3, 1, figsize=(COL2, COL2 * 0.95), sharex=True)
    fig.subplots_adjust(hspace=0.10)

    # (a) V2G discharge power
    ax = axes[0]
    bottom = np.zeros(24)
    for node in ["Res", "Com", "Ind"]:
        ax.bar(H, p_v2g[node], bottom=bottom,
               color=NODE_COLORS[node], alpha=0.85,
               label=f"Node {node}", width=0.75, linewidth=0)
        bottom += p_v2g[node].values
    ax.set_ylabel("V2G power (MW)")
    ax.legend(loc="upper right", ncol=3)
    clean_ax(ax); panel_label(ax, "(a)")

    # (b) Charging power
    ax = axes[1]
    bottom = np.zeros(24)
    for node in ["Res", "Com", "Ind"]:
        ax.bar(H, p_charge[node], bottom=bottom,
               color=NODE_COLORS[node], alpha=0.70,
               label=f"Node {node}", width=0.75, linewidth=0)
        bottom += p_charge[node].values
    ax.set_ylabel("Charging power (MW)")
    ax.legend(loc="upper right", ncol=3)
    clean_ax(ax); panel_label(ax, "(b)")

    # (c) Aggregate SoC with mobility floor
    ax = axes[2]
    for node in ["Res", "Com", "Ind"]:
        ax.plot(H, soc[node],
                color=NODE_COLORS[node], lw=1.2, label=f"Node {node}")
        floor = ev_x[node] * params["E_min_trip"]
        ax.plot(H, floor,
                color=NODE_COLORS[node], lw=0.65, ls=":", alpha=0.85)
    ax.plot([], [], "k:", lw=0.65,
            label=r"Mobility floor $x_{n,t}\,E^{\rm min}$")
    ax.set_ylabel("State of charge (MWh)")
    ax.legend(loc="upper right", ncol=2)
    clean_ax(ax); panel_label(ax, "(c)")
    hour_axis(ax)

    return fig

save(fig_ev_dispatch(), "fig05_ev_dispatch.pdf")


# ── Fig 6: Generator dispatch stack ──────────────────────────────────────────
def fig_generator():
    fig, ax = plt.subplots(figsize=(COL2, COL2 * 0.44))

    GEN_COLORS = {
        "solar_Res": SOLAR_COLOR,
        "gen_Res":   NODE_COLORS["Res"],
        "gen_Ind":   NODE_COLORS["Ind"],
        "gen_Com":   NODE_COLORS["Com"],
    }
    GEN_LABELS = {
        "solar_Res": r"Solar Res (0 \$/MWh)",
        "gen_Res":   r"Grid import Res (40 \$/MWh)",
        "gen_Ind":   r"CHP Ind (80 \$/MWh)",
        "gen_Com":   r"Gas peaker Com (130 \$/MWh)",
    }
    bottom = np.zeros(24)
    for g in ["solar_Res", "gen_Res", "gen_Ind", "gen_Com"]:
        if g in gen.columns:
            ax.bar(H, gen[g], bottom=bottom,
                   color=GEN_COLORS[g], alpha=0.85,
                   label=GEN_LABELS[g], width=0.75, linewidth=0)
            bottom += gen[g].values

    # Total non-EV load line
    ax.plot(H, demand.sum(axis=1).values,
            color="#111111", lw=0.9, ls="--",
            label="Total non-EV demand", zorder=5)

    ax.set_ylabel("Power (MW)")
    ax.legend(loc="upper left", ncol=2)
    ax.set_xlim(-0.5, 23.5)
    ax.set_xticks([0, 6, 12, 18, 23])
    ax.set_xlabel("Hour of day")
    clean_ax(ax)
    fig.tight_layout(pad=0.3)
    return fig

save(fig_generator(), "fig06_generator.pdf")


# ── Fig 7: Composite incentive signal – all nodes ─────────────────────────────
def fig_incentive_all():
    fig, axes = plt.subplots(3, 1, figsize=(COL2, COL2 * 1.05), sharex=True)
    fig.subplots_adjust(hspace=0.12)

    BAR_COLORS = {
        "v2g":   "#2271B2",    # blue  – V2G grid value
        "mob":   "#CC3311",    # red   – mobility cost (negative)
        "queue": "#009E73",    # teal  – queue waiting benefit
    }
    panel_ids = ["(a)", "(b)", "(c)"]

    for i, node in enumerate(["Res", "Com", "Ind"]):
        ax = axes[i]

        ax.bar(H, terms["term_v2g"][node],
               color=BAR_COLORS["v2g"],   alpha=0.80, width=0.65, linewidth=0,
               label=r"V2G grid value $\lambda^{\rm LMP}\bar{P}_{\rm dis}\Delta t$")
        ax.bar(H, -terms["term_mob"][node],
               color=BAR_COLORS["mob"],   alpha=0.75, width=0.65, linewidth=0,
               label=r"$-$Mobility cost $\mu_{n,t}\,E^{\rm min}$")
        ax.bar(H, terms["term_queue"][node],
               color=BAR_COLORS["queue"], alpha=0.75, width=0.65, linewidth=0,
               label=r"Queue benefit $\alpha\lambda^d|\partial W/\partial x|$")

        ax.plot(H, pi[node],
                color="#111111", lw=1.1, marker="o", ms=2.0, zorder=6,
                label=rf"$\pi_{{{node},t}}$ (composite)")

        ax.axhline(0, color=ZERO_COLOR, lw=0.45, ls="--", zorder=0)
        ax.set_ylabel(r"(\$/vehicle)")
        node_tag(ax, node, loc="upper right")
        clean_ax(ax)
        panel_label(ax, panel_ids[i])

        # Legend on first panel only to avoid clutter
        if i == 0:
            ax.legend(loc="upper left", ncol=2, fontsize=6.5)

    hour_axis(axes[-1])
    return fig

save(fig_incentive_all(), "fig07_incentive_decomp.pdf")


# ── Fig 8: Mobility–energy coupling constraint ────────────────────────────────
def fig_coupling_constraint():
    fig, axes = plt.subplots(1, 3,
                              figsize=(COL2, COL2 * 0.42),
                              sharey=False)
    fig.subplots_adjust(wspace=0.38)

    panel_ids = ["(a)", "(b)", "(c)"]
    for i, node in enumerate(["Res", "Com", "Ind"]):
        ax = axes[i]
        floor = (ev_x[node] * params["E_min_trip"]).values
        soc_n = soc[node].values
        cap   = (ev_x[node] * params["E_cap"]).values

        # Capacity envelope
        ax.fill_between(H, 0, cap, alpha=0.10,
                        color=NODE_COLORS[node], lw=0,
                        label=r"Capacity $xE^{\rm cap}$")
        # Mobility floor shading
        ax.fill_between(H, 0, floor, alpha=0.18,
                        color=ACTIVE_COLOR, lw=0,
                        label=r"Floor $xE^{\rm min}$")
        # Floor boundary
        ax.plot(H, floor, color=ACTIVE_COLOR, lw=0.7, ls=":")
        # Optimal SoC
        ax.plot(H, soc_n, color=NODE_COLORS[node],
                lw=1.2, label="Optimal SoC")

        # Mark binding hours
        active = np.abs(soc_n - floor) < 1e-3
        if active.any():
            ax.scatter(H[active], soc_n[active],
                       color=ACTIVE_COLOR, s=14, zorder=5,
                       label="Binding")

        ax.set_title(f"Node {node}", fontsize=8,
                     color=NODE_COLORS[node], fontweight="bold", pad=4)
        ax.set_xlabel("Hour of day", fontsize=7)
        if i == 0:
            ax.set_ylabel("SoC (MWh)")
        ax.set_xticks([0, 6, 12, 18, 23])
        ax.set_xlim(-0.5, 23.5)
        clean_ax(ax)
        panel_label(ax, panel_ids[i], x=-0.18, y=1.12)
        if i == 0:
            ax.legend(fontsize=6, loc="upper left")

    fig.tight_layout(pad=0.3)
    return fig

save(fig_coupling_constraint(), "fig08_coupling_constraint.pdf")


print("\nAll figures saved to:", os.path.abspath(FIG_DIR))
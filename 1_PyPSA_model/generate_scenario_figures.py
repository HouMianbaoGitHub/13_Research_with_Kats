"""
generate_scenario_figures.py
----------------------------
Generate publication-quality figures for scenario and sensitivity analysis.

Produces (saved to ../0_Paper/1_Figures/):
  fig09_msa_convergence.pdf  — MSA iteration history
  fig10_od_shift.pdf         — Equilibrium OD heatmaps + EV stock shift
  fig11_ablation.pdf         — Component ablation (S0–S4 bar comparison)
  fig12_sensitivity.pdf      — Parameter sensitivity (2x2 grid)

Style: Nature-journal conventions (identical settings to generate_paper_figures.py)

Run from 1_PyPSA_model/:
    python generate_scenario_figures.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.gridspec as gridspec
import warnings

from synthetic_data   import make_snapshots, make_demand, get_default_params
from od_matrix        import make_od_matrices, od_to_ev_dynamics
from od_response      import run_msa_equilibrium, DEFAULT_TRAVEL_COST
from scenario_analysis import run_ablation, run_sensitivity_beta, \
                               run_sensitivity_alpha, run_sensitivity_solar, \
                               run_sensitivity_line, BETA_BASE, NODES

# ── Output path ───────────────────────────────────────────────────────────────
FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "0_Paper", "1_Figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ── Column widths (Nature) ─────────────────────────────────────────────────────
COL1 = 89  / 25.4   # single column 3.50 in
COL2 = 183 / 25.4   # double column 7.20 in

# ── Colorblind-safe palette (Wong 2011) ───────────────────────────────────────
NODE_COLORS  = {"Res": "#2271B2", "Com": "#D55E00", "Ind": "#009E73"}
SCEN_COLORS  = ["#777777", "#2271B2", "#009E73", "#E69F00", "#CC3311"]  # S0..S4
SOLAR_COLOR  = "#E69F00"
LINE_COLOR   = "#CC3311"

matplotlib.rcParams.update({
    "font.family":          "sans-serif",
    "font.sans-serif":      ["Arial", "Helvetica Neue", "Helvetica", "DejaVu Sans"],
    "font.size":            8,
    "axes.labelsize":       8,
    "axes.titlesize":       8,
    "xtick.labelsize":      7,
    "ytick.labelsize":      7,
    "legend.fontsize":      7,
    "lines.linewidth":      1.0,
    "lines.markersize":     4.0,
    "patch.linewidth":      0.4,
    "axes.linewidth":       0.6,
    "xtick.major.size":     3.0,
    "ytick.major.size":     3.0,
    "xtick.major.width":    0.6,
    "ytick.major.width":    0.6,
    "xtick.direction":      "in",
    "ytick.direction":      "in",
    "xtick.top":            False,
    "ytick.right":          False,
    "axes.spines.top":      False,
    "axes.spines.right":    False,
    "axes.grid":            False,
    "legend.frameon":       False,
    "legend.handlelength":  1.2,
    "legend.handletextpad": 0.4,
    "legend.borderpad":     0.2,
    "legend.labelspacing":  0.25,
    "figure.dpi":           150,
    "savefig.dpi":          300,
    "savefig.bbox":         "tight",
    "savefig.pad_inches":   0.03,
    "pdf.fonttype":         42,
    "ps.fonttype":          42,
})

H = np.arange(24)


def save(fig, name):
    p = os.path.join(FIG_DIR, name)
    fig.savefig(p, dpi=300, bbox_inches="tight")
    print(f"  -> {p}")
    plt.close(fig)


def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def panel_label(ax, text, x=-0.13, y=1.05):
    ax.text(x, y, text, transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="top", ha="right", clip_on=False)


# ══════════════════════════════════════════════════════════════════════════════
# Data preparation
# ══════════════════════════════════════════════════════════════════════════════

print("=" * 65)
print("  Generating scenario figures  |  This may take 1–2 minutes")
print("=" * 65)

snapshots = make_snapshots()
params    = get_default_params()
demand    = make_demand(snapshots)
od_base   = make_od_matrices(snapshots)

# ── Main equilibrium run (used for fig09 and fig10) ──────────────────────────
print("\n[1] Running main MSA equilibrium (beta={}) ...".format(BETA_BASE))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    eq = run_msa_equilibrium(
        snapshots, demand, params, od_base,
        beta=BETA_BASE, max_iter=30, tol=5e-4, verbose=True,
    )

# ── Open-loop run (needed for fig10 base comparison) ─────────────────────────
print("\n[2] Running open-loop base (fixed OD) ...")
from ev_coopt_model import build_network, solve, extract_results
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    ev_x_base, lam_d_base = od_to_ev_dynamics(od_base, snapshots,
                                               n_total=params["N_total"])
    net_base = build_network(snapshots, demand, ev_x_base, params)
    net_base = solve(net_base, ev_x_base, params, solver="highs")

# ── Ablation scenarios (used for fig11) ──────────────────────────────────────
print("\n[3] Running ablation scenarios (S0–S4) ...")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    ablation = run_ablation(snapshots, demand, params, od_base,
                             beta=BETA_BASE, verbose=True)

# ── Sensitivity sweeps (used for fig12) ──────────────────────────────────────
print("\n[4] Running sensitivity sweeps ...")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    print("  beta sweep ...")
    sa_beta  = run_sensitivity_beta(snapshots, demand, params, od_base,
                                     betas=(0.10, 0.25, 0.50, 1.00, 2.00))
    print("  alpha sweep ...")
    sa_alpha = run_sensitivity_alpha(snapshots, demand, params, od_base,
                                      alphas=(1.0, 5.0, 10.0, 25.0, 50.0))
    print("  solar sweep ...")
    sa_solar = run_sensitivity_solar(snapshots, demand, params, od_base,
                                      solar_mw=(0.0, 2.0, 4.0, 6.0))
    print("  line sweep ...")
    sa_line  = run_sensitivity_line(snapshots, demand, params, od_base,
                                     s_noms=(1.0, 1.5, 2.0, 3.0))

print("\n[5] Generating figures ...")


# ══════════════════════════════════════════════════════════════════════════════
# Fig 9: MSA convergence diagnostics
# ══════════════════════════════════════════════════════════════════════════════

def fig_msa_convergence(eq_result):
    hist = eq_result["history"]
    iters = hist["iter"].values

    fig, axes = plt.subplots(1, 3, figsize=(COL2, COL2 * 0.38))
    fig.subplots_adjust(wspace=0.42)

    # (a) Relative OD change
    ax = axes[0]
    ax.semilogy(iters, hist["rel_change"].values,
                color="#2271B2", lw=1.1, marker="o", ms=3)
    ax.axhline(5e-4, color="#CC3311", lw=0.75, ls="--", label=r"$\varepsilon=5\times10^{-4}$")
    ax.set_xlabel("MSA iteration")
    ax.set_ylabel(r"Relative OD change $\delta^{(k)}$")
    ax.legend(fontsize=6)
    clean_ax(ax)
    panel_label(ax, "(a)")

    # (b) Dispatch cost
    ax = axes[1]
    ax.plot(iters, hist["obj"].values,
            color="#009E73", lw=1.1, marker="s", ms=3)
    ax.set_xlabel("MSA iteration")
    ax.set_ylabel("Dispatch cost (\$)")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(
        lambda x, _: f"{x:,.0f}"))
    clean_ax(ax)
    panel_label(ax, "(b)")

    # (c) Mean incentive signals
    ax = axes[2]
    for node in NODES:
        ax.plot(iters, hist[f"pi_{node}"].values,
                color=NODE_COLORS[node], lw=1.0, marker="o", ms=2.5,
                label=f"$\\bar{{\\pi}}_{node}$")
    ax.set_xlabel("MSA iteration")
    ax.set_ylabel(r"Mean incentive $\bar{\pi}_{n}$ (\$/vehicle)")
    ax.axhline(0, color="#888888", lw=0.4, ls=":")
    ax.legend(ncol=1, fontsize=6.5)
    clean_ax(ax)
    panel_label(ax, "(c)")

    fig.tight_layout(pad=0.3)
    return fig


save(fig_msa_convergence(eq), "fig09_msa_convergence.pdf")


# ══════════════════════════════════════════════════════════════════════════════
# Fig 10: OD shift and EV stock comparison
# ══════════════════════════════════════════════════════════════════════════════

def fig_od_shift(eq_result, od_base_dict, snapshots):
    od_eq = eq_result["od_eq"]
    ev_x_eq   = eq_result["ev_x"]
    ev_x_base_df, _ = od_to_ev_dynamics(od_base_dict, snapshots,
                                         n_total=params["N_total"])

    rep_hours = [7, 12, 17]   # representative hours for OD heatmaps
    fig = plt.figure(figsize=(COL2, COL2 * 0.82))
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.30)

    # ── Row 1: OD deviation heatmaps at 3 hours ──────────────────────────────
    vmax = 0.5   # $/h symmetric colour scale for deviation
    for col, h in enumerate(rep_hours):
        ax = fig.add_subplot(gs[0, col])
        snap = snapshots[h]
        delta = (od_eq[snap] - od_base_dict[snap]).values.astype(float)

        im = ax.imshow(delta, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                       aspect="auto", interpolation="nearest")

        ax.set_xticks([0, 1, 2]); ax.set_yticks([0, 1, 2])
        ax.set_xticklabels(NODES, fontsize=7)
        ax.set_yticklabels(NODES, fontsize=7)
        ax.set_title(f"{h:02d}:00", fontsize=8, pad=3)
        if col == 0:
            ax.set_ylabel("Origin", fontsize=7)
        if col == 1:
            ax.set_xlabel("Destination", fontsize=7)

        # Annotate cells
        for i in range(3):
            for j in range(3):
                v = delta[i, j]
                if abs(v) > 0.01:
                    ax.text(j, i, f"{v:+.2f}", ha="center", va="center",
                            fontsize=5.5,
                            color="white" if abs(v) > 0.25 else "#222222")

        panel_label(ax, ["(a)", "(b)", "(c)"][col], x=-0.20, y=1.18)

    # Add colorbar spanning all three heatmaps
    cbar_ax = fig.add_axes([0.92, 0.57, 0.012, 0.33])
    sm = plt.cm.ScalarMappable(cmap="RdBu_r",
                                norm=plt.Normalize(-vmax, vmax))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cbar_ax)
    cb.set_label(r"$\Delta q_{ij}$ (veh/h)", fontsize=6)
    cb.ax.tick_params(labelsize=5.5)

    # ── Row 2: EV stock time series (base vs equilibrium) ────────────────────
    ax = fig.add_subplot(gs[1, :])
    for node in NODES:
        c = NODE_COLORS[node]
        ax.plot(H, ev_x_base_df[node], color=c, lw=0.85, ls="--", alpha=0.7)
        ax.plot(H, ev_x_eq[node], color=c, lw=1.1,
                label=f"Node {node}")

    ax.plot([], [], "k--", lw=0.85, label="Base OD")
    ax.plot([], [], "k-",  lw=1.1,  label="Equilibrium OD")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("EV stock (vehicles)")
    ax.set_xlim(-0.5, 23.5)
    ax.set_xticks([0, 6, 12, 18, 23])
    ax.legend(ncol=3, fontsize=6.5)
    clean_ax(ax)
    panel_label(ax, "(d)", x=-0.04, y=1.05)

    return fig


save(fig_od_shift(eq, od_base, snapshots), "fig10_od_shift.pdf")


# ══════════════════════════════════════════════════════════════════════════════
# Fig 11: Component ablation comparison
# ══════════════════════════════════════════════════════════════════════════════

def fig_ablation(ablation_results):
    scenario_ids = ["S0", "S1", "S2", "S3", "S4"]
    kpis   = [ablation_results[s]["kpis"]  for s in scenario_ids]

    obj  = [k["obj"]  for k in kpis]
    v2g  = [k["v2g"]  for k in kpis]
    mob  = [k["mob"]  for k in kpis]
    co2  = [k["co2"]  for k in kpis]

    long_labels = ["No\nV2G", "Open-\nloop", "Equil.\n(base)",
                   "No\nqueue", "No\ncongestion"]

    x   = np.arange(len(scenario_ids))
    fig, axes = plt.subplots(2, 2, figsize=(COL2, COL2 * 0.80))
    fig.subplots_adjust(hspace=0.50, wspace=0.38)

    panel_data = [
        (axes[0, 0], obj, "Dispatch cost (\$)",        "(a)", ".0f"),
        (axes[0, 1], v2g, "V2G energy (MWh)",           "(b)", ".2f"),
        (axes[1, 0], mob, "Mobility waiting cost (\$)", "(c)", ".0f"),
        (axes[1, 1], co2, r"CO$_2$ emissions (tCO$_2$/day)", "(d)", ".1f"),
    ]

    for ax, vals, ylabel, plabel, fmt in panel_data:
        bars = ax.bar(x, vals, color=SCEN_COLORS, alpha=0.85,
                      width=0.55, linewidth=0.3, edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(long_labels, fontsize=6)
        ax.tick_params(axis="x", length=0)
        ax.set_ylabel(ylabel)
        clean_ax(ax)
        panel_label(ax, plabel)

        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() * 1.01,
                    format(v, fmt), ha="center", va="bottom", fontsize=5.5)

    fig.tight_layout(pad=0.3)
    return fig


save(fig_ablation(ablation), "fig11_ablation.pdf")


# ══════════════════════════════════════════════════════════════════════════════
# Fig 12: Sensitivity analysis (2×2 grid)
# ══════════════════════════════════════════════════════════════════════════════

def fig_sensitivity(sa_beta, sa_alpha, sa_solar, sa_line):
    fig, axes = plt.subplots(2, 2, figsize=(COL2, COL2 * 0.90))
    fig.subplots_adjust(hspace=0.42, wspace=0.38)

    # Helper: plot line on primary axis + twin on secondary
    def twin_plot(ax, xs, y1, y2, xlabel, y1label, y2label,
                  y1color="#2271B2", y2color="#D55E00",
                  xlog=False, marker1="o", marker2="s"):
        ax.plot(xs, y1, color=y1color, lw=1.1,
                marker=marker1, ms=3.5, label=y1label)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(y1label, color=y1color)
        ax.tick_params(axis="y", labelcolor=y1color)
        clean_ax(ax)
        if xlog:
            ax.set_xscale("log")

        ax2 = ax.twinx()
        ax2.plot(xs, y2, color=y2color, lw=1.0, ls="--",
                 marker=marker2, ms=3.0, label=y2label)
        ax2.set_ylabel(y2label, color=y2color, fontsize=7)
        ax2.tick_params(axis="y", labelcolor=y2color, labelsize=6.5)
        ax2.spines["top"].set_visible(False)
        return ax2

    # ── (a) beta sweep: mob cost (left) + dispatch cost (right) ──────────────
    ax = axes[0, 0]
    xs   = sorted(sa_beta.keys())
    mob  = [sa_beta[b]["kpis"]["mob"] for b in xs]
    obj  = [sa_beta[b]["kpis"]["obj"] for b in xs]
    twin_plot(ax, xs, mob, obj,
              xlabel=r"Logit sensitivity $\beta$ [veh/\$]",
              y1label="Mobility cost (\$)",
              y2label="Dispatch cost (\$)")
    panel_label(ax, "(a)")

    # ── (b) alpha sweep: mob cost at fixed alpha=10 (left) + V2G (right) ─────
    ax = axes[0, 1]
    xs   = sorted(sa_alpha.keys())
    mob  = [sa_alpha[a]["kpis"]["mob"] for a in xs]
    v2g  = [sa_alpha[a]["kpis"]["v2g"] for a in xs]
    twin_plot(ax, xs, mob, v2g,
              xlabel=r"Mobility weight $\alpha$ [\$/h]",
              y1label="Mobility cost (\$)",
              y2label="V2G energy (MWh)",
              y2color="#009E73", marker2="^")
    panel_label(ax, "(b)")

    # ── (c) solar sweep: dispatch cost (left) + V2G energy (right) ───────────
    ax = axes[1, 0]
    xs   = sorted(sa_solar.keys())
    obj  = [sa_solar[s]["kpis"]["obj"]  for s in xs]
    v2g  = [sa_solar[s]["kpis"]["v2g"]  for s in xs]
    twin_plot(ax, xs, obj, v2g,
              xlabel="Solar PV capacity (MW)",
              y1label="Dispatch cost (\$)",
              y2label="V2G energy (MWh)",
              y1color="#2271B2", y2color="#E69F00",
              marker2="^")
    panel_label(ax, "(c)")

    # ── (d) line sweep: dispatch cost (left) + LMP spread (right) ────────────
    ax = axes[1, 1]
    xs      = sorted(sa_line.keys())
    obj     = [sa_line[s]["kpis"]["obj"]        for s in xs]
    spread  = [sa_line[s]["kpis"]["lmp_spread"] for s in xs]
    twin_plot(ax, xs, obj, spread,
              xlabel="Line Res–Com capacity (MW)",
              y1label="Dispatch cost (\$)",
              y2label=r"LMP spread (\$/MWh)",
              y1color="#2271B2", y2color="#CC3311",
              marker2="s")
    panel_label(ax, "(d)")

    return fig


save(fig_sensitivity(sa_beta, sa_alpha, sa_solar, sa_line),
     "fig12_sensitivity.pdf")


# ══════════════════════════════════════════════════════════════════════════════
# Fig 13: Cross-scenario LMP profiles
# ══════════════════════════════════════════════════════════════════════════════

def fig_lmp_scenarios(ablation_results):
    """
    LMP time series at each node for all five ablation scenarios S0–S4.
    Legend placed at the bottom centre, outside the axes.
    """
    SCEN = [
        ("S0", "S0  No-V2G",              "#777777", "-",   1.0),
        ("S1", "S1  Open-loop V2G",        "#2271B2", "-",   1.2),
        ("S2", "S2  Equilibrium V2G",      "#009E73", "-",   1.0),
        ("S3", "S3  No-queue equil.",       "#E69F00", "--",  1.0),
        ("S4", "S4  Uncongested equil.",    "#CC3311", "--",  1.0),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(COL2, COL2 * 0.54), sharey=False)
    fig.subplots_adjust(wspace=0.38, bottom=0.30)

    panel_ids = ["(a)", "(b)", "(c)"]
    for col, node in enumerate(NODES):
        ax = axes[col]
        for sid, label, color, ls, lw in SCEN:
            lmp_df = ablation_results[sid]["result"]["results"]["lmp"]
            ax.step(H, lmp_df[node].values,
                    color=color, lw=lw, ls=ls, label=label, where="post")
        ax.set_title(f"Node {node}", fontsize=8,
                     color=NODE_COLORS[node], fontweight="bold", pad=4)
        ax.set_xlabel("Hour of day", fontsize=7)
        if col == 0:
            ax.set_ylabel(r"LMP (\$/MWh)")
        ax.set_xlim(-0.5, 23.5)
        ax.set_xticks([0, 6, 12, 18, 23])
        ax.yaxis.set_major_locator(ticker.MultipleLocator(20))
        clean_ax(ax)
        panel_label(ax, panel_ids[col], x=-0.18, y=1.12)

    # Shared legend at bottom centre, outside all axes
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels,
               loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, 0.01),
               fontsize=6.5, frameon=False,
               handlelength=1.5, handletextpad=0.4,
               columnspacing=1.0)
    return fig


save(fig_lmp_scenarios(ablation), "fig13_lmp_scenarios.pdf")


print("\nAll scenario figures saved to:", os.path.abspath(FIG_DIR))

"""
plot_results.py
---------------
Visualise the co-optimisation results: LMP, V2G dispatch, SoC,
EV availability, and the composite incentive signal.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd

# ── Style ─────────────────────────────────────────────────────────────────────
NODE_COLORS = {"A": "#2196F3", "B": "#FF9800", "C": "#4CAF50"}
FIGSIZE_WIDE = (14, 10)
OUT_DIR = os.path.join(os.path.dirname(__file__), "results")


def _hours(df: pd.DataFrame) -> np.ndarray:
    return np.arange(len(df))


def _savefig(fig, name: str) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved -> {path}")


# ── Individual panels ─────────────────────────────────────────────────────────

def plot_lmp(lmp: pd.DataFrame, ax=None) -> None:
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 3))
    h = _hours(lmp)
    for node in lmp.columns:
        ax.plot(h, lmp[node], color=NODE_COLORS[node], lw=2, label=f"Node {node}")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("LMP [$/MWh]")
    ax.set_title("Locational Marginal Price")
    ax.legend()
    ax.set_xlim(0, len(lmp) - 1)
    ax.grid(True, alpha=0.3)


def plot_ev_dispatch(p_charge: pd.DataFrame,
                     p_v2g:    pd.DataFrame,
                     ax=None) -> None:
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 3))
    h = _hours(p_charge)
    for node in p_charge.columns:
        ax.fill_between(h, 0,  p_v2g[node],
                        color=NODE_COLORS[node], alpha=0.7,
                        label=f"V2G {node}")
        ax.fill_between(h, 0, -p_charge[node],
                        color=NODE_COLORS[node], alpha=0.3,
                        linestyle="--")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Power [MW]")
    ax.set_title("EV Dispatch  (+V2G  /  −Charging)")
    ax.legend(fontsize=8)
    ax.set_xlim(0, len(p_charge) - 1)
    ax.grid(True, alpha=0.3)


def plot_soc(soc: pd.DataFrame, ev_x: pd.DataFrame,
             params: dict, ax=None) -> None:
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 3))
    h = _hours(soc)
    E_cap     = params["E_cap"]
    E_min_trip = params["E_min_trip"]
    for node in soc.columns:
        ax.plot(h, soc[node], color=NODE_COLORS[node], lw=2, label=f"SoC {node}")
        # Mobility floor: x * E_min_trip
        floor = ev_x[node] * E_min_trip
        ax.plot(h, floor, color=NODE_COLORS[node], lw=1,
                linestyle=":", alpha=0.6)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Aggregate SoC [MWh]")
    ax.set_title("EV State of Charge (dotted = mobility floor)")
    ax.legend()
    ax.set_xlim(0, len(soc) - 1)
    ax.grid(True, alpha=0.3)


def plot_ev_availability(ev_x: pd.DataFrame, ax=None) -> None:
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 3))
    h = _hours(ev_x)
    for node in ev_x.columns:
        ax.plot(h, ev_x[node], color=NODE_COLORS[node], lw=2,
                label=f"Station {node}")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("EVs parked [vehicles]")
    ax.set_title("EV Availability  x_{n,t}")
    ax.legend()
    ax.set_xlim(0, len(ev_x) - 1)
    ax.grid(True, alpha=0.3)


def plot_incentive(pi: pd.DataFrame, terms: dict, ax=None) -> None:
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 3))
    h = _hours(pi)
    for node in pi.columns:
        ax.plot(h, pi[node], color=NODE_COLORS[node], lw=2.5,
                label=f"π node {node}")
    ax.axhline(0, color="k", lw=0.8, linestyle="--")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Incentive signal [$/vehicle]")
    ax.set_title("Composite Incentive Signal  π_{n,t}")
    ax.legend()
    ax.set_xlim(0, len(pi) - 1)
    ax.grid(True, alpha=0.3)


def plot_incentive_decomposition(pi: pd.DataFrame, terms: dict,
                                 node: str = "A") -> plt.Figure:
    """Stacked-bar breakdown of π for a single node."""
    fig, ax = plt.subplots(figsize=(10, 4))
    h = _hours(pi)
    ax.bar(h, terms["term_v2g"][node],
           label="V2G grid value  λ^LMP·P̄_dis·Δt",
           color="#1565C0", alpha=0.85)
    ax.bar(h, -terms["term_mob"][node],
           label="−Mobility scarcity  μ·E_min",
           color="#B71C1C", alpha=0.75)
    ax.bar(h, terms["term_queue"][node],
           label="Queue marginal benefit  α·λ^d·|∂W/∂x|",
           color="#2E7D32", alpha=0.75, bottom=0)
    ax.plot(h, pi[node], "k-o", lw=2, ms=4, label=f"π node {node} (total)")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("[$/vehicle]")
    ax.set_title(f"Incentive Signal Decomposition — Node {node}")
    ax.legend(fontsize=8)
    ax.set_xlim(0, len(pi) - 1)
    ax.grid(True, alpha=0.3)
    return fig


# ── Dashboard ─────────────────────────────────────────────────────────────────

def plot_dashboard(results: dict, ev_x: pd.DataFrame,
                   lam_d: pd.DataFrame, pi: pd.DataFrame,
                   terms: dict, params: dict) -> plt.Figure:
    """
    6-panel dashboard summarising all key outputs.
    """
    fig = plt.figure(figsize=FIGSIZE_WIDE)
    gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.55, wspace=0.35)

    plot_ev_availability(ev_x,                              ax=fig.add_subplot(gs[0, 0]))
    plot_lmp(results["lmp"],                                ax=fig.add_subplot(gs[0, 1]))
    plot_ev_dispatch(results["p_charge"], results["p_v2g"], ax=fig.add_subplot(gs[1, 0]))
    plot_soc(results["soc"], ev_x, params,                  ax=fig.add_subplot(gs[1, 1]))
    plot_incentive(pi, terms,                               ax=fig.add_subplot(gs[2, 0]))

    # Generator dispatch summary on last panel
    ax_gen = fig.add_subplot(gs[2, 1])
    gen = results["gen"]
    h   = _hours(gen)
    gen_colors = {"gen_A": "#1565C0", "gen_B": "#D32F2F", "gen_C": "#388E3C"}
    for g in gen.columns:
        ax_gen.plot(h, gen[g], lw=2, label=g,
                    color=gen_colors.get(g, "gray"))
    ax_gen.set_xlabel("Hour of day")
    ax_gen.set_ylabel("Output [MW]")
    ax_gen.set_title("Generator Dispatch")
    ax_gen.legend(fontsize=8)
    ax_gen.set_xlim(0, len(gen) - 1)
    ax_gen.grid(True, alpha=0.3)

    fig.suptitle(
        "EV–Power Co-Optimisation Results\n"
        "3-Node Urban Microgrid · 24-Hour Horizon",
        fontsize=13, fontweight="bold",
    )
    return fig


def save_all(results, ev_x, lam_d, pi, terms, params) -> None:
    """Save dashboard + incentive decomposition to results/ folder."""
    fig1 = plot_dashboard(results, ev_x, lam_d, pi, terms, params)
    _savefig(fig1, "dashboard.png")

    for node in ["A", "B", "C"]:
        fig2 = plot_incentive_decomposition(pi, terms, node=node)
        _savefig(fig2, f"incentive_decomp_{node}.png")

    plt.close("all")

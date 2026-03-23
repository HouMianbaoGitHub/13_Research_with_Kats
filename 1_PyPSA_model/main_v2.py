"""
main_v2.py
----------
V1 vs V2 comparison runner.

V1: exogenous fleet distribution x_{n,t}, queueing cost post-processed.
V2: endogenous fleet distribution x_{n,t} (LP variable),
    queueing cost α·λ·W(x) enters LP objective via PWL epigraph.

Usage:
    python main_v2.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from synthetic_data import (
    make_snapshots, make_demand, make_ev_arrival_rate,
    make_ev_availability, get_default_params,
)
from ev_coopt_model import (
    build_network as build_v1,
    solve, extract_results,
)
from ev_coopt_model_v2 import (
    build_network as build_v2,
    solve_v2, extract_results_v2,
)
from queueing import total_mobility_cost

NODE_COLORS = {"A": "#2196F3", "B": "#FF9800", "C": "#4CAF50"}
OUT_DIR = os.path.join(os.path.dirname(__file__), "results_v2")


def _savefig(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved -> {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("  EV Co-Optimisation  |  V1 (exogenous x) vs V2 (endogenous x)")
    print("=" * 65)

    snapshots = make_snapshots()
    params    = get_default_params()
    demand    = make_demand(snapshots)
    lam_d     = make_ev_arrival_rate(snapshots)
    ev_x_exog = make_ev_availability(snapshots, n_total=params["N_total"])

    hours = np.arange(24)

    # ── Run V1 ────────────────────────────────────────────────────────────────
    print("\n[V1] Exogenous fleet distribution (original model)...")
    n1   = build_v1(snapshots, demand, ev_x_exog, params)
    n1   = solve(n1, ev_x_exog, params, solver="highs")
    r1   = extract_results(n1)
    mob1 = total_mobility_cost(ev_x_exog, lam_d, params["mu"], params["alpha"])

    # ── Run V2 ────────────────────────────────────────────────────────────────
    print("\n[V2] Endogenous fleet + PWL queueing cost in LP...")
    n2 = build_v2(snapshots, demand, params)
    n2 = solve_v2(n2, lam_d, params, solver="highs")
    r2 = extract_results_v2(n2)
    mob2 = total_mobility_cost(r2["ev_x"], lam_d, params["mu"], params["alpha"])

    # ── Summary table ─────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print(f"  {'Metric':<38} {'V1':>10} {'V2':>10}")
    print("  " + "-" * 61)
    metrics = [
        ("LP objective ($)",          n1.objective,                    n2.objective),
        ("Total V2G (MWh)",           r1["p_v2g"].sum().sum(),         r2["p_v2g"].sum().sum()),
        ("Total charging (MWh)",      r1["p_charge"].sum().sum(),      r2["p_charge"].sum().sum()),
        ("Mobility waiting cost ($)", mob1,                            mob2),
        ("Max LMP ($/MWh)",           r1["lmp"].max().max(),           r2["lmp"].max().max()),
        ("Max inter-nodal spread",    r1["lmp"].max(1).sub(r1["lmp"].min(1)).max(),
                                      r2["lmp"].max(1).sub(r2["lmp"].min(1)).max()),
    ]
    for label, v1, v2 in metrics:
        print(f"  {label:<38} {v1:>10.2f} {v2:>10.2f}")
    print("=" * 65)

    # ── Figures ───────────────────────────────────────────────────────────────
    print("\nGenerating comparison figures...")
    _plot_fleet_comparison(r1, r2, ev_x_exog, hours, lam_d)
    _plot_lmp_comparison(r1, r2, hours)
    _plot_dispatch_comparison(r1, r2, hours)
    _plot_cost_breakdown(r1, r2, ev_x_exog, lam_d, params, hours)
    print("\nDone.")


# ── Figure 1: Fleet distribution comparison ───────────────────────────────────

def _plot_fleet_comparison(r1, r2, ev_x_exog, hours, lam_d):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    nodes = ["A", "B", "C"]
    titles = {"A": "Node A (residential)", "B": "Node B (commercial)",
              "C": "Node C (industrial)"}

    for ax, node in zip(axes, nodes):
        ax.plot(hours, ev_x_exog[node], "k--", lw=2, label="V1 exogenous $x$")
        ax.plot(hours, r2["ev_x"][node], color=NODE_COLORS[node],
                lw=2.5, label="V2 optimal $x$")
        ax2 = ax.twinx()
        ax2.fill_between(hours, lam_d[node], alpha=0.15,
                         color=NODE_COLORS[node])
        ax2.set_ylabel("$\\lambda^d$ [veh/h]", color=NODE_COLORS[node],
                       fontsize=9)
        ax2.tick_params(axis="y", colors=NODE_COLORS[node])
        ax.set_title(titles[node])
        ax.set_xlabel("Hour of day")
        ax.set_xlim(0, 23)
        ax.grid(True, alpha=0.3)
        if node == "A":
            ax.set_ylabel("EVs parked [vehicles]")
        ax.legend(fontsize=8)

    fig.suptitle("V1 vs V2: Fleet Distribution $x_{n,t}$\n"
                 "(shaded = demand arrival rate $\\lambda^d$)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    _savefig(fig, "comparison_fleet.png")
    plt.close(fig)


# ── Figure 2: LMP comparison ──────────────────────────────────────────────────

def _plot_lmp_comparison(r1, r2, hours):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    for ax, (results, label) in zip(axes, [(r1, "V1 (exogenous x)"),
                                            (r2, "V2 (endogenous x + PWL)")]):
        for node in ["A", "B", "C"]:
            ax.plot(hours, results["lmp"][node],
                    color=NODE_COLORS[node], lw=2, label=f"Node {node}")
        ax.set_title(label)
        ax.set_xlabel("Hour of day")
        ax.set_ylabel("LMP [$/MWh]")
        ax.set_xlim(0, 23)
        ax.set_ylim(30, 140)
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.suptitle("Locational Marginal Price: V1 vs V2",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    _savefig(fig, "comparison_lmp.png")
    plt.close(fig)


# ── Figure 3: V2G and charging comparison ────────────────────────────────────

def _plot_dispatch_comparison(r1, r2, hours):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    for col, (results, label) in enumerate([(r1, "V1"), (r2, "V2")]):
        # V2G panel
        ax = axes[0, col]
        for node in ["A", "B", "C"]:
            ax.fill_between(hours, 0, results["p_v2g"][node],
                            alpha=0.7, color=NODE_COLORS[node],
                            label=f"Node {node}")
        ax.set_title(f"{label}: V2G dispatch")
        ax.set_ylabel("V2G power [MW]")
        ax.set_xlim(0, 23)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # SoC panel
        ax = axes[1, col]
        for node in ["A", "B", "C"]:
            ax.plot(hours, results["soc"][node],
                    color=NODE_COLORS[node], lw=2, label=f"Node {node}")
        ax.set_title(f"{label}: Aggregate SoC")
        ax.set_ylabel("SoC [MWh]")
        ax.set_xlabel("Hour of day")
        ax.set_xlim(0, 23)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle("EV Dispatch and SoC: V1 vs V2",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    _savefig(fig, "comparison_dispatch.png")
    plt.close(fig)


# ── Figure 4: Mobility cost breakdown ────────────────────────────────────────

def _plot_cost_breakdown(r1, r2, ev_x_exog, lam_d, params, hours):
    from queueing import waiting_time_matrix

    mu    = params["mu"]
    alpha = params["alpha"]

    # Compute hourly mobility cost per node for V1 and V2
    def hourly_mob_cost(ev_x, lam_d_df):
        nodes   = ["A", "B", "C"]
        cost_df = pd.DataFrame(index=ev_x.index, columns=nodes, dtype=float)
        for node in nodes:
            for t in ev_x.index:
                x   = float(ev_x.loc[t, node])
                lam = float(lam_d_df.loc[t, node])
                from queueing import erlang_c
                if x * mu <= lam:
                    cost_df.loc[t, node] = alpha * lam * 1e3
                else:
                    c = erlang_c(max(1, int(round(x))), lam / mu)
                    w = c / (x * mu - lam)
                    cost_df.loc[t, node] = alpha * lam * w
        return cost_df

    mc1 = hourly_mob_cost(ev_x_exog, lam_d)
    mc2 = hourly_mob_cost(r2["ev_x"], lam_d)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=False)
    nodes = ["A", "B", "C"]

    for ax, node in zip(axes, nodes):
        ax.plot(hours, mc1[node].values, "k--", lw=2, label="V1 (exogenous $x$)")
        ax.plot(hours, mc2[node].values, color=NODE_COLORS[node],
                lw=2.5, label="V2 (optimal $x$)")
        ax.set_title(f"Node {node}")
        ax.set_xlabel("Hour of day")
        ax.set_ylabel("Mobility cost $\\alpha\\lambda W$ [$/h]")
        ax.set_xlim(0, 23)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    tot1 = mc1.sum().sum()
    tot2 = mc2.sum().sum()
    fig.suptitle(
        f"Hourly Mobility Waiting Cost per Node: V1 vs V2\n"
        f"Total: V1={tot1:.1f} $  |  V2={tot2:.1f} $  "
        f"(reduction: {(1 - tot2/tot1)*100:.1f} %)",
        fontsize=11, fontweight="bold",
    )
    plt.tight_layout()
    _savefig(fig, "comparison_mob_cost.png")
    plt.close(fig)


if __name__ == "__main__":
    main()

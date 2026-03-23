"""
main.py
-------
Entry point for the EV–Power Co-Optimisation model.

Usage:
    python main.py

Workflow:
    1. Generate 24-h synthetic test data (3-node microgrid)
    2. Build the PyPSA network with time-varying EV constraints
    3. Solve the joint MILP (LP relaxation via HiGHS)
    4. Compute the composite incentive signal from KKT duals
    5. Save plots to  results/
"""

import sys
import os

# Allow imports from this directory
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd

from synthetic_data  import (make_snapshots, make_demand,
                              make_solar_cf, get_default_params)
from od_matrix       import make_od_matrices, od_to_ev_dynamics
from ev_coopt_model  import build_network, solve, extract_results
from incentive       import compute_incentive_signal
from plot_results    import save_all
from queueing        import total_mobility_cost


def main():
    print("=" * 60)
    print("  EV-Power Co-Optimisation  |  PyPSA 1.0.x")
    print("  3-Node Urban Microgrid - 24-Hour Horizon")
    print("=" * 60)

    # ── 1. Data ───────────────────────────────────────────────────────────
    print("\n[1] Generating synthetic test data ...")
    snapshots = make_snapshots()
    params    = get_default_params()
    demand    = make_demand(snapshots)

    # Dynamic OD matrix (exogenous travel demand, 24 x 3x3)
    od    = make_od_matrices(snapshots)
    ev_x, lam_d = od_to_ev_dynamics(od, snapshots, n_total=params["N_total"])

    print(f"    Snapshots : {len(snapshots)} hours")
    print(f"    Nodes     : Res (residential), Com (commercial), Ind (industrial)")
    print(f"    EV fleet  : {int(params['N_total'])} vehicles total")
    print(f"    EV stock  : Res={ev_x['Res'].mean():.1f}  Com={ev_x['Com'].mean():.1f}"
          f"  Ind={ev_x['Ind'].mean():.1f}  (daily avg)")
    print(f"    Arrival rt: Res={lam_d['Res'].mean():.2f}  Com={lam_d['Com'].mean():.2f}"
          f"  Ind={lam_d['Ind'].mean():.2f}  (daily avg, veh/h)")

    # ── 2. Build network ──────────────────────────────────────────────────
    print("\n[2] Building PyPSA network …")
    net = build_network(snapshots, demand, ev_x, params)
    print(f"    Buses      : {len(net.buses)}")
    print(f"    Generators : {len(net.generators)}")
    print(f"    Lines      : {len(net.lines)}")
    print(f"    StorageUnits: {len(net.storage_units)}")

    # ── 3. Solve ──────────────────────────────────────────────────────────
    print("\n[3] Solving co-optimisation (HiGHS LP) …")
    net = solve(net, ev_x, params, solver="highs")

    # ── 4. Extract results ────────────────────────────────────────────────
    print("\n[4] Extracting results ...")
    results = extract_results(net)

    # Summary statistics
    lmp = results["lmp"]
    print(f"    LMP range   : [{lmp.min().min():.1f}, {lmp.max().max():.1f}] $/MWh")
    print(f"    Total V2G   : {results['p_v2g'].sum().sum():.1f} MWh")
    print(f"    Total charge: {results['p_charge'].sum().sum():.1f} MWh")

    # Mobility cost (post-processing with queueing model)
    mob_cost = total_mobility_cost(ev_x, lam_d, params["mu"], params["alpha"])
    print(f"    Mobility waiting cost : {mob_cost:.1f} $")

    # ── 5. Incentive signal ───────────────────────────────────────────────
    print("\n[5] Computing composite incentive signal pi_{n,t} ...")
    pi, terms = compute_incentive_signal(net, ev_x, lam_d, params)
    print(f"    pi range: [{pi.min().min():.3f}, {pi.max().max():.3f}] $/vehicle")
    print()
    print("  Incentive signal summary (mean per node) [$/vehicle]:")
    print(f"    Node Res: {pi['Res'].mean():+.3f}")
    print(f"    Node Com: {pi['Com'].mean():+.3f}")
    print(f"    Node Ind: {pi['Ind'].mean():+.3f}")

    # ── 6. Plots ──────────────────────────────────────────────────────────
    print("\n[6] Saving plots to results/ ...")
    save_all(results, ev_x, lam_d, pi, terms, params)

    print("\n" + "=" * 60)
    print("  Done.")
    print("=" * 60)


if __name__ == "__main__":
    main()

"""
main_coupled.py
---------------
Entry point for the BIDIRECTIONALLY COUPLED transport-power model.

Extends main.py by closing the feedback loop:
    OD(t) --> ev_x --> PyPSA LP --> pi(t) --> logit choice --> OD(t)  [repeat]

The coupled equilibrium is found via MSA (Method of Successive Averages).
Results are compared across three scenarios:
    [0] No-V2G baseline  : conventional generation only, no EV-grid interaction
    [1] Open-loop V2G    : V2G enabled, fixed base OD (no feedback)
    [2] Equilibrium V2G  : V2G enabled, coupled OD-power (MSA)

Usage:
    python main_coupled.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd

from synthetic_data import make_snapshots, make_demand, get_default_params
from od_matrix      import make_od_matrices, od_to_ev_dynamics
from od_response    import run_msa_equilibrium, DEFAULT_TRAVEL_COST
from ev_coopt_model import build_network, solve, extract_results
from incentive      import compute_incentive_signal
from queueing       import total_mobility_cost

BETA = 0.50          # logit sensitivity [1/($/vehicle)]


def run_no_v2g(snapshots, demand, params, od_base):
    """
    Baseline scenario: no EV-grid interaction (no V2G, no smart charging).
    Grid must meet all demand purely from conventional generators + solar.
    EV dynamics still computed for queueing/mobility cost comparison.
    """
    ev_x, lam_d = od_to_ev_dynamics(od_base, snapshots, n_total=params["N_total"])
    net  = build_network(snapshots, demand, ev_x, params, ev_v2g=False)
    net  = solve(net, ev_x, params, solver="highs", ev_v2g=False)
    # No pi signal (no V2G), but compute mobility cost for comparison
    nodes = ["Res", "Com", "Ind"]
    pi = pd.DataFrame(0.0, index=snapshots, columns=nodes)
    results = extract_results(net)
    return dict(ev_x=ev_x, lam_d=lam_d, pi=pi, terms={},
                results=results, net=net)


def run_open_loop(snapshots, demand, params, od_base):
    """Single-shot solve with fixed OD and V2G enabled (no feedback)."""
    ev_x, lam_d = od_to_ev_dynamics(od_base, snapshots, n_total=params["N_total"])
    net  = build_network(snapshots, demand, ev_x, params)
    net  = solve(net, ev_x, params, solver="highs")
    pi, terms = compute_incentive_signal(net, ev_x, lam_d, params)
    results   = extract_results(net)
    return dict(ev_x=ev_x, lam_d=lam_d, pi=pi, terms=terms,
                results=results, net=net)


def _mobility_cost(df, params, nodes):
    """Compute mobility waiting cost from scenario dict."""
    c_df = pd.DataFrame(
        {n: params["c_plugs"][n] for n in nodes},
        index=df["lam_d"].index,
    )
    return total_mobility_cost(c_df, df["lam_d"], params["mu"], params["alpha"])


def print_three_way(no_v2g: dict, base: dict, eq: dict):
    """Three-scenario comparison table."""
    nodes = ["Res", "Com", "Ind"]

    obj0  = float(no_v2g["net"].objective)
    obj1  = float(base["net"].objective)
    obj2  = float(eq["net"].objective)
    mob0  = _mobility_cost(no_v2g, params, nodes)
    mob1  = _mobility_cost(base,   params, nodes)
    mob2  = _mobility_cost(eq,     params, nodes)
    v2g1  = base["results"]["p_v2g"].sum().sum()
    v2g2  = eq["results"]["p_v2g"].sum().sum()
    lmp1  = base["results"]["lmp"]
    lmp2  = eq["results"]["lmp"]

    print()
    print(f"  {'Metric':<34}  {'No-V2G':>10}  {'Open-loop':>10}  {'Equilib.':>10}")
    print(f"  {'-'*34}  {'-'*10}  {'-'*10}  {'-'*10}")
    print(f"  {'Dispatch cost ($)':<34}  {obj0:>10.1f}  {obj1:>10.1f}  {obj2:>10.1f}")
    print(f"  {'  vs No-V2G ($)':<34}  {'---':>10}  {obj1-obj0:>+10.1f}  {obj2-obj0:>+10.1f}")
    print(f"  {'  vs Open-loop ($)':<34}  {'---':>10}  {'---':>10}  {obj2-obj1:>+10.1f}")
    print(f"  {'Total V2G (MWh)':<34}  {'---':>10}  {v2g1:>10.2f}  {v2g2:>10.2f}")
    print(f"  {'Mobility waiting cost ($)':<34}  {mob0:>10.1f}  {mob1:>10.1f}  {mob2:>10.1f}")
    print(f"  {'  vs Open-loop ($)':<34}  {'---':>10}  {'---':>10}  {mob2-mob1:>+10.1f}")
    print(f"  {'LMP range ($/MWh)':<34}  {'---':>10}  "
          f"  [{lmp1.min().min():.0f},{lmp1.max().max():.0f}]"
          f"  [{lmp2.min().min():.0f},{lmp2.max().max():.0f}]")
    print(f"  {'EV stock avg (Res/Com/Ind)':<34}  "
          f"  {'%d/%d/%d' % tuple(int(no_v2g['ev_x'][n].mean()) for n in nodes):>10}  "
          f"  {'%d/%d/%d' % tuple(int(base['ev_x'][n].mean()) for n in nodes):>10}  "
          f"  {'%d/%d/%d' % tuple(int(eq['ev_x'][n].mean()) for n in nodes):>10}")
    print(f"  {'Incentive pi mean (Res/Com/Ind)':<34}  {'---':>10}  "
          + "  %+.2f/%+.2f/%+.2f" % tuple(base['pi'][n].mean() for n in nodes)
          + "  %+.2f/%+.2f/%+.2f" % tuple(eq['pi'][n].mean() for n in nodes))


def print_od_shift(od_base, od_eq, snapshots):
    """Show how the equilibrium OD differs from the base at peak hours."""
    print("\n  OD shift at peak hours (base -> equilibrium) [vehicles/h]")
    for h in [7, 12, 17]:
        snap = snapshots[h]
        diff = od_eq[snap] - od_base[snap]
        nonzero = (diff.abs() > 0.01).any().any()
        if nonzero:
            print(f"\n    Hour {h:02d}:00  delta_OD:")
            print(diff.to_string(float_format="{:+.3f}".format))


def main():
    print("=" * 65)
    print("  Coupled Transport-Power Equilibrium  |  PyPSA 1.0.x")
    print("  3-Node Urban Microgrid - 24-Hour Horizon")
    print("=" * 65)

    # ── 1. Data ───────────────────────────────────────────────────────────
    print("\n[1] Generating base data ...")
    global params
    snapshots = make_snapshots()
    params    = get_default_params()
    demand    = make_demand(snapshots)
    od_base   = make_od_matrices(snapshots)

    print(f"    Snapshots : {len(snapshots)} hours")
    print(f"    Fleet     : {int(params['N_total'])} EVs  |  "
          f"beta (logit sensitivity) : {BETA:.2f} $/vehicle^-1")

    # ── 2. No-V2G baseline ────────────────────────────────────────────────
    print("\n[2] Solving No-V2G baseline (conventional generation only) ...")
    no_v2g = run_no_v2g(snapshots, demand, params, od_base)
    print(f"    Done.  Objective = {no_v2g['net'].objective:.1f} $")

    # ── 3. Open-loop V2G base case (no feedback) ──────────────────────────
    print("\n[3] Solving open-loop V2G (fixed OD, no feedback) ...")
    base = run_open_loop(snapshots, demand, params, od_base)
    print(f"    Done.  Objective = {base['net'].objective:.1f} $  "
          f"(V2G saves {no_v2g['net'].objective - base['net'].objective:.1f} $ vs No-V2G)")

    # ── 4. MSA coupled equilibrium ────────────────────────────────────────
    print("\n[4] Running MSA coupled equilibrium ...")
    print()
    eq = run_msa_equilibrium(
        snapshots    = snapshots,
        demand       = demand,
        params       = params,
        od_base      = od_base,
        beta         = BETA,
        travel_cost  = DEFAULT_TRAVEL_COST,
        max_iter     = 30,
        tol          = 5e-4,
        verbose      = True,
    )

    # ── 5. Three-way comparison ────────────────────────────────────────────
    print("\n[5] Three-scenario comparison")
    print_three_way(no_v2g, base, eq)

    # ── 6. OD shift ────────────────────────────────────────────────────────
    print("\n[6] OD matrix shift at equilibrium")
    print_od_shift(od_base, eq["od_eq"], snapshots)

    # ── 7. Convergence summary ─────────────────────────────────────────────
    hist = eq["history"]
    print(f"\n[7] Convergence summary")
    print(f"    Iterations to convergence : {len(hist)}")
    print(f"    Final relative OD change  : {hist['rel_change'].iloc[-1]:.2e}")
    print(f"    Objective range (iter 1 to end) : "
          f"[{hist['obj'].min():.1f}, {hist['obj'].max():.1f}] $")

    print("\n" + "=" * 65)
    print("  Done.")
    print("=" * 65)

    return no_v2g, base, eq


if __name__ == "__main__":
    no_v2g, base, eq = main()
"""
scenario_analysis.py
--------------------
Systematic scenario and sensitivity analysis for the EV-power co-optimisation.

Group A: Component Ablation (isolate model contributions)
  S0: No-V2G baseline
  S1: Open-loop V2G (full model, fixed OD)
  S2: Equilibrium V2G (full model, beta=0.50)
  S3: No-Queueing Equilibrium (alpha=0, incentive without queue cost)
  S4: Uncongested Equilibrium (line_AB thermal limit -> 10 MW)

Group B: Sensitivity Analysis
  SA-beta  : logit sensitivity  beta  in {0.10, 0.25, 0.50, 1.00, 2.00}
  SA-alpha : mobility cost      alpha in {1, 5, 10, 25, 50} $/h
  SA-solar : solar PV capacity  in {0, 2, 4, 6} MW  (Node A)
  SA-line  : line A-B limit     in {1.0, 1.5, 2.0, 3.0} MW

Usage:
    python scenario_analysis.py          # runs all, prints summary tables
    import scenario_analysis as sa
    results = sa.run_all()               # returns nested dict of all results
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd

from synthetic_data import make_snapshots, make_demand, get_default_params
from od_matrix      import make_od_matrices, od_to_ev_dynamics
from od_response    import run_msa_equilibrium, DEFAULT_TRAVEL_COST
from ev_coopt_model import build_network, solve, extract_results
from incentive      import compute_incentive_signal
from queueing       import total_mobility_cost

# ── Constants ─────────────────────────────────────────────────────────────────
ALPHA_REPORT = 10.0    # $/h — fixed reference alpha for mobility cost reporting
BETA_BASE    = 0.50    # base logit sensitivity [1/($/vehicle)]
MSA_TOL      = 5e-4
MSA_MAX_ITER = 30
NODES        = ["Res", "Com", "Ind"]


# ── KPI extraction ────────────────────────────────────────────────────────────

def _kpis(result: dict, params_report: dict,
          alpha_report: float = ALPHA_REPORT) -> dict:
    """
    Extract scalar key performance indicators from a scenario result dict.

    Parameters
    ----------
    result        : dict returned by _run_no_v2g / _run_open_loop /
                    run_msa_equilibrium
    params_report : base params (used for c_plugs, mu; alpha overridden)
    alpha_report  : monetary value of waiting time used for mob cost reporting
                    (always 10 $/h regardless of alpha used in optimisation)

    Returns
    -------
    dict with keys: obj, v2g, mob, lmp_spread, lmp_max, n_iter
    """
    obj    = float(result["net"].objective)
    v2g    = float(result["results"]["p_v2g"].sum().sum())
    lmp    = result["results"]["lmp"]
    lmp_max    = float(lmp.max().max())
    lmp_min    = float(lmp.min().min())
    lmp_spread = lmp_max - lmp_min

    # Mobility cost: always use alpha_report for comparability across scenarios
    c_df = pd.DataFrame(
        {n: params_report["c_plugs"][n] for n in NODES},
        index=result["lam_d"].index,
    )
    mob = total_mobility_cost(
        c_df, result["lam_d"], params_report["mu"], alpha_report
    )

    # MSA iteration count (1 for open-loop / no-V2G)
    hist = result.get("history")
    n_iter = len(hist) if hist is not None else 1

    # CO2 emissions [tCO2/day]
    # gen DataFrame has columns = generator names, values = MW (1-h snapshots → MWh)
    ef  = params_report.get("ef", {})
    gen = result["results"].get("gen", pd.DataFrame())
    co2 = sum(float(gen[col].sum()) * ef[col]
              for col in ef if col in gen.columns)

    return dict(obj=obj, v2g=v2g, mob=mob,
                lmp_spread=lmp_spread, lmp_max=lmp_max,
                co2=co2, n_iter=n_iter)


# ── Scenario runners ──────────────────────────────────────────────────────────

def _run_no_v2g(snapshots, demand, params, od_base) -> dict:
    """S0: No-V2G baseline (conventional generation only)."""
    ev_x, lam_d = od_to_ev_dynamics(od_base, snapshots, n_total=params["N_total"])
    net = build_network(snapshots, demand, ev_x, params, ev_v2g=False)
    net = solve(net, ev_x, params, solver="highs", ev_v2g=False)
    results = extract_results(net)
    return dict(ev_x=ev_x, lam_d=lam_d, results=results, net=net, history=None)


def _run_open_loop(snapshots, demand, params, od_base,
                   line_overrides=None) -> dict:
    """S1: Open-loop V2G (V2G enabled, fixed base OD)."""
    ev_x, lam_d = od_to_ev_dynamics(od_base, snapshots, n_total=params["N_total"])
    net = build_network(snapshots, demand, ev_x, params,
                        line_overrides=line_overrides)
    net = solve(net, ev_x, params, solver="highs")
    pi, terms = compute_incentive_signal(net, ev_x, lam_d, params)
    results = extract_results(net)
    return dict(ev_x=ev_x, lam_d=lam_d, pi=pi, terms=terms,
                results=results, net=net, history=None)


# ── Group A: Component ablation ───────────────────────────────────────────────

def run_ablation(snapshots, demand, params, od_base,
                 beta: float = BETA_BASE,
                 verbose: bool = True) -> dict:
    """
    Run five ablation scenarios (S0–S4) and return KPIs.

    Scenarios
    ---------
    S0: No-V2G baseline
    S1: Open-loop V2G (fixed OD)
    S2: Equilibrium V2G (full model, beta=BETA_BASE)
    S3: Equilibrium without queueing (alpha=0 in incentive signal)
    S4: Equilibrium without network congestion (line_AB -> 10 MW)
    """
    scenarios = {}

    if verbose:
        print("  [S0] No-V2G ...")
    r0 = _run_no_v2g(snapshots, demand, params, od_base)
    scenarios["S0"] = {"result": r0, "kpis": _kpis(r0, params),
                       "label": "No-V2G"}

    if verbose:
        print("  [S1] Open-loop V2G ...")
    r1 = _run_open_loop(snapshots, demand, params, od_base)
    scenarios["S1"] = {"result": r1, "kpis": _kpis(r1, params),
                       "label": "Open-loop V2G"}

    if verbose:
        print("  [S2] Equilibrium V2G (beta={}) ...".format(beta))
    r2 = run_msa_equilibrium(snapshots, demand, params, od_base,
                              beta=beta, max_iter=MSA_MAX_ITER,
                              tol=MSA_TOL, verbose=False)
    scenarios["S2"] = {"result": r2, "kpis": _kpis(r2, params),
                       "label": "Equil. V2G"}

    if verbose:
        print("  [S3] No-queueing equilibrium (alpha=0) ...")
    p_noq = {**params, "alpha": 0.0}
    r3 = run_msa_equilibrium(snapshots, demand, p_noq, od_base,
                              beta=beta, max_iter=MSA_MAX_ITER,
                              tol=MSA_TOL, verbose=False)
    scenarios["S3"] = {"result": r3, "kpis": _kpis(r3, params),
                       "label": "No-queue equil."}

    if verbose:
        print("  [S4] Uncongested equilibrium (line_AB -> 10 MW) ...")
    r4 = run_msa_equilibrium(snapshots, demand, params, od_base,
                              beta=beta, max_iter=MSA_MAX_ITER,
                              tol=MSA_TOL, verbose=False,
                              line_overrides={"line_ResCom": {"s_nom": 10.0}})
    scenarios["S4"] = {"result": r4, "kpis": _kpis(r4, params),
                       "label": "Uncongested"}

    return scenarios


# ── Group B: Sensitivity sweeps ───────────────────────────────────────────────

def run_sensitivity_beta(snapshots, demand, params, od_base,
                          betas=(0.10, 0.25, 0.50, 1.00, 2.00),
                          verbose: bool = True) -> dict:
    """Sweep over logit sensitivity beta."""
    out = {}
    for b in betas:
        if verbose:
            print(f"    beta={b:.2f} ...")
        r = run_msa_equilibrium(snapshots, demand, params, od_base,
                                 beta=b, max_iter=MSA_MAX_ITER,
                                 tol=MSA_TOL, verbose=False)
        out[b] = {"result": r, "kpis": _kpis(r, params)}
    return out


def run_sensitivity_alpha(snapshots, demand, params, od_base,
                           alphas=(1.0, 5.0, 10.0, 25.0, 50.0),
                           verbose: bool = True) -> dict:
    """
    Sweep over mobility cost weight alpha.
    KPIs always reported with alpha_report=10 $/h for comparability.
    """
    out = {}
    for a in alphas:
        if verbose:
            print(f"    alpha={a:.1f} $/h ...")
        p = {**params, "alpha": a}
        r = run_msa_equilibrium(snapshots, demand, p, od_base,
                                 beta=BETA_BASE, max_iter=MSA_MAX_ITER,
                                 tol=MSA_TOL, verbose=False)
        out[a] = {"result": r, "kpis": _kpis(r, params)}   # params has alpha=10
    return out


def run_sensitivity_solar(snapshots, demand, params, od_base,
                           solar_mw=(0.0, 2.0, 4.0, 6.0),
                           verbose: bool = True) -> dict:
    """Sweep over solar PV installed capacity at Node A [MW]."""
    out = {}
    for s in solar_mw:
        if verbose:
            print(f"    solar_A={s:.1f} MW ...")
        p = {**params, "solar_a_pnom": s}
        r = run_msa_equilibrium(snapshots, demand, p, od_base,
                                 beta=BETA_BASE, max_iter=MSA_MAX_ITER,
                                 tol=MSA_TOL, verbose=False)
        out[s] = {"result": r, "kpis": _kpis(r, params)}
    return out


def run_sensitivity_line(snapshots, demand, params, od_base,
                          s_noms=(1.0, 1.5, 2.0, 3.0),
                          verbose: bool = True) -> dict:
    """Sweep over Line A-B thermal limit [MW]."""
    out = {}
    for s in s_noms:
        if verbose:
            print(f"    line_AB={s:.1f} MW ...")
        r = run_msa_equilibrium(snapshots, demand, params, od_base,
                                 beta=BETA_BASE, max_iter=MSA_MAX_ITER,
                                 tol=MSA_TOL, verbose=False,
                                 line_overrides={"line_ResCom": {"s_nom": s}})
        out[s] = {"result": r, "kpis": _kpis(r, params)}
    return out


# ── Master runner ─────────────────────────────────────────────────────────────

def run_all(snapshots=None, demand=None, params=None, od_base=None,
            verbose: bool = True) -> dict:
    """
    Run all ablation and sensitivity scenarios.

    Returns
    -------
    dict with keys:
        "ablation" : Group A results (S0–S4)
        "sa_beta"  : beta sensitivity
        "sa_alpha" : alpha sensitivity
        "sa_solar" : solar PV capacity sensitivity
        "sa_line"  : line A-B capacity sensitivity
    """
    if snapshots is None:
        snapshots = make_snapshots()
    if params is None:
        params = get_default_params()
    if demand is None:
        demand = make_demand(snapshots)
    if od_base is None:
        od_base = make_od_matrices(snapshots)

    print("\n=== Group A: Component Ablation ===")
    ablation = run_ablation(snapshots, demand, params, od_base, verbose=verbose)

    print("\n=== Group B-1: Sensitivity — beta (logit) ===")
    sa_beta = run_sensitivity_beta(snapshots, demand, params, od_base,
                                    verbose=verbose)

    print("\n=== Group B-2: Sensitivity — alpha (mobility cost) ===")
    sa_alpha = run_sensitivity_alpha(snapshots, demand, params, od_base,
                                      verbose=verbose)

    print("\n=== Group B-3: Sensitivity — solar PV capacity ===")
    sa_solar = run_sensitivity_solar(snapshots, demand, params, od_base,
                                      verbose=verbose)

    print("\n=== Group B-4: Sensitivity — line A-B capacity ===")
    sa_line = run_sensitivity_line(snapshots, demand, params, od_base,
                                    verbose=verbose)

    return dict(ablation=ablation,
                sa_beta=sa_beta, sa_alpha=sa_alpha,
                sa_solar=sa_solar, sa_line=sa_line)


# ── Summary printing ──────────────────────────────────────────────────────────

def _print_ablation(ablation: dict):
    print()
    print(f"  {'ID':<6}  {'Label':<22}  {'Cost ($)':>10}  "
          f"{'V2G (MWh)':>10}  {'Mob ($)':>9}  {'LMP sprd':>9}  {'Iters':>5}")
    print("  " + "-" * 76)
    for sid, s in ablation.items():
        k = s["kpis"]
        print(f"  {sid:<6}  {s['label']:<22}  {k['obj']:>10.1f}  "
              f"{k['v2g']:>10.2f}  {k['mob']:>9.1f}  "
              f"{k['lmp_spread']:>9.1f}  {k['n_iter']:>5}")


def _print_sensitivity(label: str, sweep: dict, param_name: str,
                        param_unit: str = ""):
    print(f"\n  {label}")
    print(f"  {'':>8}  {'Cost ($)':>10}  {'V2G (MWh)':>10}  "
          f"{'Mob ($)':>9}  {'LMP sprd':>9}  {'Iters':>5}")
    print("  " + "-" * 58)
    for val, s in sweep.items():
        k = s["kpis"]
        tag = f"{val}{param_unit}"
        print(f"  {tag:>8}  {k['obj']:>10.1f}  {k['v2g']:>10.2f}  "
              f"{k['mob']:>9.1f}  {k['lmp_spread']:>9.1f}  {k['n_iter']:>5}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 70)
    print("  EV-Power Co-Optimisation: Scenario & Sensitivity Analysis")
    print("=" * 70)

    all_results = run_all(verbose=True)

    print("\n" + "=" * 70)
    print("  RESULTS SUMMARY")
    print("=" * 70)

    print("\n--- Ablation (Group A) ---")
    _print_ablation(all_results["ablation"])

    _print_sensitivity("--- Sensitivity: beta ---",
                        all_results["sa_beta"], "beta", "")
    _print_sensitivity("--- Sensitivity: alpha ---",
                        all_results["sa_alpha"], "alpha", " $/h")
    _print_sensitivity("--- Sensitivity: solar ---",
                        all_results["sa_solar"], "solar_MW", " MW")
    _print_sensitivity("--- Sensitivity: line ---",
                        all_results["sa_line"], "line_AB", " MW")

    print("\n" + "=" * 70)
    print("  Done.")
    print("=" * 70)
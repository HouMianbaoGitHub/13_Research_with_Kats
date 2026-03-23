"""
od_response.py
--------------
Logit destination-choice model and MSA iteration for the
transport-power coupled equilibrium.

The OD matrix is no longer purely exogenous: EV drivers respond to
the spatiotemporal incentive signal pi_{n,t} [$/vehicle] by adjusting
destination choice while keeping total trip generation fixed.

Model
-----
For each origin i and time t, the utility of traveling to destination j is:

    V_{ij}(t) = pi_j(t) - c_{ij}

where c_{ij} is the exogenous travel cost [$/trip] (distance/time based).

Multinomial logit choice probability:

    P(j | i, t) = exp(beta * V_{ij}) / sum_{k != i} exp(beta * V_{ik})

Updated OD demand (trip totals from each origin are conserved):

    q_{ij}(t) = O_i(t) * P(j | i, t)

Equilibrium (MSA)
-----------------
Iteration k:
    1. ev_x^k, lam_d^k = od_to_ev_dynamics(od^k)
    2. pi^k             = solve_power(ev_x^k, lam_d^k)
    3. od_new^k         = logit_od_update(od_base, pi^k, beta)
    4. od^{k+1}         = (1 - 1/k) * od^k  +  (1/k) * od_new^k   [MSA]
    5. converged if  ||od^{k+1} - od^k||_F / ||od^0||_F  < tol

At convergence (od*, pi*): no EV can improve utility by unilaterally
changing destination — a Wardrop-like user equilibrium in destination choice.

References
----------
Wardrop (1952); Ben-Akiva & Lerman (1985) logit choice;
Sheffi (1985) MSA convergence.
"""

import sys
import os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

from od_matrix import NODES, od_to_ev_dynamics


# ── Exogenous travel cost matrix [$/trip] ─────────────────────────────────────
# Symmetric, derived from line reactances as a proxy for distance:
#   A-B: x=0.10 (shortest)   c=2.0
#   B-C: x=0.12               c=2.5
#   A-C: x=0.15 (longest)    c=3.0
DEFAULT_TRAVEL_COST = pd.DataFrame(
    [[0.0, 2.0, 3.0],
     [2.0, 0.0, 2.5],
     [3.0, 2.5, 0.0]],
    index=NODES, columns=NODES,
)


# ── Logit update ──────────────────────────────────────────────────────────────

def logit_od_update(
    od_base:     dict,
    pi:          pd.DataFrame,
    beta:        float,
    travel_cost: pd.DataFrame = None,
) -> dict:
    """
    Update OD matrix using the INCREMENTAL LOGIT model.

    The base OD proportions serve as prior weights so the incentive signal
    creates perturbations AROUND the base pattern rather than replacing it.
    This prevents the model from over-redistributing flows that already
    concentrate heavily on one route.

    Formula (Ben-Akiva & Lerman 1985, incremental form):

        P(j | i, t) = [q_{ij}^0(t) * exp(beta * pi_j(t))]
                      / sum_{k != i} [q_{ik}^0(t) * exp(beta * pi_k(t))]

        q_{ij}^new(t) = O_i(t) * P(j | i, t)

    Properties:
      - beta=0  →  P(j|i) = q_{ij}^0 / O_i  (reproduces base OD exactly)
      - beta>0  →  high-pi destinations attract a larger share of trips
      - Routes with q_{ij}^0=0 remain at zero (no new OD pairs created)
      - Trip totals O_i(t) are conserved

    Parameters
    ----------
    od_base     : base OD dict — provides both trip-generation totals O_i(t)
                  AND the prior distribution weights
    pi          : incentive signal DataFrame [snapshots x nodes] $/vehicle
    beta        : logit sensitivity [1/($/vehicle)].
                  Typical range 0.01–0.10.
    travel_cost : not used in incremental form (costs are implicit in base OD);
                  kept as parameter for API consistency

    Returns
    -------
    od_new : dict of updated 3x3 OD DataFrames, same keys as od_base
    """
    snapshots = list(od_base.keys())
    od_new    = {}

    for snap in snapshots:
        mat_base = od_base[snap]
        pi_t     = pi.loc[snap]          # Series indexed by node
        mat_new  = pd.DataFrame(0.0, index=NODES, columns=NODES)

        for orig in NODES:
            # Total trips generated from this origin (conserved)
            O_i = mat_base.loc[orig, :].sum()
            if O_i < 1e-6:
                continue

            dests = [n for n in NODES if n != orig]

            # Base weights w_{ij} = q_{ij}^0  (prior distribution)
            # Logit correction: multiply by exp(beta * pi_j)
            # For numerical stability subtract max(beta * pi_j) before exp
            pi_vals   = np.array([pi_t[d] for d in dests])
            q0_vals   = np.array([mat_base.loc[orig, d] for d in dests])
            scaled_pi = beta * (pi_vals - pi_vals.max())
            weights   = q0_vals * np.exp(scaled_pi)   # incremental logit weights

            denom = weights.sum()
            if denom < 1e-12:
                # Fallback: uniform split (only if ALL base flows are zero)
                probs = np.ones(len(dests)) / len(dests)
            else:
                probs = weights / denom

            for dest, p in zip(dests, probs):
                mat_new.loc[orig, dest] = round(float(O_i * p), 4)

        od_new[snap] = mat_new

    return od_new


# ── MSA averaging ─────────────────────────────────────────────────────────────

def msa_average(od_current: dict, od_new: dict, k: int) -> dict:
    """
    Method of Successive Averages update.

        OD^{k+1} = (1 - 1/k) * OD^k + (1/k) * OD_new^k

    Step size 1/k guarantees convergence for strongly monotone problems.
    """
    alpha     = 1.0 / k
    snapshots = list(od_current.keys())
    return {
        s: (1 - alpha) * od_current[s] + alpha * od_new[s]
        for s in snapshots
    }


# ── Convergence metrics ───────────────────────────────────────────────────────

def od_frobenius(od: dict) -> float:
    """Sum of Frobenius norms across all time steps."""
    return float(sum(np.linalg.norm(mat.values) for mat in od.values()))


def od_relative_change(od_new: dict, od_old: dict) -> float:
    """||OD_new - OD_old||_F  /  ||OD_old||_F"""
    diff = sum(
        np.linalg.norm((od_new[s] - od_old[s]).values)
        for s in od_new
    )
    base = od_frobenius(od_old) + 1e-12
    return float(diff / base)


# ── Full MSA equilibrium solver ───────────────────────────────────────────────

def run_msa_equilibrium(
    snapshots,
    demand:         pd.DataFrame,
    params:         dict,
    od_base:        dict,
    beta:           float         = 0.02,
    travel_cost:    pd.DataFrame  = None,
    max_iter:       int           = 30,
    tol:            float         = 5e-4,
    verbose:        bool          = True,
    line_overrides: dict          = None,  # e.g. {"line_AB": {"s_nom": 10.0}}
) -> dict:
    """
    MSA iteration to find the transport-power coupled equilibrium.

    At equilibrium (od*, pi*): no EV can improve utility by unilaterally
    changing its destination, given the current incentive signal.

    Parameters
    ----------
    beta        : logit price sensitivity [1/($/vehicle)].
                  Recommended range: 0.01 – 0.10.
                  beta=0 → no response (open-loop base case).
                  beta→inf → deterministic all-or-nothing assignment.
    travel_cost : exogenous travel cost matrix [$/trip]
    max_iter    : maximum MSA iterations
    tol         : relative OD change convergence threshold

    Returns
    -------
    dict with keys:
        od_eq    : equilibrium OD dict
        ev_x     : EV stock DataFrame at equilibrium  [snapshots x nodes]
        lam_d    : arrival rate DataFrame at equilibrium
        pi       : incentive signal DataFrame          [snapshots x nodes]
        terms    : dict of pi decomposition (v2g / mob / queue)
        net      : solved PyPSA Network (final iteration)
        results  : extracted network results
        history  : DataFrame of per-iteration diagnostics
    """
    from ev_coopt_model import build_network, solve, extract_results
    from incentive      import compute_incentive_signal

    if travel_cost is None:
        travel_cost = DEFAULT_TRAVEL_COST

    if verbose:
        print(f"  beta={beta}  tol={tol}  max_iter={max_iter}")
        print(f"  {'iter':>4}  {'obj ($)':>10}  {'rel_chg':>10}  "
              f"{'pi_Res':>7}  {'pi_Com':>7}  {'pi_Ind':>7}  "
              f"{'x_Res':>5}  {'x_Com':>5}  {'x_Ind':>5}")
        print("  " + "-" * 72)

    # Deep-copy base OD as starting point
    od_k = {s: mat.copy() for s, mat in od_base.items()}

    history = []
    net, pi, terms, results, ev_x, lam_d = [None] * 6   # populated in loop

    for k in range(1, max_iter + 1):

        # ── 1. Derive EV dynamics from current OD ─────────────────────────
        ev_x, lam_d = od_to_ev_dynamics(
            od_k, snapshots, n_total=params["N_total"]
        )

        # ── 2. Solve power system ──────────────────────────────────────────
        net = build_network(snapshots, demand, ev_x, params,
                            line_overrides=line_overrides)
        net = solve(net, ev_x, params, solver="highs")

        # ── 3. Compute incentive signal pi ─────────────────────────────────
        pi, terms = compute_incentive_signal(net, ev_x, lam_d, params)

        # ── 4. Logit destination-choice update ─────────────────────────────
        od_new = logit_od_update(od_base, pi, beta, travel_cost)

        # ── 5. MSA average ─────────────────────────────────────────────────
        od_next = msa_average(od_k, od_new, k)

        # ── 6. Convergence check ───────────────────────────────────────────
        rel_chg = od_relative_change(od_next, od_k)
        obj     = float(net.objective)

        rec = dict(
            iter      = k,
            obj       = obj,
            rel_change= rel_chg,
            pi_Res    = float(pi["Res"].mean()),
            pi_Com    = float(pi["Com"].mean()),
            pi_Ind    = float(pi["Ind"].mean()),
            ev_x_Res  = float(ev_x["Res"].mean()),
            ev_x_Com  = float(ev_x["Com"].mean()),
            ev_x_Ind  = float(ev_x["Ind"].mean()),
        )
        history.append(rec)

        if verbose:
            print(f"  {k:>4}  {obj:>10.1f}  {rel_chg:>10.6f}  "
                  f"{pi['Res'].mean():>7.3f}  {pi['Com'].mean():>7.3f}  "
                  f"{pi['Ind'].mean():>7.3f}  "
                  f"{ev_x['Res'].mean():>5.1f}  {ev_x['Com'].mean():>5.1f}  "
                  f"{ev_x['Ind'].mean():>5.1f}")

        od_k = od_next

        if k > 3 and rel_chg < tol:
            if verbose:
                print(f"\n  Converged at iteration {k}  "
                      f"(rel_change={rel_chg:.2e} < tol={tol:.0e})")
            break
    else:
        if verbose:
            print(f"\n  Warning: did not converge within {max_iter} iterations"
                  f"  (final rel_change={rel_chg:.2e})")

    results = extract_results(net)

    return dict(
        od_eq   = od_k,
        ev_x    = ev_x,
        lam_d   = lam_d,
        pi      = pi,
        terms   = terms,
        net     = net,
        results = results,
        history = pd.DataFrame(history),
    )

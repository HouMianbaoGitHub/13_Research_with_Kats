"""
incentive.py
------------
Compute the composite incentive signal π_{n,t} from the solved network's
dual variables (KKT conditions).

        π_{n,t}  =  λ^LMP_{n,t} · P̄_dis · Δt
                  - μ_{n,t}    · E_min_trip
                  - α · W(c_n, λ^d_{n,t})

where:
    λ^LMP   : Locational Marginal Price  [$/MWh]  — dual of power balance
    μ_{n,t} : mobility scarcity price   [$/veh]  — dual of MobilityFeasibility
    W(c,λ)  : Erlang-C expected waiting time for a charging plug [h/vehicle]
    c_n     : fixed number of CHAdeMO charging plugs at station n
    λ^d     : EV arrival rate at station n [vehicles/h]

Sign logic:
    + V2G term  : reward for going to a high-LMP node (earn money)
    - mob term  : penalty when SoC constraint is tight (locked-in cost)
    - queue term: penalty for going to a congested station (wait for charger)

At Wardrop equilibrium: π_i = π_j for all reachable nodes (up to travel cost).
Congestion self-regulates: more EVs → higher λ^d → higher W → lower π → fewer EVs.
"""

import numpy as np
import pandas as pd

from queueing import waiting_time


def compute_mu(n, ev_x: pd.DataFrame, params: dict) -> pd.DataFrame:
    """
    Extract the dual variable μ_{n,t} of the MobilityFeasibility constraint.

    In PyPSA 1.0.x (linopy), dual variables of named constraints are stored in
    n.model.constraints["ConstraintName"].dual  after optimisation.

    Returns
    -------
    DataFrame [snapshots × nodes], units: $/vehicle
    """
    nodes    = list(ev_x.columns)
    ev_names = [f"ev_{b}" for b in nodes]
    snapshots = ev_x.index

    try:
        # linopy stores duals in the constraint object after solve
        constraint = n.model.constraints["MobilityFeasibility"]
        dual_raw   = constraint.dual          # xarray DataArray

        # Map EV unit dimension back to node letters
        # dim name matches soc variable dim (e.g. "StorageUnit-ext" or "StorageUnit")
        unit_dim = [d for d in dual_raw.dims if d != "snapshot"][0]

        mu_df = (
            dual_raw
            .to_pandas()                    # snapshot × ev_unit
            .rename(columns={f"ev_{b}": b for b in nodes})
            [nodes]
        )
        # Duals of ≥ constraints are ≤ 0 in minimisation; take absolute value
        # so that μ represents the marginal "cost" of tightening the bound.
        return mu_df.abs()

    except (KeyError, AttributeError):
        # Fallback: return zeros (dual not available from this solver)
        print("  [incentive] Warning: MobilityFeasibility dual not available; μ=0.")
        return pd.DataFrame(
            np.zeros((len(snapshots), len(nodes))),
            index=snapshots,
            columns=nodes,
        )


def compute_incentive_signal(
    n,
    ev_x:   pd.DataFrame,
    lam_d:  pd.DataFrame,
    params: dict,
    dt:     float = 1.0,           # dispatch interval [h]
) -> pd.DataFrame:
    """
    Compute the composite incentive signal π_{n,t} [$/vehicle].

    Parameters
    ----------
    n       : solved pypsa.Network
    ev_x    : EV count DataFrame  [snapshots × nodes]
    lam_d   : EV arrival rates    [snapshots × nodes]
    params  : model parameters dict
    dt      : dispatch interval [h] (default 1 h)

    Returns
    -------
    DataFrame [snapshots × nodes]  with the incentive signal per node per hour.
    Positive π  → reward for returning EV to this station
    Negative π  → penalty (station already over-supplied)
    """
    nodes     = list(ev_x.columns)
    snapshots = ev_x.index

    P_dis     = params["P_dis_max"]
    E_min     = params["E_min_trip"]
    alpha     = params["alpha"]
    mu_svc    = params["mu"]
    c_plugs   = params["c_plugs"]          # dict {node: int}

    # ── Term 1: V2G grid value  λ^LMP · P̄_dis · Δt ──────────────────────
    lmp      = n.buses_t.marginal_price[nodes]            # [$/MWh]
    term_v2g = lmp * P_dis * dt                           # [$/vehicle]

    # ── Term 2: mobility scarcity cost  μ_{n,t} · E_min_trip ─────────────
    mu_df    = compute_mu(n, ev_x, params)                # [$/vehicle]
    term_mob = mu_df * E_min                              # [$/vehicle]

    # ── Term 3: charging congestion penalty  α · W(c_n, λ^d_{n,t}) ──────
    # EVs queue for fixed charging plugs (c_n).  Higher arrival rate λ^d
    # (more EVs heading to this node) → longer wait → lower π → self-limiting.
    # Sign: NEGATIVE — going to a congested station costs the EV waiting time.
    # W_max: cap waiting time at 4 h to avoid -inf during transient MSA
    # iterations where OD temporarily overloads a station (ρ ≥ 1).
    W_MAX = 4.0    # [h]  physically: ">4 h wait" is an absolute deterrent
    W_df = pd.DataFrame(index=snapshots, columns=nodes, dtype=float)
    for t in snapshots:
        for node in nodes:
            W_raw = waiting_time(
                c_plugs[node],          # fixed infrastructure
                lam_d.loc[t, node],     # EV arrival rate (time-varying)
                mu_svc,
            )
            W_df.loc[t, node] = min(W_raw, W_MAX)
    term_queue = alpha * W_df                             # [$/vehicle]  (positive quantity)

    # ── Composite signal ─────────────────────────────────────────────────
    pi = term_v2g - term_mob - term_queue                 # queue term is SUBTRACTED

    pi.index.name   = "snapshot"
    pi.columns.name = "node"

    return pi, {
        "term_v2g":   term_v2g,
        "term_mob":   term_mob,
        "term_queue": term_queue,
    }

"""
ev_coopt_model_v2.py
--------------------
V2: x_{n,t} (EV count) is an endogenous LP decision variable.
    Erlang-C queueing cost W(x, λ) enters the objective via a
    Piecewise-Linear (PWL) epigraph approximation.

Key differences from v1
-----------------------
| Aspect               | V1                         | V2                          |
|----------------------|----------------------------|-----------------------------|
| x_{n,t}              | Exogenous parameter        | LP decision variable        |
| Queueing cost        | Post-processing only       | Inside LP objective (PWL)   |
| Fleet conservation   | Not enforced in LP         | LP constraint Σ_n x = N     |
| Stability constraint | Implicit in data           | Explicit LP constraint      |

PWL epigraph for W(x, λ):
    For each breakpoint k: z_{n,t} >= slope_k * x_{n,t} + b_k
    Since α·λ·W is convex decreasing in x (for ρ<1), the epigraph
    constraints give a valid LP lower approximation that is tight
    at every breakpoint.
"""

import numpy as np
import pandas as pd
import xarray as xr
import pypsa

from synthetic_data import make_solar_cf
from queueing import erlang_c


# ── PWL helpers ───────────────────────────────────────────────────────────────

def _mob_cost_feasible(x_val: float, lam: float, mu: float, alpha: float) -> float:
    """α · λ · W(x, λ, μ) for FEASIBLE x only (x·μ > λ)."""
    c = erlang_c(max(1, int(round(x_val))), lam / mu)
    w = c / (x_val * mu - lam)
    return alpha * lam * w


def precompute_pwl(
    snapshots: pd.DatetimeIndex,
    lambda_d:  pd.DataFrame,
    x_bp:      np.ndarray,
    params:    dict,
) -> tuple:
    """
    Pre-compute slope / intercept arrays for every (t, n, k).

    Infeasible-zone handling
    ------------------------
    For segments where x_bp[k] ≤ x_min (= λ/μ), the queueing cost is
    undefined (ρ ≥ 1).  We handle three cases:

    1. Fully infeasible  (x_bp[k+1] ≤ x_min): set non-binding (slope=0, b=-1e6).
       The stability constraint x ≥ x_min prevents the LP from ever being here.

    2. Transition        (x_bp[k] ≤ x_min < x_bp[k+1]): use a tangent line
       anchored at the first feasible integer x_min_int.  This gives a valid
       (if slightly loose) lower bound near the stability boundary.

    3. Fully feasible    (x_bp[k] > x_min): standard chord-slope PWL.

    Returns
    -------
    slopes_arr     : ndarray (T, N_nodes, K)
    intercepts_arr : ndarray (T, N_nodes, K)
    """
    nodes  = list(lambda_d.columns)
    T, N_n = len(snapshots), len(nodes)
    K      = len(x_bp) - 1
    mu     = params["mu"]
    alpha  = params["alpha"]
    N      = params["N_total"]

    slopes_arr     = np.zeros((T, N_n, K))
    intercepts_arr = np.full((T, N_n, K), -1e6)   # default: non-binding

    for i_t, t in enumerate(snapshots):
        for i_n, node in enumerate(nodes):
            lam     = float(lambda_d.loc[t, node])
            x_min   = lam / mu                          # strict boundary

            # First feasible integer
            x_min_int = int(np.ceil(x_min)) + 1
            x_min_int = min(x_min_int, N)

            for k in range(K):
                x_k  = x_bp[k]
                x_k1 = x_bp[k + 1]

                if x_k1 <= x_min:
                    # Case 1: entirely infeasible — keep default non-binding
                    continue

                elif x_k <= x_min:
                    # Case 2: transition — tangent at x_min_int
                    f_m  = _mob_cost_feasible(x_min_int, lam, mu, alpha)
                    x_m2 = min(x_min_int + 1, N)
                    f_m2 = _mob_cost_feasible(x_m2, lam, mu, alpha)
                    s    = (f_m2 - f_m) / (x_m2 - x_min_int + 1e-12)
                    slopes_arr[i_t, i_n, k]     = s
                    intercepts_arr[i_t, i_n, k] = f_m - s * x_min_int

                else:
                    # Case 3: fully feasible — chord slope
                    f_k  = _mob_cost_feasible(x_k,  lam, mu, alpha)
                    f_k1 = _mob_cost_feasible(x_k1, lam, mu, alpha)
                    s    = (f_k1 - f_k) / (x_k1 - x_k)
                    slopes_arr[i_t, i_n, k]     = s
                    intercepts_arr[i_t, i_n, k] = f_k - s * x_k

    return slopes_arr, intercepts_arr


# ── Network builder ───────────────────────────────────────────────────────────

def build_network(
    snapshots: pd.DatetimeIndex,
    demand:    pd.DataFrame,
    params:    dict,
) -> pypsa.Network:
    """
    Construct the base PyPSA Network.

    EV StorageUnits are added with FULL-fleet capacity (p_nom = N * P_max,
    p_max_pu = 1, p_min_pu = -1).  The actual x-dependent power/SoC limits
    are injected as custom constraints in make_extra_functionality_v2().
    """
    P_ch  = params["P_ch_max"]
    P_dis = params["P_dis_max"]
    E_cap = params["E_cap"]
    eta_c = params["eta_ch"]
    eta_d = params["eta_dis"]
    N     = params["N_total"]

    net = pypsa.Network()
    net.set_snapshots(snapshots)

    for carrier in ["AC", "EV-V2G"]:
        net.add("Carrier", carrier)

    for bus in ["A", "B", "C"]:
        net.add("Bus", bus, v_nom=11.0, carrier="AC")

    # Generators — identical to v1
    for name, cfg in {
        "gen_A": {"bus": "A", "p_nom": 5.0, "marginal_cost":  40.0},
        "gen_B": {"bus": "B", "p_nom": 4.0, "marginal_cost": 130.0},
        "gen_C": {"bus": "C", "p_nom": 3.0, "marginal_cost":  80.0},
    }.items():
        net.add("Generator", name, **cfg, p_min_pu=0.0)

    solar_cf = make_solar_cf(snapshots)
    net.add("Generator", "solar_A",
            bus="A", carrier="AC", p_nom=4.0,
            marginal_cost=0.0, p_max_pu=solar_cf, p_min_pu=0.0)

    for name, cfg in {
        "line_AB": {"bus0": "A", "bus1": "B", "x": 0.10, "s_nom": 2.5},
        "line_BC": {"bus0": "B", "bus1": "C", "x": 0.12, "s_nom": 2.0},
        "line_AC": {"bus0": "A", "bus1": "C", "x": 0.15, "s_nom": 2.0},
    }.items():
        net.add("Line", name, **cfg, carrier="AC")

    for bus in ["A", "B", "C"]:
        net.add("Load", f"load_{bus}", bus=bus, p_set=demand[bus])

    # EV StorageUnits — full-fleet capacity; x-dependent limits added later
    p_nom_ev = N * max(P_ch, P_dis)
    e_nom_ev = N * E_cap                  # absolute SoC ceiling for one node

    for bus in ["A", "B", "C"]:
        net.add(
            "StorageUnit", f"ev_{bus}",
            bus=bus,
            carrier="EV-V2G",
            p_nom=p_nom_ev,
            p_max_pu=1.0,          # will be tightened by custom constraints
            p_min_pu=-1.0,
            max_hours=E_cap / max(P_ch, P_dis),   # e_nom = p_nom * max_hours
            efficiency_store=eta_c,
            efficiency_dispatch=eta_d,
            cyclic_state_of_charge=True,
            state_of_charge_initial=0.5 * (N / 3) * E_cap,
            marginal_cost=params["beta"] * params["kappa"],
        )

    return net


# ── Extra functionality (V2 core) ─────────────────────────────────────────────

def make_extra_functionality_v2(
    lambda_d: pd.DataFrame,
    params:   dict,
):
    """
    Return an extra_functionality closure for PyPSA 1.0.x / linopy 0.5.x.

    Adds to the LP:
      (a) New decision variable x_{n,t}  [EVCount]
      (b) Fleet conservation:  Σ_n x_{n,t} = N_total
      (c) Queue stability:     x_{n,t} >= ceil(λ^d_{n,t} / μ) + 1
      (d) x-dependent EV power limits:   p_dis <= x·P_dis,  p_ch <= x·P_ch
      (e) x-dependent SoC bounds:        x·E_min <= SoC <= x·E_cap
      (f) PWL epigraph variable z_{n,t}  [MobilityCostEpigraph]
      (g) K tangent-line constraints:    z >= slope_k · x + b_k
      (h) Mobility cost added to LP objective: Σ z_{n,t}
    """
    N      = params["N_total"]
    mu     = params["mu"]
    P_ch   = params["P_ch_max"]
    P_dis  = params["P_dis_max"]
    E_cap  = params["E_cap"]
    E_min  = params["E_min_trip"]
    nodes  = ["A", "B", "C"]
    ev_names = [f"ev_{b}" for b in nodes]

    # PWL breakpoints: denser near instability zone, sparser for large x
    # We start from 2 (global lower) and go up to N.
    x_bp = np.unique(np.concatenate([
        np.arange(2, 16, 1),      # dense: x = 2..15
        np.arange(16, N + 1, 3),  # sparse: x = 16..45
    ])).astype(float)

    # Pre-compute PWL coefficients outside the callback (computed once)
    # -- will be captured in the closure below after snapshots are known
    _cache = {}

    def extra_functionality(n_net: pypsa.Network, snapshots):
        m = n_net.model   # linopy.Model

        # ── Cache PWL coefficients on first call ────────────────────────────
        if "slopes" not in _cache:
            s_arr, b_arr = precompute_pwl(snapshots, lambda_d, x_bp, params)
            _cache["slopes"] = s_arr
            _cache["intercepts"] = b_arr
        slopes_arr     = _cache["slopes"]      # (T, 3, K)
        intercepts_arr = _cache["intercepts"]  # (T, 3, K)
        K = len(x_bp) - 1

        # ── (a) EV count variable x_{n,t} ───────────────────────────────────
        x = m.add_variables(
            lower=2.0,
            upper=float(N),
            coords=[snapshots, nodes],
            dims=["snapshot", "node"],
            name="EVCount",
        )

        # ── (b) Fleet conservation ───────────────────────────────────────────
        m.add_constraints(
            x.sum("node") == N,
            name="FleetConservation",
        )

        # ── (c) Queue stability: x >= ceil(λ/μ) + 1 ─────────────────────────
        stab_lb = np.ceil(lambda_d.values / mu) + 1.0   # (T, 3)
        stab_da = xr.DataArray(
            stab_lb,
            dims=["snapshot", "node"],
            coords={"snapshot": snapshots, "node": nodes},
        )
        m.add_constraints(x >= stab_da, name="QueueStability")

        # ── Retrieve PyPSA linopy variables ─────────────────────────────────
        soc = m.variables["StorageUnit-state_of_charge"]  # (snapshot, name)

        # PyPSA 1.0.x uses separate dispatch / store variables
        try:
            p_dis_var = m.variables["StorageUnit-p_dispatch"]
            p_ch_var  = m.variables["StorageUnit-p_store"]
            split = True
        except KeyError:
            p_net_var = m.variables["StorageUnit-p"]
            split = False

        # ── (d) x-dependent power limits + (e) SoC bounds ───────────────────
        for node, ev_name in zip(nodes, ev_names):
            x_n = x.sel(node=node)           # linopy Variable (snapshot,)
            s_n = soc.sel(name=ev_name)      # linopy Variable (snapshot,)

            if split:
                m.add_constraints(
                    p_dis_var.sel(name=ev_name) <= x_n * P_dis,
                    name=f"V2GLimit_{node}",
                )
                m.add_constraints(
                    p_ch_var.sel(name=ev_name) <= x_n * P_ch,
                    name=f"ChgLimit_{node}",
                )
            else:
                m.add_constraints(
                    p_net_var.sel(name=ev_name) <=  x_n * P_dis,
                    name=f"V2GLimit_{node}",
                )
                m.add_constraints(
                    p_net_var.sel(name=ev_name) >= -x_n * P_ch,
                    name=f"ChgLimit_{node}",
                )

            m.add_constraints(s_n >= x_n * E_min, name=f"MobFeas_{node}")
            m.add_constraints(s_n <= x_n * E_cap, name=f"SoCCap_{node}")

        # ── (f) PWL epigraph variable z_{n,t} ───────────────────────────────
        z = m.add_variables(
            lower=0.0,
            coords=[snapshots, nodes],
            dims=["snapshot", "node"],
            name="MobilityCostEpigraph",
        )

        # ── (g) Tangent-line constraints (vectorized over snapshot × node) ───
        for k in range(K):
            slope_da = xr.DataArray(
                slopes_arr[:, :, k],
                dims=["snapshot", "node"],
                coords={"snapshot": snapshots, "node": nodes},
            )
            b_da = xr.DataArray(
                intercepts_arr[:, :, k],
                dims=["snapshot", "node"],
                coords={"snapshot": snapshots, "node": nodes},
            )
            m.add_constraints(
                z >= slope_da * x + b_da,
                name=f"PWL_k{k}",
            )

        # ── (h) Add Σ z_{n,t} to LP objective ───────────────────────────────
        m.objective = m.objective + z.sum()

    return extra_functionality


# ── Solver ────────────────────────────────────────────────────────────────────

def solve_v2(
    net:      pypsa.Network,
    lambda_d: pd.DataFrame,
    params:   dict,
    solver:   str = "highs",
) -> pypsa.Network:
    extra_fn = make_extra_functionality_v2(lambda_d, params)
    status, condition = net.optimize(
        solver_name=solver,
        extra_functionality=extra_fn,
    )
    if status != "ok":
        raise RuntimeError(f"V2 solve failed: {status} / {condition}")
    print(f"  Solver : {solver}")
    print(f"  Status : {status} / {condition}")
    print(f"  Obj.   : {net.objective:.2f} $")
    return net


# ── Result extraction ─────────────────────────────────────────────────────────

def extract_results_v2(net: pypsa.Network) -> dict:
    """
    Extract V2 results.  Includes 'ev_x' (optimal fleet distribution).
    """
    nodes    = ["A", "B", "C"]
    ev_names = [f"ev_{b}" for b in nodes]

    lmp      = net.buses_t.marginal_price[nodes].copy()
    p_net    = net.storage_units_t.p[ev_names].copy()
    p_net.columns = nodes
    p_v2g    = p_net.clip(lower=0.0)
    p_charge = (-p_net).clip(lower=0.0)
    soc      = net.storage_units_t.state_of_charge[ev_names].copy()
    soc.columns = nodes
    gen       = net.generators_t.p.copy()
    line_flow = net.lines_t.p0.copy()

    # Optimal EV fleet distribution (endogenous)
    x_sol = net.model.variables["EVCount"].solution
    ev_x_opt = pd.DataFrame(
        x_sol.values,
        index=net.snapshots,
        columns=nodes,
    )

    return {
        "lmp":       lmp,
        "p_charge":  p_charge,
        "p_v2g":     p_v2g,
        "soc":       soc,
        "gen":       gen,
        "line_flow": line_flow,
        "ev_x":      ev_x_opt,   # NEW vs v1
    }

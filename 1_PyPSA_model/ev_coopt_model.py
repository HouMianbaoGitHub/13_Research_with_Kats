"""
ev_coopt_model.py
-----------------
Build and solve the coupled EV-power co-optimization model using PyPSA 1.0.x.

Network topology (3-node, 11 kV distribution ring):

    Res ──────── Com
    │  (Res-Com)│
    │           │  (Com-Ind)
    │           │
    └──(Res-Ind)─Ind

Each node has:
  - A conventional generator
  - A non-EV load (time-varying)
  - A StorageUnit representing the aggregated EV fleet

Custom constraints (via extra_functionality / linopy):
  ① Mobility–energy coupling : SoC_{n,t} ≥ x_{n,t} · E_min_trip
  ② Time-varying SoC cap     : SoC_{n,t} ≤ x_{n,t} · E_cap
"""

import numpy as np
import pandas as pd
import xarray as xr
import pypsa
from synthetic_data import make_solar_cf


# ── Network builder ───────────────────────────────────────────────────────────

def build_network(
    snapshots:      pd.DatetimeIndex,
    demand:         pd.DataFrame,      # [snapshots × nodes]  MW
    ev_x:           pd.DataFrame,      # [snapshots × nodes]  vehicles
    params:         dict,
    ev_v2g:         bool = True,       # False → no EV StorageUnits (no-V2G baseline)
    line_overrides: dict = None,       # e.g. {"line_AB": {"s_nom": 10.0}}
) -> pypsa.Network:
    """
    Construct the PyPSA Network object.

    EV fleets are modelled as StorageUnits whose charge/discharge power
    limits scale with the (exogenous) EV count x_{n,t}.
    The time-varying SoC bounds and mobility coupling are injected via
    extra_functionality at solve time.

    Parameters
    ----------
    snapshots : 24-hour DatetimeIndex
    demand    : non-EV electricity demand [MW]
    ev_x      : EV count at each station [vehicles]
    params    : dict from synthetic_data.get_default_params()

    Returns
    -------
    pypsa.Network (unsolved)
    """
    P_ch  = params["P_ch_max"]
    P_dis = params["P_dis_max"]
    E_cap = params["E_cap"]
    eta_c = params["eta_ch"]
    eta_d = params["eta_dis"]
    N     = params["N_total"]

    n = pypsa.Network()
    n.set_snapshots(snapshots)

    # ── Carriers (suppress PyPSA consistency warnings) ────────────────────
    for carrier in ["AC", "EV-V2G"]:
        n.add("Carrier", carrier)

    # ── Buses ──────────────────────────────────────────────────────────────
    for bus in ["Res", "Com", "Ind"]:
        n.add("Bus", bus, v_nom=11.0, carrier="AC")

    # ── Conventional generators ────────────────────────────────────────────
    #   Reduced capacities to create congestion and LMP spread
    gen_cfg = {
        "gen_Res": {"bus": "Res", "p_nom":  5.0, "marginal_cost":  40.0},
        "gen_Com": {"bus": "Com", "p_nom":  4.0, "marginal_cost": 130.0},
        "gen_Ind": {"bus": "Ind", "p_nom":  3.0, "marginal_cost":  80.0},
    }
    for name, cfg in gen_cfg.items():
        n.add("Generator", name, **cfg, p_min_pu=0.0)

    # ── Solar PV (marginal_cost = 0 → price collapses during peak sun) ────────
    # Node Res: residential rooftops, optimal south-facing, peak at 12:00
    #         500 households × ~8 kW = 4.0 MW
    # Node Com: commercial parking canopy, slight E-bias, peak at 11:00
    #         ~300 kW (smaller area, sub-optimal orientation)
    # Node Ind: industrial/warehouse rooftop, slight W-bias, peak at 13:00
    #         ~500 kW (large flat roof, but partly shaded by equipment)
    solar_a_pnom = params.get("solar_a_pnom", 4.0)  # allow scenario override
    solar_cfg = [
        ("solar_Res", "Res", solar_a_pnom, 12.0),   # (name, bus, p_nom [MW], peak_hour)
        ("solar_Com", "Com", 0.3,          11.0),
        ("solar_Ind", "Ind", 0.5,          13.0),
    ]
    for name, bus, p_nom, peak_hour in solar_cfg:
        n.add(
            "Generator", name,
            bus=bus, carrier="AC",
            p_nom=p_nom,
            marginal_cost=0.0,
            p_max_pu=make_solar_cf(snapshots, peak_hour=peak_hour),
            p_min_pu=0.0,
        )

    # ── Distribution lines (DC power flow, 11 kV ring) ─────────────────────
    #   Tight capacities to force congestion and create LMP spread
    line_cfg = {
        "line_ResCom": {"bus0": "Res", "bus1": "Com", "x": 0.10, "s_nom": 1.5},
        "line_ComInd": {"bus0": "Com", "bus1": "Ind", "x": 0.12, "s_nom": 1.6},
        "line_ResInd": {"bus0": "Res", "bus1": "Ind", "x": 0.15, "s_nom": 1.6},
    }
    if line_overrides:
        for lname, overrides in line_overrides.items():
            if lname in line_cfg:
                line_cfg[lname].update(overrides)
    for name, cfg in line_cfg.items():
        n.add("Line", name, **cfg, carrier="AC")

    # ── Non-EV loads ───────────────────────────────────────────────────────
    for bus in ["Res", "Com", "Ind"]:
        n.add("Load", f"load_{bus}", bus=bus, p_set=demand[bus])

    # ── EV StorageUnits ────────────────────────────────────────────────────
    # p_nom  = N_total * P_ch_max  (maximum possible fleet power)
    # p_max_pu[t] = x_{n,t} * P_dis / p_nom    → V2G upper bound
    # p_min_pu[t] = -x_{n,t} * P_ch / p_nom    → charging lower bound
    # max_hours   = E_cap / P_ch  → e_nom = N * E_cap (absolute SoC ceiling)
    #
    # Time-varying tighter bounds (SoC ≤ x*E_cap, SoC ≥ x*E_min_trip)
    # are added as custom constraints in make_extra_functionality().
    if ev_v2g:
        p_nom_ev = N * max(P_ch, P_dis)    # MW

        for bus in ["Res", "Com", "Ind"]:
            x_t = ev_x[bus]                # pd.Series [snapshots]

            p_max_pu = (x_t * P_dis / p_nom_ev).clip(lower=0.0)
            p_min_pu = -(x_t * P_ch / p_nom_ev).clip(lower=0.0)

            n.add(
                "StorageUnit",
                f"ev_{bus}",
                bus=bus,
                carrier="EV-V2G",
                p_nom=p_nom_ev,
                p_max_pu=p_max_pu,
                p_min_pu=p_min_pu,
                max_hours=E_cap / max(P_ch, P_dis),   # e_nom = N * E_cap
                efficiency_store=eta_c,
                efficiency_dispatch=eta_d,
                cyclic_state_of_charge=True,
                # Start at 50 % of the fleet's capacity
                state_of_charge_initial=0.5 * x_t.mean() * E_cap,
                marginal_cost=params["beta"] * params["kappa"],
            )

    return n


# ── Custom constraints (linopy / extra_functionality) ─────────────────────────

def make_extra_functionality(ev_x: pd.DataFrame, params: dict):
    """
    Return an extra_functionality closure compatible with
    n.optimize(extra_functionality=...) in PyPSA 1.0.x (linopy backend).

    Adds two constraint blocks per EV unit:
      ① SoC ≥ x_{n,t} · E_min_trip   [MobilityFeasibility]
      ② SoC ≤ x_{n,t} · E_cap        [EVSoCCapacity]
    """
    E_min = params["E_min_trip"]
    E_cap = params["E_cap"]
    nodes = list(ev_x.columns)

    def extra_functionality(n: pypsa.Network, snapshots):
        m = n.model                  # linopy.Model

        soc      = m.variables["StorageUnit-state_of_charge"]
        ev_names = [f"ev_{b}" for b in nodes]

        # Detect the component dimension name — PyPSA 0.x uses 'StorageUnit',
        # PyPSA 1.x used 'name'.  Both are non-snapshot dimensions.
        unit_dim = next(d for d in soc.dims if d != "snapshot")

        # Build xarray DataArrays for RHS aligned to soc's coordinates
        def make_rhs(per_vehicle_value):
            """RHS = x_{n,t} * per_vehicle_value, shape (snapshot, unit_dim)."""
            data = np.array(
                [[ev_x.loc[t, b] * per_vehicle_value for b in nodes]
                 for t in snapshots]
            )
            return xr.DataArray(
                data,
                dims=["snapshot", unit_dim],
                coords={"snapshot": snapshots, unit_dim: ev_names},
            )

        soc_ev = soc.sel({unit_dim: ev_names})

        # ① Mobility–energy coupling : SoC ≥ x · E_min_trip
        m.add_constraints(
            soc_ev >= make_rhs(E_min),
            name="MobilityFeasibility",
        )

        # ② Time-varying SoC capacity cap : SoC ≤ x · E_cap
        m.add_constraints(
            soc_ev <= make_rhs(E_cap),
            name="EVSoCCapacity",
        )

    return extra_functionality


# ── Solver entry point ────────────────────────────────────────────────────────

def solve(
    n:       pypsa.Network,
    ev_x:    pd.DataFrame,
    params:  dict,
    solver:  str = "highs",
    ev_v2g:  bool = True,
) -> pypsa.Network:
    """
    Optimise the network and return the solved Network object.

    Parameters
    ----------
    n      : PyPSA Network (from build_network)
    ev_x   : EV availability DataFrame [snapshots × nodes]
    params : model parameters
    solver : LP solver name ("highs", "glpk", "gurobi", …)
    ev_v2g : if False, skip MobilityFeasibility / EVSoCCapacity constraints
             (no StorageUnits in the network, so extra_functionality not needed)
    """
    extra_fn = make_extra_functionality(ev_x, params) if ev_v2g else None

    status, termination = n.optimize(
        solver_name=solver,
        extra_functionality=extra_fn,
    )

    if status != "ok":
        raise RuntimeError(
            f"Optimisation failed: status={status}, condition={termination}"
        )

    print(f"  Solver  : {solver}")
    print(f"  Status  : {status} / {termination}")
    print(f"  Obj.    : {n.objective:.2f} $")
    return n


# ── Result extraction ─────────────────────────────────────────────────────────

def extract_results(n: pypsa.Network) -> dict:
    """
    Pull key time-series results out of the solved network.

    Returns
    -------
    dict with keys:
        lmp       : DataFrame [snapshots × nodes]  Locational Marginal Price [$/MWh]
        p_charge  : DataFrame [snapshots × nodes]  EV charging power [MW]  (positive)
        p_v2g     : DataFrame [snapshots × nodes]  EV V2G power [MW]       (positive)
        soc       : DataFrame [snapshots × nodes]  EV aggregate SoC [MWh]
        gen       : DataFrame [snapshots × gens]   Generator dispatch [MW]
        line_flow : DataFrame [snapshots × lines]  Line active power [MW]
    """
    nodes    = ["Res", "Com", "Ind"]
    ev_names = [f"ev_{b}" for b in nodes]

    # LMP = dual of nodal power balance [$/MWh]
    lmp = n.buses_t.marginal_price[nodes].copy()

    # EV dispatch: positive = V2G, negative = charging
    # (zeros when no-V2G baseline — StorageUnits not present in network)
    snapshots = n.snapshots
    if len(n.storage_units) > 0 and all(e in n.storage_units_t.p.columns for e in ev_names):
        p_net = n.storage_units_t.p[ev_names].copy()
        p_net.columns = nodes
        p_v2g    = p_net.clip(lower=0.0)
        p_charge = (-p_net).clip(lower=0.0)
        soc = n.storage_units_t.state_of_charge[ev_names].copy()
        soc.columns = nodes
    else:
        import numpy as np
        zeros = pd.DataFrame(0.0, index=snapshots, columns=nodes)
        p_v2g    = zeros.copy()
        p_charge = zeros.copy()
        soc      = zeros.copy()

    # Generators
    gen = n.generators_t.p.copy()

    # Line flows
    line_flow = n.lines_t.p0.copy()

    return {
        "lmp":       lmp,
        "p_charge":  p_charge,
        "p_v2g":     p_v2g,
        "soc":       soc,
        "gen":       gen,
        "line_flow": line_flow,
    }

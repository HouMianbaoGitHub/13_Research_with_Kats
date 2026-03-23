"""
od_matrix.py
------------
Dynamic Origin-Destination (OD) matrix for the 3-node urban microgrid.

Nodes:
    Res — Residential   (origin-heavy in AM, destination-heavy in PM)
    Com — Commercial    (destination-heavy in AM, mixed midday)
    Ind — Industrial    (destination-heavy in AM, some overnight)

OD matrix Q[t] is 3×3, units: [vehicle-trips / hour].
Rows = Origin, Columns = Destination.

Diagonal (intra-zonal trips) is set to zero — we only model
inter-zonal movements that cause EV relocation across nodes.

Time resolution: 1 hour, 24 snapshots (00:00–23:00).
"""

import numpy as np
import pandas as pd

NODES   = ["Res", "Com", "Ind"]
N_HOURS = 24


# ── helper: smooth Gaussian pulse ────────────────────────────────────────────

def _gauss(t: np.ndarray, mu: float, sigma: float, amp: float) -> np.ndarray:
    return amp * np.exp(-((t - mu) ** 2) / (2 * sigma ** 2))


# ── core builder ─────────────────────────────────────────────────────────────

def make_od_matrices(snapshots: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """
    Build 24 hourly OD matrices.

    Returns
    -------
    od : dict
        Keys are snapshot timestamps (pd.Timestamp).
        Values are 3×3 DataFrames with index/columns = NODES,
        entries = trip demand [vehicles/h].

    Pattern rationale
    -----------------
    AM peak  (07–09)  : Res→Com (commute to office), Res→Ind (commute to factory)
    Midday   (11–14)  : Com→Ind (business travel), Ind→Com (light return)
    PM peak  (17–19)  : Com→Res (office home), Ind→Res (factory home)
    Night    (21–23)  : negligible (a few late returns)
    """
    t = np.arange(N_HOURS)

    # ── Define each directed OD pair as sum of Gaussian pulses ───────────────
    #    Each entry: od_flows["A","B"] = array of shape (24,)

    od_flows = {}

    # Res → Com  (residential → commercial): AM commute + small lunch return
    od_flows[("Res", "Com")] = (
        _gauss(t, mu=7.5, sigma=1.0, amp=6.0)   # AM peak
      + _gauss(t, mu=12.0, sigma=1.2, amp=1.5)  # lunch errand
    )

    # Res → Ind  (residential → industrial): AM commute (factory workers)
    od_flows[("Res", "Ind")] = (
        _gauss(t, mu=6.5, sigma=0.8, amp=4.0)   # early-AM shift start
      + _gauss(t, mu=14.5, sigma=0.8, amp=1.5)  # afternoon shift
    )

    # Com → Res  (commercial → residential): PM commute home
    od_flows[("Com", "Res")] = (
        _gauss(t, mu=17.5, sigma=1.0, amp=6.0)  # PM peak
      + _gauss(t, mu=12.5, sigma=0.8, amp=1.0)  # early lunch home
    )

    # Com → Ind  (commercial → industrial): business/delivery trips
    od_flows[("Com", "Ind")] = (
        _gauss(t, mu=10.0, sigma=1.5, amp=1.5)  # morning delivery
      + _gauss(t, mu=14.0, sigma=1.2, amp=1.2)  # afternoon delivery
    )

    # Ind → Res  (industrial → residential): PM shift end
    od_flows[("Ind", "Res")] = (
        _gauss(t, mu=16.0, sigma=0.8, amp=3.5)  # early-PM shift end
      + _gauss(t, mu=22.0, sigma=0.8, amp=1.0)  # night-shift start (reverse)
    )

    # Ind → Com  (industrial → commercial): workers to shops / lunch
    od_flows[("Ind", "Com")] = (
        _gauss(t, mu=12.0, sigma=1.0, amp=1.5)  # lunch break
      + _gauss(t, mu=17.0, sigma=1.0, amp=1.0)  # after-work shopping
    )

    # ── Assemble into per-hour DataFrames ────────────────────────────────────
    od = {}
    for snap, h in zip(snapshots, t):
        mat = pd.DataFrame(0.0, index=NODES, columns=NODES)
        for (orig, dest), series in od_flows.items():
            mat.loc[orig, dest] = max(round(float(series[h]), 2), 0.0)
        od[snap] = mat

    return od


# ── EV dynamics derived from OD matrix ───────────────────────────────────────

def od_to_ev_dynamics(
    od:        dict,
    snapshots: pd.DatetimeIndex,
    n_total:   int = 45,
    min_stock: int = 3,
) -> tuple:
    """
    Derive EV stock x_{n,t} and arrival rate lam_d_{n,t} from the OD matrices.

    Stock conservation equation (per node, per hour):
        x[n, t+1] = x[n, t]
                    + sum_{j!=n} q_{jn}(t)   [arrivals at n]
                    - sum_{j!=n} q_{nj}(t)   [departures from n]

    This replaces the heuristic make_ev_availability() and
    make_ev_arrival_rate() functions in synthetic_data.py with OD-consistent
    dynamics.

    Initial stock is set proportional to each node's daily attraction share
    (nodes that attract more trips end up with more EVs overnight).

    Parameters
    ----------
    od        : dict of hourly 3x3 OD DataFrames (keys = pd.Timestamp)
    snapshots : 24-hour DatetimeIndex
    n_total   : total shared EV fleet size [vehicles]
    min_stock : hard floor — never fewer than this many EVs at any node

    Returns
    -------
    ev_x  : DataFrame [snapshots x NODES]  EV count at each node [vehicles]
    lam_d : DataFrame [snapshots x NODES]  EV arrival rate [vehicles/h]
                                            (= EVs arriving after a trip,
                                             used as queueing demand input)
    """
    # ── Step 1: compute per-hour arrivals and departures for each node ────────
    arrivals   = pd.DataFrame(0.0, index=snapshots, columns=NODES)
    departures = pd.DataFrame(0.0, index=snapshots, columns=NODES)

    for snap in snapshots:
        mat = od[snap]
        for node in NODES:
            arrivals.loc[snap, node]   = mat.loc[:, node].sum()   # col sum
            departures.loc[snap, node] = mat.loc[node, :].sum()   # row sum

    net_flow = arrivals - departures   # positive = net inflow

    # ── Step 2: initial stock proportional to daily attraction share ──────────
    daily_attr  = arrivals.sum()                         # total arrivals per node
    init_frac   = daily_attr / daily_attr.sum()          # share [0,1]
    init_stock  = (init_frac * n_total).round()          # integer vehicles

    # Adjust rounding error so sum == n_total exactly
    surplus = int(n_total - init_stock.sum())
    if surplus != 0:
        # Add/remove from the node with largest attraction
        init_stock[daily_attr.idxmax()] += surplus

    # ── Step 3: propagate stock forward (hour-by-hour Euler step) ────────────
    ev_x  = pd.DataFrame(0.0, index=snapshots, columns=NODES)
    stock = init_stock.copy().astype(float)

    for snap in snapshots:
        # Record current stock (before applying this hour's flows)
        ev_x.loc[snap] = stock.clip(lower=float(min_stock))

        # Update for next hour
        stock = stock + net_flow.loc[snap]
        stock = stock.clip(lower=float(min_stock))

    # Rescale each hour so the fleet total stays at n_total
    # (clipping at min_stock can inflate the sum slightly)
    row_totals = ev_x.sum(axis=1)
    ev_x = ev_x.multiply(n_total / row_totals, axis=0).round(1)

    # ── Step 4: arrival rate for queueing model ───────────────────────────────
    # Arriving EVs need a charging slot → they are the "customers" in M/M/c
    lam_d = arrivals.clip(lower=0.1)   # floor avoids division-by-zero in Erlang-C

    return ev_x, lam_d


# ── summary helpers ───────────────────────────────────────────────────────────

def od_to_dataframe(od: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Flatten the dict of 3×3 matrices into a tidy long-format DataFrame.

    Columns: hour, origin, destination, demand
    """
    records = []
    for snap, mat in od.items():
        for orig in NODES:
            for dest in NODES:
                if orig != dest:
                    records.append({
                        "hour":        snap.hour,
                        "snapshot":    snap,
                        "origin":      orig,
                        "destination": dest,
                        "demand":      mat.loc[orig, dest],
                    })
    return pd.DataFrame(records)


def od_totals(od: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Hourly totals: total trips generated and attracted at each node.

    Returns DataFrame with columns:
        hour, node, generated (row sum), attracted (col sum)
    """
    records = []
    for snap, mat in od.items():
        for node in NODES:
            records.append({
                "hour":      snap.hour,
                "node":      node,
                "generated": mat.loc[node, :].sum(),   # row sum
                "attracted": mat.loc[:, node].sum(),    # col sum
            })
    return pd.DataFrame(records)


# ── quick demo ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from synthetic_data import make_snapshots

    snapshots = make_snapshots()
    od        = make_od_matrices(snapshots)

    # Print matrices for a few representative hours
    for h in [0, 7, 12, 17, 22]:
        snap = snapshots[h]
        print(f"\n== Hour {h:02d}:00  [{snap.strftime('%Y-%m-%d %H:%M')}] ==")
        print(od[snap].to_string(float_format="{:5.2f}".format))

    # Tidy summary
    print("\n== Daily totals per OD pair ==")
    tidy   = od_to_dataframe(od)
    totals = (tidy.groupby(["origin", "destination"])["demand"]
                  .sum()
                  .reset_index()
                  .rename(columns={"demand": "daily_trips"}))
    print(totals.to_string(index=False))

    # Node generation / attraction balance
    print("\n== Hourly generation & attraction (selected hours) ==")
    bal = od_totals(od)
    print(bal[bal["hour"].isin([7, 8, 12, 17, 18])].to_string(index=False))

"""
synthetic_data.py
-----------------
Generate 24-hour test data for a 3-node urban microgrid.

Topology (11 kV distribution ring):
    Res (residential) --- Com (commercial) --- Ind (industrial)
         \\___________________________________/

EV fleet of N_TOTAL vehicles shared across three charging stations.
"""

import numpy as np
import pandas as pd

# ── Constants ─────────────────────────────────────────────────────────────────
NODES    = ["Res", "Com", "Ind"]
N_HOURS  = 24
N_TOTAL  = 300          # total shared EV fleet size [vehicles]
                        # Based on Japanese household stats (Sendai area):
                        #   Node Res (residential): 500 households × 1.2 cars × 35% EV ≈ 210 EVs
                        #   Node Com (commercial):  company + customer EVs ≈ 40 EVs
                        #   Node Ind (industrial):  delivery fleet + workers ≈ 50 EVs
                        #   Total ≈ 300 EVs @ 6 kW CHAdeMO V2G


def make_snapshots() -> pd.DatetimeIndex:
    return pd.date_range("2024-01-01", periods=N_HOURS, freq="h")


def make_demand(snapshots: pd.DatetimeIndex) -> pd.DataFrame:
    """Non-EV electricity demand [MW] at each node."""
    t = np.arange(N_HOURS)
    return pd.DataFrame({
        # residential: morning + evening peaks
        "Res": 2.0 + 1.2 * np.exp(-((t - 8)**2) / 6)
                + 1.8 * np.exp(-((t - 19)**2) / 5),
        # commercial: low overnight base + sharp business-hours peak
        # (Japan commercial districts: ~0.8 MW at night, 5.5 MW midday peak)
        # Night: line_ResCom (1.5 MW) can cover → gen_B off → LMP_B = 40 $/MWh
        # Business hours: gen_B marginal → LMP_B = 130 $/MWh
        # → V2G temporal arbitrage at B becomes profitable
        "Com": 0.8 + 4.7 * np.exp(-((t - 12)**2) / 25),
        # industrial: flat
        "Ind": 1.5 * np.ones(N_HOURS),
    }, index=snapshots)


def make_ev_arrival_rate(snapshots: pd.DatetimeIndex) -> pd.DataFrame:
    """
    EV demand arrival rate λ^d_{n,t} [vehicles / h].
    Bimodal (commute morning + evening).
    """
    t = np.arange(N_HOURS)
    return pd.DataFrame({
        "Res": np.clip(3 + 8  * np.exp(-((t -  8)**2) / 4)
                       + 10 * np.exp(-((t - 18)**2) / 3), 0.1, None),
        "Com": np.clip(2 + 5  * np.exp(-((t -  9)**2) / 4)
                       + 6  * np.exp(-((t - 17)**2) / 3), 0.1, None),
        "Ind": np.clip(1 + 3  * np.exp(-((t - 12)**2) / 8)
                       + 2  * np.exp(-((t - 20)**2) / 4), 0.1, None),
    }, index=snapshots)


def make_ev_availability(snapshots: pd.DatetimeIndex,
                         n_total: int = N_TOTAL) -> pd.DataFrame:
    """
    EV count x_{n,t} [vehicles] parked at each station.

    Heuristic initial distribution: uniform across nodes with sinusoidal
    variation reflecting morning departure / evening return pattern.
    All values are clipped to [5, n_total] and rounded to integers.
    """
    t    = np.arange(N_HOURS)
    base = n_total / len(NODES)
    raw  = pd.DataFrame({
        "Res": base + 12 * np.sin(2 * np.pi * (t - 6) / 24),
        "Com": base +  8 * np.sin(2 * np.pi * (t - 4) / 24),
        "Ind": base -  5 * np.sin(2 * np.pi * (t - 8) / 24),
    }, index=snapshots)
    return raw.clip(lower=5, upper=n_total).round().astype(float)


def make_solar_cf(snapshots: pd.DatetimeIndex, peak_hour: float = 12.0) -> pd.Series:
    """
    Solar capacity factor profile (bell curve).

    Parameters
    ----------
    peak_hour : float
        Hour of peak irradiance.
        Node Res (residential, optimal south-facing) : 12.0
        Node Com (commercial parking canopy, E-bias) : 11.0
        Node Ind (industrial rooftop, W-bias)        : 13.0
    """
    t = np.arange(N_HOURS)
    cf = np.clip(1.1 * np.exp(-((t - peak_hour)**2) / 10), 0.0, 1.0)
    return pd.Series(cf, index=snapshots, name="solar_cf")


def get_default_params() -> dict:
    """Model parameters (physical + economic)."""
    return {
        # ── EV physical parameters ─────────────────────────────────
        "P_ch_max":    0.006,   # max charging rate per EV  [MW/vehicle]  = 6 kW  (CHAdeMO V2G home standard)
        "P_dis_max":   0.006,   # max V2G rate per EV       [MW/vehicle]  = 6 kW  (CHAdeMO V2G home standard)
        "E_cap":       0.040,   # battery capacity per EV   [MWh/vehicle] = 40 kWh (Nissan LEAF 40G)
        "E_min_trip":  0.008,   # min SoC per EV for a trip [MWh/vehicle] = 8 kWh  (~20% of 40 kWh)
        "eta_ch":      0.95,    # charging efficiency
        "eta_dis":     0.95,    # discharging efficiency

        # ── Charging infrastructure (fixed, per station) ──────────
        # c_plugs: number of CHAdeMO chargers at each station.
        # Sized so peak ρ = λ_d_peak / (c × μ) ≈ 0.65–0.70:
        #   Node Res peak arrivals ≈ 9–10 veh/h  → c=14, ρ≈0.68
        #   Node Com peak arrivals ≈ 7–8  veh/h  → c=11, ρ≈0.68
        #   Node Ind peak arrivals ≈ 5–6  veh/h  → c=8,  ρ≈0.69
        "c_plugs":    {"Res": 12, "Com": 9, "Ind": 6},

        # ── Queueing parameters ────────────────────────────────────
        # mu: service rate per charger plug [vehicles/h]
        # 6 kW plug, E_min_trip = 8 kWh → min charge time = 1.33 h → μ ≈ 0.75
        # Use 0.75 for physical consistency with CHAdeMO 6 kW specs
        "mu":          0.75,    # service rate per charging plug [vehicles/h]

        # ── Cost / weighting parameters ───────────────────────────
        "alpha":       10.0,    # charging wait cost weight [$/h·vehicle]
        "beta":        1.0,     # battery degradation weight
        "kappa":       3.0,     # degradation cost [$/MWh cycled]

        # ── Fleet ─────────────────────────────────────────────────
        "N_total":     N_TOTAL,

        # ── CO2 emission factors [tCO2/MWh] ───────────────────────
        # gen_Res  : Tohoku grid baseload (MoE Japan FY2022: 0.43 kgCO2/kWh)
        # gen_Com  : OCGT gas peaker (IPCC AR6 default: 0.65 kgCO2/kWh)
        # gen_Ind  : CCGT/CHP mid-merit (IPCC AR6 default: 0.45 kgCO2/kWh)
        # solar_Res: direct operational emissions = 0
        "ef": {
            "solar_Res": 0.00,
            "gen_Res":   0.43,
            "gen_Com":   0.65,
            "gen_Ind":   0.45,
        },
    }

"""
queueing.py
-----------
M/M/c queueing functions for EV availability modelling.

Each charging station is treated as an M/M/c queue where:
    - Arrivals  : Poisson with rate λ^d  [vehicles/h]
    - Servers   : x available EVs  (c = integer)
    - Service   : Exponential with rate μ per EV [1/h]

Reference: Kleinrock (1975), Queueing Systems Vol. 1.
"""

import math
import numpy as np


# ── Core M/M/c formulas ───────────────────────────────────────────────────────

def erlang_c(c: int, a: float) -> float:
    """
    Erlang-C formula: probability that an arriving user must wait.

    Parameters
    ----------
    c : number of servers (available EVs, cast to int)
    a : offered load = λ / μ  (must satisfy a < c for stability)

    Returns
    -------
    C(c, a) ∈ [0, 1]
    """
    c = max(int(round(c)), 1)
    a = float(a)

    if a <= 0.0:
        return 0.0
    if a >= c:
        return 1.0          # unstable: always queuing

    # Log-space computation to handle large c without factorial overflow
    log_a = math.log(a)

    # Σ_{k=0}^{c-1}  a^k / k!  (in log space, then exponentiated relatively)
    log_terms = []
    log_kfact = 0.0
    for k in range(c):
        if k > 0:
            log_kfact += math.log(k)
        log_terms.append(k * log_a - log_kfact)

    # Last term: a^c / c! · c/(c-a)
    log_cfact   = log_kfact + math.log(c)
    log_last    = c * log_a - log_cfact + math.log(c / (c - a))

    max_log = max(max(log_terms), log_last)
    denom   = sum(math.exp(lt - max_log) for lt in log_terms) \
              + math.exp(log_last - max_log)

    return math.exp(log_last - max_log) / denom


def waiting_time(x: float, lam_d: float, mu: float) -> float:
    """
    Expected waiting time W(x, λ^d) in M/M/c queue [hours].

    Parameters
    ----------
    x     : available EVs (servers), cast to int
    lam_d : demand arrival rate [vehicles/h]
    mu    : service rate per EV [1/h]

    Returns
    -------
    W ≥ 0, or np.inf if the system is unstable (lam_d ≥ x·μ)
    """
    c = max(int(round(x)), 1)
    if lam_d <= 0.0:
        return 0.0
    if mu <= 0.0:
        return np.inf

    a = lam_d / mu
    if a >= c:
        return np.inf       # unstable

    C = erlang_c(c, a)
    return C / (c * mu - lam_d)


def mobility_cost(x: float, lam_d: float, mu: float,
                  alpha: float = 1.0) -> float:
    """
    Total mobility waiting cost = α · λ^d · W(x, λ^d)  [$/h or $/period].

    This is the term entering the objective function.
    """
    W = waiting_time(x, lam_d, mu)
    if np.isinf(W):
        return np.inf
    return alpha * lam_d * W


def dW_dx(x: float, lam_d: float, mu: float,
          dx: float = 0.5) -> float:
    """
    Numerical ∂W/∂x via central finite difference.

    Always ≤ 0: adding one more EV reduces expected waiting time.
    Used in the incentive signal formula (Eq. 3.10 in methods).
    """
    x_hi = max(x + dx, 1.0)
    x_lo = max(x - dx, 1.0)
    W_hi = waiting_time(x_hi, lam_d, mu)
    W_lo = waiting_time(x_lo, lam_d, mu)

    if np.isinf(W_hi) or np.isinf(W_lo):
        return 0.0
    return (W_hi - W_lo) / (2.0 * dx)


# ── Vectorised helpers ────────────────────────────────────────────────────────

def waiting_time_matrix(ev_x, lam_d, mu: float) -> np.ndarray:
    """
    Compute W for all (t, n) pairs.

    Parameters
    ----------
    ev_x  : DataFrame [snapshots × nodes], EV counts
    lam_d : DataFrame [snapshots × nodes], arrival rates
    mu    : service rate [1/h]

    Returns
    -------
    W_mat : ndarray [snapshots × nodes]
    """
    W = np.zeros_like(ev_x.values, dtype=float)
    for i, t in enumerate(ev_x.index):
        for j, node in enumerate(ev_x.columns):
            W[i, j] = waiting_time(ev_x.iloc[i, j], lam_d.iloc[i, j], mu)
    return W


def total_mobility_cost(ev_x, lam_d, mu: float,
                        alpha: float = 1.0) -> float:
    """Σ_{t,n} α · λ^d_{n,t} · W(x_{n,t}, λ^d_{n,t})"""
    W_mat = waiting_time_matrix(ev_x, lam_d, mu)
    finite = np.isfinite(W_mat)
    return alpha * (lam_d.values[finite] * W_mat[finite]).sum()

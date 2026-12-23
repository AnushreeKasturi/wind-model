"""Demand-side management (S6 plan): day-ahead quantile forecasts and flexible-load scheduling.

Everything here works on hourly steps of one day (24 steps). Money is in rupees.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

QUANTILES = (0.1, 0.5, 0.9)


# ---------------------------------------------------------------- forecasts
def pinball(y: np.ndarray, q_pred: np.ndarray, quantiles=QUANTILES) -> float:
    """Mean quantile (pinball) loss over the given quantiles; q_pred has one column per quantile."""
    y = np.asarray(y, float)[:, None]
    e = y - np.asarray(q_pred, float)
    tau = np.asarray(quantiles)[None, :]
    return float(np.mean(np.maximum(tau * e, (tau - 1) * e)))


def interval_scores(y, q_pred) -> dict:
    """MAE and RMSE of the median, and coverage and width of the 10-90% interval."""
    y, q = np.asarray(y, float), np.asarray(q_pred, float)
    err = q[:, 1] - y
    return {"MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "coverage_10_90_%": float(100 * np.mean((y >= q[:, 0]) & (y <= q[:, 2]))),
            "width_10_90": float(np.mean(q[:, 2] - q[:, 0])), "pinball": pinball(y, q)}


def sort_quantiles(q: np.ndarray) -> np.ndarray:
    """Stop the 10th, 50th and 90th percentiles from crossing."""
    return np.sort(np.asarray(q, float), axis=-1)


# ---------------------------------------------------------------- demand (ASSUMED)
def build_demand(shape_kw: pd.Series, index: pd.DatetimeIndex, temp_c: pd.Series, d: dict) -> pd.Series:
    """Hourly demand in kW from the lab's time-of-day shape, scaled to the plan's 5-20 kW.

    shape_kw: lab demand per hour of day (0-23). Base load runs from d['base_min_kw'] to
    d['base_max_kw']; at weekends the part above the minimum is scaled by d['weekend_factor'];
    occupied hours add d['cooling_kw_per_c'] for each degree above d['cooling_from_c'].
    """
    s = shape_kw.reindex(range(24)).to_numpy()
    rel = (s - s.min()) / (s.max() - s.min())
    hour = index.hour.to_numpy()
    base = d["base_min_kw"] + (d["base_max_kw"] - d["base_min_kw"]) * rel[hour]
    weekend = index.dayofweek.to_numpy() >= 5
    base = np.where(weekend, d["base_min_kw"] + d["weekend_factor"] * (base - d["base_min_kw"]), base)
    occupied = rel[hour] > 0.05
    cool = d["cooling_kw_per_c"] * np.clip(temp_c.to_numpy() - d["cooling_from_c"], 0, None) * occupied
    return pd.Series(np.minimum(base + cool, d["max_kw"]), index=index, name="demand_kw")


# ---------------------------------------------------------------- scheduling
def discomfort(app: dict) -> np.ndarray:
    """Hours between each hour and the appliance's preferred run block (0 inside the block)."""
    t = np.arange(24)
    a, b = app["preferred_start"], app["preferred_start"] + app["hours"]
    return np.where(t < a, a - t, np.where(t >= b, t - b + 1, 0)).astype(float)


def allowed(app: dict) -> np.ndarray:
    t = np.arange(24)
    return (t >= app["window"][0]) & (t < app["window"][1])


def plan_day(pv: np.ndarray, demand: np.ndarray, weights, price: np.ndarray, apps: list[dict],
             bat: dict, cost: dict) -> dict:
    """Day-ahead MILP over S scenarios (rows of pv and demand, kW per hour).

    The appliance schedule x and the grid peak limit are shared by all scenarios; grid,
    curtailment and battery can differ per scenario. S = 1 is the deterministic plan.
    Minimises sum_s w_s sum_t (price_t grid + mu curtail) + lambda peak + rho discomfort.
    """
    pv, demand = np.atleast_2d(pv), np.atleast_2d(demand)
    S, T, A = pv.shape[0], 24, len(apps)
    # Charging and discharging in the same hour is not ruled out here (it would need 24 binaries per
    # scenario and makes the plan about 5x slower); the plan only passes its state of charge to
    # operate_day, which never does both.
    w = np.asarray(weights, float) / np.sum(weights)
    # variable layout: x (A*T), peak (1), then per scenario: grid, curt, ch, dis, mode (T each), soc (T+1)
    nx = A * T
    per = 5 * T + T + 1
    n = nx + 1 + S * per
    ix = lambda a, t: a * T + t
    ip = nx
    def iv(s, k, t):  # k: 0 grid, 1 curt, 2 ch, 3 dis, 4 mode, 5 soc
        return nx + 1 + s * per + k * T + t

    c = np.zeros(n)
    lb, ub = np.zeros(n), np.full(n, np.inf)
    integ = np.zeros(n)
    for a, app in enumerate(apps):
        ok, dis_ = allowed(app), discomfort(app)
        for t in range(T):
            integ[ix(a, t)] = 1
            ub[ix(a, t)] = 1.0 if ok[t] else 0.0
            c[ix(a, t)] = cost["rho_discomfort"] * dis_[t]
    c[ip] = cost["lambda_peak"]
    for s in range(S):
        for t in range(T):
            c[iv(s, 0, t)] = w[s] * price[t]
            c[iv(s, 1, t)] = w[s] * cost["mu_curtail"]
            ub[iv(s, 2, t)] = ub[iv(s, 3, t)] = bat["power_kw"]
            ub[iv(s, 4, t)] = 1  # mode: continuous; operate_day never charges and discharges in one hour
        for t in range(T + 1):
            lb[iv(s, 5, t)], ub[iv(s, 5, t)] = bat["soc_min_kwh"], bat["capacity_kwh"]
        lb[iv(s, 5, 0)] = ub[iv(s, 5, 0)] = bat["soc_start_kwh"]
        lb[iv(s, 5, T)] = bat["soc_start_kwh"]

    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0
    def add(entries, l, h):
        nonlocal r
        for j, v in entries:
            rows.append(r); cols.append(j); vals.append(v)
        lo.append(l); hi.append(h); r += 1

    for a, app in enumerate(apps):  # required run hours inside the window
        add([(ix(a, t), 1.0) for t in range(T) if allowed(app)[t]], app["hours"], app["hours"])
    eff = bat["efficiency"]
    for s in range(S):
        for t in range(T):
            # pv + grid + dis - ch - curt - sum P_a x = demand
            e = [(iv(s, 0, t), 1), (iv(s, 3, t), 1), (iv(s, 2, t), -1), (iv(s, 1, t), -1)]
            e += [(ix(a, t), -app["kw"]) for a, app in enumerate(apps)]
            add(e, demand[s, t] - pv[s, t], demand[s, t] - pv[s, t])
            add([(iv(s, 1, t), 1)], -np.inf, max(pv[s, t], 0))           # curtail only solar
            add([(iv(s, 5, t + 1), 1), (iv(s, 5, t), -1), (iv(s, 2, t), -eff), (iv(s, 3, t), 1 / eff)], 0, 0)
            add([(iv(s, 0, t), 1), (ip, -1)], -np.inf, 0)                 # grid <= peak
            add([(iv(s, 2, t), 1), (iv(s, 4, t), -bat["power_kw"])], -np.inf, 0)       # charge only in mode 1
            add([(iv(s, 3, t), 1), (iv(s, 4, t), bat["power_kw"])], -np.inf, bat["power_kw"])  # discharge in mode 0
    A_ = coo_matrix((vals, (rows, cols)), shape=(r, n)).tocsr()
    res = milp(c, integrality=integ, bounds=Bounds(lb, ub), constraints=LinearConstraint(A_, lo, hi),
               options={"time_limit": 30, "mip_rel_gap": 1e-3})
    if res.x is None:
        raise RuntimeError(f"scheduling MILP failed: {res.message}")
    x = res.x
    out = {"x": np.round(x[:nx].reshape(A, T)).astype(int), "peak_limit": float(x[ip]),
           "soc": np.array([[x[iv(s, 5, t)] for t in range(T + 1)] for s in range(S)])}
    return out


def no_dsm_schedule(apps: list[dict]) -> np.ndarray:
    """Every appliance runs as one block from its preferred start (the habit without DSM)."""
    x = np.zeros((len(apps), 24), int)
    for a, app in enumerate(apps):
        x[a, app["preferred_start"]:app["preferred_start"] + app["hours"]] = 1
    return x


def operate_day(pv: np.ndarray, demand: np.ndarray, x: np.ndarray, apps: list[dict], bat: dict,
                price: np.ndarray, cost: dict, soc_plan: np.ndarray | None = None,
                peak_limit: float | None = None) -> dict:
    """Run one real day hour by hour with the actual pv and demand.

    The battery follows the planned state of charge when there is one (otherwise it stores
    surplus solar and covers deficits). Surplus that does not fit is curtailed (no export).
    If the grid would exceed the planned peak limit, the battery discharges more; if it
    cannot, the hour is a scheduling violation.
    """
    flex = (x * np.array([a["kw"] for a in apps])[:, None]).sum(0)
    eff, pmax = bat["efficiency"], bat["power_kw"]
    soc = bat["soc_start_kwh"]
    grid, curt = np.zeros(24), np.zeros(24)
    viol_h, viol_kwh = 0, 0.0
    for t in range(24):
        net = demand[t] + flex[t] - pv[t]
        b_max = min(pmax, (bat["capacity_kwh"] - soc) / eff)   # most charge this hour
        b_min = -min(pmax, (soc - bat["soc_min_kwh"]) * eff)    # most discharge this hour
        if soc_plan is None:
            b = -net
        else:
            d = soc_plan[t + 1] - soc
            b = d / eff if d > 0 else d * eff
        b = float(np.clip(b, b_min, b_max))
        g = net + b
        if g < 0:                       # surplus: charge more, then curtail
            extra = min(-g, b_max - b)
            b += extra
            g += extra
            curt[t] = -g
            g = 0.0
        if peak_limit is not None and g > peak_limit + 1e-6:
            more = min(g - peak_limit, b - b_min)
            b -= more
            g -= more
            if g > peak_limit + 1e-6:
                viol_h += 1
                viol_kwh += g - peak_limit
        soc += b * eff if b > 0 else b / eff
        grid[t] = g
    energy_cost = float(price @ grid)
    soc_value = (soc - bat["soc_start_kwh"]) * cost["soc_value_per_kwh"]
    return {"grid": grid, "curtail": curt, "flex": flex, "peak_kw": float(grid.max()),
            "energy_cost": energy_cost, "peak_cost": cost["lambda_peak"] * float(grid.max()),
            "cost": energy_cost + cost["lambda_peak"] * float(grid.max()) - soc_value,
            "pv_kwh": float(pv.sum()), "curtail_kwh": float(curt.sum()),
            "violation_hours": viol_h, "violation_kwh": viol_kwh,
            "discomfort": float(sum((x[a] * discomfort(app)).sum() for a, app in enumerate(apps)))}


# ---------------------------------------------------------------- calibration
def conformity_scores(y, q_lo, q_hi, norm=None) -> np.ndarray:
    """Conformalised quantile regression scores: how far y falls outside [q_lo, q_hi]
    (negative when inside), divided by norm (for example clear-sky sunlight) if given."""
    e = np.maximum(np.asarray(q_lo) - y, np.asarray(y) - q_hi)
    return e / norm if norm is not None else e


def conformal_offset(scores: np.ndarray, level: float) -> float:
    """Finite-sample conformal quantile: widening that makes the interval cover `level`."""
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    k = int(np.ceil((n + 1) * level)) - 1
    return float(s[min(max(k, 0), n - 1)])

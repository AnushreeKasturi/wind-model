"""Budget planner (mixed-integer linear programme) for combined step 5."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp


def typical_weeks(df: pd.DataFrame, block: np.ndarray) -> list[np.ndarray]:
    """One real 7-day stretch per recorded month: the one whose mean wind and
    sun are closest to that month's means."""
    out = []
    start = np.flatnonzero((df.index.hour == 0) & (df.index.minute == 30))  # first half-hour of a day
    for m in sorted(df["month"].unique()):
        mean = df.loc[df["month"] == m, ["wind", "solar"]].mean()
        best = None
        for i in start:
            j = i + 336
            if (j > len(df) or df["month"].iloc[i] != m or df["month"].iloc[j - 1] != m or block[i] != block[j - 1]
                    or df.index[j - 1] - df.index[i] != pd.Timedelta(hours=167.5)):
                continue
            gap = float((((df[["wind", "solar"]].iloc[i:j].mean() - mean) / mean) ** 2).sum())
            if best is None or gap < best[0]:
                best = (gap, i)
        if best is None:
            raise ValueError(f"month {m} has no complete week")
        out.append(np.arange(best[1], best[1] + 336))
    return out


def plan(sun: np.ndarray, wind: np.ndarray, load: np.ndarray, w: np.ndarray, unit: dict, price: dict, budget: float,
         eff: float = 0.9, time_limit: float = 300) -> dict:
    """Whole numbers of panels, turbine kW and battery packs that cover the most
    demand within the budget. Arrays are [week, step], energy per kW (kWh) and
    demand (kWh); each week ends with the battery as full as it began."""
    nw, nt = sun.shape
    n = nw * nt
    # columns: panels, turbine units, packs, then met, charge, use, stored for every step
    met, ch, use, soc = (3 + k * n + np.arange(n) for k in range(4))
    r = np.arange(n)
    nxt = (np.arange(n).reshape(nw, nt)[:, np.r_[1:nt, 0]]).ravel()
    S_, W_ = sun.ravel() * unit["solar"], wind.ravel() * unit["wind"]
    one = np.ones(n)
    shape = (n, 3 + 4 * n)
    mk = lambda parts: sparse.csr_array((np.concatenate([p[2] for p in parts]), (np.concatenate([p[0] for p in parts]),
                                         np.concatenate([p[1] for p in parts]))), shape=shape)
    zero = np.zeros(n, int)
    power = mk([(r, met, one), (r, ch, one), (r, use, -one), (r, zero, -S_), (r, zero + 1, -W_)])
    store = mk([(r, soc[nxt], one), (r, soc, -one), (r, ch, -eff * one), (r, use, one)])
    room = mk([(r, soc, one), (r, zero + 2, -unit["battery"] * one)])
    cost = np.array([price["solar"] * unit["solar"], price["wind"] * unit["wind"], price["battery"] * unit["battery"]])
    money = sparse.csr_array((cost, (np.zeros(3, int), np.arange(3))), shape=(1, shape[1]))
    c = np.zeros(shape[1])
    c[met] = -w.ravel() / (load * w).sum()
    ub = np.full(shape[1], np.inf)
    ub[met] = load.ravel()
    ub[:3] = np.floor(budget / cost)
    kind = np.zeros(shape[1])
    kind[:3] = 1
    res = milp(c, integrality=kind, bounds=Bounds(0, ub),
               constraints=[LinearConstraint(power, -np.inf, 0), LinearConstraint(store, 0, 0),
                            LinearConstraint(room, -np.inf, 0), LinearConstraint(money, -np.inf, budget)],
               options={"time_limit": time_limit, "mip_rel_gap": 5e-4})
    if res.x is None:
        raise RuntimeError(res.message)
    k = np.round(res.x[:3]).astype(int)
    return {"n": k, "covered": -100 * res.fun, "cost": float(k @ cost), "finished": res.status == 0}

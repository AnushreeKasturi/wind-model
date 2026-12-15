"""Turbine shadow on panels and wake between turbines (combined step 3)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import solar as S


def shadow_map(d: pd.DataFrame, bhi: pd.Series, total: pd.Series, w: np.ndarray, site: dict, panel: dict,
               tilt: float, azimuth: float, tb: dict, xs: np.ndarray, ys: np.ndarray,
               patch: float = 2.0, minutes: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Yearly % of panel sunlight lost at each ground position, turbine at (0, 0),
    x east and y north in metres. Returns (shaded-area estimate, worst case).

    Flat ground, panels at ground level (real panels sit higher, so shadows are
    slightly shorter). The tower is a vertical bar. The rotor is treated as a
    ball of its radius, which covers every direction it can face; the area
    estimate lets `rotor_solidity` of the light be blocked inside it. The worst
    case loses all direct light whenever any shadow touches the patch."""
    gx, gy = (g.ravel() for g in np.meshgrid(xs, ys))
    low, high = np.zeros(gx.size), np.zeros(gx.size)
    half, r, hub = patch / 2, tb["rotor_diameter_m"] / 2, tb["hub_height_m"]
    cover = min(1.0, tb["tower_width_m"] / patch)
    lit = ((d["sun_elevation"] > -2) & (bhi > 0)).to_numpy()
    b, t_ = np.radians(tilt), np.radians(azimuth)
    offs = np.arange(minutes / 2, 30, minutes)
    for m in offs:
        p = S.sun_position(d.index[lit] - pd.Timedelta(minutes=float(m)), site["lat"], site["lon"])
        el, az = np.radians(p["elevation"].to_numpy()), np.radians(p["azimuth"].to_numpy())
        cos_i = np.sin(el) * np.cos(b) + np.cos(el) * np.sin(b) * np.cos(az - t_)
        rb = np.clip(cos_i, 0, None) / np.maximum(np.sin(el), np.sin(np.radians(5)))
        beam = bhi.to_numpy()[lit] * rb * w[lit] / len(offs) * (el > np.radians(1))
        ok = beam > 0
        el, az, beam = el[ok], az[ok], beam[ok]
        for c in range(0, len(el), 400):
            e, a, q = el[c:c + 400, None], az[c:c + 400, None], beam[c:c + 400, None]
            along = -(gx * np.sin(a) + gy * np.cos(a))
            across = np.abs(gx * np.cos(a) - gy * np.sin(a))
            reach = hub / np.tan(e)
            tower = (along > -half) & (along < reach + half) & (across < tb["tower_width_m"] / 2 + half)
            rotor = ((along - reach) / (r / np.sin(e) + half)) ** 2 + (across / (r + half)) ** 2 < 1
            low += (q * np.minimum(1, tower * cover + rotor * tb["rotor_solidity"])).sum(axis=0)
            high += (q * (tower | rotor)).sum(axis=0)
    scale = 100 / float((total.to_numpy() * w).sum())
    return (low * scale).reshape(len(ys), len(xs)), (high * scale).reshape(len(ys), len(xs))


def array_loss(m: np.ndarray, xs: np.ndarray, ys: np.ndarray, cx: float, cy: float, width: float, depth: float) -> float:
    """Mean loss over a panel field centred at (cx, cy), width E-W and depth N-S."""
    ix, iy = np.abs(xs - cx) <= width / 2, np.abs(ys - cy) <= depth / 2
    return float(m[np.ix_(iy, ix)].mean())


def wake_loss(speed: np.ndarray, wind_from_deg: np.ndarray, w: np.ndarray, power, bearing: float, spacing_d: float,
              diameter: float, ct: float = 0.8, k: float = 0.075) -> float:
    """% of the pair's yearly energy lost to wakes (Jensen model). The second
    turbine stands `spacing_d` rotor diameters away at compass `bearing`."""
    x, r = spacing_d * diameter, diameter / 2
    free = power(speed)
    lost = np.zeros(len(speed))
    for b in (bearing, bearing + 180):  # each turbine in turn is downwind
        ang = np.radians((wind_from_deg - b + 180) % 360 - 180)
        down, side = x * np.cos(ang), np.abs(x * np.sin(ang))
        rw = r + k * np.clip(down, 0, None)
        part = np.clip((rw + r - side) / (2 * r), 0, 1) * (down > 0)  # share of the rotor inside the wake
        deficit = (1 - np.sqrt(1 - ct)) * (r / rw) ** 2 * part
        lost += free - power(speed * (1 - deficit))
    return 100 * float((lost * w).sum() / (2 * (free * w).sum()))

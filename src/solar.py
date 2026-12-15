"""Solar model: load and validate measured sunlight against the sun's position.

Uses the same corrected clock as the wind model (validate.correct_clock).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import validate as V

SOLAR_CONSTANT = 1361.0  # W/m^2
# W/m^2 averaged over 30 min -> Langleys, the unit of the "Solar Energy" column
W_TO_LANGLEY = 1800 / 41840

SOLAR_COLUMNS = {
    "Solar Rad.": "ghi",          # mean over the interval, W/m^2 (measured)
    "Hi Solar Rad.": "ghi_max",   # highest reading in the interval, W/m^2
    "Solar Energy": "energy_ly",  # same quantity as ghi, in Langleys
    "Temp Out": "temp_c",
    "Out Hum": "humidity_pct",
    "Wind Speed": "wind_speed",
    "Rain": "rain",
}
# Columns in the sheet that are calculated, not measured (checked, never used).
CALCULATED = ["GHI", "DNI", "DHI", "Total Irradiance Nominal", "Cell Temperature", "PV Actual Power"]


def load(path: str, sheet: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (measured solar frame indexed by corrected time, calculated columns)."""
    raw = pd.read_excel(path, sheet_name=sheet)
    raw.columns = [str(c).strip() for c in raw.columns]
    raw.insert(0, "row_id", np.arange(len(raw)))
    raw = raw.dropna(subset=["Date", "Time"])
    t = V.correct_clock(V.parse_timestamps(raw))
    num = t[list(SOLAR_COLUMNS) + CALCULATED].apply(pd.to_numeric, errors="coerce")
    num.index = pd.DatetimeIndex(t["ts_corrected"], name="ts")
    out = num[list(SOLAR_COLUMNS)].rename(columns=SOLAR_COLUMNS)
    out.insert(0, "row_id", t["row_id"].to_numpy())
    return out, num[CALCULATED]


def sun_position(ts: pd.DatetimeIndex, lat: float, lon: float, tz_hours: float = 5.5) -> pd.DataFrame:
    """Solar elevation and azimuth (degrees, azimuth clockwise from north) with
    the NOAA/Spencer formulas; about 0.3 degree accuracy, no refraction."""
    hour = ts.hour + ts.minute / 60 + ts.second / 3600
    g = 2 * np.pi / 365 * (ts.dayofyear - 1 + (hour - 12) / 24)
    eot = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
           + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    ha = np.radians((hour * 60 + eot + 4 * lon - 60 * tz_hours) / 4 - 180)
    la = np.radians(lat)
    sin_el = np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha)
    az = np.degrees(np.arctan2(-np.cos(dec) * np.sin(ha),
                               np.sin(dec) * np.cos(la) - np.cos(dec) * np.sin(la) * np.cos(ha))) % 360
    e0 = 1 + 0.033 * np.cos(2 * np.pi * ts.dayofyear / 365)
    return pd.DataFrame({"elevation": np.degrees(np.arcsin(sin_el)), "azimuth": az,
                         "cosz": np.clip(sin_el, 0, None), "e0": e0}, index=ts)


def add_sun(df: pd.DataFrame, lat: float, lon: float) -> pd.DataFrame:
    """Sun position at the interval midpoint; cos(zenith), extraterrestrial and
    clear-sky (Haurwitz) irradiance averaged over the 30-min interval."""
    out = df.copy()
    mid = sun_position(df.index - pd.Timedelta(minutes=15), lat, lon)
    out["sun_elevation"], out["sun_azimuth"] = mid["elevation"].to_numpy(), mid["azimuth"].to_numpy()
    cosz, ext, clear = [], [], []
    for m in np.arange(2.5, 30, 5):
        p = sun_position(df.index - pd.Timedelta(minutes=float(m)), lat, lon)
        c = p["cosz"].to_numpy()
        cosz.append(c)
        ext.append(SOLAR_CONSTANT * p["e0"].to_numpy() * c)
        clear.append(1098 * c * np.exp(-0.057 / np.maximum(c, 1e-3)))
    out["cosz"], out["ghi_ext"], out["ghi_clear"] = np.mean(cosz, 0), np.mean(ext, 0), np.mean(clear, 0)
    out["day"] = out["cosz"] > 0
    out["clear_index"] = (out["ghi"] / out["ghi_clear"]).where(out["sun_elevation"] > 10)
    return out


def checks(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flag suspect rows. Only physically impossible values become NaN."""
    out = d.copy()
    dark = out["sun_elevation"] < -6
    high = out["sun_elevation"] > 10
    tests = [
        ("missing", out["ghi"].isna(), True),
        ("negative", out["ghi"] < 0, True),
        ("light in full darkness (sun > 6 deg below horizon, > 5 W/m2)", dark & (out["ghi"] > 5), True),
        ("above the sunlight reaching the atmosphere", high & (out["ghi"] > out["ghi_ext"]), True),
        ("more than 20% above clear sky (cloud-edge reflection is possible)", high & (out["clear_index"] > 1.2), False),
        ("zero while the sun is > 10 deg up", high & (out["ghi"] == 0), False),
        ("interval maximum below interval mean", out["ghi_max"] < out["ghi"], False),
        ("disagrees with the Solar Energy column", (out["ghi"] * W_TO_LANGLEY - out["energy_ly"]).abs() > 0.05, False),
    ]
    rows, bad = [], pd.Series(False, index=out.index)
    flag = bad.copy()
    for name, m, invalid in tests:
        m = m.fillna(False)
        rows.append({"check": name, "rows": int(m.sum()), "action": "set to NaN" if invalid else "flag only"})
        bad |= m if invalid else False
        flag |= m
    out["flag"] = flag
    out["ghi"] = out["ghi"].mask(bad)
    return out, pd.DataFrame(rows)


def daily(d: pd.DataFrame) -> pd.DataFrame:
    """Daily sunlight (kWh/m^2) for days with all 48 half-hours."""
    day = (d.index - pd.Timedelta(minutes=1)).normalize()
    g = d.groupby(day)
    t = pd.DataFrame({"rows": g["ghi"].count(), "kwh_m2": g["ghi"].sum() * 0.5 / 1000,
                      "clear_kwh_m2": g["ghi_clear"].sum() * 0.5 / 1000})
    return t[t["rows"] == 48]

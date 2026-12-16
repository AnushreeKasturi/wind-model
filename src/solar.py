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


def shadow_check(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Look for a fixed object shading the sensor, using clear days only (high
    clear index both at 10:00-11:30 and 14:30-16:00, so the middle of the day is free
    to differ). Returns (median measured / clear-sky by sun position, share of
    clear-day sunlight lost by month, number of clear days)."""
    t = d[["ghi", "ghi_clear", "clear_index", "sun_azimuth", "sun_elevation"]].copy()
    mid = t.index - pd.Timedelta(minutes=15)
    t["hh"], t["date"] = mid.hour + (mid.minute >= 30) * 0.5, mid.normalize()
    p = t.pivot_table(index="date", columns="hh", values="clear_index")
    ok = (p[[10, 10.5, 11]].min(axis=1) > 0.85) & (p[[14.5, 15, 15.5]].min(axis=1) > 0.75)
    t = t[t["date"].isin(p.index[ok])]
    grid = (t.groupby([pd.cut(t["sun_elevation"], [40, 50, 60, 70, 77, 90]),
                       pd.cut(t["sun_azimuth"], [150, 175, 185, 195, 205, 215, 225, 250])], observed=True)
            ["clear_index"].median().unstack().round(2).iloc[::-1])
    low = (t["clear_index"] < 0.7) & t["hh"].between(11.5, 14.5)
    filled = t["clear_index"].mask(low).groupby(t["date"]).transform(lambda v: v.interpolate())
    lost = ((filled - t["clear_index"]) * t["ghi_clear"]).where(low, 0)
    m = t.index.to_period("M")
    g = pd.DataFrame({"clear_days": t.groupby(m)["date"].nunique(),
                      "lost_%": 100 * lost.groupby(m).sum() / (t["ghi"] + lost).groupby(m).sum()}).round(1)
    return grid, g, int(ok.sum())


# ---------------------------------------------------------------- step 2
def _midpoints(idx: pd.DatetimeIndex) -> tuple[np.ndarray, pd.DatetimeIndex]:
    mid = idx - pd.Timedelta(minutes=15)
    return np.asarray(mid.hour + (mid.minute >= 30) * 0.5), mid.normalize()


def _sky_vector(el: np.ndarray, az: np.ndarray) -> np.ndarray:
    e, a = np.radians(el), np.radians(az)
    return np.column_stack([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)])


def shaded_rows(d: pd.DataFrame, learn: pd.Series, radius_deg: float = 3.0,
                threshold: float = 0.93, min_points: int = 3) -> pd.Series:
    """Rows whose sun position is one where the sensor is normally shaded.

    Learned from clear days inside `learn` (training weeks). Each clear-day
    reading is divided by a line drawn between that day's late-morning and
    mid-afternoon clear index; a position is shaded when the median of the
    readings within `radius_deg` of it is below `threshold`. The rule uses the
    sun's position only, never the reading being judged."""
    hh, date = _midpoints(d.index)
    t = pd.DataFrame({"hh": hh, "date": date, "k": d["clear_index"].to_numpy(),
                      "learn": learn.to_numpy()}, index=d.index)
    p = t[t["learn"]].pivot_table(index="date", columns="hh", values="k")
    am, pm = p[[10, 10.5, 11]], p[[14.5, 15, 15.5]]
    ok = (am.min(axis=1, skipna=False) > 0.85) & (pm.min(axis=1, skipna=False) > 0.75)
    a, b = t["date"].map(am.mean(axis=1)[ok]), t["date"].map(pm.mean(axis=1)[ok])
    ratio = t["k"] / (a + (b - a) * (t["hh"] - 10.5) / 4.5)
    ref = (t["learn"] & ratio.notna() & t["hh"].between(10, 15.5)).to_numpy()
    vec = _sky_vector(d["sun_elevation"].to_numpy(), d["sun_azimuth"].to_numpy())
    cand = np.flatnonzero((d["sun_azimuth"].between(170, 225) & (d["sun_elevation"] > 35)).to_numpy())
    near = vec[cand] @ vec[ref].T >= np.cos(np.radians(radius_deg))
    r = ratio.to_numpy()[ref]
    out = np.zeros(len(d), bool)
    for i, n in zip(cand, near):
        out[i] = n.sum() >= min_points and np.median(r[n]) < threshold
    return pd.Series(out, index=d.index)


def fill_from_neighbours(d: pd.DataFrame, mask: pd.Series) -> pd.Series:
    """Sunlight with masked rows estimated: the clear index is interpolated in
    time between the readings before and after, then scaled by clear sky."""
    _, date = _midpoints(d.index)
    k = d["clear_index"].mask(mask).groupby(date).transform(
        lambda v: v.interpolate(limit_area="inside"))
    return d["ghi"].where(~mask, (k * d["ghi_clear"]).fillna(d["ghi"]))


def test_fill(d: pd.DataFrame, shaded: pd.Series, first: float, last: float) -> pd.DataFrame:
    """Hide first..last (interval start hours) on full days with no shadow,
    estimate them, and compare with what was measured."""
    hh, date = _midpoints(d.index)
    g = pd.DataFrame({"s": shaded.to_numpy(), "n": 1}, index=d.index).groupby(date).agg({"s": "sum", "n": "sum"})
    use = pd.Series(date, index=d.index).isin(g.index[(g["s"] == 0) & (g["n"] == 48)])
    hide = use & (hh >= first) & (hh <= last)
    est, true = fill_from_neighbours(d, hide)[hide], d.loc[hide, "ghi"]
    day = pd.DataFrame({"est": est, "true": true}).groupby(date[hide.to_numpy()]).mean()
    return pd.DataFrame([{"days": len(day), "bias_%": 100 * (est.sum() / true.sum() - 1),
                          "half_hour_MAE_W_m2": (est - true).abs().mean(),
                          "daily_gap_MAE_%": 100 * (day["est"] - day["true"]).abs().mean() / day["true"].mean(),
                          "mean_measured_W_m2": true.mean()}])


def split_diffuse(ghi: pd.Series, d: pd.DataFrame) -> pd.DataFrame:
    """Split global sunlight into beam and diffuse (Erbs et al. 1982)."""
    kt = (ghi / d["ghi_ext"]).where(d["ghi_ext"] > 0, 0).clip(0, 1)
    f = np.where(kt <= 0.22, 1 - 0.09 * kt,
                 np.where(kt <= 0.8, 0.9511 - 0.1604 * kt + 4.388 * kt**2 - 16.638 * kt**3 + 12.336 * kt**4, 0.165))
    f = np.where(d["sun_elevation"] < 5, 1.0, f)  # beam is unreliable at the horizon
    return pd.DataFrame({"dhi": ghi * f, "bhi": ghi * (1 - f)}, index=d.index)


def panel_irradiance(ghi: pd.Series, parts: pd.DataFrame, d: pd.DataFrame,
                     tilt: float, azimuth: float, albedo: float, sky_model: str = "hay-davies") -> pd.Series:
    """Sunlight on a tilted panel, W/m^2 (isotropic ground). sky_model "isotropic"
    spreads all diffuse light evenly; the default puts part of it near the sun."""
    b, el = np.radians(tilt), np.radians(d["sun_elevation"])
    cos_i = np.sin(el) * np.cos(b) + np.cos(el) * np.sin(b) * np.cos(np.radians(d["sun_azimuth"] - azimuth))
    rb = (cos_i.clip(lower=0) / np.sin(el).clip(lower=np.sin(np.radians(5)))).where(d["sun_elevation"] > 0, 0)
    ai = (parts["bhi"] / d["ghi_ext"]).where(d["ghi_ext"] > 0, 0).clip(0, 1)
    if sky_model == "isotropic":
        ai = 0 * ai
    sky = parts["dhi"] * (ai * rb + (1 - ai) * (1 + np.cos(b)) / 2)
    return parts["bhi"] * rb + sky + ghi * albedo * (1 - np.cos(b)) / 2


def panel_energy(poa: pd.Series, temp_c: pd.Series, wind_ms: pd.Series, panel: dict,
                 step_hours: float) -> pd.DataFrame:
    """Cell temperature (Faiman) and energy per interval, kWh."""
    cell = temp_c + poa / (panel["faiman_u0"] + panel["faiman_u1"] * wind_ms)
    kw = (panel["rated_kw"] * poa / 1000 * (1 + panel["temp_coeff_per_c"] * (cell - 25))
          * (1 - panel["other_losses"])).clip(lower=0)
    return pd.DataFrame({"poa": poa, "cell_c": cell, "power_kw": kw, "energy_kwh": kw * step_hours})


# ---------------------------------------------------------------- step 3
def month_weights(idx: pd.DatetimeIndex) -> np.ndarray:
    """Weight per half-hour so the record stands for one average year: each
    calendar month counts by its length however often it was recorded. August
    (not recorded) is represented by equal parts of July and September."""
    month = (idx - pd.Timedelta(minutes=15)).month
    days = {1: 31, 2: 28.25, 3: 31, 4: 30, 5: 31, 6: 30, 7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31}
    n = pd.Series(month).value_counts()
    if 8 not in n.index:
        half = days.pop(8) / 2
        days[7], days[9] = days[7] + half, days[9] + half
    return np.array([days[m] * 48 / n[m] for m in month])


def orientation_energy(ghi: pd.Series, d: pd.DataFrame, wind_ms: pd.Series, panel: dict, step_hours: float,
                       azimuths: np.ndarray, tilts: np.ndarray, sky_model: str = "hay-davies") -> np.ndarray:
    """Energy per half-hour (rows) for each direction and tilt: [row, azimuth, tilt]."""
    parts = split_diffuse(ghi, d)
    out = np.empty((len(d), len(azimuths), len(tilts)), dtype="float32")
    for i, a in enumerate(azimuths):
        for j, t in enumerate(tilts):
            poa = panel_irradiance(ghi, parts, d, t, a, panel["albedo"], sky_model)
            out[:, i, j] = panel_energy(poa, d["temp_c"], wind_ms, panel, step_hours)["energy_kwh"]
    return out


def bootstrap_year(e: np.ndarray, idx: pd.DatetimeIndex, n_boot: int, seed: int) -> np.ndarray:
    """Yearly energy per direction and tilt, resampling whole weeks inside each
    calendar month: [boot, azimuth, tilt]. Covers this record's weather only."""
    rng = np.random.default_rng(seed)
    mid = idx - pd.Timedelta(minutes=15)
    w = month_weights(idx)
    key = pd.Series(mid.to_period("W").astype(str) + "|" + mid.month.astype(str))
    code, names = pd.factorize(key)
    # month total weight is kept fixed: work with sums and row counts per week
    sums = np.stack([e[code == c].sum(axis=0) for c in range(len(names))])
    rows = np.bincount(code)
    wt = np.array([w[code == c].sum() for c in range(len(names))])
    month = np.array([int(n.split("|")[1]) for n in names])
    out = np.zeros((n_boot, *e.shape[1:]))
    for m in np.unique(month):
        g = np.flatnonzero(month == m)
        for b in range(n_boot):
            pick = rng.choice(g, len(g))
            out[b] += wt[g].sum() * sums[pick].sum(axis=0) / rows[pick].sum()
    return out


# ---------------------------------------------------------------- step 4
SOLAR_SEQ = 6  # 30-min steps of history (3 h), as in the wind models


def build_forecast_frame(d: pd.DataFrame, t: pd.DataFrame, wind: pd.DataFrame, panel: dict,
                         step_hours: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Inputs for forecasting panel energy at step t from information available
    before t. Returns (X, baselines, per-step base series).

    The shadow-corrected values in solar_target were interpolated from readings
    before AND after the shadow, so they are not used as inputs. Here a shaded
    step carries the last unshaded cloudiness forward (past only). Nothing
    measured at step t is used; the sun's position is known in advance."""
    from src.models import lagged_within_block
    b = wind["block_id"]
    clear = panel_irradiance(d["ghi_clear"], split_diffuse(d["ghi_clear"], d), d,
                             panel["tilt"], panel["azimuth"], panel["albedo"])
    ec = (panel["rated_kw"] * clear / 1000 * (1 - panel["other_losses"]) * step_hours).clip(lower=0)
    seen = (d["sun_elevation"] > 10) & ~t["estimated"]
    ratio = (t["energy_kwh"] / ec).where(seen).clip(0, 1.3).groupby(b).ffill()
    base = pd.DataFrame({
        "ratio": ratio, "energy": t["energy_kwh"].where(~t["estimated"], ratio * ec), "clear_energy": ec,
        "gust_light": (d["ghi_max"] / d["ghi_clear"]).where(seen).clip(0, 2).groupby(b).ffill(),
        "temp_c": d["temp_c"], "humidity": d["humidity_pct"], "wind": wind["wind_speed"].groupby(b).ffill(),
        "pressure": wind["p_station_hpa"].groupby(b).ffill(), "rain": d["rain"],
        "elevation": d["sun_elevation"],
    })
    lag = lambda s, k: lagged_within_block(s, b, k)
    X = pd.DataFrame(index=d.index)
    for k in (1, 2, 3, 4, 6):
        X[f"ratio_lag{k}"] = lag(base["ratio"], k)
    last = pd.concat([lag(base["ratio"], k) for k in range(1, 7)], axis=1)
    X["ratio_mean_3h"], X["ratio_sd_3h"] = last.mean(axis=1, skipna=False), last.std(axis=1, skipna=False)
    X["energy_lag1"], X["energy_lag2"] = lag(base["energy"], 1), lag(base["energy"], 2)
    for c in ("gust_light", "temp_c", "humidity", "wind", "pressure", "rain"):
        X[f"{c}_lag1"] = lag(base[c], 1)
    X["pressure_change_3h"] = lag(base["pressure"], 1) - lag(base["pressure"], 6)
    now = now_inputs(d, ec)
    X = X.join(now)
    ref = pd.DataFrame({"Same as last half-hour": X["energy_lag1"],
                        "Same cloudiness": X["ratio_lag1"] * ec})
    return X, ref, base


def now_inputs(d: pd.DataFrame, ec: pd.Series) -> pd.DataFrame:
    az = np.radians(d["sun_azimuth"])
    yr = 2 * np.pi * np.asarray(d.index.dayofyear) / 365.25
    return pd.DataFrame({"clear_energy": ec, "sun_elevation": d["sun_elevation"], "sun_az_sin": np.sin(az),
                         "sun_az_cos": np.cos(az), "year_sin": np.sin(yr), "year_cos": np.cos(yr)}, index=d.index)


def solar_sequences(base: pd.DataFrame, rows: pd.Index) -> np.ndarray:
    """Steps t-6..t-1 of every base series. Callers pass only rows whose lagged
    inputs exist, which guarantees the history lies inside one block."""
    v = base.to_numpy(dtype="float32")
    return np.stack([v[p - SOLAR_SEQ:p] for p in base.index.get_indexer(rows)])


def forecast_scores(p: pd.DataFrame, models: list[str], rated_kwh: float, reference: str) -> pd.DataFrame:
    """Accuracy on daylight test steps. Shares 'within 25%' count only steps
    with at least 10% of rated energy; below that a percentage means little."""
    y = p["y_true"]
    on = y >= 0.1 * rated_kwh
    wk = p.groupby("sub_block")[["y_true", *models]].sum()
    rmse = {m: float(np.sqrt(((p[m] - y) ** 2).mean())) for m in models}
    return pd.DataFrame([{
        "model": m, "RMSE_kwh": rmse[m], "MAE_kwh": (p[m] - y).abs().mean(),
        f"RMSE_vs_{reference.replace(' ', '_')}_%": 100 * (rmse[m] / rmse[reference] - 1),
        "r2": 1 - ((p[m] - y) ** 2).sum() / ((y - y.mean()) ** 2).sum(),
        "within_10pct": 100 * ((p[m] - y).abs() <= 0.10 * y)[on].mean(),
        "within_25pct": 100 * ((p[m] - y).abs() <= 0.25 * y)[on].mean(),
        "total_energy_accuracy": 100 - abs(100 * (p[m].sum() / y.sum() - 1)),
        "weeks_total_within_10pct": int(((wk[m] / wk["y_true"] - 1).abs() <= 0.10).sum()),
    } for m in models]).set_index("model")


# ---------------------------------------------------------------- step 6: pvlib
def pvlib_sky(ghi: pd.Series, d: pd.DataFrame, lat: float, lon: float) -> pd.DataFrame:
    """Sun position, clear-sky light and the Erbs split from pvlib, at each interval's midpoint."""
    import pvlib
    mid = (d.index - pd.Timedelta(minutes=15)).tz_localize("Asia/Kolkata")
    sun = pvlib.solarposition.get_solarposition(mid, lat, lon)
    z = sun["zenith"].to_numpy()
    e = pvlib.irradiance.erbs(ghi.to_numpy(), z, mid)
    return pd.DataFrame({"zenith": z, "azimuth": sun["azimuth"].to_numpy(), "ghi": ghi.to_numpy(),
                         "dni": np.nan_to_num(e["dni"]), "dhi": np.where(np.isfinite(e["dhi"]), e["dhi"], ghi),
                         "extra": np.asarray(pvlib.irradiance.get_extra_radiation(mid)),
                         "airmass": pvlib.atmosphere.get_relative_airmass(z),
                         "clear": pvlib.clearsky.haurwitz(pd.Series(z, index=d.index))["ghi"].to_numpy()}, index=d.index)


def orientation_energy_pvlib(sky: pd.DataFrame, d: pd.DataFrame, wind_ms: pd.Series, panel: dict, step_hours: float,
                             azimuths: np.ndarray, tilts: np.ndarray, model: str) -> np.ndarray:
    """Same table as orientation_energy, with pvlib doing the tilted-panel light and cell temperature."""
    import pvlib
    out = np.empty((len(d), len(azimuths), len(tilts)), dtype="float32")
    for i, a in enumerate(azimuths):
        for j, b in enumerate(tilts):
            poa = pvlib.irradiance.get_total_irradiance(
                b, a, sky["zenith"], sky["azimuth"], sky["dni"], sky["ghi"], sky["dhi"], dni_extra=sky["extra"],
                airmass=sky["airmass"], albedo=panel["albedo"], model=model)["poa_global"].fillna(0)
            cell = pvlib.temperature.faiman(poa, d["temp_c"], wind_ms, panel["faiman_u0"], panel["faiman_u1"])
            kw = pvlib.pvsystem.pvwatts_dc(poa, cell, panel["rated_kw"], panel["temp_coeff_per_c"]) * (1 - panel["other_losses"])
            out[:, i, j] = kw.clip(lower=0) * step_hours
    return out

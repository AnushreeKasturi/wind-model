"""Step 2: per-step features and per-sector wind statistics.

Per-step features are computed row by row, so they carry nothing across rows
or blocks. Per-sector statistics (frequency, Weibull) are aggregates: here they
are descriptive only. Any model input built from them must be refitted on the
training blocks alone (step 4/5) so the test blocks never shape features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, special, stats
from scipy.special import gamma as G

R_D = 287.05        # J/(kg K), specific gas constant of dry air
G0 = 9.80665        # m/s^2
LAPSE = 0.0065      # K/m, standard-atmosphere lapse rate
MMHG_TO_PA = 133.322

# Davis reports wind speed in whole mph, converted to m/s to one decimal.
SPEED_STEP = 0.44704  # m/s


# ---------------------------------------------------------------- timestamps
def set_time_index(df: pd.DataFrame, ts_col: str, label: str = "end") -> pd.DataFrame:
    """Use the chosen timestamp. label='end' keeps the logger's interval-end
    stamp; 'start' shifts it back 30 min."""
    out = df.dropna(subset=[ts_col]).copy()
    ts = out[ts_col]
    if label == "start":
        ts = ts - pd.Timedelta(minutes=30)
    elif label != "end":
        raise ValueError("label must be 'end' or 'start'")
    out["ts"] = ts
    out = out.sort_values("ts")
    if out["ts"].duplicated().any():
        raise ValueError("duplicate timestamps after choosing the time column")
    return out.set_index("ts")


def add_block_id(df: pd.DataFrame, step: str = "30min") -> pd.DataFrame:
    """Number contiguous runs of 30-min records (a gap starts a new block)."""
    out = df.copy()
    gap = out.index.to_series().diff().ne(pd.Timedelta(step))
    out["block_id"] = gap.cumsum().astype(int) - 1
    return out


# ---------------------------------------------------------------- sectors
def sector_of(deg: pd.Series, n_sectors: int) -> pd.Series:
    """Sector index 0..n-1, sector 0 centred on north. NaN stays NaN."""
    w = 360.0 / n_sectors
    idx = np.floor(((deg + w / 2) % 360) / w)
    return idx.astype("Int64")


def sector_labels(n_sectors: int) -> list[str]:
    w = 360.0 / n_sectors
    return [f"{i * w:g}" for i in range(n_sectors)]


# ---------------------------------------------------------------- air density
def station_pressure_pa(p_sea_mmhg: pd.Series, temp_c: pd.Series, elevation_m: float) -> pd.Series:
    """Undo the sea-level reduction with the hypsometric equation.

    p_stn = p_sl * exp(-g h / (R_d * T_mean)), with T_mean the mean temperature
    of the air column between the station and sea level, taken as the station
    temperature plus half the standard lapse-rate increase over h. This is an
    approximation of whatever reduction the console used.
    """
    t_mean = temp_c + 273.15 + LAPSE * elevation_m / 2
    return p_sea_mmhg * MMHG_TO_PA * np.exp(-G0 * elevation_m / (R_D * t_mean))


def air_density(p_pa: pd.Series, temp_c: pd.Series) -> pd.Series:
    """rho = P / (R_d * T_K). Dry-air ideal gas; humidity ignored (moist air
    is ~1% lighter at these temperatures and humidities)."""
    return p_pa / (R_D * (temp_c + 273.15))


# ---------------------------------------------------------------- per step
def wind_power_density(rho: pd.Series, v: pd.Series) -> pd.Series:
    """Instantaneous 0.5 * rho * v^3 in W/m^2 for each time step."""
    return 0.5 * rho * v ** 3


def peak_factor(duration_s: float, sample_s: float) -> float:
    """Gaussian peak factor for the expected maximum of duration/sample
    samples (Davenport): g = sqrt(2 ln n) + 0.5772 / sqrt(2 ln n)."""
    a = np.sqrt(2 * np.log(duration_s / sample_s))
    return a + 0.5772 / a


def turbulence_from_gust(v: pd.Series, gust: pd.Series, g: float, min_speed: float) -> tuple[pd.Series, pd.Series]:
    """Gust factor G = Hi Speed / Wind Speed and approximate turbulence
    intensity TI ~ (G - 1) / g. Only for v >= min_speed: at low speeds the ratio
    is dominated by the 1 mph resolution."""
    ok = v >= min_speed
    gf = (gust / v).where(ok)
    return gf, ((gf - 1) / g).where(ok)


def cyclic(values: pd.Series, period: float, name: str) -> pd.DataFrame:
    ang = 2 * np.pi * values / period
    return pd.DataFrame({f"{name}_sin": np.sin(ang), f"{name}_cos": np.cos(ang)}, index=values.index)


def build_step_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """One row per 30-min record; only same-row inputs are used."""
    n = cfg["n_sectors"]
    out = pd.DataFrame(index=df.index)
    out["block_id"] = df["block_id"]
    out["ts_logged"] = df["ts_date_time"]  # uncorrected clock, kept for the step-4 split
    out["wind_speed"] = df["Wind Speed"]
    out["gust_speed"] = df["Hi Speed"]
    out["wind_dir_logged_deg"] = df["Wind Dir"]
    out["wind_dir_deg"] = (df["Wind Dir"] + cfg["vane_turn_deg"]) % 360  # vane mounted backwards, see step 13
    out["sector"] = sector_of(out["wind_dir_deg"], n)
    out["calm"] = df["Wind Speed"].eq(0)
    out["temp_c"] = df["Temp Out"]
    out["bar_sea_mmhg"] = df["Bar"]
    out["p_station_hpa"] = station_pressure_pa(df["Bar"], df["Temp Out"], cfg["site_elevation_m"]) / 100
    out["rho"] = air_density(out["p_station_hpa"] * 100, df["Temp Out"])
    out["wpd_w_m2"] = wind_power_density(out["rho"], out["wind_speed"])
    g = peak_factor(30 * 60, cfg["gust_sample_s"])
    out["gust_factor"], out["ti_approx"] = turbulence_from_gust(
        out["wind_speed"], out["gust_speed"], g, cfg["ti_min_speed"])
    out["wind_samp"] = df["Wind Samp"]
    hour = df.index.hour + df.index.minute / 60
    out = out.join(cyclic(pd.Series(hour, index=df.index), 24, "hour"))
    out = out.join(cyclic(pd.Series(df.index.month, index=df.index), 12, "month"))
    out["any_flag"] = df["any_flag"]
    return out


# ---------------------------------------------------------------- per sector
def fit_weibull_binned(v: np.ndarray, step: float = SPEED_STEP) -> tuple[float, float]:
    """Weibull (k, A) by maximum likelihood, treating each reading as the
    1 mph bin it was rounded into. Calms (0) become the bin [0, step/2], so
    they are kept rather than dropped."""
    v = np.asarray(v, dtype=float)
    v = v[~np.isnan(v)]
    lo = np.clip(v - step / 2, 0, None)
    hi = v + step / 2
    data = stats.CensoredData.interval_censored(low=lo, high=hi)
    k, _, a = stats.weibull_min.fit(data, floc=0)
    return float(k), float(a)


def sector_table(feat: pd.DataFrame, n_sectors: int, rho_ref: float | None = None) -> pd.DataFrame:
    """Frequency, mean speed, Weibull k/A, mean WPD and approximate TI per
    sector. Calms without a direction are reported separately."""
    valid = feat.dropna(subset=["wind_speed"])
    n_total = len(valid)
    rho = rho_ref if rho_ref is not None else valid["rho"].mean()
    rows = []
    for s, label in enumerate(sector_labels(n_sectors)):
        d = valid[valid["sector"] == s]
        k, a = fit_weibull_binned(d["wind_speed"].to_numpy()) if len(d) >= 30 else (np.nan, np.nan)
        rows.append({
            "sector": s,
            "centre_deg": float(label),
            "n": len(d),
            "frequency_%": 100 * len(d) / n_total,
            "mean_speed": d["wind_speed"].mean(),
            "weibull_k": k,
            "weibull_A": a,
            "weibull_mean_speed": a * G(1 + 1 / k),
            "mean_wpd_w_m2": d["wpd_w_m2"].mean(),
            "weibull_wpd_w_m2": 0.5 * rho * a ** 3 * G(1 + 3 / k),
            "share_ge_3ms_%": 100 * (d["wind_speed"] >= 3).mean() if len(d) else np.nan,
            "n_ti": int(d["ti_approx"].notna().sum()),
            "mean_gust_factor": d["gust_factor"].mean(),
            "ti_approx": d["ti_approx"].mean(),
        })
    t = pd.DataFrame(rows).set_index("sector")
    contrib = t["n"] * t["mean_wpd_w_m2"]
    t.insert(t.columns.get_loc("mean_wpd_w_m2") + 1, "energy_share_%", 100 * contrib / contrib.sum())
    no_dir = valid["sector"].isna().sum()
    t.attrs["no_direction_rows"] = int(no_dir)
    return t


# ---------------------------------------------------------------- target (step 3)
RHO_STD = 1.225  # kg/m^3, density at which power curves are specified


def generic_power_curve(rated_kw: float, v_cut_in: float, v_rated: float, v_cut_out: float):
    """Generic pitch-regulated power curve, not any manufacturer's.

    0 below cut-in and at/above cut-out; rated power from v_rated to cut-out;
    between cut-in and rated, P = P_r * (v^3 - v_ci^3) / (v_r^3 - v_ci^3).
    Returns a vectorised function of speed (m/s) -> power (kW).
    """
    def curve(v):
        v = np.asarray(v, dtype=float)
        ramp = rated_kw * (v ** 3 - v_cut_in ** 3) / (v_rated ** 3 - v_cut_in ** 3)
        p = np.where(v < v_cut_in, 0.0, np.where(v < v_rated, ramp, rated_kw))
        p = np.where(v >= v_cut_out, 0.0, p)
        return np.where(np.isnan(v), np.nan, p)
    return curve


def shear_factor(sensor_h: float, hub_h: float, alpha: float) -> float:
    """Power-law vertical extrapolation: v_hub = v_sensor * (hub/sensor)^alpha."""
    return (hub_h / sensor_h) ** alpha


def density_factor(rho, rho_std: float = RHO_STD):
    """IEC 61400-12-1 density normalisation for pitch-regulated turbines:
    v_eff = v * (rho / rho_std)^(1/3)."""
    return (rho / rho_std) ** (1 / 3)


def build_energy_target(feat: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per-step hub-height speed, power and energy (target A)."""
    pc = cfg["power_curve"]
    curve = generic_power_curve(pc["rated_kw"], pc["v_cut_in"], pc["v_rated"], pc["v_cut_out"])
    shear = shear_factor(cfg["sensor_height_m"], cfg["hub_height_m"], cfg["shear_alpha"])
    out = pd.DataFrame(index=feat.index)
    out["sector"] = feat["sector"]
    out["block_id"] = feat["block_id"]
    out["v_hub"] = feat["wind_speed"] * shear
    out["v_hub_eff"] = out["v_hub"] * density_factor(feat["rho"])
    out["power_kw"] = curve(out["v_hub_eff"])
    out["energy_kwh"] = out["power_kw"] * cfg["step_hours"]
    out["above_cut_in"] = out["v_hub_eff"] >= pc["v_cut_in"]
    return out


def weibull_expected_power(k: float, a: float, curve, v_max: float = 40.0, dv: float = 0.01) -> float:
    """Mean power (kW) of the curve over a Weibull(k, A) speed distribution."""
    v = np.arange(0, v_max, dv) + dv / 2
    return float(np.sum(curve(v) * stats.weibull_min.pdf(v, k, scale=a)) * dv)


def weibull_sector_energy(sector_stats: pd.DataFrame, cfg: dict, rho: float, n_steps: int) -> pd.DataFrame:
    """Target B: Weibull-based energy per sector.

    Each sector's (k, A) at sensor height is moved to hub height (A scales with
    the shear factor and the density factor; k is unchanged under a power law),
    then E_s = frequency_s * n_steps * step_hours * mean power over Weibull_s.
    """
    pc = cfg["power_curve"]
    curve = generic_power_curve(pc["rated_kw"], pc["v_cut_in"], pc["v_rated"], pc["v_cut_out"])
    scale = shear_factor(cfg["sensor_height_m"], cfg["hub_height_m"], cfg["shear_alpha"]) * density_factor(rho)
    out = pd.DataFrame(index=sector_stats.index)
    out["weibull_A_hub_eff"] = sector_stats["weibull_A"] * scale
    out["weibull_k"] = sector_stats["weibull_k"]
    out["mean_power_kw"] = [weibull_expected_power(k, a, curve) if np.isfinite(k) else np.nan
                            for k, a in zip(out["weibull_k"], out["weibull_A_hub_eff"])]
    p_above = []
    for k, a in zip(out["weibull_k"], out["weibull_A_hub_eff"]):
        p_above.append(100 * stats.weibull_min.sf(pc["v_cut_in"], k, scale=a) if np.isfinite(k) else np.nan)
    out["weibull_share_above_cut_in_%"] = p_above
    out["weibull_energy_kwh"] = (sector_stats["frequency_%"] / 100 * n_steps * cfg["step_hours"]
                                 * out["mean_power_kw"])
    return out


# ---------------------------------------------------------------- step 12: von Mises
def _vm_bins(params: np.ndarray, k: int, n_sectors: int) -> np.ndarray:
    """Probability of each direction sector under a mixture of k von Mises curves."""
    mu, kappa = params[:k], np.exp(np.clip(params[k:2 * k], -4, 5))
    w = np.exp(np.append(params[2 * k:], 0.0))
    w = w / w.sum()
    width = 2 * np.pi / n_sectors
    sub = (np.arange(n_sectors)[:, None] + (np.arange(9) - 4) / 9) * width
    p = sum(wi * np.exp(ki * (np.cos(sub - m) - 1)) / (2 * np.pi * special.ive(0, ki))
            for m, ki, wi in zip(mu, kappa, w)).mean(axis=1)
    return p / p.sum()


def fit_von_mises(weight: np.ndarray, k: int, seed: int, starts: int = 12) -> np.ndarray:
    """Maximum-likelihood mixture of k von Mises curves for directions logged in
    equal sectors; `weight` is the count (or energy) per sector."""
    n, share = len(weight), weight / weight.sum()
    rng = np.random.default_rng(seed)
    loss = lambda q: -float(np.sum(share * np.log(_vm_bins(q, k, n) + 1e-12)))
    best = None
    for s in range(starts):
        mu = (np.argsort(share)[::-1][:k] if s == 0 else rng.choice(n, k, replace=False, p=share * 0.9 + 0.1 / n)) * 2 * np.pi / n
        r = optimize.minimize(loss, np.concatenate([mu, rng.uniform(0, 2.5, k), np.zeros(k - 1)]), method="L-BFGS-B")
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def von_mises_table(params: np.ndarray, k: int) -> pd.DataFrame:
    """Readable peaks: centre, spread and share of each curve, largest first."""
    kappa = np.exp(np.clip(params[k:2 * k], -4, 5))
    w = np.exp(np.append(params[2 * k:], 0.0))
    spread = np.degrees(np.sqrt(-2 * np.log(special.ive(1, kappa) / special.ive(0, kappa))))
    return (pd.DataFrame({"centre_deg": np.degrees(params[:k]) % 360, "kappa": kappa, "spread_deg": spread,
                          "share_%": 100 * w / w.sum()}).sort_values("share_%", ascending=False).reset_index(drop=True))

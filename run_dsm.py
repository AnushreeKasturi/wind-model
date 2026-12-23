"""Demand-side management (the S6 plan). Run one step at a time:

    python run_dsm.py --step 1    # hourly data, assumed demand, archived day-ahead weather forecasts
    python run_dsm.py --step 2    # day-ahead 10/50/90% forecasts of solar and demand
    python run_dsm.py --step 3    # flexible-load scheduling: deterministic vs uncertainty-aware
    python run_dsm.py --step 4    # calibrated intervals, and how interval coverage changes the scheduling

Needs run_solar.py step 2 (features/solar_target.parquet).
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.request

import numpy as np
import pandas as pd

from run_wind import CONFIG, DATA, RESULTS, ROOT, SEED, set_seeds, show
from src import dsm as D

OUT = RESULTS / "dsm"
FIG = OUT / "figures"

# Plan section 4. Everything marked ASSUMED is a placeholder until real values are given.
SYSTEM = {"pv_kw": 20.0, "hours_per_step": 1.0, "horizon_h": 24}
BATTERY = {"capacity_kwh": 30.0, "power_kw": 10.0, "efficiency": 0.95,      # ASSUMED power and efficiency
           "soc_min_kwh": 3.0, "soc_start_kwh": 15.0}
DEMAND = {"base_min_kw": 5.0, "base_max_kw": 15.0, "weekend_factor": 0.5,   # ASSUMED (plan: fixed demand 5-20 kW)
          "cooling_kw_per_c": 0.7, "cooling_from_c": 26.0, "max_kw": 20.0}
# ASSUMED flexible loads (plan: 5-10 appliances): power, run hours, allowed window [start, end), usual start
APPS = [
    {"name": "EV charging", "kw": 7.0, "hours": 3, "window": (8, 18), "preferred_start": 9},
    {"name": "Water pumping", "kw": 3.0, "hours": 2, "window": (6, 18), "preferred_start": 7},
    {"name": "Lab oven", "kw": 5.0, "hours": 2, "window": (9, 17), "preferred_start": 10},
    {"name": "Washing", "kw": 2.0, "hours": 1, "window": (7, 22), "preferred_start": 19},
    {"name": "Batch computing", "kw": 3.0, "hours": 4, "window": (0, 24), "preferred_start": 18},
    {"name": "Chiller pre-cooling", "kw": 4.0, "hours": 2, "window": (10, 17), "preferred_start": 14},
]
# ASSUMED time-of-day tariff (rupees per kWh) and cost weights
TARIFF = {"night": 6.0, "day": 8.0, "evening_peak": 10.0}   # 22-06, 06-18, 18-22
COST = {"lambda_peak": 12.0,        # demand charge, rupees per kW of the day's peak (about 360 per kW-month)
        "mu_curtail": 1.0,          # planning penalty per kWh of wasted solar (not money)
        "rho_discomfort": 1.0,      # planning penalty per appliance-hour moved from its usual time
        "soc_value_per_kwh": 6.0}   # battery energy left over at the end of a day, valued at the night price
SCENARIO_WEIGHTS = (0.3, 0.4, 0.3)  # Swanson's rule for P10, P50, P90
TRAIN_END, TEST_START = pd.Timestamp("2024-10-01"), pd.Timestamp("2024-10-01")
OM_URL = ("https://previous-runs-api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
          "&hourly=shortwave_radiation_previous_day1,temperature_2m_previous_day1,cloud_cover_previous_day1"
          "&start_date=2024-01-01&end_date=2025-02-18&timezone=Asia%2FKolkata")


def price_curve(t: dict = TARIFF) -> np.ndarray:
    h = np.arange(24)
    return np.where((h >= 22) | (h < 6), t["night"], np.where(h < 18, t["day"], t["evening_peak"]))


def demand_shape() -> pd.Series:
    """Lab demand by hour of day (the file's dates are corrupted, so only the daily shape is used)."""
    r = pd.read_csv(DATA / "raw/lab_demand.csv", parse_dates=["Datetime"])
    return r.groupby(r["Datetime"].dt.hour)["TotalDemand_kW"].median()


def load_open_meteo() -> pd.DataFrame:
    path = DATA / "raw/openmeteo_dayahead.json"
    if not path.exists():
        url = OM_URL.format(**CONFIG["site"])
        with urllib.request.urlopen(url, timeout=120) as f:
            path.write_bytes(f.read())
    h = pd.DataFrame(json.loads(path.read_text())["hourly"])
    h["time"] = pd.to_datetime(h["time"]) - pd.Timedelta(hours=1)  # hour-ending value -> hour start
    return h.set_index("time").rename(columns={"shortwave_radiation_previous_day1": "om_ghi",
                                               "temperature_2m_previous_day1": "om_temp",
                                               "cloud_cover_previous_day1": "om_cloud"})


# ---------------------------------------------------------------- step 1
def step1() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report = ["Hourly steps; stamps are the hour's start, local time (IST). A day counts only if all 24 hours have both "
              "half-hours, a weather forecast and the previous day.\n"]
    t = pd.read_parquet(ROOT / "features/solar_target.parquet")
    c = pd.read_parquet(DATA / "clean/solar_clean.parquet")
    half = pd.DataFrame({"pv_kwh_per_kw": t["energy_kwh"], "temp_c": c["temp_c"], "ghi_clear": c["ghi_clear"]})
    hour = (half.index - pd.Timedelta(minutes=1)).floor("h")  # interval-end stamps -> hour start
    g = half.groupby(hour)
    h = pd.DataFrame({"pv_kwh_per_kw": g["pv_kwh_per_kw"].sum(min_count=2), "temp_c": g["temp_c"].mean(),
                      "clear_wm2": g["ghi_clear"].mean(), "n": g["pv_kwh_per_kw"].count()})
    h = h[(h["n"] == 2) & h["temp_c"].notna()].drop(columns="n")
    om = load_open_meteo()
    h = h.join(om, how="inner").dropna()
    h["demand_kw"] = D.build_demand(demand_shape(), h.index, h["temp_c"], DEMAND)

    day = h.index.normalize()
    full = day.value_counts()
    full = set(full[full == 24].index)
    h = h[day.isin(full)]
    day = h.index.normalize()
    prev_ok = pd.Index(day - pd.Timedelta(days=1)).isin(full)
    h["pv_lag24"] = h["pv_kwh_per_kw"].shift(24).where(prev_ok)
    h["dem_lag24"] = h["demand_kw"].shift(24).where(prev_ok)
    lag7 = pd.Index(day - pd.Timedelta(days=7)).isin(full)
    h7 = h["demand_kw"].copy()
    h7.index = h7.index + pd.Timedelta(days=7)
    h["dem_lag168"] = h7.reindex(h.index).where(lag7)
    h = h[prev_ok]
    h["role"] = np.where(h.index < TRAIN_END, "train", "test")
    tr_days = np.sort(h.loc[h["role"] == "train"].index.normalize().unique())
    val_days = tr_days[int(0.8 * len(tr_days)):]
    h.loc[h.index.normalize().isin(val_days), "role"] = "validation"
    h.to_parquet(ROOT / "features/dsm_hourly.parquet")

    days = h.groupby([h.index.to_period("M"), "role"]).size().unstack(fill_value=0) // 24
    report.append(show("Complete days by month and role (chronological split)", days))
    report.append(show("Split", pd.Series({r: f"{(h['role'] == r).sum() // 24} days, "
                                              f"{h.index[h['role'] == r].min():%d %b %Y} to {h.index[h['role'] == r].max():%d %b %Y}"
                                           for r in ["train", "validation", "test"]})))
    report.append(show("ASSUMED demand (lab daily shape scaled to the plan's 5-20 kW, plus cooling)",
                       "\n".join(f"{k}: {v}" for k, v in DEMAND.items())))
    report.append(show("Demand, kW", h["demand_kw"].describe().round(2)))
    report.append(show("Day-ahead weather forecast against the station (all hours)", pd.Series({
        "temperature bias, deg C": (h["om_temp"] - h["temp_c"]).mean(),
        "temperature MAE, deg C": (h["om_temp"] - h["temp_c"]).abs().mean(),
        "corr(forecast sunlight, panel energy)": h[["om_ghi", "pv_kwh_per_kw"]].corr().iloc[0, 1]}).round(3)))
    report.append(show("System (plan section 4)", "\n".join(
        [f"PV {SYSTEM['pv_kw']} kW, battery {BATTERY['capacity_kwh']} kWh / {BATTERY['power_kw']} kW",
         f"tariff (ASSUMED) rupees/kWh: {TARIFF}", f"cost weights (ASSUMED): {COST}"]
        + [f"{a['name']}: {a['kw']} kW for {a['hours']} h, window {a['window'][0]}-{a['window'][1]} h, "
           f"usual start {a['preferred_start']} h (ASSUMED)" for a in APPS])))
    report.append("\nWeather forecasts: Open-Meteo previous-runs API, *_previous_day1 (the forecast issued a day "
                  "earlier), so no future observed weather is used. Saved as data/raw/openmeteo_dayahead.json.\n")
    (OUT / "step1_data_report.txt").write_text("".join(report), encoding="utf-8")


# ---------------------------------------------------------------- step 2
PV_X = ["om_ghi", "om_cloud", "om_temp", "clear_wm2", "hsin", "hcos", "dsin", "dcos", "pv_lag24"]
DEM_X = ["om_temp", "hsin", "hcos", "weekend", "dsin", "dcos", "dem_lag24", "dem_lag168"]
TARGETS = {"pv": ("pv_kwh_per_kw", PV_X), "demand": ("demand_kw", DEM_X)}


def add_calendar(h: pd.DataFrame) -> pd.DataFrame:
    h = h.copy()
    hr, doy = h.index.hour.to_numpy(), h.index.dayofyear.to_numpy()
    h["hsin"], h["hcos"] = np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)
    h["dsin"], h["dcos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    h["weekend"] = (h.index.dayofweek >= 5).astype(float)
    h["dem_lag168"] = h["dem_lag168"].fillna(h["dem_lag24"])
    return h


def persistence(h, target, fit_mask):
    """Yesterday's value (demand: same hour last week, else yesterday), with the 10-90% spread
    of the training errors for each hour of the day."""
    base = h["pv_lag24"] if target == "pv" else h["dem_lag168"]
    y = h[TARGETS[target][0]]
    err = (y - base)[fit_mask]
    q = err.groupby(err.index.hour).quantile([0.1, 0.5, 0.9]).unstack()
    off = q.reindex(h.index.hour).to_numpy()
    pred = base.to_numpy()[:, None] + off
    pred[:, 1] = base.to_numpy()
    return pred


def fit_xgb(h, target, fit_mask, eval_mask=None):
    import xgboost as xgb
    col, X = TARGETS[target]
    grid = [{"max_depth": d, "n_estimators": n} for d in (3, 5) for n in (200, 500)]
    def make(p):
        return xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=np.array(D.QUANTILES),
                                learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=SEED,
                                n_jobs=4, **p)
    best = None
    if eval_mask is not None:
        for p in grid:
            m = make(p).fit(h.loc[fit_mask, X], h.loc[fit_mask, col])
            s = D.pinball(h.loc[eval_mask, col], D.sort_quantiles(m.predict(h.loc[eval_mask, X])))
            if best is None or s < best[0]:
                best = (s, p)
    return best


def day_tensor(h, X, col):
    days = h.index.normalize().unique()
    Xa = h[X].to_numpy().reshape(len(days), 24, len(X))
    ya = h[col].to_numpy().reshape(len(days), 24)
    return Xa, ya


def fit_rnn(h, target, kind, fit_mask, val_mask):
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    tf.keras.utils.set_random_seed(SEED)
    col, X = TARGETS[target]
    Xtr, ytr = day_tensor(h[fit_mask], X, col)
    Xva, yva = day_tensor(h[val_mask], X, col)
    mu, sd = Xtr.reshape(-1, len(X)).mean(0), Xtr.reshape(-1, len(X)).std(0) + 1e-9
    scale = float(ytr.max())
    q = tf.constant(D.QUANTILES, dtype=tf.float32)
    def loss(y, p):
        e = y[..., None] - p
        return tf.reduce_mean(tf.maximum(q * e, (q - 1) * e))
    Cell = tf.keras.layers.GRU if kind == "GRU" else tf.keras.layers.LSTM
    model = tf.keras.Sequential([tf.keras.layers.Input((24, len(X))),
                                 tf.keras.layers.Bidirectional(Cell(32, return_sequences=True)),
                                 tf.keras.layers.Dense(3)])
    model.compile(optimizer=tf.keras.optimizers.Adam(3e-3), loss=loss)
    model.fit((Xtr - mu) / sd, ytr / scale, validation_data=((Xva - mu) / sd, yva / scale), epochs=400,
              batch_size=16, verbose=0, callbacks=[tf.keras.callbacks.EarlyStopping(patience=40, restore_best_weights=True)])
    def predict(hh):
        Xa, _ = day_tensor(hh, X, col)
        return D.sort_quantiles(model.predict((Xa - mu) / sd, verbose=0).reshape(-1, 3) * scale)
    return predict


def step2() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    set_seeds()
    h = add_calendar(pd.read_parquet(ROOT / "features/dsm_hourly.parquet"))
    role = h["role"]
    fit, val, train, test = role == "train", role == "validation", role != "test", role == "test"
    report = ["Day-ahead: issued at midnight for the next 24 hours, using the archived weather forecast and the "
              "previous day's values. Models are chosen on the validation days (the last 20% of training days, "
              "chronologically); the test days come after all of them.\n"]
    preds, val_pin, rows = {}, {}, []
    for target, (col, X) in TARGETS.items():
        y = h[col]
        cap = SYSTEM["pv_kw"] if target == "pv" else 1.0
        p = {"Persistence": (persistence(h, target, fit), persistence(h, target, train))}
        best = fit_xgb(h, target, fit, val)
        import xgboost as xgb
        mk = lambda: xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=np.array(D.QUANTILES),
                                      learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=SEED,
                                      n_jobs=4, **best[1])
        m_val = mk().fit(h.loc[fit, X], y[fit])
        m_all = mk().fit(h.loc[train, X], y[train])
        p["XGBoost"] = (D.sort_quantiles(m_val.predict(h[X])), D.sort_quantiles(m_all.predict(h[X])))
        report.append(show(f"{target}: XGBoost settings chosen on validation", best[1]))
        for kind in ("GRU", "LSTM"):
            f = fit_rnn(h, target, kind, fit, val)
            full = f(h)
            p[kind] = (full, full)
        lit = (h["clear_wm2"] > 0).to_numpy() if target == "pv" else np.ones(len(h), bool)
        for name, (pv_, pt_) in p.items():
            if target == "pv":
                pv_, pt_ = np.clip(pv_, 0, None) * lit[:, None], np.clip(pt_, 0, None) * lit[:, None]
            val_pin[(target, name)] = D.pinball(y[val & lit], pv_[(val & lit).to_numpy()])
            s = D.interval_scores(y[test & lit] * cap, pt_[(test & lit).to_numpy()] * cap)
            rows.append({"target": target, "model": name, **s, "validation_pinball": val_pin[(target, name)] * cap})
            for i, qn in enumerate(("q10", "q50", "q90")):
                preds[f"{target}_{name}_{qn}"] = pt_[:, i]
    scores = pd.DataFrame(rows).set_index(["target", "model"])
    chosen = {t: scores.loc[t]["validation_pinball"].idxmin() for t in TARGETS}
    report.append(show("Test days (PV in kW for the 20 kW array, daylight hours only; demand in kW, all hours). "
                       "Coverage should be near 80% for a 10-90% interval",
                       scores.round(3)))
    report.append(show("Chosen for scheduling (lowest validation pinball loss)", pd.Series(chosen)))
    out = pd.DataFrame(preds, index=h.index)
    out["pv_actual"], out["demand_actual"], out["role"] = h["pv_kwh_per_kw"], h["demand_kw"], role
    out["temp_c"], out["clear_wm2"] = h["temp_c"], h["clear_wm2"]
    out[test].to_parquet(ROOT / "features/dsm_forecasts.parquet")
    json.dump({"chosen": chosen, "scores": [{"target": t, "model": m, **{k: round(v, 4) for k, v in r.items()}}
                                            for (t, m), r in scores.iterrows()]},
              open(OUT / "dsm_forecast_accuracy.json", "w"), indent=1)

    FIG.mkdir(parents=True, exist_ok=True)
    wk = out[test].index.normalize().unique()[7:14]
    sel = out[test & h.index.normalize().isin(wk)]
    fig, ax = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True)
    for a, target, cap, unit in [(ax[0], "pv", SYSTEM["pv_kw"], "solar, kW (20 kW array)"),
                                 (ax[1], "demand", 1.0, "demand, kW")]:
        m = chosen[target]
        tt = np.arange(len(sel))
        a.fill_between(tt, sel[f"{target}_{m}_q10"] * cap, sel[f"{target}_{m}_q90"] * cap, color="#4C78A8",
                       alpha=0.25, label="10-90% forecast")
        a.plot(tt, sel[f"{target}_{m}_q50"] * cap, color="#4C78A8", label=f"median forecast ({m})")
        a.plot(tt, sel[f"{target}_actual"] * cap, color="#F58518", lw=1.2, label="actual")
        a.set_ylabel(unit)
        a.legend(loc="upper right", frameon=False, ncol=3, fontsize=9)
    ax[1].set_xticks(np.arange(0, len(sel), 24), [f"{d:%d %b}" for d in sel.index.normalize().unique()])
    ax[0].set_title("Day-ahead forecasts for one test week")
    fig.tight_layout()
    fig.savefig(FIG / "step2_forecast_bands.png", dpi=150)
    (OUT / "step2_forecast_report.txt").write_text("".join(report), encoding="utf-8")


# ---------------------------------------------------------------- step 3
METHODS = ["No DSM", "Deterministic", "Uncertainty-aware", "Perfect forecast"]


def run_cases(f: pd.DataFrame, chosen: dict) -> pd.DataFrame:
    pv_kw = SYSTEM["pv_kw"]
    shape = demand_shape()
    rows = []
    for d, g in f.groupby(f.index.normalize()):
        q_pv = np.stack([g[f"pv_{chosen['pv']}_{q}"].to_numpy() for q in ("q10", "q50", "q90")]) * pv_kw
        q_dem = np.stack([g[f"demand_{chosen['demand']}_{q}"].to_numpy() for q in ("q10", "q50", "q90")])
        q_pv = np.clip(q_pv, 0, pv_kw)
        pv_act = g["pv_actual"].to_numpy() * pv_kw
        dem_act = g["demand_actual"].to_numpy()
        day_ratio = g["pv_actual"].sum() / max(g["clear_wm2"].sum() / 1000, 1e-9)
        hot_dem = D.build_demand(shape, g.index, g["temp_c"] + 5.0, DEMAND).to_numpy()
        drop = pv_act.copy()
        drop[11:14] *= 0.3
        cases = {"Normal": (pv_act, dem_act, price_curve()),
                 "Heat event (+5 deg C, not forecast)": (pv_act * (1 - 0.0041 * 5), hot_dem, price_curve()),
                 "Sudden PV drop (70% for 11-14 h)": (drop, dem_act, price_curve()),
                 "High tariff (all prices x2)": (pv_act, dem_act, 2 * price_curve())}
        plans = {}
        for case, (pv_a, dem_a, price) in cases.items():
            key = "high" if case.startswith("High") else "normal"
            if key not in plans:
                det = D.plan_day(q_pv[1], q_dem[1], [1.0], price, APPS, BATTERY, COST)
                sto = D.plan_day(q_pv[[0, 1, 2]], q_dem[[2, 1, 0]], SCENARIO_WEIGHTS, price, APPS, BATTERY, COST)
                plans[key] = {"Deterministic": (det["x"], det["soc"][0], det["peak_limit"]),
                              "Uncertainty-aware": (sto["x"], sto["soc"][1], sto["peak_limit"])}
            ora = D.plan_day(pv_a, dem_a, [1.0], price, APPS, BATTERY, COST)
            runs = {"No DSM": (D.no_dsm_schedule(APPS), None, None), **plans[key],
                    "Perfect forecast": (ora["x"], ora["soc"][0], ora["peak_limit"])}
            for m, (x, soc, lim) in runs.items():
                r = D.operate_day(pv_a, dem_a, x, APPS, BATTERY, price, COST, soc, lim)
                rows.append({"day": d, "case": case, "method": m, "day_ratio": day_ratio,
                             **{k: v for k, v in r.items() if not isinstance(v, np.ndarray)}})
    return pd.DataFrame(rows)


def summarise(r: pd.DataFrame) -> pd.DataFrame:
    out = []
    for case, g in r.groupby("case", sort=False):
        base = g[g["method"] == "No DSM"].set_index("day")
        for m in METHODS:
            s = g[g["method"] == m].set_index("day")
            out.append({"case": case, "method": m, "days": len(s), "cost_rupees_per_day": s["cost"].mean(),
                        "cost_saving_%": 100 * (1 - s["cost"].sum() / base["cost"].sum()),
                        "peak_kw": s["peak_kw"].mean(),
                        "peak_reduction_%": 100 * (1 - s["peak_kw"].mean() / base["peak_kw"].mean()),
                        "solar_used_%": 100 * (1 - s["curtail_kwh"].sum() / s["pv_kwh"].sum()),
                        "violation_hours_per_day": s["violation_hours"].mean(),
                        "days_with_violation_%": 100 * (s["violation_hours"] > 0).mean(),
                        "violation_kwh_per_day": s["violation_kwh"].mean(),
                        "discomfort_hours_per_day": s["discomfort"].mean()})
    return pd.DataFrame(out)


def step3() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f = pd.read_parquet(ROOT / "features/dsm_forecasts.parquet")
    chosen = json.load(open(OUT / "dsm_forecast_accuracy.json"))["chosen"]
    r = run_cases(f, chosen)
    normal = r[r["case"] == "Normal"]
    lo, hi = normal["day_ratio"].quantile([1 / 3, 2 / 3])
    sunny = normal[normal["day_ratio"] >= hi].assign(case="Sunny days (top third)")
    cloudy = normal[normal["day_ratio"] <= lo].assign(case="Cloudy days (bottom third)")
    order = ["Normal", "Sunny days (top third)", "Cloudy days (bottom third)", "Heat event (+5 deg C, not forecast)",
             "Sudden PV drop (70% for 11-14 h)", "High tariff (all prices x2)"]
    allr = pd.concat([r, sunny, cloudy])
    allr["case"] = pd.Categorical(allr["case"], order)
    allr = allr.sort_values(["case", "day"])
    summ = summarise(allr)
    report = [f"{normal['day'].nunique()} test days ({normal['day'].min():%d %b %Y} to {normal['day'].max():%d %b %Y}), "
              f"forecasts from {chosen}. Plans are made the day before from the forecasts; each day is then run hour by "
              "hour with the actual solar and demand. 'No DSM' runs every appliance at its usual time and uses the "
              "battery only to store surplus solar. 'Perfect forecast' plans with the actual values (a best case). "
              "Violations: hours when the grid goes above the planned peak limit even after using the battery.\n",
              "Cost = energy at the tariff + demand charge on the day's peak - value of battery energy left over. "
              "All prices, appliances and the demand are ASSUMED.\n"]
    pd.set_option("display.width", 250)
    report.append(show("Results by test case", summ.set_index(["case", "method"]).round(2)))
    (OUT / "step3_scheduling_report.txt").write_text("".join(report), encoding="utf-8")
    json.dump({"assumed": {"tariff": TARIFF, "cost": COST, "battery": BATTERY, "demand": DEMAND, "appliances": APPS},
               "results": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}
                           for row in summ.to_dict("records")]},
              open(OUT / "dsm_results.json", "w"), indent=1, default=str)

    FIG.mkdir(parents=True, exist_ok=True)
    cols = {"No DSM": "#9a9a9a", "Deterministic": "#F58518", "Uncertainty-aware": "#4C78A8", "Perfect forecast": "#54A24B"}
    short = ["Normal", "Sunny", "Cloudy", "Heat event", "PV drop", "High tariff"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, (k, lab) in zip(axes.ravel(), [("cost_saving_%", "cost saving vs no DSM (%)"),
                                           ("peak_reduction_%", "peak reduction vs no DSM (%)"),
                                           ("violation_hours_per_day", "hours above planned peak, per day"),
                                           ("solar_used_%", "solar energy used (%)")]):
        ms = METHODS if k in ("solar_used_%",) else (METHODS[1:] if k != "violation_hours_per_day" else METHODS[1:3])
        w = 0.8 / len(ms)
        for j, m in enumerate(ms):
            v = summ[summ["method"] == m].set_index("case").reindex(order)[k].to_numpy()
            ax.bar(np.arange(len(order)) + (j - (len(ms) - 1) / 2) * w, v, w, color=cols[m], label=m)
        ax.set_xticks(range(len(order)), short)
        ax.set_ylabel(lab)
        ax.axhline(0, color="#999999", lw=0.8)
    if summ["solar_used_%"].min() > 90:
        axes[1, 1].set_ylim(90, 100.5)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=cols[m]) for m in METHODS], METHODS, loc="lower center",
               ncol=4, frameon=False)
    fig.suptitle("Flexible-load scheduling on the test days (ASSUMED demand, tariff and appliances)")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / "step3_scheduling.png", dpi=150)


# ---------------------------------------------------------------- step 4
LEVELS = [0.5, 0.65, 0.8, 0.9, 0.95]   # target coverage of the calibrated interval
WINDOW_DAYS = 30                       # rolling calibration window (past days only)


def calibrated_forecasts(h: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """XGBoost trained on the training days only, so the validation and test days are both
    out of sample. For each test day the 10-90% interval is widened or narrowed by rolling
    conformalised quantile regression on the previous WINDOW_DAYS days (validation days at first)."""
    import xgboost as xgb
    role = h["role"]
    fit, val = role == "train", role == "validation"
    out = pd.DataFrame(index=h.index)
    params = {}
    for target, (col, X) in TARGETS.items():
        best = fit_xgb(h, target, fit, val)
        params[target] = best[1]
        m = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=np.array(D.QUANTILES),
                             learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=SEED,
                             n_jobs=4, **best[1]).fit(h.loc[fit, X], h.loc[fit, col])
        q = D.sort_quantiles(m.predict(h[X]))
        if target == "pv":
            q = np.clip(q, 0, None) * (h["clear_wm2"] > 0).to_numpy()[:, None]
        for i, n in enumerate(("q10", "q50", "q90")):
            out[f"{target}_{n}"] = q[:, i]
    out["pv_norm"] = (h["clear_wm2"] / 1000).clip(lower=0.05)
    out["pv_actual"], out["demand_actual"] = h["pv_kwh_per_kw"], h["demand_kw"]
    out["temp_c"], out["clear_wm2"], out["role"] = h["temp_c"], h["clear_wm2"], role
    out["lit"] = h["clear_wm2"] > 0
    out["pv_score"] = D.conformity_scores(out["pv_actual"], out["pv_q10"], out["pv_q90"], out["pv_norm"])
    out["demand_score"] = D.conformity_scores(out["demand_actual"], out["demand_q10"], out["demand_q90"])
    days = np.sort(out.index.normalize().unique())
    pool = out[out["role"] != "train"]
    for d in days[np.isin(days, out.index[out["role"] == "test"].normalize())]:
        past = pool[pool.index < d]
        recent = past[past.index.normalize().isin(np.sort(past.index.normalize().unique())[-WINDOW_DAYS:])]
        today = out.index.normalize() == d
        for lev in LEVELS:
            for target in TARGETS:
                sc = recent.loc[recent["lit"], f"{target}_score"] if target == "pv" else recent[f"{target}_score"]
                off = D.conformal_offset(sc.to_numpy(), lev)
                norm = out.loc[today, "pv_norm"] if target == "pv" else 1.0
                lo = out.loc[today, f"{target}_q10"] - off * norm
                hi = out.loc[today, f"{target}_q90"] + off * norm
                mid = out.loc[today, f"{target}_q50"]
                lo, hi = np.minimum(lo, mid), np.maximum(hi, mid)
                if target == "pv":
                    lo, hi = lo.clip(lower=0) * out.loc[today, "lit"], hi.clip(lower=0) * out.loc[today, "lit"]
                out.loc[today, f"{target}_lo_{lev}"], out.loc[today, f"{target}_hi_{lev}"] = lo, hi
    return out[out["role"] == "test"], params


def step4() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    set_seeds()
    h = add_calendar(pd.read_parquet(ROOT / "features/dsm_hourly.parquet"))
    f, params = calibrated_forecasts(h)
    lit = f["lit"]
    variants = {"Uncalibrated 10-90%": ("q10", "q90")} | {f"Calibrated to {int(l * 100)}%": (f"lo_{l}", f"hi_{l}")
                                                          for l in LEVELS}
    cov = []
    for name, (a, b) in variants.items():
        row = {"variant": name}
        for target in TARGETS:
            m = lit if target == "pv" else pd.Series(True, index=f.index)
            y, lo, hi = f.loc[m, f"{target}_actual"], f.loc[m, f"{target}_{a}"], f.loc[m, f"{target}_{b}"]
            cap = SYSTEM["pv_kw"] if target == "pv" else 1.0
            row[f"{target}_coverage_%"] = 100 * ((y >= lo) & (y <= hi)).mean()
            row[f"{target}_width_kw"] = cap * (hi - lo).mean()
        cov.append(row)
    cov = pd.DataFrame(cov).set_index("variant")

    pv_kw, shape, price = SYSTEM["pv_kw"], demand_shape(), price_curve()
    rows = []
    for d, g in f.groupby(f.index.normalize()):
        pv_act = g["pv_actual"].to_numpy() * pv_kw
        dem_act = g["demand_actual"].to_numpy()
        drop = pv_act.copy()
        drop[11:14] *= 0.3
        cases = {"Normal": (pv_act, dem_act),
                 "Heat event (+5 deg C, not forecast)": (pv_act * (1 - 0.0041 * 5),
                                                         D.build_demand(shape, g.index, g["temp_c"] + 5.0, DEMAND).to_numpy()),
                 "Sudden PV drop (70% for 11-14 h)": (drop, dem_act)}
        mid_pv = np.clip(g["pv_q50"].to_numpy() * pv_kw, 0, pv_kw)
        mid_dem = g["demand_q50"].to_numpy()
        plans = {"No DSM": (D.no_dsm_schedule(APPS), None, None)}
        det = D.plan_day(mid_pv, mid_dem, [1.0], price, APPS, BATTERY, COST)
        plans["Deterministic"] = (det["x"], det["soc"][0], det["peak_limit"])
        for name, (a, b) in variants.items():
            pv_s = np.clip(np.stack([g[f"pv_{a}"], g["pv_q50"], g[f"pv_{b}"]]).astype(float) * pv_kw, 0, pv_kw)
            dem_s = np.stack([g[f"demand_{b}"], g["demand_q50"], g[f"demand_{a}"]]).astype(float)
            p = D.plan_day(pv_s, dem_s, SCENARIO_WEIGHTS, price, APPS, BATTERY, COST)
            plans[name] = (p["x"], p["soc"][1], p["peak_limit"])
        ratio = g["pv_actual"].sum() / max(g["clear_wm2"].sum() / 1000, 1e-9)
        for case, (pv_a, dem_a) in cases.items():
            for m, (x, soc, lim) in plans.items():
                r = D.operate_day(pv_a, dem_a, x, APPS, BATTERY, price, COST, soc, lim)
                rows.append({"day": d, "case": case, "method": m, "day_ratio": ratio,
                             **{k: v for k, v in r.items() if not isinstance(v, np.ndarray)}})
    r = pd.DataFrame(rows)
    normal = r[r["case"] == "Normal"]
    cloudy = normal[normal["day_ratio"] <= normal["day_ratio"].quantile(1 / 3)].assign(case="Cloudy days (bottom third)")
    order = ["Normal", "Cloudy days (bottom third)", "Heat event (+5 deg C, not forecast)", "Sudden PV drop (70% for 11-14 h)"]
    allr = pd.concat([r, cloudy])
    methods = ["No DSM", "Deterministic", *variants]
    summ = []
    for case in order:
        g = allr[allr["case"] == case]
        base = g[g["method"] == "No DSM"]
        for m in methods[1:]:
            s = g[g["method"] == m]
            summ.append({"case": case, "method": m, "cost_saving_%": 100 * (1 - s["cost"].sum() / base["cost"].sum()),
                         "peak_reduction_%": 100 * (1 - s["peak_kw"].mean() / base["peak_kw"].mean()),
                         "days_with_violation_%": 100 * (s["violation_hours"] > 0).mean(),
                         "violation_hours_per_day": s["violation_hours"].mean(),
                         "violation_kwh_per_day": s["violation_kwh"].mean()})
    summ = pd.DataFrame(summ)
    report = [f"{normal['day'].nunique()} test days. XGBoost trained on the training days only ({params}); the validation "
              f"days and earlier test days calibrate each test day's interval (rolling {WINDOW_DAYS}-day conformalised quantile "
              "regression; solar errors are divided by clear-sky sunlight). The median forecast is not changed, so the "
              "deterministic plan is the same for every variant. The uncertainty-aware plan uses the interval ends as its "
              "low and high scenarios (weights 0.3/0.4/0.3).\n"]
    pd.set_option("display.width", 250)
    report.append(show("Interval coverage on the test days (solar: daylight hours)", cov.round(1)))
    report.append(show("Scheduling for each interval", summ.set_index(["case", "method"]).round(2)))
    (OUT / "step4_calibration_report.txt").write_text("".join(report), encoding="utf-8")
    json.dump({"coverage": cov.round(2).reset_index().to_dict("records"),
               "scheduling": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()}
                              for x in summ.to_dict("records")]}, open(OUT / "dsm_calibration.json", "w"), indent=1)

    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    cal = cov.drop(index="Uncalibrated 10-90%")
    tgt = [100 * l for l in LEVELS]
    ax[0].plot([45, 100], [45, 100], color="#bbbbbb", lw=1, label="perfect calibration")
    ax[0].plot(tgt, cal["pv_coverage_%"], "o-", color="#F58518", label="solar")
    ax[0].plot(tgt, cal["demand_coverage_%"], "s-", color="#4C78A8", label="demand")
    ax[0].plot(80, cov.loc["Uncalibrated 10-90%", "pv_coverage_%"], "x", color="#F58518", ms=10, mew=2,
               label="solar, uncalibrated 10-90%")
    ax[0].set_xlabel("target coverage (%)")
    ax[0].set_ylabel("actual coverage on test days (%)")
    ax[0].set_title("Calibration")
    ax[0].legend(frameon=False, fontsize=8)
    colors = {"Normal": "#4C78A8", "Cloudy days (bottom third)": "#72B7B2",
              "Heat event (+5 deg C, not forecast)": "#E45756", "Sudden PV drop (70% for 11-14 h)": "#F58518"}
    for k, (col, lab) in enumerate([("days_with_violation_%", "days above the planned peak (%)"),
                                    ("cost_saving_%", "cost saving vs no DSM (%)")]):
        a = ax[k + 1]
        for case in order:
            s = summ[summ["case"] == case].set_index("method")
            y = [s.loc[f"Calibrated to {int(l * 100)}%", col] for l in LEVELS]
            a.plot(cal["pv_coverage_%"], y, "o-", color=colors[case], label=case.split(" (")[0])
            a.axhline(s.loc["Deterministic", col], color=colors[case], ls=":", lw=1)
        a.set_xlabel("actual solar interval coverage (%)")
        a.set_ylabel(lab)
    ax[1].set_title("Violations (dotted: deterministic plan)")
    ax[2].set_title("Cost (dotted: deterministic plan)")
    ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "step4_calibration.png", dpi=150)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--step", type=int, required=True)
    {1: step1, 2: step2, 3: step3, 4: step4}[p.parse_args().step]()


if __name__ == "__main__":
    main()

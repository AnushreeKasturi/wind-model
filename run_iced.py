"""Predict Karnataka's daily solar and wind generation from weather (ICED data).

Data (kept in data/iced/, never committed):
- ICED (NITI Aayog): Karnataka daily generation by source (CEA, MU), monthly installed capacity (MW),
  Bengaluru monthly solar insolation (ISRO VEDAS, kWh/m2).
- NASA POWER daily weather at the main solar areas (Pavagada, Raichur, Kalaburagi, Vijayapura, Bengaluru)
  and wind areas (Chitradurga, Gadag, Davanagere, Koppal, Belagavi, Bagalkot). ICED's sunlight is
  monthly only and it has no daily wind, so NASA POWER supplies the daily weather. Step 1 checks it
  against ICED's insolation.

Target: the daily capacity factor (generation / (installed MW x 24 h)), so growth in capacity is not
mistaken for weather. Predictions are turned back into MU with that day's capacity.

Split by time: train 20 Jun 2019 - 31 Dec 2023, validation Jan - Jun 2024 (early stopping and the 80%
calibration), test 1 Jul 2024 - 20 Jun 2025 (never seen).

Steps:
  1  build the daily table, check NASA POWER against ICED's insolation, plot the data
  2  train and test the models for solar and wind, plot, write results/iced/
  3  fresh check: retrain on all known days, predict Jul 2025 - Nov 2026, compare with ICED's monthly totals
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from run_wind import RESULTS, ROOT, SEED, show

DATA = ROOT / "data" / "iced"
OUT = RESULTS / "iced"
FIG = OUT / "figures"
TABLE = DATA / "karnataka_daily.parquet"
SOLAR_SITES = ["pavagada", "raichur", "kalaburagi", "vijayapura", "bengaluru"]
WIND_SITES = ["chitradurga", "gadag", "davanagere", "koppal", "belagavi", "bagalkot"]
VAL_START, TEST_START = "2024-01-01", "2024-07-01"
SEEDS = (SEED, SEED + 1, SEED + 2)
TAU_RISK = 0.1   # the risk-aware percentile found by the scheduler in run_novel step 3 (daytime hours)


def load_generation() -> pd.DataFrame:
    g = pd.read_csv(DATA / "karnataka_generation_daily.csv", parse_dates=["date"]).set_index("date")
    c = pd.read_csv(DATA / "karnataka_capacity_monthly.csv", parse_dates=["month"]).set_index("month")
    cap = c.reindex(pd.date_range(c.index.min(), g.index.max(), freq="D")).ffill()
    d = pd.DataFrame({"solar_mu": g["solar_mu"], "wind_mu": g["wind_mu"],
                      "solar_mw": cap["solar_mw"], "wind_mw": cap["wind_mw"]})
    d["solar_cf"] = d.solar_mu * 1000 / (d.solar_mw * 24)
    d["wind_cf"] = d.wind_mu * 1000 / (d.wind_mw * 24)
    return d


def load_weather() -> pd.DataFrame:
    cols: dict[str, pd.Series] = {}
    for folder in ("nasa_power", "nasa_power_2026"):      # 2026 is a later download, used by step 3
        for f in sorted((DATA / folder).glob("*.json")):
            j = json.loads(f.read_text())
            name = j["site"]["name"]
            for var, series in j["properties"]["parameter"].items():
                s = pd.Series(series, dtype=float)
                s.index = pd.to_datetime(s.index, format="%Y%m%d")
                s = s.where(s > -900)
                k = f"{name}_{var}"
                cols[k] = s if k not in cols else cols[k].combine_first(s)
    w = pd.DataFrame(cols).interpolate(limit=3)
    # NASA publishes clear-sky sunlight and cloud cover a few months late. Clear-sky sunlight repeats
    # every year, so a gap takes the same calendar day's mean from other years (cloud too, which is
    # rougher); the sunlight ratio KT is then recomputed from the measured all-sky sunlight.
    doy = w.index.dayofyear
    for c in [c for c in w if c.endswith(("_CLRSKY_SFC_SW_DWN", "_CLOUD_AMT"))]:
        w[c] = w[c].fillna(w[c].groupby(doy).transform("mean"))
    for c in [c for c in w if c.endswith("_ALLSKY_KT")]:
        site = c[: -len("_ALLSKY_KT")]
        w[c] = w[c].fillna((w[f"{site}_ALLSKY_SFC_SW_DWN"] / w[f"{site}_CLRSKY_SFC_SW_DWN"]).clip(0, 1))
    w = w.ffill().bfill()
    for kind, sites in (("solar", SOLAR_SITES), ("wind", WIND_SITES)):
        for var in ("ALLSKY_SFC_SW_DWN", "CLRSKY_SFC_SW_DWN", "ALLSKY_KT", "T2M", "T2M_MAX", "PRECTOTCORR",
                    "CLOUD_AMT", "RH2M", "WS10M", "WS50M", "WS50M_MAX"):
            w[f"{kind}avg_{var}"] = w[[f"{s}_{var}" for s in sites]].mean(axis=1)
    # wind power grows with the cube of speed until the turbine's rated speed (about 12 m/s at hub)
    for s in WIND_SITES:
        w[f"{s}_ws_cube"] = np.minimum(w[f"{s}_WS50M"] * 1.15, 12.0) ** 3 / 12.0 ** 3
    w["windavg_ws_cube"] = w[[f"{s}_ws_cube" for s in WIND_SITES]].mean(axis=1)
    doy = w.index.dayofyear
    w["dsin"], w["dcos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    return w


def role(index: pd.DatetimeIndex) -> np.ndarray:
    return np.where(index >= TEST_START, "test", np.where(index >= VAL_START, "val", "train"))


def step1() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    report = []
    d = load_generation().join(load_weather(), how="inner")
    d["role"] = role(d.index)
    # data problems: a day with almost no solar across a whole state is a reporting gap, not weather
    bad = (d.solar_cf < 0.03) | d.solar_cf.isna() | d.wind_cf.isna()
    d["bad"] = bad
    d.to_parquet(TABLE)
    report.append(show("Daily table", pd.DataFrame({
        "days": d.groupby("role").size(),
        "from": d.reset_index().groupby("role")["index"].min().dt.date,
        "to": d.reset_index().groupby("role")["index"].max().dt.date,
        "reporting gaps dropped": d.groupby("role")["bad"].sum()}).loc[["train", "val", "test"]]))

    # NASA POWER vs ICED (ISRO VEDAS) monthly insolation at Bengaluru
    ic = pd.read_csv(DATA / "bengaluru_insolation_monthly.csv")
    ic["month"] = pd.to_datetime(ic.year.astype(str) + "-" + ic.month, format="%Y-%b")
    nasa = load_weather()["bengaluru_ALLSKY_SFC_SW_DWN"].resample("MS").sum()
    m = ic.set_index("month")["insolation_kwh_m2"].to_frame("ICED (ISRO VEDAS)").join(nasa.rename("NASA POWER"), how="inner")
    r = m.corr().iloc[0, 1]
    bias = (m["NASA POWER"] / m["ICED (ISRO VEDAS)"] - 1).mean() * 100
    report.append(show("Bengaluru monthly insolation, NASA POWER vs ICED", pd.Series({
        "months": len(m), "correlation": round(r, 3), "NASA higher by %": round(bias, 1),
        "mean ICED kWh/m2": round(m.iloc[:, 0].mean(), 1), "mean NASA kWh/m2": round(m.iloc[:, 1].mean(), 1)})))
    # how much weather explains, before any model
    ok = d[~d.bad]
    report.append(show("Correlation of daily capacity factor with state-average weather (all days)", pd.Series({
        "solar vs sunlight (GHI)": round(ok.solar_cf.corr(ok.solaravg_ALLSKY_SFC_SW_DWN), 3),
        "solar vs cloud": round(ok.solar_cf.corr(ok.solaravg_CLOUD_AMT), 3),
        "wind vs wind speed at 50 m": round(ok.wind_cf.corr(ok.windavg_WS50M), 3),
        "wind vs power-curve (speed cubed, capped)": round(ok.wind_cf.corr(ok.windavg_ws_cube), 3)})))

    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    ax[0].scatter(m.iloc[:, 0], m.iloc[:, 1], s=14, color="#257de0")
    lo, hi = m.min().min() * 0.95, m.max().max() * 1.05
    ax[0].plot([lo, hi], [lo, hi], color="#9a9a9a", lw=1, ls="--")
    ax[0].set(xlabel="ICED, ISRO VEDAS (kWh/m2 per month)", ylabel="NASA POWER (kWh/m2 per month)",
              title=f"Bengaluru monthly sunlight: r = {r:.2f}")
    ax[1].scatter(ok.solaravg_ALLSKY_SFC_SW_DWN, ok.solar_cf * 100, s=3, alpha=0.35, color="#f47230")
    ax[1].set(xlabel="Sunlight, solar-area average (kWh/m2 per day)", ylabel="Solar capacity factor (%)",
              title="Karnataka solar vs daily sunlight")
    ax[2].scatter(ok.windavg_WS50M, ok.wind_cf * 100, s=3, alpha=0.35, color="#2a9d5c")
    ax[2].set(xlabel="Wind speed at 50 m, wind-area average (m/s)", ylabel="Wind capacity factor (%)",
              title="Karnataka wind vs daily wind speed")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "step1_iced_data.png", dpi=130)
    plt.close(fig)
    (OUT / "step1_data_report.txt").write_text("".join(report))


# ---------------------------------------------------------------- models
def features(d: pd.DataFrame, kind: str) -> list[str]:
    sites = SOLAR_SITES if kind == "solar" else WIND_SITES
    if kind == "solar":
        v = ["ALLSKY_SFC_SW_DWN", "CLRSKY_SFC_SW_DWN", "ALLSKY_KT", "T2M_MAX", "PRECTOTCORR", "CLOUD_AMT", "RH2M"]
    else:
        v = ["WS50M", "WS50M_MAX", "WS10M", "ws_cube", "PRECTOTCORR"]
    cols = [f"{s}_{x}" for s in sites for x in v if f"{s}_{x}" in d] + [f"{kind}avg_{x}" for x in v if f"{kind}avg_{x}" in d]
    return cols + ["dsin", "dcos"]


def climatology(tr: pd.DataFrame, te: pd.DataFrame, y: str) -> np.ndarray:
    mo = tr.groupby(tr.index.month)[y].mean()
    return te.index.month.map(mo).to_numpy()


def linear_physics(tr, te, kind):
    from sklearn.linear_model import LinearRegression
    x = ["solaravg_ALLSKY_SFC_SW_DWN", "solaravg_T2M_MAX"] if kind == "solar" else ["windavg_ws_cube", "windavg_WS50M"]
    m = LinearRegression().fit(tr[x], tr[f"{kind}_cf"])
    return m.predict(te[x])


def xgb_quantiles(tr, va, te, cols, y):
    import xgboost as xgb
    params = dict(objective="reg:quantileerror", quantile_alpha=np.array([0.1, 0.5, 0.9]), learning_rate=0.03,
                  max_depth=4, subsample=0.8, colsample_bytree=0.7, min_child_weight=5, tree_method="hist")
    out = {}
    for part in ("val", "test"):
        out[part] = []
    for seed in SEEDS:
        m = xgb.XGBRegressor(n_estimators=1500, early_stopping_rounds=60, random_state=seed, **params)
        m.fit(tr[cols], tr[y], eval_set=[(va[cols], va[y])], verbose=False)
        out["val"].append(m.predict(va[cols]))
        out["test"].append(m.predict(te[cols]))
    v, t = (np.sort(np.mean(out[p], axis=0), axis=1) for p in ("val", "test"))
    return v, t


def physics_net(tr, va, te, cols, kind):
    """Our physics-guided quantile network: it predicts an ordered fraction of a physics cap.
    Solar cap = k x clear-sky sunlight (so a clear day bounds the output); wind cap = k x capped
    speed-cubed power curve plus a floor (wind farms still run a little on calm days)."""
    import tensorflow as tf
    from src.timexer import PhysicsQuantiles, pinball_loss
    y = f"{kind}_cf"
    if kind == "solar":
        base = lambda f: f["solaravg_CLRSKY_SFC_SW_DWN"].to_numpy()
    else:
        base = lambda f: 0.15 + f["windavg_ws_cube"].to_numpy()
    k = np.quantile(tr[y] / base(tr), 0.98)
    mu, sd = tr[cols].mean(), tr[cols].std().replace(0, 1)
    X = lambda f: ((f[cols] - mu) / sd).to_numpy("float32")
    C = lambda f: (k * base(f) / 1.3).astype("float32").reshape(-1, 1)   # f50 max 1.3 -> cap reached at k*base
    preds = {"val": [], "test": []}
    for seed in SEEDS:
        tf.keras.utils.set_random_seed(seed)
        xi = tf.keras.Input((len(cols),)); ci = tf.keras.Input((1,))
        h = tf.keras.layers.Dense(64, activation="gelu")(xi)
        h = tf.keras.layers.Dropout(0.1)(h)
        h = tf.keras.layers.Dense(32, activation="gelu")(h)
        z = tf.keras.layers.Reshape((1, 3))(tf.keras.layers.Dense(3)(h))
        q = PhysicsQuantiles()(z, ci)
        m = tf.keras.Model([xi, ci], tf.keras.layers.Reshape((3,))(q))
        m.compile(tf.keras.optimizers.Adam(2e-3), loss=pinball_loss)
        stop = tf.keras.callbacks.EarlyStopping(patience=25, restore_best_weights=True)
        m.fit([X(tr), C(tr)], tr[y].to_numpy("float32"), validation_data=([X(va), C(va)], va[y].to_numpy("float32")),
              epochs=400, batch_size=64, verbose=0, callbacks=[stop])
        preds["val"].append(m.predict([X(va), C(va)], verbose=0))
        preds["test"].append(m.predict([X(te), C(te)], verbose=0))
        tf.keras.backend.clear_session()
    return np.mean(preds["val"], axis=0), np.mean(preds["test"], axis=0)


def conformal(qv: np.ndarray, yv: np.ndarray, qt: np.ndarray) -> np.ndarray:
    """Widen (or narrow) the 10-90% band by one offset so it covers 80% of the validation days."""
    s = np.maximum(qv[:, 0] - yv, yv - qv[:, 2])
    n = len(s)
    off = np.quantile(s, min(1.0, np.ceil((n + 1) * 0.8) / n))
    out = qt.copy()
    out[:, 0] = np.maximum(qt[:, 0] - off, 0)
    out[:, 2] = qt[:, 2] + off
    return out


def risk_aware(qv: np.ndarray, yv: np.ndarray, qt: np.ndarray) -> np.ndarray:
    """The TAU_RISK quantile of the truth given the median: median + the 10th percentile of the
    validation errors (the same rule as run_novel step 3, on days instead of hours)."""
    return np.maximum(qt[:, 1] + np.quantile(yv - qv[:, 1], TAU_RISK), 0)


def adapt(qv, yv, qt, yt, window=30, calib=90):
    """Use the actual generation of the last `window` days (known by forecast time, the day before).
    Each day's quantiles are scaled by actual/predicted over those days, which follows slow changes
    the weather cannot explain (new capacity not yet running, curtailment, outages). The 80% band is
    then re-calibrated on the last `calib` days, and the risk-aware value uses their errors too.
    Uses only days before the one being forecast."""
    q = np.vstack([qv, qt]); y = np.concatenate([yv, yt]); n0 = len(qv)
    scaled = np.full_like(q, np.nan)
    for i in range(window, len(q)):
        r = y[i - window:i].sum() / max(q[i - window:i, 1].sum(), 1e-9)
        scaled[i] = q[i] * np.clip(r, 0.5, 1.5)
    band, ra = qt.copy(), qt[:, 1].copy()
    for j, i in enumerate(range(n0, len(q))):
        lo = max(window, i - calib)
        s = np.maximum(scaled[lo:i, 0] - y[lo:i], y[lo:i] - scaled[lo:i, 2])
        off = np.quantile(s, min(1.0, np.ceil((len(s) + 1) * 0.8) / len(s)))
        band[j] = [max(scaled[i, 0] - off, 0), scaled[i, 1], scaled[i, 2] + off]
        ra[j] = max(scaled[i, 1] + np.quantile(y[lo:i] - scaled[lo:i, 1], TAU_RISK), 0)
    return band, ra


def cached(name, fn):
    f = OUT / "cache" / f"{name}.npz"
    if f.exists():
        z = np.load(f); return z["v"], z["t"]
    v, t = fn()
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, v=v, t=t)
    return v, t


def scores(y_mu, p_mu, lo=None, hi=None) -> dict:
    e = p_mu - y_mu
    r = {"MAE (MU/day)": np.mean(np.abs(e)), "RMSE (MU/day)": np.sqrt(np.mean(e ** 2)),
         "R2": 1 - np.sum(e ** 2) / np.sum((y_mu - y_mu.mean()) ** 2),
         "error % of mean": np.mean(np.abs(e)) / y_mu.mean() * 100, "bias (MU/day)": e.mean()}
    if lo is not None:
        r["80% band covers %"] = np.mean((y_mu >= lo) & (y_mu <= hi)) * 100
        r["band width (MU)"] = np.mean(hi - lo)
    return {k: round(float(v), 3) for k, v in r.items()}


def step2() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = pd.read_parquet(TABLE)
    d = d[~d.bad]
    tr, va, te = (d[d.role == r] for r in ("train", "val", "test"))
    report, acc, daily = [], {}, {}
    for kind in ("solar", "wind"):
        y, mw = f"{kind}_cf", f"{kind}_mw"
        cols = features(d, kind)
        to_mu = lambda cf, f=te: cf * f[mw].to_numpy() * 24 / 1000
        y_mu = te[f"{kind}_mu"].to_numpy()
        res, keep = {}, {"actual": y_mu}
        p = climatology(pd.concat([tr, va]), te, y)
        res["Same month last years (no weather)"] = scores(y_mu, to_mu(p))
        p = linear_physics(pd.concat([tr, va]), te, kind)
        res["Linear physics (2 weather inputs)"] = scores(y_mu, to_mu(p))
        for name, tag, fn in (("XGBoost quantile", "xgb", lambda: xgb_quantiles(tr, va, te, cols, y)),
                              ("Physics-guided quantile net (ours)", "pnet", lambda: physics_net(tr, va, te, cols, kind))):
            qv, qt = cached(f"{kind}_{tag}", fn)
            yv, yt = va[y].to_numpy(), te[y].to_numpy()
            versions = {"weather only": (conformal(qv, yv, qt), risk_aware(qv, yv, qt)),
                        "+ last 30 days' actuals": adapt(qv, yv, qt, yt)}
            for ver, (band, ra) in versions.items():
                key = f"{name}, {ver}"
                res[key] = scores(y_mu, to_mu(band[:, 1]), to_mu(band[:, 0]), to_mu(band[:, 2]))
                res[key]["risk-aware: days actual below it %"] = round(float(np.mean(y_mu < to_mu(ra)) * 100), 1)
                keep[key] = to_mu(band[:, 1]); keep[key + " lo"] = to_mu(band[:, 0]); keep[key + " hi"] = to_mu(band[:, 2])
                keep[key + " risk-aware"] = to_mu(ra)
        t = pd.DataFrame(res).T
        report.append(show(f"{kind.title()}: test 1 Jul 2024 - 20 Jun 2025 ({len(te)} days, mean {y_mu.mean():.1f} MU/day)", t))
        mt = pd.DataFrame(keep, index=te.index).resample("MS").sum()
        mon = {n: round(float(np.mean(np.abs(mt[n] - mt.actual) / mt.actual) * 100), 2)
               for n in res if n in mt}
        report.append(show(f"{kind.title()}: error in each month's total (mean %, test months)", pd.Series(mon)))
        acc[kind] = {"daily": res, "monthly_total_error_%": mon, "test_days": len(te), "mean_mu": round(float(y_mu.mean()), 2)}
        daily[kind] = pd.DataFrame(keep, index=te.index)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "iced_accuracy.json").write_text(json.dumps(acc, indent=2))
    (OUT / "step2_models_report.txt").write_text("".join(report))
    pd.concat(daily, axis=1).to_parquet(OUT / "test_predictions.parquet")

    best = "Physics-guided quantile net (ours), + last 30 days' actuals"
    fig, ax = plt.subplots(2, 1, figsize=(14, 7.5), sharex=True)
    for a, kind, col in ((ax[0], "solar", "#f47230"), (ax[1], "wind", "#2a9d5c")):
        k = daily[kind]
        a.fill_between(k.index, k[best + " lo"], k[best + " hi"], color=col, alpha=0.18, lw=0, label="80% range (calibrated)")
        a.plot(k.index, k.actual, color="#222831", lw=1.1, label="Actual (CEA, via ICED)")
        a.plot(k.index, k[best], color=col, lw=1.4, label="Predicted (median)")
        r2 = acc[kind]["daily"][best]["R2"]; er = acc[kind]["daily"][best]["error % of mean"]
        a.set_title(f"Karnataka {kind}: R2 {r2:.2f}, daily error {er:.1f}% of the mean", fontsize=11, loc="left")
        a.set_ylabel("MU per day")
        a.spines[["top", "right"]].set_visible(False)
        a.legend(loc="upper right", frameon=False, fontsize=9, ncol=3)
    fig.suptitle("Karnataka daily generation predicted from weather, test year Jul 2024 - Jun 2025 (never seen in training)")
    fig.tight_layout()
    fig.savefig(FIG / "step2_iced_test_year.png", dpi=130)
    plt.close(fig)


NEW_END = "2026-11-30"


def load_monthly_new() -> pd.DataFrame:
    """ICED's later download: Karnataka MONTHLY generation, Jun 2025 - Nov 2026 (no daily data after
    20 Jun 2025). Newest file wins."""
    f = sorted(DATA.glob("Electricity_Power_Generation_*.xlsx"))[-1]
    x = pd.read_excel(f)
    x = x[x["State"].notna()].set_index("Parameter").drop(columns="State").T
    x.index = pd.to_datetime(x.index)
    x = x.replace("-", np.nan).apply(pd.to_numeric, errors="coerce")
    return pd.DataFrame({"solar_mu": x.filter(like="Solar").iloc[:, 0], "wind_mu": x.filter(like="Wind").iloc[:, 0]})


def step3() -> None:
    """A fresh check on months no one has looked at: Jul 2025 - Nov 2026."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = pd.read_parquet(TABLE)
    d = d[~d.bad]
    w = load_weather()
    tr, va = d[d.index < "2025-01-01"], d[d.index >= "2025-01-01"]      # all known days; Jan-Jun 2025 for early stopping
    days = w.loc["2025-06-01":NEW_END]
    cap = d.iloc[-1][["solar_mw", "wind_mw"]]                           # capacity after Jun 2025 is not in the download
    act = load_monthly_new()
    months = act.loc["2025-07-01":NEW_END].index
    report, out, rows = [], {}, {}
    report.append(show("Fresh check setup", pd.Series({
        "trained on": f"{d.index.min().date()} - {d.index.max().date()} (all known days)",
        "predicted": f"every day 1 Jun 2025 - {NEW_END}, summed to months",
        "checked against": "ICED monthly generation (CEA), Jul 2025 - Nov 2026",
        "capacity used": f"June 2025 (solar {cap.solar_mw:.0f} MW, wind {cap.wind_mw:.0f} MW): later additions are not in the data"})))
    for kind in ("solar", "wind"):
        y = f"{kind}_cf"
        cols = features(d, kind)
        to_mu = lambda cf: cf * cap[f"{kind}_mw"] * 24 / 1000
        preds = {}
        for name, tag, fn in (("XGBoost quantile", "xgb", lambda: xgb_quantiles(tr, va, days, cols, y)),
                              ("Physics-guided quantile net (ours)", "pnet", lambda: physics_net(tr, va, days, cols, kind))):
            _, qt = cached(f"step3_{kind}_{tag}", fn)
            preds[name] = pd.Series(to_mu(qt[:, 1]), index=days.index).resample("MS").sum()
        a = act[f"{kind}_mu"]
        for name, p in preds.items():
            wo = p.reindex(months)
            # last month's actuals: scale by actual / predicted of the month before (known by then)
            ratio = (a / p).shift(1).reindex(months).clip(0.5, 1.5)
            corr = wo * ratio
            for ver, v in (("weather only", wo), ("+ last month's actual", corr)):
                key = f"{name}, {ver}"
                e = (v - a.reindex(months)) / a.reindex(months) * 100
                rows[(kind, key)] = {"mean error %": round(float(e.abs().mean()), 1), "bias %": round(float(e.mean()), 1),
                                     "months within 10%": f"{int((e.abs() <= 10).sum())} of {len(e)}",
                                     "R2 over months": round(float(1 - ((v - a.reindex(months)) ** 2).sum() / ((a.reindex(months) - a.reindex(months).mean()) ** 2).sum()), 2)}
                out[(kind, key)] = v
        out[(kind, "actual")] = a.reindex(months)
    t = pd.DataFrame(rows).T
    report.append(show("Fresh check: monthly totals, Jul 2025 - Nov 2026 (17 months)", t))
    m = pd.DataFrame(out).round(0)
    m.index = m.index.strftime("%b %Y")
    report.append(show("Monthly totals (MU)", m[[c for c in m.columns if "XGBoost" not in c[1]]]))
    (OUT / "step3_fresh_check_report.txt").write_text("".join(report))
    acc = json.loads((OUT / "iced_accuracy.json").read_text())
    acc["fresh_monthly_check"] = {f"{k[0]} | {k[1]}": v for k, v in rows.items()}
    (OUT / "iced_accuracy.json").write_text(json.dumps(acc, indent=2))

    best = "Physics-guided quantile net (ours)"
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.6))
    x = np.arange(len(months))
    for a_, kind, col in ((ax[0], "solar", "#f47230"), (ax[1], "wind", "#2a9d5c")):
        a_.bar(x - 0.27, out[(kind, "actual")], 0.26, color="#222831", label="Actual (ICED)")
        a_.bar(x, out[(kind, f"{best}, weather only")], 0.26, color=col, alpha=0.45, label="Predicted, weather only")
        a_.bar(x + 0.27, out[(kind, f"{best}, + last month's actual")], 0.26, color=col, label="Predicted, + last month's actual")
        r = rows[(kind, f"{best}, + last month's actual")]
        a_.set_title(f"Karnataka {kind}: mean monthly error {r['mean error %']}% (with last month's actual)", fontsize=11, loc="left")
        a_.set_xticks(x, [d_.strftime("%b\n%y") for d_ in months], fontsize=8)
        a_.set_ylabel("MU per month")
        a_.spines[["top", "right"]].set_visible(False)
        a_.legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Fresh check on new months (Jul 2025 - Nov 2026): daily predictions from weather, summed to months")
    fig.tight_layout()
    fig.savefig(FIG / "step3_iced_fresh_check.png", dpi=130)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--step", type=int, required=True)
    {1: step1, 2: step2, 3: step3}[p.parse_args().step]()


if __name__ == "__main__":
    main()

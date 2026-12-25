"""Novel model: physics-guided TimeXer for day-ahead solar generation. Run one step at a time:

    python run_novel.py --step 1    # physics-guided TimeXer vs plain TimeXer vs XGBoost (forecast quality)
    python run_novel.py --step 2    # decision-focused training, calibration, and scheduling with each model
    python run_novel.py --step 3    # scheduler-chosen percentile (newsvendor rule) as the point forecast
    python run_novel.py --step 4    # weather-only model for the web page's Predict tab (written into web/index.html)

Needs run_dsm.py steps 1-2 (features/dsm_hourly.parquet, features/dsm_forecasts.parquet).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from run_dsm import SYSTEM, add_calendar
from run_wind import RESULTS, ROOT, SEED, show
from src import dsm as D

OUT = RESULTS / "novel"
FIG = OUT / "figures"
LOOKBACK, HORIZON = 48, 24
SEEDS = (SEED, SEED + 1, SEED + 2)     # three training runs, averaged
STRIDE = 3                             # training windows start every 3 hours (light on memory and time)
EXO = ["om_ghi", "om_cloud", "om_temp", "clear_wm2", "csi_fc", "hsin", "hcos", "dsin", "dcos"]


def timeline() -> tuple[pd.DataFrame, float]:
    """Hourly data on a gap-free clock (missing hours are NaN), plus the physics clear-sky factor k.

    cap = k * clear-sky GHI / 1000 is the physics estimate of clear-sky output per kW of panels;
    k is the 95th percentile of measured output / clear-sky GHI in sunny training hours."""
    h = add_calendar(pd.read_parquet(ROOT / "features/dsm_hourly.parquet"))
    h["csi_fc"] = np.where(h["clear_wm2"] > 20, (h["om_ghi"] / h["clear_wm2"].clip(lower=1)).clip(0, 1.5), 0.0)
    sunny = (h["role"] == "train") & (h["clear_wm2"] > 300)
    k = float((h.loc[sunny, "pv_kwh_per_kw"] / (h.loc[sunny, "clear_wm2"] / 1000)).quantile(0.95))
    h["cap"] = k * h["clear_wm2"] / 1000
    full = pd.date_range(h.index.min(), h.index.max(), freq="h")
    return h.reindex(full), k


def samples(t: pd.DataFrame, exo_z: np.ndarray, role: str, every_hour: bool):
    """Forecast start positions whose 48 h history and 24 h target are all present and in `role`.
    Training uses every STRIDE-th hour as a start (more samples); validation and test start at midnight
    (the day-ahead schedule)."""
    from src import timexer as TX
    y = t["pv_kwh_per_kw"].to_numpy()
    ok = ~np.isnan(y) & ~np.isnan(exo_z).any(1)
    is_role = (t["role"] == role).to_numpy()
    mid = t.index.hour == 0
    starts = [i for i in range(LOOKBACK, len(t) - HORIZON + 1)
              if ((every_hour and i % STRIDE == 0) or mid[i]) and ok[i - LOOKBACK:i + HORIZON].all() and is_role[i:i + HORIZON].all()]
    starts = np.array(starts)
    return starts, TX.windows(y, exo_z, t["cap"].to_numpy(), starts, LOOKBACK, HORIZON)


def train(physics: bool, tr, va, seed: int, full=None, weights=None):
    """Early stopping on the validation days picks the number of epochs; then, like XGBoost in
    run_dsm step 2, a fresh model is trained for that many epochs on training + validation.
    weights = (training, validation) arrays of shape (samples, 24): the decision weight of each hour."""
    import tensorflow as tf
    from src import timexer as TX
    def make():
        tf.keras.utils.set_random_seed(seed)
        m = TX.build(LOOKBACK, HORIZON, len(EXO), physics=physics)
        m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=TX.pinball_loss)
        return m
    (E, X, C, Y), (Ev, Xv, Cv, Yv) = tr, va
    m = make()
    stop = tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)
    wtr, wva = weights if weights is not None else (None, None)
    val = ([Ev, Xv, Cv], Yv) if wva is None else ([Ev, Xv, Cv], Yv, wva)
    hist = m.fit([E, X, C], Y, sample_weight=wtr, validation_data=val, epochs=80, batch_size=64, verbose=0,
                 callbacks=[stop])
    if full is None:
        return m
    best = int(np.argmin(hist.history["val_loss"])) + 1
    tf.keras.backend.clear_session()
    m = make()
    m.fit(list(full[:3]), full[3], epochs=best, batch_size=64, verbose=0)
    return m


def cached_run(name: str, physics: bool, tr, va, te, seed: int, full) -> np.ndarray:
    """Train one run and keep its test predictions on disk, so an interrupted step 1 resumes."""
    import tensorflow as tf
    path = OUT / "cache" / f"{'physics' if physics else 'plain'}_{seed}.npy"
    if path.exists():
        return np.load(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    p = train(physics, tr, va, seed, full).predict(list(te[:3]), verbose=0)
    np.save(path, p)
    tf.keras.backend.clear_session()
    print(f"done: {name}, seed {seed}", flush=True)
    return p


def step1() -> None:
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    report = []
    t, k = timeline()
    fit = (t["role"] == "train").to_numpy()
    raw = t[EXO].to_numpy(float)
    mu, sd = np.nanmean(raw[fit], 0), np.nanstd(raw[fit], 0) + 1e-9
    exo_z = (raw - mu) / sd
    s_tr, tr = samples(t, exo_z, "train", every_hour=True)
    s_va, va = samples(t, exo_z, "validation", every_hour=False)
    s_te, te = samples(t, exo_z, "test", every_hour=False)
    _, va_all = samples(t, exo_z, "validation", every_hour=True)
    full = tuple(np.concatenate([a, b]) for a, b in zip(tr, va_all))
    report.append(show("Data", pd.Series({
        "physics clear-sky factor k (kWh per kW per kW/m2)": round(k, 3),
        "training windows (every 3 h)": len(s_tr), "validation days": len(s_va), "test days": len(s_te),
        "lookback / horizon (h)": f"{LOOKBACK} / {HORIZON}"})))

    preds = {}
    for name, physics in [("TimeXer (plain)", False), ("TimeXer (physics-guided)", True)]:
        preds[name] = np.sort(np.mean([cached_run(name, physics, tr, va, te, s, full) for s in SEEDS], axis=0), axis=-1)

    idx = pd.DatetimeIndex(np.concatenate([t.index[i:i + HORIZON] for i in s_te]))
    kw = SYSTEM["pv_kw"]
    y = te[3].reshape(-1) * kw
    f = pd.read_parquet(ROOT / "features/dsm_forecasts.parquet").reindex(idx)
    assert np.allclose(f["pv_actual"].to_numpy() * kw, y, atol=1e-6), "test hours do not line up with run_dsm"
    rows = {"XGBoost (current best)": f[[f"pv_XGBoost_q{q}" for q in (10, 50, 90)]].to_numpy() * kw,
            "Persistence": f[[f"pv_Persistence_q{q}" for q in (10, 50, 90)]].to_numpy() * kw}
    rows.update({n: p.reshape(-1, 3) * kw for n, p in preds.items()})
    day = t.loc[idx, "clear_wm2"].to_numpy() > 0
    tab = pd.DataFrame({n: D.interval_scores(y, q) for n, q in rows.items()}).T
    tab["MAE daylight"] = [float(np.mean(np.abs(q[day, 1] - y[day]))) for q in rows.values()]
    tab["night output (kWh)"] = [float(np.clip(q[~day, 1], 0, None).sum()) for q in rows.values()]
    tab = tab.sort_values("pinball")
    report.append(show(f"Day-ahead solar forecast, {len(s_te)} test days, {kw:g} kW array (kW)", tab.round(3)))

    out = pd.DataFrame(index=idx)
    out["pv_actual"] = y
    for n, q in rows.items():
        for j, qq in enumerate((10, 50, 90)):
            out[f"{n}_q{qq}"] = q[:, j]
    out.to_parquet(ROOT / "features/novel_forecasts.parquet")
    (OUT / "novel_accuracy.json").write_text(json.dumps({"k": k, "scores": tab.round(4).to_dict("index")}, indent=2))
    plot_week(out, list(rows))
    (OUT / "step1_timexer_report.txt").write_text("".join(report), encoding="utf-8")


def plot_week(out: pd.DataFrame, names: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    days = out.index.normalize().unique()
    wk = out[(out.index >= days[20]) & (out.index < days[27])]
    show_n = ["XGBoost (current best)", "TimeXer (physics-guided)"]
    fig, axes = plt.subplots(len(show_n), 1, figsize=(12, 6), sharex=True, sharey=True)
    for ax, n in zip(axes, show_n):
        x = np.arange(len(wk))
        ax.fill_between(x, wk[f"{n}_q10"], wk[f"{n}_q90"], color="#257de0", alpha=0.2, label="10-90% range")
        ax.plot(x, wk[f"{n}_q50"], color="#257de0", lw=1.5, label="forecast (median)")
        ax.plot(x, wk["pv_actual"], color="#222", lw=1, label="measured")
        ax.set_title(n, loc="left", fontsize=11); ax.set_ylabel("kW")
    axes[0].legend(loc="upper right", frameon=False, ncol=3, fontsize=9)
    axes[-1].set_xticks(np.arange(0, len(wk), 24), [d.strftime("%d %b") for d in wk.index.normalize().unique()])
    fig.suptitle("Day-ahead solar forecast, one test week (20 kW array)")
    fig.tight_layout()
    fig.savefig(FIG / "step1_timexer_week.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- step 2: decision-focused training
LEVELS2 = (0.8, 0.9)
VARIANTS = ["XGBoost", "XGBoost (decision-focused)", "TimeXer physics", "TimeXer physics (decision-focused)"]


def decision_weights(h: pd.DataFrame) -> pd.DataFrame:
    """How much one kWh of solar shortfall costs the scheduler at each hour of the day.

    On every TRAINING day: plan the day with the real solar and demand, then cut the solar of one
    hour by 30% and operate the plan. The extra cost (energy + peak charge + one rupee-weight per kWh
    above the planned peak) divided by the kWh removed is that hour's cost per kWh. Averaged over
    days and scaled to a mean of 1 over daylight hours, this is the decision weight."""
    from run_dsm import APPS, BATTERY, COST, price_curve
    tr = h[h["role"] == "train"]
    price, kw = price_curve(), SYSTEM["pv_kw"]
    cost, lost = np.zeros(24), np.zeros(24)
    for _, g in tr.groupby(tr.index.normalize()):
        pv, dem = g["pv_kwh_per_kw"].to_numpy() * kw, g["demand_kw"].to_numpy()
        p = D.plan_day(pv, dem, [1.0], price, APPS, BATTERY, COST)
        base = D.operate_day(pv, dem, p["x"], APPS, BATTERY, price, COST, p["soc"][0], p["peak_limit"])
        for t in np.flatnonzero(pv > 0.05 * kw):
            pv2 = pv.copy(); pv2[t] *= 0.7
            r = D.operate_day(pv2, dem, p["x"], APPS, BATTERY, price, COST, p["soc"][0], p["peak_limit"])
            cost[t] += r["cost"] - base["cost"] + COST["lambda_peak"] * r["violation_kwh"]
            lost[t] += 0.3 * pv[t]
    per_kwh = np.where(lost > 0, cost / np.maximum(lost, 1e-9), np.nan)
    day = ~np.isnan(per_kwh)
    w = np.ones(24)
    w[day] = np.clip(per_kwh[day] / np.nanmean(per_kwh[day]), 0.25, 4.0)
    w[day] /= w[day].mean()
    return pd.DataFrame({"cost_per_kwh_shortfall": per_kwh, "weight": w}, index=pd.Index(range(24), name="hour"))


def calibrate(f: pd.DataFrame, levels=LEVELS2) -> pd.DataFrame:
    """Rolling conformalised quantile regression for solar, as in run_dsm step 4: each test day uses
    the previous WINDOW_DAYS days (validation days first), errors divided by clear-sky sunlight."""
    from run_dsm import WINDOW_DAYS
    f = f.copy()
    f["norm"] = (f["clear_wm2"] / 1000).clip(lower=0.05)
    f["lit"] = f["clear_wm2"] > 0
    f["score"] = D.conformity_scores(f["y"], f["q10"], f["q90"], f["norm"])
    days = f.index.normalize()
    for d in np.sort(days[f["role"] == "test"].unique()):
        past = f[(days < d)]
        keep = np.sort(past.index.normalize().unique())[-WINDOW_DAYS:]
        sc = past.loc[past.index.normalize().isin(keep) & past["lit"], "score"].to_numpy()
        today = days == d
        for lev in levels:
            off = D.conformal_offset(sc, lev)
            lo = np.minimum(f.loc[today, "q10"] - off * f.loc[today, "norm"], f.loc[today, "q50"])
            hi = np.maximum(f.loc[today, "q90"] + off * f.loc[today, "norm"], f.loc[today, "q50"])
            f.loc[today, f"lo_{lev}"] = lo.clip(lower=0) * f.loc[today, "lit"]
            f.loc[today, f"hi_{lev}"] = hi.clip(lower=0) * f.loc[today, "lit"]
    return f[f["role"] == "test"]


def step2_forecasts(h, t, w) -> pd.DataFrame:
    """Train-only forecasts (validation and test days are out of sample) for the four variants,
    on the days where TimeXer has its 48 h history. Cached per run."""
    import tensorflow as tf
    import xgboost as xgb
    from run_dsm import PV_X, fit_xgb
    fit = (t["role"] == "train").to_numpy()
    raw = t[EXO].to_numpy(float)
    mu, sd = np.nanmean(raw[fit], 0), np.nanstd(raw[fit], 0) + 1e-9
    exo_z = (raw - mu) / sd
    s_tr, tr = samples(t, exo_z, "train", every_hour=True)
    s_va, va = samples(t, exo_z, "validation", every_hour=False)
    s_te, te = samples(t, exo_z, "test", every_hour=False)
    hours = lambda st: np.stack([t.index[i:i + HORIZON].hour for i in st])
    wtr, wva = w[hours(s_tr)], w[hours(s_va)]
    starts = np.concatenate([s_va, s_te])
    idx = pd.DatetimeIndex(np.concatenate([t.index[i:i + HORIZON] for i in starts]))
    out = pd.DataFrame(index=idx)
    out["y"] = h.loc[idx, "pv_kwh_per_kw"].to_numpy()
    out["clear_wm2"], out["role"] = h.loc[idx, "clear_wm2"].to_numpy(), h.loc[idx, "role"].to_numpy()
    lit = (out["clear_wm2"] > 0).to_numpy()[:, None]

    params = fit_xgb(h, "pv", h["role"] == "train", h["role"] == "validation")[1]
    trn = h[h["role"] == "train"]
    for name, sw in [("XGBoost", None), ("XGBoost (decision-focused)", w[trn.index.hour])]:
        m = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=np.array(D.QUANTILES), learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=4, **params)
        m.fit(trn[PV_X], trn["pv_kwh_per_kw"], sample_weight=sw)
        q = np.clip(D.sort_quantiles(m.predict(h.loc[idx, PV_X])), 0, None) * lit
        out[[f"{name}|q10", f"{name}|q50", f"{name}|q90"]] = q

    X_all = [np.concatenate([a, b]) for a, b in zip(va[:3], te[:3])]
    for name, wts in [("TimeXer physics", None), ("TimeXer physics (decision-focused)", (wtr, wva))]:
        runs = []
        for seed in SEEDS:
            path = OUT / "cache" / f"step2_{'df' if wts else 'plain'}_{seed}.npy"
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, train(True, tr, va, seed, weights=wts).predict(X_all, verbose=0))
                tf.keras.backend.clear_session()
                print(f"done: {name}, seed {seed}", flush=True)
            runs.append(np.load(path))
        out[[f"{name}|q10", f"{name}|q50", f"{name}|q90"]] = np.sort(np.mean(runs, 0), -1).reshape(-1, 3)
    return out


def step2() -> None:
    from run_dsm import (APPS, BATTERY, COST, DEMAND, SCENARIO_WEIGHTS, calibrated_forecasts, demand_shape,
                         price_curve)
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    report = []
    h = add_calendar(pd.read_parquet(ROOT / "features/dsm_hourly.parquet"))
    t, _ = timeline()
    wpath = OUT / "decision_weights.csv"
    if not wpath.exists():
        decision_weights(h).to_csv(wpath)
    wt = pd.read_csv(wpath, index_col=0)
    w = wt["weight"].to_numpy()
    report.append(show("Decision weights from the scheduler (training days): cost of 1 kWh solar shortfall by hour",
                       wt[wt["cost_per_kwh_shortfall"].notna()].round(2)))

    fpath = ROOT / "features/novel_step2_forecasts.parquet"
    if not fpath.exists():
        step2_forecasts(h, t, w).to_parquet(fpath)
    fc = pd.read_parquet(fpath)

    kw = SYSTEM["pv_kw"]
    cal, acc = {}, []
    for v in VARIANTS:
        f = fc[["y", "clear_wm2", "role"]].join(fc[[f"{v}|q10", f"{v}|q50", f"{v}|q90"]].set_axis(["q10", "q50", "q90"], axis=1))
        cal[v] = c = calibrate(f)
        lit = c["clear_wm2"] > 0
        q = c[["q10", "q50", "q90"]].to_numpy()
        sc = D.interval_scores(c["y"] * kw, q * kw)
        wh = w[c.index.hour]
        acc.append({"model": v, "MAE (kW)": sc["MAE"], "RMSE (kW)": sc["RMSE"], "pinball": sc["pinball"],
                    "decision-weighted MAE (kW)": float(np.average(np.abs(q[:, 1] - c["y"]) * kw, weights=wh)),
                    **{f"coverage at {int(l * 100)}% (daylight)": 100 * float(((c["y"] >= c[f"lo_{l}"]) & (c["y"] <= c[f"hi_{l}"]))[lit].mean())
                       for l in LEVELS2},
                    **{f"width at {int(l * 100)}% (kW)": kw * float((c[f"hi_{l}"] - c[f"lo_{l}"])[lit].mean()) for l in LEVELS2}})
    acc = pd.DataFrame(acc).set_index("model")
    test_days = np.sort(cal[VARIANTS[0]].index.normalize().unique())
    report.append(show(f"Forecast quality on {len(test_days)} test days (models trained on training days only)", acc.round(3)))

    dem = calibrated_forecasts(h)[0]
    price, shape = price_curve(), demand_shape()
    rpath = OUT / "cache" / "step2_schedules.parquet"
    rows = []
    done = pd.read_parquet(rpath) if rpath.exists() else pd.DataFrame(columns=["day"])
    for d in test_days:
        have = set(zip(done.loc[done["day"] == d, "model"], done.loc[done["day"] == d, "point"])) if len(done) else set()
        todo = {k: p for k, p in point.items() if k not in have}
        if not todo:
            continue
        g_d = dem[dem.index.normalize() == d]
        pv_act = g_d["pv_actual"].to_numpy() * kw
        dem_act = g_d["demand_actual"].to_numpy()
        drop = pv_act.copy(); drop[11:14] *= 0.3
        cases = {"Normal": (pv_act, dem_act),
                 "Heat event (+5 deg C, not forecast)": (pv_act * (1 - 0.0041 * 5),
                                                         D.build_demand(shape, g_d.index, g_d["temp_c"] + 5.0, DEMAND).to_numpy()),
                 "Sudden PV drop (70% for 11-14 h)": (drop, dem_act)}
        plans = {("No DSM", "-"): (D.no_dsm_schedule(APPS), None, None)}
        for v in VARIANTS:
            g = cal[v][cal[v].index.normalize() == d]
            det = D.plan_day(np.clip(g["q50"].to_numpy() * kw, 0, kw), g_d["demand_q50"].to_numpy(), [1.0], price, APPS, BATTERY, COST)
            plans[(v, "Deterministic")] = (det["x"], det["soc"][0], det["peak_limit"])
            for l in LEVELS2:
                pv_s = np.clip(np.stack([g[f"lo_{l}"], g["q50"], g[f"hi_{l}"]]).astype(float) * kw, 0, kw)
                dem_s = np.stack([g_d[f"demand_hi_{l}"], g_d["demand_q50"], g_d[f"demand_lo_{l}"]]).astype(float)
                p = D.plan_day(pv_s, dem_s, SCENARIO_WEIGHTS, price, APPS, BATTERY, COST)
                plans[(v, f"Calibrated {int(l * 100)}%")] = (p["x"], p["soc"][1], p["peak_limit"])
        for case, (pa, da) in cases.items():
            for (v, plan), (x, soc, lim) in plans.items():
                r = D.operate_day(pa, da, x, APPS, BATTERY, price, COST, soc, lim)
                rows.append({"day": d, "case": case, "model": v, "plan": plan,
                             **{k: val for k, val in r.items() if not isinstance(val, np.ndarray)}})
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True) if rows else done
        rows = []
        done.to_parquet(rpath)
    r = done
    summ = []
    for case in r["case"].unique():
        g = r[r["case"] == case]
        base = g[g["model"] == "No DSM"]
        for (v, plan), s in g[g["model"] != "No DSM"].groupby(["model", "plan"], sort=False):
            summ.append({"case": case, "model": v, "plan": plan,
                         "cost saving %": 100 * (1 - s["cost"].sum() / base["cost"].sum()),
                         "peak reduction %": 100 * (1 - s["peak_kw"].mean() / base["peak_kw"].mean()),
                         "days over planned peak %": 100 * (s["violation_hours"] > 0).mean(),
                         "kWh over peak per day": s["violation_kwh"].mean()})
    summ = pd.DataFrame(summ)
    report.append(show("Scheduling on the test days, by forecast model and plan",
                       summ.set_index(["case", "plan", "model"]).sort_index().round(2)))
    (OUT / "step2_decision_report.txt").write_text("".join(report), encoding="utf-8")
    (OUT / "novel_decision.json").write_text(json.dumps({
        "weights": wt.round(4).reset_index().to_dict("records"),
        "accuracy": acc.round(4).reset_index().to_dict("records"),
        "scheduling": summ.round(4).to_dict("records")}, indent=1, default=str))


# ---------------------------------------------------------------- step 3: scheduler-chosen percentile
KAPPAS = {"money only (kappa 0)": 0.0, "violations cost 12 per kWh (kappa 12)": 12.0}


def decision_tau(h: pd.DataFrame) -> pd.DataFrame:
    """For each hour, the percentile the forecast should aim at: tau = c_under / (c_under + c_over)
    (the newsvendor rule). On every training day the plan is made with solar 30% too HIGH (or too LOW)
    for a 3-hour block centred on that hour and then operated with the real solar; the extra cost per
    kWh of error is c_over (or c_under). kappa adds a penalty per kWh above the planned peak.
    Tau is clipped to [0.1, 0.9] and smoothed over neighbouring hours."""
    from run_dsm import APPS, BATTERY, COST, price_curve
    tr = h[h["role"] == "train"]
    price, kw = price_curve(), SYSTEM["pv_kw"]
    c = {(k, s): np.zeros(24) for k in KAPPAS.values() for s in (1, -1)}
    err = np.zeros(24)
    cache = OUT / "cache" / "tau_days.parquet"
    rows = pd.read_parquet(cache) if cache.exists() else pd.DataFrame(columns=["day"])
    for d, g in tr.groupby(tr.index.normalize()):
        if (rows["day"] == d).any():
            continue
        pv, dem = g["pv_kwh_per_kw"].to_numpy() * kw, g["demand_kw"].to_numpy()
        p0 = D.plan_day(pv, dem, [1.0], price, APPS, BATTERY, COST)
        base = D.operate_day(pv, dem, p0["x"], APPS, BATTERY, price, COST, p0["soc"][0], p0["peak_limit"])
        new_rows = []
        for t in np.flatnonzero(pv > 0.05 * kw):
            blk = slice(max(t - 1, 0), t + 2)
            row = {"day": d, "hour": int(t), "err_kwh": 0.3 * pv[blk].sum()}
            try:
                for sgn in (1, -1):
                    pf = pv.copy(); pf[blk] *= 1 + 0.3 * sgn
                    p = D.plan_day(np.clip(pf, 0, kw), dem, [1.0], price, APPS, BATTERY, COST)
                    r = D.operate_day(pv, dem, p["x"], APPS, BATTERY, price, COST, p["soc"][0], p["peak_limit"])
                    row[f"cost_{sgn}"] = r["cost"] - base["cost"]
                    row[f"viol_{sgn}"] = r["violation_kwh"]
            except RuntimeError:          # a plan that hit the solver time limit: leave this hour out
                continue
            new_rows.append(row)
        rows = pd.concat([rows, pd.DataFrame(new_rows or [{"day": d, "hour": -1}])], ignore_index=True)
        rows.to_parquet(cache)
    ok = rows[rows["hour"] >= 0]
    for t, g in ok.groupby("hour"):
        err[int(t)] = g["err_kwh"].sum()
        for k in KAPPAS.values():
            for sgn in (1, -1):
                c[(k, sgn)][int(t)] = (g[f"cost_{sgn}"] + k * g[f"viol_{sgn}"]).sum()
    out = pd.DataFrame(index=pd.Index(range(24), name="hour"))
    day = err > 0
    for name, k in KAPPAS.items():
        over = np.clip(c[(k, 1)] / np.maximum(err, 1e-9), 1e-6, None)
        under = np.clip(c[(k, -1)] / np.maximum(err, 1e-9), 1e-6, None)
        tau = np.where(day, np.clip(under / (under + over), 0.1, 0.9), 0.5)
        sm = pd.Series(tau).where(day).rolling(3, center=True, min_periods=1).mean().fillna(0.5).to_numpy()
        out[f"over cost/kWh, {name}"] = np.where(day, over, np.nan)
        out[f"under cost/kWh, {name}"] = np.where(day, under, np.nan)
        out[f"tau, {name}"] = np.where(day, sm, np.nan)
    return out


RISK = {"Normal": 0.8, "Heat event": 0.1, "Sudden PV drop": 0.1}   # ASSUMED chances of each kind of day
RISK_KAPPAS = {"risk-aware (kappa 0)": 0.0, "risk-aware (kappa 12)": 12.0}


def stressed(pv, dem, g, shape):
    """The day as it really happens under each kind of surprise the forecast does not see."""
    from run_dsm import DEMAND
    drop = pv.copy(); drop[11:14] *= 0.3
    heat = D.build_demand(shape, g.index, g["temp_c"] + 5.0, DEMAND).to_numpy()
    return {"Normal": (pv, dem), "Heat event": (pv * (1 - 0.0041 * 5), heat), "Sudden PV drop": (drop, dem)}


def decision_tau_risk(h: pd.DataFrame) -> pd.DataFrame:
    """As decision_tau, but each plan is operated on the day as it really happens under every kind
    of surprise in RISK (normal, unforecast heat, sudden PV drop), and the costs are averaged with
    the RISK chances. So the cost of over-forecasting now includes the peak violations it causes."""
    from run_dsm import APPS, BATTERY, COST, demand_shape, price_curve
    tr = h[h["role"] == "train"]
    price, kw, shape = price_curve(), SYSTEM["pv_kw"], demand_shape()
    cache = OUT / "cache" / "tau_risk_days.parquet"
    rows = pd.read_parquet(cache) if cache.exists() else pd.DataFrame(columns=["day"])
    for d, g in tr.groupby(tr.index.normalize()):
        if (rows["day"] == d).any():
            continue
        pv, dem = g["pv_kwh_per_kw"].to_numpy() * kw, g["demand_kw"].to_numpy()
        real = stressed(pv, dem, g, shape)
        p0 = D.plan_day(pv, dem, [1.0], price, APPS, BATTERY, COST)
        base = {c: D.operate_day(a, b, p0["x"], APPS, BATTERY, price, COST, p0["soc"][0], p0["peak_limit"])
                for c, (a, b) in real.items()}
        new_rows = []
        for t in np.flatnonzero(pv > 0.05 * kw):
            blk = slice(max(t - 1, 0), t + 2)
            row = {"day": d, "hour": int(t), "err_kwh": 0.3 * pv[blk].sum()}
            try:
                for sgn in (1, -1):
                    pf = pv.copy(); pf[blk] *= 1 + 0.3 * sgn
                    p = D.plan_day(np.clip(pf, 0, kw), dem, [1.0], price, APPS, BATTERY, COST)
                    for c, (a, b) in real.items():
                        r = D.operate_day(a, b, p["x"], APPS, BATTERY, price, COST, p["soc"][0], p["peak_limit"])
                        row[f"cost_{sgn}_{c}"] = r["cost"] - base[c]["cost"]
                        row[f"viol_{sgn}_{c}"] = r["violation_kwh"] - base[c]["violation_kwh"]
            except RuntimeError:          # a plan that hit the solver time limit: leave this hour out
                continue
            new_rows.append(row)
        rows = pd.concat([rows, pd.DataFrame(new_rows or [{"day": d, "hour": -1}])], ignore_index=True)
        rows.to_parquet(cache)
    ok = rows[rows["hour"] >= 0]
    out = pd.DataFrame(index=pd.Index(range(24), name="hour"))
    err = ok.groupby("hour")["err_kwh"].sum().reindex(range(24), fill_value=0).to_numpy()
    day = err > 0
    for name, k in RISK_KAPPAS.items():
        cst = {}
        for sgn in (1, -1):
            tot = sum(w * (ok[f"cost_{sgn}_{c}"] + k * ok[f"viol_{sgn}_{c}"]) for c, w in RISK.items())
            cst[sgn] = tot.groupby(ok["hour"]).sum().reindex(range(24), fill_value=0).to_numpy()
        over = np.clip(cst[1] / np.maximum(err, 1e-9), 1e-6, None)
        under = np.clip(cst[-1] / np.maximum(err, 1e-9), 1e-6, None)
        tau = np.where(day, np.clip(under / (under + over), 0.1, 0.9), 0.5)
        sm = pd.Series(tau).where(day).rolling(3, center=True, min_periods=1).mean().fillna(0.5).to_numpy()
        out[f"over cost/kWh, {name}"] = np.where(day, over, np.nan)
        out[f"under cost/kWh, {name}"] = np.where(day, under, np.nan)
        out[f"tau, {name}"] = np.where(day, sm, np.nan)
    return out


def decision_quantile(c: pd.DataFrame, fc: pd.DataFrame, v: str, tau: np.ndarray) -> pd.Series:
    """Calibrated forecast of the tau(hour) percentile: the model's median plus the tau(hour)
    quantile of its recent errors (rolling WINDOW_DAYS, daylight, divided by clear-sky sunlight)."""
    from run_dsm import WINDOW_DAYS
    f = fc[["y", "clear_wm2", "role"]].copy()
    f["q50"] = fc[f"{v}|q50"]
    f["norm"] = (f["clear_wm2"] / 1000).clip(lower=0.05)
    f["r"] = (f["y"] - f["q50"]) / f["norm"]
    lit = f["clear_wm2"] > 0
    days = f.index.normalize()
    out = pd.Series(0.0, index=c.index)
    for d in np.sort(c.index.normalize().unique()):
        keep = np.sort(days[days < d].unique())[-WINDOW_DAYS:]
        r = f.loc[days.isin(keep) & lit, "r"].to_numpy()
        today = c.index.normalize() == d
        g = f.loc[c.index[today]]
        off = np.quantile(r, tau[g.index.hour])
        out[today] = np.clip(g["q50"] + off * g["norm"], 0, None) * (g["clear_wm2"] > 0)
    return out


def step3() -> None:
    from run_dsm import (APPS, BATTERY, COST, DEMAND, SCENARIO_WEIGHTS, calibrated_forecasts, demand_shape,
                         price_curve)
    pd.set_option("display.width", 250)
    report = []
    h = add_calendar(pd.read_parquet(ROOT / "features/dsm_hourly.parquet"))
    tpath = OUT / "decision_tau.csv"
    if not tpath.exists():
        decision_tau(h).to_csv(tpath)
    tt = pd.read_csv(tpath, index_col=0)
    rpath_tau = OUT / "decision_tau_risk.csv"
    if not rpath_tau.exists():
        decision_tau_risk(h).to_csv(rpath_tau)
    tr_ = pd.read_csv(rpath_tau, index_col=0)
    report.append(show("Scheduler-chosen percentile by hour, normal training days: tau = c_under / (c_under + c_over)",
                       tt.dropna().round(3)))
    report.append(show(f"Scheduler-chosen percentile by hour, risk-aware (chances {RISK})", tr_.dropna().round(3)))
    tt = tt.join(tr_)
    points = ["money only (kappa 0)", *RISK_KAPPAS]
    fc = pd.read_parquet(ROOT / "features/novel_step2_forecasts.parquet")
    kw = SYSTEM["pv_kw"]
    models = ["XGBoost", "TimeXer physics"]
    cal = {v: calibrate(fc[["y", "clear_wm2", "role"]].join(
        fc[[f"{v}|q10", f"{v}|q50", f"{v}|q90"]].set_axis(["q10", "q50", "q90"], axis=1)), levels=(0.8,)) for v in models}
    point = {}
    for v in models:
        point[(v, "median")] = cal[v]["q50"]
        for name in points:
            point[(v, name)] = decision_quantile(cal[v], fc, v, tt[f"tau, {name}"].fillna(0.5).to_numpy())
    test_days = np.sort(cal[models[0]].index.normalize().unique())
    y = cal[models[0]]["y"]
    lit = cal[models[0]]["clear_wm2"] > 0
    acc = pd.DataFrame([{"model": v, "point forecast": n, "bias (kW)": kw * float((p - y)[lit].mean()),
                         "MAE (kW)": kw * float((p - y).abs().mean()),
                         "share of hours over-predicted %": 100 * float((p > y)[lit].mean())}
                        for (v, n), p in point.items()]).set_index(["model", "point forecast"])
    report.append(show(f"Point forecasts on {len(test_days)} test days", acc.round(3)))

    dem = calibrated_forecasts(h)[0]
    price, shape = price_curve(), demand_shape()
    rpath = OUT / "cache" / "step3_schedules.parquet"
    done = pd.read_parquet(rpath) if rpath.exists() else pd.DataFrame(columns=["day"])
    for d in test_days:
        have = set(zip(done.loc[done["day"] == d, "model"], done.loc[done["day"] == d, "point"])) if len(done) else set()
        todo = {k: p for k, p in point.items() if k not in have}
        if not todo:
            continue
        g_d = dem[dem.index.normalize() == d]
        pv_act, dem_act = g_d["pv_actual"].to_numpy() * kw, g_d["demand_actual"].to_numpy()
        drop = pv_act.copy(); drop[11:14] *= 0.3
        cases = {"Normal": (pv_act, dem_act),
                 "Heat event (+5 deg C, not forecast)": (pv_act * (1 - 0.0041 * 5),
                                                         D.build_demand(shape, g_d.index, g_d["temp_c"] + 5.0, DEMAND).to_numpy()),
                 "Sudden PV drop (70% for 11-14 h)": (drop, dem_act)}
        plans = {} if ("No DSM", "-") in have else {("No DSM", "-", "-"): (D.no_dsm_schedule(APPS), None, None)}
        for (v, n), p in todo.items():
            g = cal[v][cal[v].index.normalize() == d]
            mid = np.clip(p[g.index].to_numpy() * kw, 0, kw)
            det = D.plan_day(mid, g_d["demand_q50"].to_numpy(), [1.0], price, APPS, BATTERY, COST)
            plans[(v, n, "Deterministic")] = (det["x"], det["soc"][0], det["peak_limit"])
            pv_s = np.clip(np.stack([np.minimum(g["lo_0.8"] * kw, mid), mid, np.maximum(g["hi_0.8"] * kw, mid)]).astype(float), 0, kw)
            dem_s = np.stack([g_d["demand_hi_0.8"], g_d["demand_q50"], g_d["demand_lo_0.8"]]).astype(float)
            st = D.plan_day(pv_s, dem_s, SCENARIO_WEIGHTS, price, APPS, BATTERY, COST)
            plans[(v, n, "Calibrated 80%")] = (st["x"], st["soc"][1], st["peak_limit"])
        rows = []
        for case, (pa, da) in cases.items():
            for (v, n, plan), (x, soc, lim) in plans.items():
                r = D.operate_day(pa, da, x, APPS, BATTERY, price, COST, soc, lim)
                rows.append({"day": d, "case": case, "model": v, "point": n, "plan": plan,
                             **{k: val for k, val in r.items() if not isinstance(val, np.ndarray)}})
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        done.to_parquet(rpath)
    r = done[done["point"].isin(["-", "median", *points])]
    summ = []
    for case in r["case"].unique():
        g = r[r["case"] == case]
        base = g[g["model"] == "No DSM"]
        for (v, n, plan), s in g[g["model"] != "No DSM"].groupby(["model", "point", "plan"], sort=False):
            summ.append({"case": case, "plan": plan, "model": v, "point forecast": n,
                         "cost saving %": 100 * (1 - s["cost"].sum() / base["cost"].sum()),
                         "peak reduction %": 100 * (1 - s["peak_kw"].mean() / base["peak_kw"].mean()),
                         "days over planned peak %": 100 * (s["violation_hours"] > 0).mean(),
                         "kWh over peak per day": s["violation_kwh"].mean()})
    summ = pd.DataFrame(summ)
    report.append(show("Scheduling on the test days with each point forecast",
                       summ.set_index(["case", "plan", "model", "point forecast"]).sort_index().round(2)))
    (OUT / "step3_decision_quantile_report.txt").write_text("".join(report), encoding="utf-8")
    (OUT / "novel_decision_quantile.json").write_text(json.dumps({
        "tau": tt.round(4).reset_index().to_dict("records"), "point_accuracy": acc.round(4).reset_index().to_dict("records"),
        "scheduling": summ.round(4).to_dict("records")}, indent=1, default=str))
    plot_step3()


# ---------------------------------------------------------------- step 4: model for the web page's Predict tab
WEB_VARIANTS = {"irradiance + cloud": ("ghi", "cloud"), "irradiance": ("ghi",), "cloud": ("cloud",)}


def clear_sky_hourly(index: pd.DatetimeIndex, lat: float, lon: float, tz: float) -> np.ndarray:
    """Haurwitz clear-sky GHI (W/m2), averaged over four points inside each hour that starts at index.
    The same formula runs in the web page (NOAA solar position), so the two always agree."""
    doy = index.dayofyear.to_numpy()[:, None]
    hr = index.hour.to_numpy()[:, None] + np.array([0.125, 0.375, 0.625, 0.875])[None, :]
    g = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
           - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    ha = np.deg2rad((hr * 60 + eqt + 4 * lon - 60 * tz) / 4 - 180)
    phi = np.deg2rad(lat)
    cz = np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.cos(ha)
    ghi = np.where(cz > 0.01, 1098 * cz * np.exp(-0.057 / np.maximum(cz, 0.01)), 0.0)
    return ghi.mean(1)


def web_features(ghi, cloud, temp, clear, index, variant) -> np.ndarray:
    """Per-hour inputs, in the order the web page builds them."""
    cols = []
    if "ghi" in WEB_VARIANTS[variant]:
        cols += [np.where(clear > 20, np.clip(ghi / np.maximum(clear, 1), 0, 1.5), 0.0), ghi / 1000]
    if "cloud" in WEB_VARIANTS[variant]:
        cols += [cloud / 100]
    hr, doy = index.hour.to_numpy() + 0.5, index.dayofyear.to_numpy()
    cols += [(temp - 25) / 10, clear / 1000, np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24),
             np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)]
    return np.column_stack(cols).astype("float32")


def step4() -> None:
    """Weather-only physics-guided quantile network for the Predict tab, exported into web/index.html.

    Inputs per hour: forecast or measured irradiance and/or cloud cover, temperature, clear-sky
    sunlight and the calendar. Output: P10/P50/P90 as a clear-sky fraction x the clear-sky estimate,
    like the physics-guided TimeXer (which needs past generation, so it cannot run on a weather file
    alone). Trained on training + validation days; the test days give the reported accuracy and the
    calibration: the 80% conformal offset and the risk-aware percentile offsets (step 3)."""
    import tensorflow as tf
    from run_wind import CONFIG
    from src import timexer as TX
    pd.set_option("display.width", 250)
    h = pd.read_parquet(ROOT / "features/dsm_hourly.parquet")
    lat, lon, tz = CONFIG["site"]["lat"], CONFIG["site"]["lon"], 5.5
    clear = clear_sky_hourly(h.index, lat, lon, tz)
    fitm = (h["role"] != "test").to_numpy()
    sunny = fitm & (clear > 300)
    k = float(np.quantile(h["pv_kwh_per_kw"].to_numpy()[sunny] / (clear[sunny] / 1000), 0.95))
    cap = (k * clear / 1000).astype("float32")
    y = h["pv_kwh_per_kw"].to_numpy().astype("float32")
    tau = pd.read_csv(OUT / "decision_tau_risk.csv", index_col=0)["tau, risk-aware (kappa 0)"].fillna(0.5).to_numpy()
    norm = np.maximum(clear / 1000, 0.05)
    lit = clear > 0
    test = ~fitm
    rows, export = [], {"k": k, "site": {"lat": lat, "lon": lon, "tz": tz}, "variants": {}}
    for name in WEB_VARIANTS:
        X = web_features(h["om_ghi"].to_numpy(), h["om_cloud"].to_numpy(), h["om_temp"].to_numpy(), clear, h.index, name)
        mu, sd = X[fitm].mean(0), X[fitm].std(0) + 1e-6
        Z = (X - mu) / sd
        tf.keras.utils.set_random_seed(SEED)
        inp, c_in = tf.keras.Input((X.shape[1],)), tf.keras.Input((1,))
        z = tf.keras.layers.Dense(32, activation="gelu")(inp)
        z = tf.keras.layers.Dense(32, activation="gelu")(z)
        z = tf.keras.layers.Reshape((1, 3))(tf.keras.layers.Dense(3)(z))   # one "hour" per sample
        out = TX.PhysicsQuantiles()(z, c_in)                                  # (B, 1, 3)
        m = tf.keras.Model([inp, c_in], out)
        m.compile(optimizer=tf.keras.optimizers.Adam(3e-3), loss=TX.pinball_loss)
        m.fit([Z[fitm], cap[fitm, None]], y[fitm, None], epochs=60, batch_size=128, verbose=0)
        q = m.predict([Z, cap[:, None]], verbose=0)[:, 0, :]
        sc = D.interval_scores(y[test] * SYSTEM["pv_kw"], q[test] * SYSTEM["pv_kw"])
        score = D.conformity_scores(y[test & lit], q[test & lit, 0], q[test & lit, 2], norm[test & lit])
        off80 = float(D.conformal_offset(score, 0.8))
        r = (y[test & lit] - q[test & lit, 1]) / norm[test & lit]
        risk_off = [float(np.quantile(r, t)) for t in tau]
        lo = np.minimum(q[:, 0] - off80 * norm, q[:, 1]).clip(0) * lit
        hi = np.maximum(q[:, 2] + off80 * norm, q[:, 1]) * lit
        rows.append({"inputs": name, "MAE (kW)": sc["MAE"], "RMSE (kW)": sc["RMSE"], "pinball": sc["pinball"],
                     "raw 10-90% coverage (daylight) %": 100 * float(((y >= q[:, 0]) & (y <= q[:, 2]))[test & lit].mean()),
                     "calibrated 80% coverage (daylight) %": 100 * float(((y >= lo) & (y <= hi))[test & lit].mean())})
        W = [np.round(w.astype(float), 5).tolist() for w in m.get_weights()]
        export["variants"][name] = {"mu": mu.tolist(), "sd": sd.tolist(), "W": W, "off80": off80,
                                    "risk_off": risk_off, "mae_kw_20": sc["MAE"]}
        tf.keras.backend.clear_session()
    acc = pd.DataFrame(rows).set_index("inputs")
    report = [show(f"Predict-tab model on {int(test.sum() / 24)} test days (20 kW array). Clear-sky factor k = {k:.3f}", acc.round(3))]
    export["tau"] = tau.tolist()
    sample = h.loc[h["role"] == "test"].iloc[24 * 20:24 * 27]
    wf = pd.read_parquet(ROOT / "features/wind_features.parquet")["wind_speed"]
    wind_h = wf.groupby((wf.index - pd.Timedelta(minutes=1)).floor("h")).mean()
    lines = ["time,shortwave_radiation_wm2,cloud_cover_pct,temperature_c,wind_speed_ms"]
    for ts, rr in sample.iterrows():
        ws = wind_h.get(ts, np.nan)
        lines.append(f"{ts:%Y-%m-%d %H:%M},{rr['om_ghi']:.0f},{rr['om_cloud']:.0f},{rr['om_temp']:.1f},"
                     + ("" if pd.isna(ws) else f"{ws:.2f}"))
    export["sample"] = "\n".join(lines)
    export["sample_actual_kw_per_kw"] = sample["pv_kwh_per_kw"].round(4).tolist()
    blob = json.dumps(export, separators=(",", ":"))
    page = (ROOT / "web/index.html").read_text(encoding="utf-8")
    tag_a, tag_b = '<script id="pmodel" type="application/json">', "</script>"
    if tag_a in page:
        i = page.index(tag_a); j = page.index(tag_b, i)
        page = page[:i] + tag_a + blob + page[j:]
    else:
        page = page.replace('<script id="data" type="application/json">', tag_a + blob + tag_b + "\n" +
                            '<script id="data" type="application/json">', 1)
    (ROOT / "web/index.html").write_text(page, encoding="utf-8")
    report.append(show("Saved", f"model JSON ({len(blob) // 1024} KB) inside web/index.html"))
    (OUT / "step4_web_model_report.txt").write_text("".join(report), encoding="utf-8")


def plot_step3() -> None:
    """Three panels: violations in a heat event, cost saving in a heat event, peak cut on normal days,
    for each model and planning method."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sc = pd.DataFrame(json.loads((OUT / "novel_decision_quantile.json").read_text())["scheduling"])
    methods = [("Deterministic", "median", "Single forecast (median)", "#9a9a9a"),
               ("Calibrated 80%", "median", "Calibrated 80% range, 3 scenarios", "#f47230"),
               ("Deterministic", "risk-aware (kappa 0)", "Single forecast, risk-aware percentile (new)", "#257de0")]
    panels = [("Heat event (+5 deg C, not forecast)", "days over planned peak %", "Heat event: days over planned peak (%)"),
              ("Heat event (+5 deg C, not forecast)", "cost saving %", "Heat event: cost saving (%)"),
              ("Normal", "peak reduction %", "Normal days: peak reduction (%)")]
    models = ["XGBoost", "TimeXer physics"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    x = np.arange(len(models))
    for ax, (case, col, title) in zip(axes, panels):
        for j, (plan, pt, label, c) in enumerate(methods):
            vals = [float(sc[(sc["case"] == case) & (sc["model"] == m) & (sc["plan"] == plan) & (sc["point forecast"] == pt)][col].iloc[0])
                    for m in models]
            b = ax.bar(x + (j - 1) * 0.26, vals, 0.24, color=c, label=label)
            ax.bar_label(b, fmt="%.1f", fontsize=8, padding=2)
        ax.set_xticks(x, models); ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(y=0.15)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Risk-aware percentile: far fewer peak violations and more saving in bad weather, smaller peak cut on normal days")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(FIG / "step3_risk_aware.png", dpi=130)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--step", type=int, required=True)
    {1: step1, 2: step2, 3: step3, 4: step4}[p.parse_args().step]()


if __name__ == "__main__":
    main()

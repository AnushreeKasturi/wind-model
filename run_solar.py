"""Solar model pipeline. Run one step at a time:

    python run_solar.py --step 1

Shares the source file, site and corrected clock with run_wind.py.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from run_wind import CONFIG, DATA, RESULTS, ROOT, SEED, set_seeds, show
from src import models as M
from src import solar as S

# ASSUMED panel (no measured panel output exists): generic polycrystalline.
PANEL = {
    "name": "generic 1 kW polycrystalline (PLACEHOLDER)",
    "rated_kw": 1.0,
    "temp_coeff_per_c": -0.0041,  # typical polycrystalline power loss per deg C
    "other_losses": 0.14,         # wiring, dirt, reflection, inverter
    "faiman_u0": 25.0, "faiman_u1": 6.84,  # cell cooling, open rack
    "tilt": 13.0, "azimuth": 180.0,        # reference: tilt = latitude, facing south
    "albedo": 0.2,
}


def step1() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = []
    site = CONFIG["site"]
    d, calc = S.load(str(CONFIG["raw_xlsx"]), CONFIG["sheet"])
    d, chk = S.checks(S.add_sun(d, site["lat"], site["lon"]))
    report.append(show("Loaded", f"{len(d)} half-hours, {d.index.min()} -> {d.index.max()} (corrected clock)"))
    report.append(show("Validation checks", chk.to_string(index=False)))

    up = d["sun_elevation"] > 10
    report.append(show("Are the sheet's solar columns measured or calculated?", pd.DataFrame({
        "corr_with_sheet_GHI": calc.corrwith(calc["GHI"]),
        "corr_with_measured_daytime": calc[up.to_numpy()].corrwith(d.loc[up, "ghi"]),
        "max_in_full_darkness": calc[(d["sun_elevation"] < -6).to_numpy()].max(),
    }).round(3)))

    day = S.daily(d)
    m = day.groupby(day.index.to_period("M")).agg(full_days=("kwh_m2", "size"), kwh_m2_day=("kwh_m2", "mean"),
                                                  clear_sky=("clear_kwh_m2", "mean"))
    m["share_of_clear_%"] = 100 * m["kwh_m2_day"] / m["clear_sky"]
    report.append(show("Sunlight per day by month (full days only)", m.round(2)))

    k = d["clear_index"].dropna()
    q = k.groupby(k.index.to_period("M")).quantile([0.5, 0.95]).unstack().round(2)
    q.columns = ["median", "95th_pct"]
    report.append(show("Measured / clear-sky by month (95th pct near 1 = sensor reads true on clear days)", q))

    grid, lost, n = S.shadow_check(d)
    report.append(show(f"Shadow check on {n} clear days: median measured / clear-sky by sun elevation (rows) and "
                       "compass direction (columns); values far below 1 = something blocks the sun", grid))
    report.append(show("Estimated sunlight lost to the shadow on clear days (% of the unshaded total)", lost))

    out = DATA / "clean/solar_clean.parquet"
    d.to_parquet(out)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    h = d.index.hour + d.index.minute / 60 - 0.25
    prof = d.groupby(h)[["ghi", "ghi_clear"]].mean()
    ax[0].plot(prof.index, prof["ghi_clear"], color="#bbbbbb", label="clear sky (calculated)")
    ax[0].plot(prof.index, prof["ghi"], color="#F58518", label="measured")
    ax[0].set(xlabel="hour (corrected clock)", ylabel="W/m²", title="Average day"); ax[0].legend(frameon=False)
    x = np.arange(len(m))
    ax[1].bar(x, m["clear_sky"], color="#dddddd", label="clear sky (calculated)")
    ax[1].bar(x, m["kwh_m2_day"], color="#F58518", label="measured")
    ax[1].set_xticks(x, [str(i) for i in m.index], rotation=60)
    ax[1].set(ylabel="kWh/m² per day", title="Sunlight by month (full days)"); ax[1].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    (RESULTS / "solar/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS / "solar/figures/step1_sunlight.png", dpi=130)
    report.append(show("Overall", f"{len(day)} full days, mean {day['kwh_m2'].mean():.2f} kWh/m2 per day "
                                  f"({100 * day['kwh_m2'].sum() / day['clear_kwh_m2'].sum():.0f}% of clear sky); "
                                  f"max half-hour {d['ghi'].max():.0f} W/m2"))
    (RESULTS / "solar/step1_validation_report.txt").write_text("".join(report), encoding="utf-8")


def per_year(e: pd.Series) -> tuple[float, float]:
    """kWh per year two ways: recorded hours scaled to 8,760, and monthly means
    weighted by month length (August, not recorded, = mean of July and September)."""
    m = e.groupby((e.index - pd.Timedelta(minutes=15)).month).mean().reindex(range(1, 13))
    m[8] = (m[7] + m[9]) / 2
    days = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    return e.mean() * 2 * 8760, float((m.to_numpy() * 48 * days).sum())


def step2() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = []
    d = pd.read_parquet(DATA / "clean/solar_clean.parquet")
    role = pd.read_parquet(ROOT / "features/wind_split.parquet")["role"]
    wind = pd.read_parquet(ROOT / "features/wind_features.parquet")["wind_speed"]
    if not (d.index.equals(role.index) and d.index.equals(wind.index)):
        raise ValueError("solar and wind rows do not line up; rerun run_wind.py steps 1-4")

    shaded = S.shaded_rows(d, role == "train")
    d["ghi_corrected"], d["estimated"] = S.fill_from_neighbours(d, shaded), shaded
    hh = (d.index - pd.Timedelta(minutes=15)).hour + ((d.index - pd.Timedelta(minutes=15)).minute >= 30) * 0.5
    report.append(show("Half-hours treated as shaded (by month and interval start); learned from training weeks only",
                       d[shaded].groupby([d.index[shaded].to_period("M"), hh[shaded]]).size().unstack(fill_value=0)))
    report.append(show("Test of the estimate: same hours hidden on days without shadow, then compared with the "
                       "measurement", pd.concat({f"{a:g}-{b + .5:g} h": S.test_fill(d, shaded, a, b).iloc[0]
                                                 for a, b in [(13.0, 13.5), (12.5, 13.5), (12.0, 14.0)]}, axis=1).T.round(1)))
    report.append(show("Extra sunlight from the correction under other shadow settings, % (0.93 and 3 deg used)", pd.DataFrame(
        {f"{r:g} deg": {t: 100 * (S.fill_from_neighbours(d, S.shaded_rows(d, role == "train", r, t)).sum()
                                  / d["ghi"].sum() - 1) for t in (0.85, 0.90, 0.93)} for r in (2.0, 3.0)}).round(1)))
    left, _, _ = S.shadow_check(d.assign(clear_index=(d["ghi_corrected"] / d["ghi_clear"]).where(d["sun_elevation"] > 10),
                                         ghi=d["ghi_corrected"]))
    report.append(show("Shadow check after the correction (should be near 1 everywhere)", left))

    report.append(show("Assumed panel", "\n".join(f"{k}: {v}" for k, v in PANEL.items())))
    w = wind.fillna(wind.median())
    res = {}
    for name, col in [("as measured", "ghi"), ("corrected", "ghi_corrected")]:
        parts = S.split_diffuse(d[col], d)
        poa = S.panel_irradiance(d[col], parts, d, PANEL["tilt"], PANEL["azimuth"], PANEL["albedo"])
        res[name] = S.panel_energy(poa, d["temp_c"], w, PANEL, CONFIG["step_hours"]).assign(ghi=d[col], **parts)
    rows = []
    for name, r in res.items():
        simple, monthly = per_year(r["energy_kwh"])
        stc = PANEL["rated_kw"] * r["poa"].sum() / 1000 * CONFIG["step_hours"]
        lit = r["poa"] > 0
        hot = 1 + PANEL["temp_coeff_per_c"] * ((r["cell_c"] * r["poa"])[lit].sum() / r["poa"][lit].sum() - 25)
        rows.append({"": name, "sunlight_kwh_m2_day": r["ghi"].mean() * 24 / 1000, "record_kwh": r["energy_kwh"].sum(),
                     "kwh_per_year_scaled": simple, "kwh_per_year_by_month": monthly,
                     "capacity_factor_%": 100 * simple / 8760 / PANEL["rated_kw"],
                     "heat_loss_%": 100 * (1 - hot), "performance_ratio": r["energy_kwh"].sum() / stc})
    report.append(show("Energy from the reference panel (all recorded half-hours)",
                       pd.DataFrame(rows).set_index("").T.round(3)))
    m = pd.DataFrame({n: r["energy_kwh"].groupby(r.index.to_period("M")).mean() * 48 for n, r in res.items()})
    m["change_%"] = 100 * (m["corrected"] / m["as measured"] - 1)
    report.append(show("Panel energy per day by month (kWh per kW installed)", m.round(2)))

    res["corrected"].join(d[["estimated"]]).join(
        res["as measured"]["energy_kwh"].rename("energy_kwh_as_measured")).to_parquet(ROOT / "features/solar_target.parquet")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    win = d.index.month.isin([12, 1, 2])
    prof = d[win].groupby(hh[win])[["ghi_clear", "ghi_corrected", "ghi"]].mean()
    for c, col, lab in [("ghi_clear", "#bbbbbb", "clear sky (calculated)"), ("ghi_corrected", "#4C78A8", "shadow corrected"),
                        ("ghi", "#F58518", "as measured")]:
        ax[0].plot(prof.index, prof[c], color=col, label=lab)
    ax[0].set(xlabel="hour (interval start)", ylabel="W/m²", title="Average day, December to February"); ax[0].legend(frameon=False)
    x = np.arange(len(m))
    ax[1].bar(x - 0.2, m["as measured"], 0.4, color="#F58518", label="as measured")
    ax[1].bar(x + 0.2, m["corrected"], 0.4, color="#4C78A8", label="shadow corrected")
    ax[1].set_xticks(x, [str(i) for i in m.index], rotation=60)
    ax[1].set(ylabel="kWh per day", title="1 kW panel, 13° tilt, facing south", ylim=(0, m.iloc[:, :2].max().max() * 1.25))
    ax[1].legend(frameon=False, ncols=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(RESULTS / "solar/figures/step2_energy.png", dpi=130)
    (RESULTS / "solar/step2_energy_report.txt").write_text("".join(report), encoding="utf-8")


SECTORS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
AZIMUTHS = np.arange(16) * 22.5
TILTS = np.arange(0, 91, 5)


def step3() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = []
    d = pd.read_parquet(DATA / "clean/solar_clean.parquet")
    t = pd.read_parquet(ROOT / "features/solar_target.parquet")
    wind = pd.read_parquet(ROOT / "features/wind_features.parquet")["wind_speed"]
    wind = wind.fillna(wind.median())
    w = S.month_weights(d.index)
    e = {name: S.orientation_energy(g, d, wind, PANEL, CONFIG["step_hours"], AZIMUTHS, TILTS)
         for name, g in [("corrected", t["ghi"]), ("as measured", d["ghi"])]}
    year = {k: pd.DataFrame(np.einsum("i,ijk->jk", w, v), index=SECTORS, columns=TILTS) for k, v in e.items()}
    for k, y in year.items():
        report.append(show(f"Sun rose, {k}: kWh per year per kW by direction the panel faces (rows) and tilt (columns)",
                           y.iloc[:, ::2].round(0).astype(int)))

    boot = S.bootstrap_year(e["corrected"], d.index, 1000, SEED)
    rows = []
    for k, y in year.items():
        a, b = np.unravel_index(y.to_numpy().argmax(), y.shape)
        rows.append({"": k, "best_direction": SECTORS[a], "best_tilt": TILTS[b], "kwh": y.iloc[a, b],
                     "flat_kwh": y.loc["S", 0], "gain_over_flat_%": 100 * (y.iloc[a, b] / y.loc["S", 0] - 1)})
    report.append(show("Best fixed panel", pd.DataFrame(rows).set_index("").round(1)))
    best = [np.unravel_index(x.argmax(), x.shape) for x in boot]
    report.append(show("Best direction over 1,000 weekly resamples of the corrected record (% of resamples)",
                       (100 * pd.Series([SECTORS[a] for a, _ in best]).value_counts(normalize=True)).round(1)))
    report.append(show("Best tilt over the same resamples (5th, 50th, 95th percentile)",
                       np.percentile([TILTS[b] for _, b in best], [5, 50, 95])))

    y = year["corrected"]
    top = y.to_numpy().max()
    near = y >= 0.98 * top
    report.append(show("Directions and tilts within 2% of the best", "\n".join(
        f"{s:>3}: {', '.join(str(c) for c in TILTS[near.loc[s].to_numpy()])}" for s in SECTORS if near.loc[s].any())))
    rose = []
    for i, s in enumerate(SECTORS):
        j = int(y.loc[s].to_numpy().argmax())
        lo, hi = np.percentile(boot[:, i, 6], [5, 95])
        rose.append({"direction": s, "best_tilt": TILTS[j], "kwh_at_best_tilt": y.iloc[i, j],
                     "kwh_at_30deg": y.loc[s, 30], "p05": lo, "p95": hi, "kwh_vertical": y.loc[s, 90],
                     "30deg_vs_best_%": 100 * (y.loc[s, 30] / top - 1)})
    rose = pd.DataFrame(rose).set_index("direction")
    report.append(show("By direction, corrected (p05-p95: weekly resampling, 30 deg tilt)", rose.round(1)))

    # Where direct sunlight comes from: the counterpart of the wind rose.
    sec = ((d["sun_azimuth"] + 11.25) % 360 // 22.5).astype(int)
    beam = (t["bhi"] / np.sin(np.radians(d["sun_elevation"])).clip(lower=np.sin(np.radians(5)))).where(d["sun_elevation"] > 5, 0)
    arr = pd.Series(beam.to_numpy() * w * 0.5 / 1000).groupby(sec.to_numpy()).sum().reindex(range(16), fill_value=0)
    arr.index = SECTORS
    report.append(show("Direct sunlight by the direction it comes from (kWh/m2 per year, facing the sun)",
                       pd.DataFrame({"kwh_m2": arr, "share_%": 100 * arr / arr.sum()}).round(1)))
    month = (d.index - pd.Timedelta(minutes=15)).month
    tm = pd.DataFrame({m: e["corrected"][month == m][:, 8, :].mean(axis=0) * 48 for m in np.unique(month)}, index=TILTS).T
    report.append(show("Facing south, by month: best tilt and kWh per day at 0, 15 and 30 deg",
                       pd.DataFrame({"best_tilt": tm.idxmax(axis=1), "0": tm[0], "15": tm[15], "30": tm[30]}).round(2)))

    out = pd.concat({k: v.rename_axis("direction").rename_axis("tilt", axis=1).stack() for k, v in year.items()}, axis=1)
    out.round(2).reset_index().to_json(RESULTS / "solar/sun_rose.json", orient="records", indent=1)

    fig = plt.figure(figsize=(12, 5.4))
    ax = fig.add_subplot(1, 2, 1, projection="polar")
    th, r = np.radians(np.append(AZIMUTHS - 11.25, 348.75)), np.append(TILTS - 2.5, 92.5)
    r[0] = 0
    pc = ax.pcolormesh(th, r, y.to_numpy().T, cmap="YlOrRd", shading="flat")
    fig.colorbar(pc, ax=ax, shrink=0.75, pad=0.12, label="kWh per year per kW")
    ax.set_title("Panel energy: direction faced, tilt outward\n(centre = flat, edge = vertical)", pad=18)
    ax.set_yticks([30, 60, 90], ["30°", "60°", "90°"])
    ax2 = fig.add_subplot(1, 2, 2, projection="polar")
    ax2.bar(np.radians(AZIMUTHS), 100 * arr / arr.sum(), width=np.radians(20), color="#F58518")
    ax2.set_title("Where direct sunlight comes from\n(% of the year's direct sunlight)", pad=18)
    for a in (ax, ax2):
        a.set_theta_zero_location("N"); a.set_theta_direction(-1)
        a.set_xticks(np.radians(AZIMUTHS), SECTORS)
    fig.tight_layout()
    fig.savefig(RESULTS / "solar/figures/step3_sun_rose.png", dpi=130)
    (RESULTS / "solar/step3_sun_rose_report.txt").write_text("".join(report), encoding="utf-8")


def step4() -> None:
    """Forecast the next half-hour of panel energy; same split and CV as wind."""
    import os
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = []
    d = pd.read_parquet(DATA / "clean/solar_clean.parquet")
    t = pd.read_parquet(ROOT / "features/solar_target.parquet")
    wind = pd.read_parquet(ROOT / "features/wind_features.parquet")
    split = pd.read_parquet(ROOT / "features/wind_split.parquet")
    cap = PANEL["rated_kw"] * CONFIG["step_hours"]
    X, ref, base = S.build_forecast_frame(d, t, wind, PANEL, CONFIG["step_hours"])
    day = d["sun_elevation"] > 0
    ok = X.notna().all(axis=1)
    keep = day & ~t["estimated"] & ok
    report.append(show("Setup", (
        f"Target: energy of the assumed panel ({PANEL['tilt']:g} deg, south) in the next half-hour, kWh.\n"
        "Rows: daylight only (night is always 0 and would flatter the scores); shadow-estimated half-hours are not "
        f"trained on or scored ({int((day & t['estimated']).sum())} rows); {int((day & ~t['estimated'] & ~ok).sum())} "
        "rows at block starts have no 3 h of history.\n"
        "Inputs: past readings only, plus the sun's position. Shaded steps in the history carry the last unshaded "
        "cloudiness forward, because the step-2 estimates also use later readings.\n"
        f"{list(X.columns)}")))
    X, ref, y, sp = X[keep], ref[keep], t["energy_kwh"][keep], split[keep]
    tr, te = (sp["role"] == "train").to_numpy(), (sp["role"] == "test").to_numpy()
    Xtr, ytr = X[tr], y[tr]
    folds = M.blocked_cv_folds(sp["sub_block"][tr], sp["role"][tr], CONFIG["cv_folds"], CONFIG["buffer_steps"])
    report.append(show("Rows", f"train {tr.sum()}, test {te.sum()} in {sp['sub_block'][te].nunique()} test weeks "
                               "(same weeks as the wind model)"))

    rmse = lambda a, b: float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))
    preds = pd.DataFrame({"y_true": y[te], "sub_block": sp["sub_block"][te]})
    cv = []
    ratio = lambda rows: ytr.iloc[rows].sum() / Xtr["clear_energy"].iloc[rows].sum()
    cv.append(("Average weather", np.mean([rmse(ratio(a) * Xtr["clear_energy"].iloc[b], ytr.iloc[b]) for a, b in folds]), "-"))
    preds["Average weather"] = ratio(np.arange(len(ytr))) * X["clear_energy"][te]
    for name in ref:
        cv.append((name, np.mean([rmse(ref[name][tr].iloc[b], ytr.iloc[b]) for _, b in folds]), "-"))
        preds[name] = ref[name][te]
    for name, est, grid in M.make_estimators(SEED):
        model, best, score, _ = M.tune_and_fit(name, est, grid, Xtr, ytr, folds, SEED)
        preds[name] = np.clip(model.predict(X[te]), 0, cap)
        cv.append((name, score, str(best)))
        joblib.dump(model, ROOT / f"models/solar_{name.lower()}.pkl")
        print(f"  {name}: CV RMSE {score:.4f}", flush=True)
        if name == "RandomForest":
            imp = pd.Series(model.feature_importances_, index=X.columns).nlargest(8)

    seq, now = S.solar_sequences(base, X.index), S.now_inputs(d, base["clear_energy"])[keep].to_numpy(dtype="float32")
    yv = (y / cap).to_numpy(dtype="float32")
    best = None
    for units in (16, 32):
        for lr in (1e-3, 3e-3):
            r, ep = [], []
            for a, b in folds:
                sc = M.SeqScaler().fit(seq[tr][a], now[tr][a])
                va = sc.transform(seq[tr][b], now[tr][b])
                m, e = M.fit_lstm(*sc.transform(seq[tr][a], now[tr][a]), yv[tr][a], units, lr, 80, SEED, *va, yv[tr][b])
                r.append(rmse(np.clip(m.predict(list(va), verbose=0).ravel(), 0, 1) * cap, ytr.iloc[b])); ep.append(e)
            print(f"  LSTM {units}/{lr:g}: CV RMSE {np.mean(r):.4f}", flush=True)
            if best is None or np.mean(r) < best[0]:
                best = (np.mean(r), units, lr, int(np.median(ep)))
    sc = M.SeqScaler().fit(seq[tr], now[tr])
    m, _ = M.fit_lstm(*sc.transform(seq[tr], now[tr]), yv[tr], best[1], best[2], best[3], SEED)
    m.save(ROOT / "models/solar_lstm.keras")
    preds["LSTM"] = np.clip(m.predict(list(sc.transform(seq[te], now[te])), verbose=0).ravel(), 0, 1) * cap
    cv.append(("LSTM", best[0], f"units {best[1]}, lr {best[2]:g}, epochs {best[3]}"))

    cv = pd.DataFrame(cv, columns=["model", "cv_RMSE_kwh", "settings"]).set_index("model")
    report.append(show("Blocked CV on training weeks", cv.round(4)))
    chosen = cv.loc[["SVR", "RandomForest", "XGBoost", "LSTM"], "cv_RMSE_kwh"].idxmin()
    report.append(show("Model chosen by CV (before looking at the test weeks)", chosen))
    names = [c for c in preds.columns if c not in ("y_true", "sub_block")]
    sc_t = S.forecast_scores(preds, names, cap, "Same cloudiness")
    report.append(show("Test weeks, daylight steps", sc_t.round(4)))

    rng = np.random.default_rng(SEED)
    sq = pd.DataFrame({n: (preds[n] - preds["y_true"]) ** 2 for n in names}).groupby(preds["sub_block"]).agg(["sum", "size"])
    rows = []
    for n in names:
        if n == "Same cloudiness":
            continue
        bs = []
        for _ in range(5000):
            k = rng.integers(0, len(sq), len(sq))
            bs.append(100 * (np.sqrt(sq[(n, "sum")].to_numpy()[k].sum() / sq[("Same cloudiness", "sum")].to_numpy()[k].sum()) - 1))
        rows.append({"model": n, "p05": np.percentile(bs, 5), "median": np.median(bs), "p95": np.percentile(bs, 95)})
    report.append(show("RMSE change vs 'Same cloudiness', resampling the test weeks (%; below 0 = better)",
                       pd.DataFrame(rows).set_index("model").round(1)))
    k = (preds["y_true"] / X["clear_energy"][te]).where(d["sun_elevation"].reindex(preds.index) > 10)
    sky = pd.cut(k, [-1, 0.35, 0.7, 9], labels=["overcast", "partly cloudy", "mostly clear"])
    g = pd.DataFrame({n: (preds[n] - preds["y_true"]) ** 2 for n in names}).groupby(sky, observed=True).mean() ** 0.5
    g.insert(0, "steps", sky.value_counts())
    report.append(show("RMSE by actual sky (kWh, sun above 10 deg)", g.round(4)))
    wk = preds.groupby("sub_block").sum()
    report.append(show(f"Energy by test week, kWh: measured vs {chosen}", pd.DataFrame({
        "start": preds.groupby("sub_block").apply(lambda q: q.index.min().date()), "measured": wk["y_true"],
        "predicted": wk[chosen], "error_%": 100 * (wk[chosen] / wk["y_true"] - 1)}).round(2)))
    report.append(show("Inputs the random forest uses most", imp.round(3).to_string()))

    preds.to_parquet(ROOT / "features/solar_test_predictions.parquet")
    sc_t.round(4).reset_index().to_json(RESULTS / "solar/solar_accuracy.json", orient="records", indent=1)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), width_ratios=[1, 1.5])
    ax[0].scatter(preds["y_true"], preds[chosen], s=6, alpha=0.35, color="#4C78A8")
    ax[0].plot([0, cap], [0, cap], color="#888888", lw=1)
    ax[0].set(xlabel="from measured sunlight (kWh per half-hour)", ylabel="predicted", title=f"{chosen}, test weeks")
    w = preds[preds["sub_block"] == sorted(preds["sub_block"].unique())[2]]
    w = w.reindex(pd.date_range(w.index.min(), w.index.max(), freq="30min"))
    ax[1].plot(w.index, w["y_true"], color="#F58518", label="from measured sunlight")
    ax[1].plot(w.index, w[chosen], color="#4C78A8", label="predicted")
    ax[1].set(ylabel="kWh per half-hour", title="One test week (gaps: night and shaded steps)", ylim=(0, cap * 1.1))
    ax[1].tick_params(axis="x", rotation=30); ax[1].legend(frameon=False, ncols=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(RESULTS / "solar/figures/step4_forecast.png", dpi=130)
    (RESULTS / "solar/step4_forecast_report.txt").write_text("".join(report), encoding="utf-8")


# Step 5: what-if scenarios, the counterpart of SENSITIVITY in run_wind.py.
SCENARIOS = {"sunlight": ["corrected", "as measured"], "sky_model": ["hay-davies", "isotropic"],
             "other_losses": [0.10, 0.14, 0.20]}


def step5() -> None:
    """Per-direction solar table in the layout of results/wind_rose_export.json."""
    import json

    report = []
    d = pd.read_parquet(DATA / "clean/solar_clean.parquet")
    t = pd.read_parquet(ROOT / "features/solar_target.parquet")
    wind = pd.read_parquet(ROOT / "features/wind_features.parquet")["wind_speed"]
    wind = wind.fillna(wind.median())
    w = S.month_weights(d.index)
    light = {"corrected": t["ghi"], "as measured": d["ghi"]}
    base = None
    rows, per_dir = [], []
    for sun in SCENARIOS["sunlight"]:
        for sky in SCENARIOS["sky_model"]:
            e = S.orientation_energy(light[sun], d, wind, PANEL, CONFIG["step_hours"], AZIMUTHS, TILTS, sky)
            if base is None:
                base = e
            y0 = np.einsum("i,ijk->jk", w, e)
            for loss in SCENARIOS["other_losses"]:
                y = y0 * (1 - loss) / (1 - PANEL["other_losses"])
                a, b = np.unravel_index(y.argmax(), y.shape)
                rows.append({"sunlight": sun, "sky_model": sky, "other_losses_%": 100 * loss, "best_direction": SECTORS[a],
                             "best_tilt": TILTS[b], "best_kwh": y[a, b], "flat_kwh": y[8, 0], "south_15deg_kwh": y[8, 3]})
                per_dir.append(y)
    sc = pd.DataFrame(rows)
    report.append(show("What-if scenarios (kWh per year per kW)", sc.round(0).to_string(index=False)))

    year = np.einsum("i,ijk->jk", w, base)
    top, allsc = year.max(), np.stack(per_dir)
    i_best, j_best = np.unravel_index(year.argmax(), year.shape)
    j15, j30 = list(TILTS).index(15), list(TILTS).index(30)
    beam = (t["bhi"] / np.sin(np.radians(d["sun_elevation"])).clip(lower=np.sin(np.radians(5)))).where(d["sun_elevation"] > 5, 0)
    sec = ((d["sun_azimuth"] + 11.25) % 360 // 22.5).astype(int).to_numpy()
    arr = pd.Series(beam.to_numpy() * w).groupby(sec).sum().reindex(range(16), fill_value=0)
    out = pd.DataFrame({
        "direction": SECTORS, "centre_deg": AZIMUTHS,
        "sun_time_pct": 100 * pd.Series(np.where(d["sun_elevation"] > 0, w, 0)).groupby(sec).sum().reindex(range(16), fill_value=0)
                        / np.where(d["sun_elevation"] > 0, w, 0).sum(),
        "direct_sunlight_share_pct": 100 * arr / arr.sum(),
        "best_tilt_deg": TILTS[year.argmax(axis=1)],
        "panel_energy_kwh_per_year_best_tilt": year.max(axis=1),
        "panel_energy_kwh_per_year_15deg": year[:, j15], "panel_energy_kwh_per_year_30deg": year[:, j30],
        "panel_energy_kwh_per_year_vertical": year[:, -1],
        "energy_15deg_vs_best_pct": 100 * year[:, j15] / top,
        "panel_energy_kwh_per_year_15deg_min": allsc[:, :, j15].min(axis=0),
        "panel_energy_kwh_per_year_15deg_max": allsc[:, :, j15].max(axis=0),
    }).rename_axis("sector").round(4)
    report.append(show("Sun rose export", out.round(1)))

    mid = d.index - pd.Timedelta(minutes=15)
    prof = pd.Series(base[:, i_best, j_best] * 2, index=d.index).groupby([mid.month, mid.hour]).mean().unstack().round(4)
    sizes = pd.Series(base[:, i_best, j_best], index=d.index).groupby(mid.month).mean() * 48
    acc = pd.read_json(RESULTS / "solar/solar_accuracy.json").set_index("model")
    meta = {
        "site": {"lat": CONFIG["site"]["lat"], "lon": CONFIG["site"]["lon"]},
        "period": f"{d.index.min()} to {d.index.max()} (interval-end stamps, 5 blocks, 74.8% of 30-min slots)",
        "n_sectors": 16, "sector_width_deg": 22.5, "sector_0_centred_on": "north",
        "direction_convention": "sun_* and direct_*: direction the sunlight comes FROM; panel_*: direction the panel FACES",
        "assumptions": {
            "panel": PANEL["name"], "rated_kw": PANEL["rated_kw"],
            "temp_coeff_per_c": PANEL["temp_coeff_per_c"], "other_losses": PANEL["other_losses"],
            "ground_reflection": PANEL["albedo"],
            "sunlight": f"measured Solar Rad.; {int(t['estimated'].sum())} shaded half-hours estimated",
            "direct_diffuse_split": "Erbs formula (not measured); Hay-Davies sky",
            "year": "calendar months weighted by length; August (not recorded) = mean of July and September",
        },
        "best_fixed_panel": {"direction": SECTORS[i_best], "tilt_deg": int(TILTS[j_best]), "kwh_per_year_per_kw": round(float(top), 1),
                             "flat_kwh_per_year_per_kw": round(float(year[8, 0]), 1),
                             "range_over_scenarios": [round(float(sc["best_kwh"].min()), 1), round(float(sc["best_kwh"].max()), 1)]},
        "columns": {
            "sun_time_pct": "share of daylight with the sun in this sector",
            "direct_sunlight_share_pct": "share of the year's direct sunlight from this sector",
            "panel_energy_kwh_per_year_*": "yearly energy of 1 kW of panels facing this way at that tilt",
            "energy_15deg_vs_best_pct": "15 deg tilt as % of the best fixed panel",
            "*_min/max": f"range over the {len(sc)} step-5 scenarios",
        },
        "caveats": [
            "single site, single sensor, short record (Aug 2024 missing)",
            "assumed panel; no measured panel output to check against",
            "a fixed object shades the sensor around midday Oct-Mar; those values are estimates",
            "direct and diffuse light are split by formula, which affects steep panels most",
            "yearly energy here weights months equally by length; the wind export scales the record to 8760 h, "
            "so recompute both on one basis before adding them",
        ],
        "forecast_accuracy_daylight": acc.loc["RandomForest"].round(4).to_dict(),
        "sectors": out.reset_index().to_dict(orient="records"),
        "monthly_kwh_per_day_best_panel": {int(m): round(float(v), 3) for m, v in sizes.items()},
        "mean_kw_by_month_and_hour_best_panel": {int(m): [float(v) for v in r] for m, r in zip(prof.index, prof.to_numpy())},
    }
    (RESULTS / "solar/sun_rose_export.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    report.append(show("Saved", "results/solar/sun_rose_export.json"))

    w_json = json.loads((RESULTS / "wind_rose_export.json").read_text(encoding="utf-8"))
    s_json = json.loads((RESULTS / "solar/sun_rose_export.json").read_text(encoding="utf-8"))
    key = lambda j: [(r["sector"], r["direction"], r["centre_deg"]) for r in j["sectors"]]
    if key(w_json) != key(s_json) or w_json["period"] != s_json["period"]:
        raise ValueError("wind and solar exports do not line up")
    report.append(show("Check", "wind and solar exports have the same 16 sectors and the same period"))
    (RESULTS / "solar/step5_export_report.txt").write_text("".join(report), encoding="utf-8")


def step6() -> None:
    """Check the solar formulas against pvlib, add the Perez sky model, and try an MLP forecast."""
    import warnings
    import joblib
    import pvlib
    from sklearn.base import clone
    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    report = []
    d = pd.read_parquet(DATA / "clean/solar_clean.parquet")
    t = pd.read_parquet(ROOT / "features/solar_target.parquet")
    wind_f = pd.read_parquet(ROOT / "features/wind_features.parquet")
    wind = wind_f["wind_speed"].fillna(wind_f["wind_speed"].median())
    w = S.month_weights(d.index)
    sky = S.pvlib_sky(t["ghi"], d, CONFIG["site"]["lat"], CONFIG["site"]["lon"])
    up = (d["sun_elevation"] > 5).to_numpy()
    turn = (sky["azimuth"] - d["sun_azimuth"] + 180) % 360 - 180
    report.append(show(f"Our formulas against pvlib {pvlib.__version__} (sun above 5 deg)", pd.DataFrame({
        "average difference": {"sun height, deg": (90 - sky["zenith"] - d["sun_elevation"])[up].abs().mean(),
                               "sun direction, deg (weighted by cos height)": (turn * np.cos(np.radians(d["sun_elevation"])))[up].abs().mean(),
                               "clear-sky light, % of total": 100 * (sky["clear"].sum() / d["ghi_clear"].sum() - 1),
                               "scattered light (Erbs), % of total": 100 * (sky["dhi"][up].sum() / t["dhi"][up].sum() - 1)}}).round(3)))

    years = {"ours, Hay-Davies (used)": np.einsum("i,ijk->jk", w, S.orientation_energy(t["ghi"], d, wind, PANEL, CONFIG["step_hours"], AZIMUTHS, TILTS)),
             "ours, isotropic": np.einsum("i,ijk->jk", w, S.orientation_energy(t["ghi"], d, wind, PANEL, CONFIG["step_hours"], AZIMUTHS, TILTS, "isotropic"))}
    for m in ["haydavies", "isotropic", "perez"]:
        years[f"pvlib, {m}"] = np.einsum("i,ijk->jk", w, S.orientation_energy_pvlib(sky, d, wind, PANEL, CONFIG["step_hours"], AZIMUTHS, TILTS, m))
        print("  done", m, flush=True)
    rows = []
    for n, y in years.items():
        a, b = np.unravel_index(y.argmax(), y.shape)
        rows.append({"method": n, "best": f"{SECTORS[a]} {TILTS[b]} deg", "best_kwh": y[a, b], "flat": y[0, 0], "S 15": y[8, 3],
                     "S 30": y[8, 6], "E 15": y[4, 3], "W 15": y[12, 3], "N 15": y[0, 3], "E vertical": y[4, -1], "S vertical": y[8, -1],
                     "S15_vs_best_%": 100 * y[8, 3] / y.max()})
    report.append(show("Yearly energy per kW (kWh), by method", pd.DataFrame(rows).set_index("method").T.to_string(float_format="{:.1f}".format)))

    # MLP: same rows, inputs, split and folds as step 4
    cap = PANEL["rated_kw"] * CONFIG["step_hours"]
    split = pd.read_parquet(ROOT / "features/wind_split.parquet")
    X, _, _ = S.build_forecast_frame(d, t, wind_f, PANEL, CONFIG["step_hours"])
    keep = (d["sun_elevation"] > 0) & ~t["estimated"] & X.notna().all(axis=1)
    X, y, sp = X[keep], t["energy_kwh"][keep], split[keep]
    tr, te = (sp["role"] == "train").to_numpy(), (sp["role"] == "test").to_numpy()
    Xtr, ytr = X[tr], y[tr]
    folds = M.blocked_cv_folds(sp["sub_block"][tr], sp["role"][tr], CONFIG["cv_folds"], CONFIG["buffer_steps"])
    est, grid = M.make_mlp(SEED)
    model, best, score, _ = M.tune_and_fit("MLP", est, grid, Xtr, ytr, folds, SEED)
    joblib.dump(model, ROOT / "models/solar_mlp.pkl")
    report.append(show("MLP settings chosen by CV", {k.split("__")[-1]: v for k, v in best.items()}))

    def fold_rmse(m):
        return [float(np.sqrt(np.mean((np.clip(clone(m).fit(Xtr.iloc[a], ytr.iloc[a]).predict(Xtr.iloc[b]), 0, cap) - ytr.to_numpy()[b]) ** 2)))
                for a, b in folds]
    cvs = {n: fold_rmse(joblib.load(ROOT / f"models/solar_{n.lower()}.pkl")) for n in ["RandomForest", "XGBoost"]}
    for s_ in range(SEED, SEED + 5):
        cvs[f"MLP seed {s_}"] = fold_rmse(clone(model).set_params(regressor__mlpregressor__random_state=s_))
        print("  seed", s_, flush=True)
    cvs = pd.DataFrame(cvs, index=[f"fold {i + 1}" for i in range(len(folds))]).T
    cvs.insert(0, "mean", cvs.mean(axis=1))
    report.append(show("Same training folds, RMSE kWh", cvs.round(4)))

    preds = pd.read_parquet(ROOT / "features/solar_test_predictions.parquet")
    if not preds.index.equals(X.index[te]):
        raise ValueError("test rows differ from step 4; rerun step 4")
    preds["MLP"] = np.clip(model.predict(X[te]), 0, cap)
    names = [c for c in preds.columns if c not in ("y_true", "sub_block")]
    sc = S.forecast_scores(preds, names, cap, "Same cloudiness")
    report.append(show("Test weeks, daylight steps", sc.round(4)))
    q = pd.DataFrame({n: (preds[n] - preds["y_true"]) ** 2 for n in ["MLP", "RandomForest"]}).groupby(preds["sub_block"]).sum().to_numpy()
    z = q[np.random.default_rng(SEED).integers(0, len(q), (2000, len(q)))].sum(axis=1)
    gap = 100 * (np.sqrt(z[:, 0] / z[:, 1]) - 1)
    report.append(show("Test weeks resampled 2000x: MLP RMSE against random forest (%)",
                       f"90% range {np.percentile(gap, 5):.1f} to {np.percentile(gap, 95):.1f}; MLP better in {100 * (gap < 0).mean():.0f}% of resamples"))
    preds.to_parquet(ROOT / "features/solar_test_predictions.parquet")
    sc.round(4).reset_index().to_json(RESULTS / "solar/solar_accuracy.json", orient="records", indent=1)
    (RESULTS / "solar/step6_pvlib_mlp_report.txt").write_text("".join(report), encoding="utf-8")


def step7() -> None:
    """Train on the earlier months, test on the later ones (see run_wind.py step 14)."""
    import warnings
    from run_wind import EARLY_END, LATE_START
    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    d = pd.read_parquet(DATA / "clean/solar_clean.parquet")
    t = pd.read_parquet(ROOT / "features/solar_target.parquet")
    wind = pd.read_parquet(ROOT / "features/wind_features.parquet")
    split = pd.read_parquet(ROOT / "features/wind_split.parquet")
    cap = PANEL["rated_kw"] * CONFIG["step_hours"]
    X, ref, _ = S.build_forecast_frame(d, t, wind, PANEL, CONFIG["step_hours"])
    keep = (d["sun_elevation"] > 0) & ~t["estimated"] & X.notna().all(axis=1)
    X, ref, y, sb = X[keep], ref[keep], t["energy_kwh"][keep], split["sub_block"][keep]
    early, late = X.index < EARLY_END, X.index >= LATE_START
    folds = M.blocked_cv_folds(sb[early], pd.Series("train", index=X.index)[early], CONFIG["cv_folds"], CONFIG["buffer_steps"])
    p = pd.DataFrame({"y_true": y[late], "sub_block": sb[late]})
    for name in ref:
        p[name] = ref[name][late]
    for name, est, grid in [*M.make_estimators(SEED), ("MLP", *M.make_mlp(SEED))]:
        model, _, _, _ = M.tune_and_fit(name, est, grid, X[early], y[early], folds, SEED)
        p[name] = np.clip(model.predict(X[late]), 0, cap)
        print("  done", name, flush=True)
    names = [c for c in p.columns if c not in ("y_true", "sub_block")]
    report = [show("Setup", f"Train up to {X.index[early].max():%d %b %Y} ({early.sum()} daylight half-hours), test from "
                            f"{X.index[late].min():%d %b %Y} to {X.index[late].max():%d %b %Y} ({late.sum()}). Not a full year.\n"
                            "Shaded sun positions were learned from training weeks across the whole record, so the shadow mask is shared."),
              show("Later months", S.forecast_scores(p, names, cap, "Same cloudiness").round(4))]
    (RESULTS / "solar/step7_later_months_report.txt").write_text("".join(report), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--step", type=int, required=True, choices=[1, 2, 3, 4, 5, 6, 7])
    args = p.parse_args()
    set_seeds()
    pd.set_option("display.width", 170)
    {1: step1, 2: step2, 3: step3, 4: step4, 5: step5, 6: step6, 7: step7}[args.step]()


if __name__ == "__main__":
    main()

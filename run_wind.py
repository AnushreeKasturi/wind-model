"""Wind model pipeline. Run one step at a time:

    python run_wind.py --step 1

Choices still waiting on the user are None in CONFIG; a step that needs one
stops with a message instead of guessing.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import evaluate as E  # noqa: E402
from src import features as F  # noqa: E402
from src import models as M  # noqa: E402
from src import validate as V  # noqa: E402

SEED = 42

CONFIG = {
    "raw_xlsx": ROOT / "data/raw/Updated_Solar_Wind_Data_Polycrystalline_1.xlsx",
    "sheet": "Sheet1",
    "site": {"lat": 12.894, "lon": 77.6757},
    # --- decided (step 1/2 review) ---------------------------------------
    # Date + Time (dd-mm-yyyy). Datetime is the previous row's stamp with
    # day/month swapped for days <= 12, so it is not used.
    "timestamp_source": "ts_date_time",
    "timestamp_label": "end",   # logger stamps the end of each 30-min interval
    # 16 sectors = native resolution of the 16-point compass labels.
    "n_sectors": 16,
    # Bar is sea-level-reduced (mmHg); corrected back to station pressure.
    "site_elevation_m": 900.0,  # approximate ground elevation of the site
    "gust_sample_s": 2.5,       # Davis ISS wind update interval
    "ti_min_speed": 3.0,        # m/s, TI only computed at or above this speed
    # --- step 3 (user has no sensor or turbine data: ASSUMPTIONS) --------
    "sensor_height_m": 10.0,    # ASSUMED: WMO standard height; real height unknown
    "hub_height_m": 80.0,       # PLACEHOLDER: typical for a 1.5 MW turbine
    "shear_alpha": 1 / 7,       # ASSUMED: power-law exponent, open terrain
    "step_hours": 0.5,
    # PLACEHOLDER generic 1.5 MW pitch-regulated curve (not a real turbine).
    "power_curve": {"name": "generic 1.5 MW (PLACEHOLDER)", "rated_kw": 1500.0,
                    "v_cut_in": 3.5, "v_rated": 12.0, "v_cut_out": 25.0},
    # --- step 4 (decided): weekly sub-blocks ------------------------------
    "test_every": 5,            # every 5th weekly sub-block is test ...
    "test_offset": 2,           # ... starting from the 3rd (fixed, not random)
    "buffer_steps": 48,         # 1 day purged on each side of held-out weeks
    "cv_folds": 5,
}

DATA = ROOT / "data"
RESULTS = ROOT / "results"


def set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def show(title: str, obj) -> str:
    text = obj.to_string() if hasattr(obj, "to_string") else str(obj)
    block = f"\n=== {title} ===\n{text}\n"
    print(block)
    return block


def step1() -> None:
    report = []
    raw = V.load_sheet(str(CONFIG["raw_xlsx"]), CONFIG["sheet"])
    report.append(show("Loaded", f"{len(raw)} rows, {raw.shape[1] - 1} wind-model columns from "
                                 f"{CONFIG['raw_xlsx'].name} / {CONFIG['sheet']}"))

    lat, lon = raw["Latitude"].dropna().unique(), raw["Longitude"].dropna().unique()
    report.append(show("Site check", f"unique latitude {lat}, unique longitude {lon}"))

    df = V.parse_timestamps(raw)
    (DATA / "raw").mkdir(parents=True, exist_ok=True)
    df.astype({"Date": "string", "Time": "string"}).to_parquet(DATA / "raw/wind_raw.parquet", index=False)

    report.append(show("TIMESTAMP OFFSET TABLE: Datetime - (Date + Time)", V.offset_table(df)))
    report.append(show("Example rows per offset", V.offset_examples(df).to_string(index=False)))

    df, blank = V.drop_blank_rows(df)
    report.append(show("Blank rows dropped", blank[["row_id", "Date", "Time", "Datetime"]].to_string(index=False)
                       if len(blank) else "none"))

    df, checks = V.apply_checks(df)
    report.append(show("Validation checks (values set to NaN, rows kept)", checks.to_string(index=False)))

    bad = df[df["any_flag"]][["row_id", "Datetime", "Wind Dir label", "Hi Dir label",
                               "Wind Speed", "Temp Out", "Bar"]]
    report.append(show(f"Flagged rows ({len(bad)})", bad.to_string(index=False) if len(bad) else "none"))
    report.append(show("Wind Samp (samples per 30-min record)", V.wind_samp_summary(df)))

    for ts in ["ts_datetime", "ts_date_time"]:
        report.append(show(f"Monthly coverage using {ts}", V.monthly_coverage(df, ts)))
        blocks = V.find_blocks(df[ts])
        report.append(show(f"Contiguous blocks using {ts}",
                           f"{len(blocks)} blocks; rows per block: "
                           f"median {blocks['rows'].median():.0f}, min {blocks['rows'].min()}, "
                           f"max {blocks['rows'].max()}"))
        rec = V.recovery_rate(df, ts)
        report.append(show(f"Data recovery rate using {ts}", pd.Series(rec)))

    rec = V.recovery_rate(df, "ts_date_time")
    if rec["recovery_vs_span_%"] < 90:
        report.append(show("WARNING", (
            f"Data recovery rate is {rec['recovery_vs_span_%']}% of possible 30-min slots, "
            "below the 90% guideline (IEC 61400-12 / NREL resource assessment practice). "
            "The record is a set of short blocks, not a continuous series: monthly and "
            "seasonal statistics will be biased toward the sampled days.")))

    (DATA / "clean").mkdir(parents=True, exist_ok=True)
    df.astype({"Date": "string", "Time": "string", "Wind Dir label": "string",
               "Hi Dir label": "string"}).to_parquet(DATA / "clean/wind_clean.parquet", index=False)
    report.append(show("Saved", "data/raw/wind_raw.parquet (as loaded, both timestamps)\n"
                                "data/clean/wind_clean.parquet (checked, flags kept, NOT yet merged/resampled)"))

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "step1_validation_report.txt").write_text("".join(report), encoding="utf-8")

    if CONFIG["timestamp_source"] is None:
        print("\nSTOP: choose the timestamp (CONFIG['timestamp_source']) before step 2.")


def step2() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if CONFIG["timestamp_source"] is None:
        sys.exit("STOP: choose CONFIG['timestamp_source'] first (see step 1).")
    report = []
    clean = pd.read_parquet(DATA / "clean/wind_clean.parquet")
    df = F.set_time_index(clean, CONFIG["timestamp_source"], CONFIG["timestamp_label"])
    df = F.add_block_id(df)
    report.append(show("Time base", f"{CONFIG['timestamp_source']} (interval {CONFIG['timestamp_label']}), "
                                    f"{len(df)} rows, {df['block_id'].nunique()} blocks, "
                                    f"{df.index.min()} -> {df.index.max()}"))

    feat = F.build_step_features(df, CONFIG)
    (ROOT / "features").mkdir(exist_ok=True)
    feat.to_parquet(ROOT / "features/wind_features.parquet")
    report.append(show("Feature table (features/wind_features.parquet)",
                       f"{feat.shape[0]} rows x {feat.shape[1]} columns\n{list(feat.columns)}"))
    report.append(show("Per-step feature summary", feat.describe().T.round(3)))

    g = F.peak_factor(30 * 60, CONFIG["gust_sample_s"])
    report.append(show("Air density assumption", (
        f"Bar is sea-level-reduced pressure in mmHg (mean {feat['bar_sea_mmhg'].mean():.1f} mmHg = "
        f"{feat['bar_sea_mmhg'].mean() * F.MMHG_TO_PA / 100:.0f} hPa). Station pressure recovered with the "
        f"hypsometric equation at {CONFIG['site_elevation_m']:.0f} m: mean {feat['p_station_hpa'].mean():.1f} hPa.\n"
        f"rho = P_station / (R_d * T_K), R_d = {F.R_D} J/(kg K), T = Temp Out, dry air. "
        f"Mean rho {feat['rho'].mean():.4f} kg/m3 (range {feat['rho'].min():.3f}-{feat['rho'].max():.3f}). "
        f"Using Bar as-is would give {(feat['bar_sea_mmhg'] * F.MMHG_TO_PA / (F.R_D * (feat['temp_c'] + 273.15))).mean():.4f}.")))
    report.append(show("Turbulence: what was computed", (
        "Measured TI needs the standard deviation of speed, which the file does not have. "
        "Wind Samp is only a count of received packets, so it cannot give TI.\n"
        "Computed instead: gust factor G = Hi Speed / Wind Speed (Hi Speed = highest ~2.5 s reading in the 30 min), "
        f"and approximate TI = (G - 1) / g with Gaussian peak factor g = {g:.2f} for {30 * 60 / CONFIG['gust_sample_s']:.0f} "
        f"samples. Only for Wind Speed >= {CONFIG['ti_min_speed']} m/s ({feat['ti_approx'].notna().sum()} rows). "
        "This is an indirect estimate; treat it as relative between sectors, not as an IEC TI.")))

    n = CONFIG["n_sectors"]
    tab = F.sector_table(feat, n)
    report.append(show(f"Per-sector statistics, {n} sectors (DESCRIPTIVE, all blocks; "
                       "model inputs will be refitted on train blocks only)", tab.round(3)))
    report.append(show("Rows without a direction (calm '---')", tab.attrs["no_direction_rows"]))
    report.append(show("Weibull fit check (all directions)", pd.Series({
        "share of steps >= 3 m/s, %": round(100 * (feat["wind_speed"] >= 3).mean(), 1),
        "measured mean WPD, W/m2": round(feat["wpd_w_m2"].mean(), 2),
        "WPD from mean speed (wrong way), W/m2": round(0.5 * feat["rho"].mean() * feat["wind_speed"].mean() ** 3, 2),
    })))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "step2_sector_stats.txt").write_text(tab.round(4).to_string(), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, subplot_kw={"projection": "polar"}, figsize=(11, 5))
    theta = np.deg2rad(tab["centre_deg"].to_numpy())
    width = 2 * np.pi / n * 0.9
    for ax, col, title in [(axes[0], "frequency_%", "Frequency of occurrence (%)"),
                           (axes[1], "energy_share_%", "Share of total wind energy (%)")]:
        ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
        ax.bar(theta, tab[col].to_numpy(), width=width, color="#4C78A8", edgecolor="white")
        ax.set_title(title, pad=18)
    fig.suptitle(f"Measured wind rose, all blocks, sensor height, {n} sectors", y=1.04)
    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS / "figures/step2_wind_rose_measured.png", dpi=130, bbox_inches="tight")
    report.append(show("Saved", "features/wind_features.parquet\nresults/step2_sector_stats.txt\n"
                                "results/figures/step2_wind_rose_measured.png"))
    (RESULTS / "step2_features_report.txt").write_text("".join(report), encoding="utf-8")


def step3() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for key in ["sensor_height_m", "hub_height_m", "power_curve"]:
        if CONFIG.get(key) is None:
            sys.exit(f"STOP: CONFIG['{key}'] is not set. Ask the user before building the target.")
    report = []
    pc = CONFIG["power_curve"]
    feat = pd.read_parquet(ROOT / "features/wind_features.parquet")
    tgt = F.build_energy_target(feat, CONFIG)
    tgt.to_parquet(ROOT / "features/wind_target.parquet")

    shear = F.shear_factor(CONFIG["sensor_height_m"], CONFIG["hub_height_m"], CONFIG["shear_alpha"])
    dens = F.density_factor(feat["rho"])
    report.append(show("ASSUMPTIONS (no sensor or turbine data was provided)", (
        f"Sensor height {CONFIG['sensor_height_m']:g} m: ASSUMED (WMO standard), real height unknown.\n"
        f"Hub height {CONFIG['hub_height_m']:g} m, power law alpha = {CONFIG['shear_alpha']:.3f}: "
        f"speeds x {shear:.3f}.\n"
        f"Density normalisation (IEC 61400-12-1): v_eff = v_hub * (rho/1.225)^(1/3), mean factor {dens.mean():.3f}.\n"
        f"Power curve: {pc['name']}: cut-in {pc['v_cut_in']} m/s, rated {pc['rated_kw']:g} kW at "
        f"{pc['v_rated']} m/s, cut-out {pc['v_cut_out']} m/s; cubic ramp between cut-in and rated. "
        "NOT a manufacturer curve.\n"
        "Direction at hub height taken equal to sensor direction (no veer).")))

    n_steps = int(tgt["v_hub"].notna().sum())
    total = tgt["energy_kwh"].sum()
    hours = n_steps * CONFIG["step_hours"]
    report.append(show("Target A: per-step energy (features/wind_target.parquet)", pd.Series({
        "steps": n_steps,
        "mean hub speed (effective), m/s": round(tgt["v_hub_eff"].mean(), 2),
        "max hub speed (effective), m/s": round(tgt["v_hub_eff"].max(), 2),
        "steps above cut-in": int(tgt["above_cut_in"].sum()),
        "share of steps above cut-in, %": round(100 * tgt["above_cut_in"].mean(), 1),
        "share of steps with zero energy, %": round(100 * (tgt["energy_kwh"] == 0).mean(), 1),
        "total energy, MWh": round(total / 1000, 1),
        "capacity factor, %": round(100 * total / (pc["rated_kw"] * hours), 2),
    })))

    n = CONFIG["n_sectors"]
    stats_tab = F.sector_table(feat, n)
    by = tgt.groupby("sector")
    sec = pd.DataFrame({
        "centre_deg": stats_tab["centre_deg"],
        "steps": by.size(),
        "share_above_cut_in_%": 100 * by["above_cut_in"].mean(),
        "energy_kwh": by["energy_kwh"].sum(),
    }).reindex(stats_tab.index)
    sec["energy_share_%"] = 100 * sec["energy_kwh"] / sec["energy_kwh"].sum()
    wb = F.weibull_sector_energy(stats_tab, CONFIG, rho=feat["rho"].mean(), n_steps=n_steps)
    sec = sec.join(wb[["weibull_share_above_cut_in_%", "weibull_energy_kwh"]])
    sec["weibull_energy_share_%"] = 100 * sec["weibull_energy_kwh"] / sec["weibull_energy_kwh"].sum()
    sec["weibull_vs_measured_%"] = 100 * (sec["weibull_energy_kwh"] / sec["energy_kwh"].replace(0, np.nan) - 1)
    report.append(show("Per sector: measured energy (A), time above cut-in, Weibull energy (B) "
                       "[DESCRIPTIVE, all blocks; step 5 refits B on train blocks only]", sec.round(2)))
    report.append(show("Energy in steps with no direction ('---')",
                       round(tgt.loc[tgt["sector"].isna(), "energy_kwh"].sum(), 3)))
    report.append(show("Totals: measured vs Weibull", pd.Series({
        "measured (A), MWh": round(sec["energy_kwh"].sum() / 1000, 1),
        "Weibull (B), MWh": round(sec["weibull_energy_kwh"].sum() / 1000, 1),
    })))
    (RESULTS / "step3_sector_energy.txt").write_text(sec.round(3).to_string(), encoding="utf-8")

    curve = F.generic_power_curve(pc["rated_kw"], pc["v_cut_in"], pc["v_rated"], pc["v_cut_out"])
    vv = np.linspace(0, 27, 541)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(vv, curve(vv), color="#4C78A8")
    axes[0].hist(tgt["v_hub_eff"].dropna(), bins=np.arange(0, 27, 0.5), weights=np.full(n_steps, pc["rated_kw"] / n_steps * 4),
                 color="#bbbbbb", label="hub speeds (scaled histogram)")
    axes[0].set(xlabel="effective hub-height speed (m/s)", ylabel="power (kW)",
                title=f"{pc['name']} and the site's speeds")
    axes[0].legend(frameon=False)
    x = np.arange(n)
    axes[1].bar(x - 0.2, sec["energy_kwh"] / 1000, 0.4, label="measured (A)", color="#4C78A8")
    axes[1].bar(x + 0.2, sec["weibull_energy_kwh"] / 1000, 0.4, label="Weibull (B)", color="#F58518")
    axes[1].set_xticks(x, [f"{d:g}" for d in sec["centre_deg"]], rotation=90)
    axes[1].set(xlabel="sector centre (deg)", ylabel="energy (MWh)", title="Energy per sector, all blocks")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "figures/step3_power_curve_and_sector_energy.png", dpi=130)
    report.append(show("Saved", "features/wind_target.parquet\nresults/step3_sector_energy.txt\n"
                                "results/figures/step3_power_curve_and_sector_energy.png"))
    (RESULTS / "step3_target_report.txt").write_text("".join(report), encoding="utf-8")


def step4() -> None:
    report = []
    feat = pd.read_parquet(ROOT / "features/wind_features.parquet")
    tgt = pd.read_parquet(ROOT / "features/wind_target.parquet")
    df = feat[["block_id", "sector"]].join(tgt[["energy_kwh", "above_cut_in"]])
    df["sub_block"] = M.weekly_sub_blocks(df.index, df["block_id"])
    df["role"] = M.assign_roles(df["sub_block"], CONFIG["test_every"], CONFIG["test_offset"],
                                CONFIG["buffer_steps"])
    df["cv_fold"] = M.cv_fold_ids(df["sub_block"], df["role"], CONFIG["cv_folds"])
    df[["block_id", "sub_block", "role", "cv_fold"]].to_parquet(ROOT / "features/wind_split.parquet")

    report.append(show("Why this split", (
        "The brief asked for the 2024 blocks as test. With the corrected timestamps the record has only "
        "5 blocks, and blocks 1-3 (2024) hold ~68% of rows and nearly all the energy, so training would "
        "never see the easterly monsoon regime. Agreed instead (user decision): cut each block into calendar "
        f"weeks (Mon-Sun; fragments < 1 day merged into a neighbour), hold out every {CONFIG['test_every']}th "
        f"week in time order starting at week {CONFIG['test_offset']} (deterministic, no shuffling), and purge "
        f"{CONFIG['buffer_steps'] // 48} day(s) of rows on each side of every test week so neighbouring "
        "half-hours do not leak across. Test rows are never used for features, tuning or model selection.")))

    roles = df["role"].value_counts().reindex(["train", "buffer", "test"])
    e = df.groupby("role")["energy_kwh"].sum().reindex(roles.index) / 1000
    report.append(show("Rows and energy by role", pd.DataFrame({
        "rows": roles, "rows_%": (100 * roles / len(df)).round(1),
        "energy_mwh": e.round(1), "energy_%": (100 * e / e.sum()).round(1),
        "share_above_cut_in_%": (100 * df.groupby("role")["above_cut_in"].mean()).reindex(roles.index).round(1),
    })))

    tab = M.split_table(df)
    report.append(show(f"Sub-blocks ({len(tab)}; {int((tab['role'] == 'test').sum())} test)", tab.assign(**tab.select_dtypes("number").round(2)).to_string()))

    m = df.groupby([df.index.to_period("M"), "role"]).size().unstack(fill_value=0).reindex(
        columns=["train", "buffer", "test"], fill_value=0)
    report.append(show("Rows per month by role", m))

    sec = df.groupby(["sector", "role"]).size().unstack(fill_value=0).reindex(columns=["train", "test"], fill_value=0)
    sec["test_%"] = (100 * sec["test"] / sec.sum(axis=1)).round(1)
    sec.index = [f"{F.sector_labels(CONFIG['n_sectors'])[int(i)]}" for i in sec.index]
    report.append(show("Steps per sector by role", sec))

    folds = M.blocked_cv_folds(df["sub_block"], df["role"], CONFIG["cv_folds"], CONFIG["buffer_steps"])
    report.append(show("Blocked CV inside train (positional sizes)", pd.DataFrame(
        [{"fold": i, "train_rows": len(a), "val_rows": len(b),
          "val_weeks": int(tab[(tab["role"] == "train") & (tab["cv_fold"] == i)].shape[0])}
         for i, (a, b) in enumerate(folds)]).set_index("fold")))

    (RESULTS / "step4_split.txt").write_text(tab.assign(**tab.select_dtypes("number").round(3)).to_string(), encoding="utf-8")
    report.append(show("Saved", "features/wind_split.parquet (role per row)\nresults/step4_split.txt "
                                "(which sub-block went to train/test, with CV fold)"))
    (RESULTS / "step4_split_report.txt").write_text("".join(report), encoding="utf-8")


def load_step5_frame():
    """Inputs, target and roles; rows whose 3 h of past wind is not inside the
    block are dropped (the first 6 steps of each block)."""
    feat = pd.read_parquet(ROOT / "features/wind_features.parquet")
    tgt = pd.read_parquet(ROOT / "features/wind_target.parquet")
    split = pd.read_parquet(ROOT / "features/wind_split.parquet")
    X = M.build_model_inputs(feat, tgt)
    # calm steps have no direction: encode as (0, 0) rather than dropping them
    for c in ["dir_sin", "dir_cos", "dir_lag1_sin", "dir_lag1_cos"]:
        X[c] = X[c].fillna(0.0)
    ok = X.notna().all(axis=1) & tgt["energy_kwh"].notna()
    dropped = split.loc[~ok, "role"].value_counts().to_dict()
    return feat[ok], tgt[ok], split[ok], X[ok], tgt.loc[ok, "energy_kwh"], dropped


def clip_energy(pred):
    return np.clip(pred, 0, CONFIG["power_curve"]["rated_kw"] * CONFIG["step_hours"])


def step5() -> None:
    import joblib
    from sklearn.base import clone

    report = []
    feat, tgt, split, X, y, dropped = load_step5_frame()
    tr = (split["role"] == "train").to_numpy()
    te = (split["role"] == "test").to_numpy()
    Xtr, ytr = X[tr], y[tr]
    folds = M.blocked_cv_folds(split["sub_block"][tr], split["role"][tr], CONFIG["cv_folds"], CONFIG["buffer_steps"])
    report.append(show("Inputs (forecast of step t; no same-step speed, gust or power density)", (
        f"{list(X.columns)}\n"
        f"Rows used: train {tr.sum()}, test {te.sum()}. Dropped at block starts (no 3 h of past wind): {dropped}.\n"
        "Target: per-step energy (target A), kWh. Tuning: grid search on 5 blocked CV folds of training weeks, "
        "scored by RMSE. MAE was not used for selection because it rewards predicting 0 and biases totals low. "
        "Predictions are clipped to [0, rated x 0.5 h].")))

    pc = CONFIG["power_curve"]
    curve = F.generic_power_curve(pc["rated_kw"], pc["v_cut_in"], pc["v_rated"], pc["v_cut_out"])
    shear = F.shear_factor(CONFIG["sensor_height_m"], CONFIG["hub_height_m"], CONFIG["shear_alpha"])

    def weibull_fit_predict(fit_idx, pred_idx):
        f_fit, f_pred = feat.iloc[fit_idx], feat.iloc[pred_idx]
        params = M.weibull_baseline_fit(f_fit["wind_speed"], f_fit["sector"], CONFIG["n_sectors"], F.fit_weibull_binned)
        pred = M.weibull_baseline_predict(params, f_pred["sector"], f_pred["rho"], CONFIG,
                                          F.weibull_expected_power, curve, shear, F.density_factor)
        return params, pred.to_numpy()

    def scores(y_true, y_pred):
        e = y_pred - y_true
        return {"MAE_kwh": np.mean(np.abs(e)), "RMSE_kwh": np.sqrt(np.mean(e ** 2)),
                "total_err_%": 100 * (y_pred.sum() / y_true.sum() - 1)}

    tr_pos = np.flatnonzero(tr)
    cv_rows, cv_tables, best = [], [], {}
    # references, scored on the same folds
    for name in ["Weibull baseline", "Persistence (extra)"]:
        per_fold = []
        for a, b in folds:
            yt = ytr.to_numpy()[b]
            if name.startswith("Weibull"):
                _, p_ = weibull_fit_predict(tr_pos[a], tr_pos[b])
            else:
                p_ = Xtr["energy_lag1"].to_numpy()[b]
            per_fold.append(scores(yt, p_))
        cv_rows.append({"model": name, **pd.DataFrame(per_fold).mean().to_dict(), "best_params": "-"})

    preds = pd.DataFrame(index=X.index[te])
    preds["y_true"] = y[te].to_numpy()
    preds["sector"] = feat["sector"][te].to_numpy()
    preds["sub_block"] = split["sub_block"][te].to_numpy()
    wb_params, preds["Weibull baseline"] = weibull_fit_predict(tr_pos, np.flatnonzero(te))
    preds["Persistence (extra)"] = X["energy_lag1"][te].to_numpy()
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(wb_params, ROOT / "models/weibull_baseline.pkl")

    for name, est, grid in M.make_estimators(SEED):
        print(f"tuning {name} ...", flush=True)
        model, params, _, cv = M.tune_and_fit(name, est, grid, Xtr, ytr, folds, SEED)
        cv_tables.append(cv)
        per_fold = []
        for a, b in folds:  # CV scores of the chosen settings, all three metrics
            m = clone(model)
            m.fit(Xtr.iloc[a], ytr.iloc[a])
            per_fold.append(scores(ytr.to_numpy()[b], clip_energy(m.predict(Xtr.iloc[b]))))
        cv_rows.append({"model": name, **pd.DataFrame(per_fold).mean().to_dict(), "best_params": params})
        joblib.dump(model, ROOT / f"models/{name.lower()}.pkl")
        preds[name] = clip_energy(model.predict(X[te]))
        best[name] = model

    cvt = pd.DataFrame(cv_rows).set_index("model")
    base = cvt.loc["Weibull baseline", "RMSE_kwh"]
    cvt["RMSE_vs_Weibull_%"] = 100 * (cvt["RMSE_kwh"] / base - 1)
    pd.set_option("display.max_colwidth", 120)
    report.append(show("Blocked CV on training weeks (mean of 5 folds; test weeks untouched)",
                       cvt[["MAE_kwh", "RMSE_kwh", "RMSE_vs_Weibull_%", "total_err_%"]].round(2)))
    report.append(show("Chosen settings", cvt["best_params"].to_string()))
    report.append(show("All grid results (RMSE kWh)", pd.concat(cv_tables).assign(
        RMSE=lambda d: (-d["mean_test_score"]).round(2), sd=lambda d: d["std_test_score"].round(2))[
        ["model", "params", "RMSE", "sd"]].to_string(index=False)))
    report.append(show("Weibull baseline parameters (fitted on train rows only, sensor height)", wb_params.round(3)))

    rf = best["RandomForest"]
    imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    report.append(show("Random forest feature importance (impurity, train)", imp.round(3)))

    preds.to_parquet(ROOT / "features/wind_test_predictions.parquet")
    (RESULTS / "step5_cv_scores.txt").write_text(cvt.round(3).to_string(), encoding="utf-8")
    report.append(show("Saved", "models/*.pkl (git-ignored)\nfeatures/wind_test_predictions.parquet "
                                "(test predictions; NOT scored yet, that is step 6)\nresults/step5_cv_scores.txt"))
    (RESULTS / "step5_models_report.txt").write_text("".join(report), encoding="utf-8")


def step6() -> None:
    report = []
    preds = pd.read_parquet(ROOT / "features/wind_test_predictions.parquet")
    n = CONFIG["n_sectors"]
    labels = F.sector_labels(n)
    models = ["Weibull baseline", "Persistence (extra)", "SVR", "RandomForest", "XGBoost"]

    t = E.metrics_table(preds, models, labels)
    t.to_csv(RESULTS / "wind_metrics.csv", index=False)
    (RESULTS / "wind_metrics.txt").write_text(t.round(3).to_string(index=False), encoding="utf-8")

    ov = t[t["scope"] == "overall"].set_index("model")
    report.append(show(f"TEST weeks, overall ({len(preds)} steps, {preds['sub_block'].nunique()} weeks)",
                       ov[["MAE_kwh", "RMSE_kwh", "RMSE_vs_baseline_%", "measured_mwh", "predicted_mwh",
                           "total_err_%"]].round(2)))

    for metric in ["total_err_%", "RMSE_kwh", "RMSE_vs_baseline_%"]:
        w = t[t["scope"] != "overall"].pivot(index="scope", columns="model", values=metric)
        w = w.reindex(labels)[models]
        if metric == "total_err_%":
            w.insert(0, "measured_mwh", t[(t["model"] == models[0]) & (t["scope"] != "overall")]
                     .set_index("scope")["measured_mwh"].reindex(labels))
            w.insert(0, "n_steps", t[(t["model"] == models[0]) & (t["scope"] != "overall")]
                     .set_index("scope")["n_steps"].reindex(labels))
        report.append(show(f"Per sector: {metric}", w.round(2)))

    sec = E.sector_energy(preds, ["y_true", *models], n)
    share = 100 * sec / sec.sum()
    share.index = labels
    report.append(show("Wind rose: share of test energy per sector (%)", share.round(1)))

    wk = preds.groupby("sub_block")[["y_true", *models]].sum() / 1000
    wk_err = (100 * (wk[models].div(wk["y_true"], axis=0) - 1)).round(1)
    wk_err.insert(0, "measured_mwh", wk["y_true"].round(2))
    report.append(show("Per test week: measured MWh and total error % (shows how few weeks drive the result)", wk_err))

    centres = np.array([float(x) for x in labels])
    E.plot_roses(sec, models, centres, RESULTS / "figures/wind_rose_test_pred_vs_measured.png",
                 "Test weeks: measured vs predicted energy per sector (placeholder 1.5 MW turbine, 80 m hub)")
    report.append(show("WARNING: how far these results can be trusted", (
        "* Single site, single sensor: nothing here transfers to other locations, and turbine/panel "
        "placement cannot be compared across sites with this record.\n"
        "* Short record: 5 blocks, Nov 2023 - Feb 2025, 74.8% of slots, one partial monsoon (Aug 2024 "
        "missing). Test = 10 weeks; 2 monsoon weeks hold most of the test energy, so test totals hinge "
        "on them.\n"
        "* Very low wind: mean 2.4 m/s at the sensor; 71% of steps produce zero energy and the placeholder "
        "turbine's capacity factor is ~2%. Percentage errors in sectors with tiny energy are unstable.\n"
        "* Energy rests on ASSUMPTIONS: 10 m sensor height, 80 m hub, alpha = 1/7, generic 1.5 MW curve "
        "(PLACEHOLDER), site elevation 900 m. Change any of them and every energy figure changes.\n"
        "* Direction: the E-in-monsoon / NW-in-winter pattern is the reverse of Bengaluru climatology; "
        "the vane alignment is unverified. If it is off, the rose is rotated.\n"
        "* Models are short-term (30-min-ahead) forecasts from past wind; they are not a climatology and "
        "do not by themselves give a long-term energy rose.")))
    report.append(show("Saved", "results/wind_metrics.csv (git-ignored by *.csv)\nresults/wind_metrics.txt "
                                "(same table, committed)\nresults/figures/wind_rose_test_pred_vs_measured.png"))
    (RESULTS / "step6_evaluation_report.txt").write_text("".join(report), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--step", type=int, required=True, choices=[1, 2, 3, 4, 5, 6])
    args = p.parse_args()
    set_seeds()
    pd.set_option("display.width", 160)
    {1: step1, 2: step2, 3: step3, 4: step4, 5: step5, 6: step6}[args.step]()


if __name__ == "__main__":
    main()

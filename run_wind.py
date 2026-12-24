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
    # The logger clock was also wrong in two periods; ts_corrected fixes them
    # (see validate.CLOCK_FIXES).
    "timestamp_source": "ts_corrected",
    "timestamp_label": "end",   # logger stamps the end of each 30-min interval
    # 16 sectors = native resolution of the 16-point compass labels.
    "n_sectors": 16,
    # Bar is sea-level-reduced (mmHg); corrected back to station pressure.
    # The vane is mounted backwards: step 13 compares it with ERA5 and NASA POWER.
    # Added to every logged direction; the logged value is kept beside it.
    "vane_turn_deg": 180.0,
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

# Step 7: sensitivity scenarios. Same data and split; only the assumptions change.
TURBINES = {
    "1.5 MW @ 80 m": {"hub_height_m": 80.0, "power_curve": CONFIG["power_curve"]},
    # PLACEHOLDER generic small turbine (not a real model)
    "10 kW @ 20 m": {"hub_height_m": 20.0, "power_curve": {
        "name": "generic 10 kW (PLACEHOLDER)", "rated_kw": 10.0,
        "v_cut_in": 2.5, "v_rated": 11.0, "v_cut_out": 25.0}},
}
SENSITIVITY = {"sensor_height_m": [10.0, 3.0], "shear_alpha": [1 / 7, 0.25]}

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

    df = V.correct_clock(V.parse_timestamps(raw))
    (DATA / "raw").mkdir(parents=True, exist_ok=True)
    df.astype({"Date": "string", "Time": "string"}).to_parquet(DATA / "raw/wind_raw.parquet", index=False)

    report.append(show("TIMESTAMP OFFSET TABLE: Datetime - (Date + Time)", V.offset_table(df)))
    report.append(show("Example rows per offset", V.offset_examples(df).to_string(index=False)))

    df, blank = V.drop_blank_rows(df)
    report.append(show("Blank rows dropped", blank[["row_id", "Date", "Time", "Datetime"]].to_string(index=False)
                       if len(blank) else "none"))

    report.append(show("Clock fixes applied to Date + Time", "\n".join(
        f"rows {a}-{b} (logged from {s}): {h:+d} h. {why}" for a, b, s, h, why in V.CLOCK_FIXES)))
    for ts in ["ts_date_time", "ts_corrected"]:
        report.append(show(f"Clock check with {ts}: daylight midpoint minus solar noon (h, should be ~0)",
                           V.clock_check(df, ts, CONFIG["site"]["lon"])))

    df, checks = V.apply_checks(df)
    report.append(show("Validation checks (values set to NaN, rows kept)", checks.to_string(index=False)))

    bad = df[df["any_flag"]][["row_id", "Datetime", "Wind Dir label", "Hi Dir label",
                               "Wind Speed", "Temp Out", "Bar"]]
    report.append(show(f"Flagged rows ({len(bad)})", bad.to_string(index=False) if len(bad) else "none"))
    report.append(show("Wind Samp (samples per 30-min record)", V.wind_samp_summary(df)))
    trend, hits = V.trend_checks(df, "ts_corrected", 1.0)
    report.append(show("Trend checks: sudden jumps and stuck sensors (flag only, values kept)", trend.to_string(index=False)))
    if len(hits):
        ev = hits.assign(day=hits["time"].dt.date).groupby(["check", "day"]).agg(rows=("time", "size"), first=("time", "min"),
                                                                                 largest=("value", lambda v: v.loc[v.abs().idxmax()]))
        report.append(show("   Days flagged", ev))
        # A stuck vane would freeze the gust direction too, so compare the two.
        stuck = df["ts_corrected"].isin(hits.loc[hits["check"].str.startswith("wind direction"), "time"])
        east = (df["Wind Dir"] == 90) & (df["Wind Speed"] > 2)
        cmp = pd.DataFrame({name: 100 * df.loc[m, "Hi Dir label"].astype("string").value_counts(normalize=True)
                            for name, m in [("long steady runs", stuck), ("other east wind > 2 m/s", east & ~stuck)]})
        report.append(show("   Was the vane stuck? Gust direction (% of rows) while the mean direction is E",
                           cmp.fillna(0).sort_values("long steady runs", ascending=False).head(6).round(1)))

    for ts in ["ts_datetime", "ts_date_time", "ts_corrected"]:
        report.append(show(f"Monthly coverage using {ts}", V.monthly_coverage(df, ts)))
        blocks = V.find_blocks(df[ts])
        report.append(show(f"Contiguous blocks using {ts}",
                           f"{len(blocks)} blocks; rows per block: "
                           f"median {blocks['rows'].median():.0f}, min {blocks['rows'].min()}, "
                           f"max {blocks['rows'].max()}"))
        rec = V.recovery_rate(df, ts)
        report.append(show(f"Data recovery rate using {ts}", pd.Series(rec)))

    rec = V.recovery_rate(df, "ts_corrected")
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
        vals = tab[col].to_numpy()
        # Greens: light for small values, dark for large ones (start at 0.25 so the smallest bars stay visible).
        norm = plt.Normalize(0, vals.max())
        cmap = plt.cm.colors.LinearSegmentedColormap.from_list("greens", plt.cm.Greens(np.linspace(0.25, 1, 256)))
        ax.bar(theta, vals, width=width, color=cmap(norm(vals)), edgecolor="white")
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.6, pad=0.1, label="%")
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
    # Weeks are cut on the logged clock, as in the first version, so that the
    # same rows stay held out after the clock correction. Buffers below use the
    # corrected time (two logged blocks turned out to be adjacent).
    logged = pd.DatetimeIndex(feat["ts_logged"])
    lb = pd.Series((logged.to_series().diff() != pd.Timedelta("30min")).cumsum().to_numpy() - 1, index=logged)
    df["sub_block"] = M.weekly_sub_blocks(logged, lb).to_numpy()
    df["role"] = M.assign_roles(df["sub_block"], CONFIG["test_every"], CONFIG["test_offset"],
                                CONFIG["buffer_steps"])
    df["cv_fold"] = M.cv_fold_ids(df["sub_block"], df["role"], CONFIG["cv_folds"])
    df[["block_id", "sub_block", "role", "cv_fold"]].to_parquet(ROOT / "features/wind_split.parquet")

    report.append(show("Why this split", (
        "The brief asked for the 2024 blocks as test. The record has only 5 contiguous blocks, and 2024 holds "
        "most of the rows and nearly all the energy, so training would never see the westerly monsoon "
        "regime. Agreed instead (user decision): cut each block into calendar "
        f"weeks (Mon-Sun; fragments < 1 day merged into a neighbour), hold out every {CONFIG['test_every']}th "
        f"week in time order starting at week {CONFIG['test_offset']} (deterministic, no shuffling), and purge "
        f"{CONFIG['buffer_steps'] // 48} day(s) of rows on each side of every test week so neighbouring "
        "half-hours do not leak across. Weeks are cut on the logged clock, so the held-out rows stayed the same "
        "after the clock correction. Test rows are never used for features, tuning or model selection.")))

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
    models += [m for m in ("LSTM", "MLP") if m in preds.columns]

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
        f"* Direction: logged directions are turned {CONFIG['vane_turn_deg']:g} deg because the vane is mounted backwards "
        "(step 13). The remaining alignment is uncertain by about 20 deg, roughly one sector.\n"
        "* Models are short-term (30-min-ahead) forecasts from past wind; they are not a climatology and "
        "do not by themselves give a long-term energy rose.")))
    report.append(show("Saved", "results/wind_metrics.csv (git-ignored by *.csv)\nresults/wind_metrics.txt "
                                "(same table, committed)\nresults/figures/wind_rose_test_pred_vs_measured.png"))
    (RESULTS / "step6_evaluation_report.txt").write_text("".join(report), encoding="utf-8")


def step7() -> None:
    """Sensitivity of energy and of the model comparison to the assumptions
    that have no data behind them (sensor height, shear, turbine)."""
    import copy
    import itertools

    import joblib
    from sklearn.base import clone

    report = []
    feat_all = pd.read_parquet(ROOT / "features/wind_features.parquet")
    split_all = pd.read_parquet(ROOT / "features/wind_split.parquet")
    templates = {n: joblib.load(ROOT / f"models/{n.lower()}.pkl") for n in ["RandomForest", "XGBoost"]}

    rows = []
    for (tname, tcfg), h, a in itertools.product(TURBINES.items(), SENSITIVITY["sensor_height_m"],
                                                 SENSITIVITY["shear_alpha"]):
        cfg = copy.deepcopy(CONFIG)
        cfg.update(copy.deepcopy(tcfg))
        cfg["sensor_height_m"], cfg["shear_alpha"] = h, a
        pc = cfg["power_curve"]
        print(f"scenario: {tname}, sensor {h:g} m, alpha {a:.3f}", flush=True)

        tgt = F.build_energy_target(feat_all, cfg)
        hours = tgt["energy_kwh"].notna().sum() * cfg["step_hours"]
        total = tgt["energy_kwh"].sum()
        by_sec = tgt.groupby("sector")["energy_kwh"].sum()
        row = {
            "turbine": tname, "sensor_m": h, "alpha": round(a, 3),
            "speed_factor": round(F.shear_factor(h, cfg["hub_height_m"], a), 3),
            "mean_hub_speed": tgt["v_hub_eff"].mean(),
            "above_cut_in_%": 100 * tgt["above_cut_in"].mean(),
            "zero_energy_%": 100 * (tgt["energy_kwh"] == 0).mean(),
            "energy_MWh_record": total / 1000,
            "energy_MWh_per_year": total / 1000 / hours * 8760,
            "capacity_factor_%": 100 * total / (pc["rated_kw"] * hours),
            "W_sector_share_%": 100 * by_sec.get(12, 0) / by_sec.sum(),
            "WNW_sector_share_%": 100 * by_sec.get(13, 0) / by_sec.sum(),
        }

        # model comparison on this scenario's target, same split, step-5 settings (not retuned)
        X = M.build_model_inputs(feat_all, tgt)
        for c in ["dir_sin", "dir_cos", "dir_lag1_sin", "dir_lag1_cos"]:
            X[c] = X[c].fillna(0.0)
        ok = (X.notna().all(axis=1) & tgt["energy_kwh"].notna()).to_numpy()
        feat, split, X, y = feat_all[ok], split_all[ok], X[ok], tgt["energy_kwh"][ok]
        tr = (split["role"] == "train").to_numpy()
        te = (split["role"] == "test").to_numpy()
        cap = pc["rated_kw"] * cfg["step_hours"]
        yt = y[te].to_numpy()
        preds = {"Weibull": M.weibull_fit_predict(feat, np.flatnonzero(tr), np.flatnonzero(te), cfg, F)[1],
                 "Persistence": X["energy_lag1"][te].to_numpy()}
        for name, tmpl in templates.items():
            m = clone(tmpl)
            m.fit(X[tr], y[tr])
            preds[name] = np.clip(m.predict(X[te]), 0, cap)
        rmse = {k: np.sqrt(np.mean((p - yt) ** 2)) for k, p in preds.items()}
        for k, p in preds.items():
            row[f"nRMSE_{k}_%"] = 100 * rmse[k] / cap   # RMSE as % of one step at rated power
            row[f"total_err_{k}_%"] = 100 * (p.sum() / yt.sum() - 1)
        best = min(["RandomForest", "XGBoost"], key=rmse.get)
        row["best_model"] = best
        row["best_vs_Weibull_RMSE_%"] = 100 * (rmse[best] / rmse["Weibull"] - 1)
        row["best_vs_Persistence_RMSE_%"] = 100 * (rmse[best] / rmse["Persistence"] - 1)
        rows.append(row)

    t = pd.DataFrame(rows)
    t.to_csv(RESULTS / "wind_sensitivity.csv", index=False)
    (RESULTS / "wind_sensitivity.txt").write_text(t.round(3).to_string(index=False), encoding="utf-8")
    pd.set_option("display.max_columns", 50)
    key = ["turbine", "sensor_m", "alpha", "speed_factor"]
    report.append(show("What changes (same data, same split; base case = 1.5 MW @ 80 m, sensor 10 m, alpha 0.143)", (
        "Sensor height {10 m (WMO), 3 m (short station pole)} x shear alpha {1/7 open terrain, 0.25 suburban/urban} "
        "x turbine {generic 1.5 MW at 80 m, generic 10 kW at 20 m}; both turbines are PLACEHOLDERS. "
        "Models: random forest and XGBoost refitted per scenario with the step-5 settings (not retuned; SVR "
        "left out for run time), scored on the same 10 test weeks. Site elevation is not varied: "
        "+-50 m changes density by ~0.6% and energy by <1%.")))
    report.append(show("Energy under each scenario", t[key + ["mean_hub_speed", "above_cut_in_%", "zero_energy_%",
                       "energy_MWh_per_year", "capacity_factor_%", "W_sector_share_%", "WNW_sector_share_%"]]
                       .round(2).to_string(index=False)))
    report.append(show("Model comparison under each scenario (test weeks)", t[key[:3] + [
        "nRMSE_Weibull_%", "nRMSE_Persistence_%", "nRMSE_RandomForest_%", "nRMSE_XGBoost_%", "best_model",
        "best_vs_Weibull_RMSE_%", "best_vs_Persistence_RMSE_%", "total_err_Weibull_%",
        "total_err_RandomForest_%", "total_err_XGBoost_%"]].round(2).to_string(index=False)))
    rng = t.groupby("turbine").agg(cf_min=("capacity_factor_%", "min"), cf_max=("capacity_factor_%", "max"),
                                    mwh_min=("energy_MWh_per_year", "min"), mwh_max=("energy_MWh_per_year", "max"),
                                    W_share_min=("W_sector_share_%", "min"), W_share_max=("W_sector_share_%", "max"))
    report.append(show("Ranges across sensor height and shear, per turbine", rng.round(2)))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, tname in zip(axes, TURBINES):
        d = t[t["turbine"] == tname].reset_index(drop=True)
        lab = [f"{h:g} m, a={a:.2f}" for h, a in zip(d["sensor_m"], d["alpha"])]
        ax.bar(range(len(d)), d["capacity_factor_%"], color="#4C78A8")
        ax.set_xticks(range(len(d)), lab, rotation=20)
        ax.set(title=f"{tname} (PLACEHOLDER)", ylabel="capacity factor (%)", xlabel="sensor height, shear alpha")
        for i, v in enumerate(d["capacity_factor_%"]):
            ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    fig.suptitle("Sensitivity of capacity factor to the unknown sensor height and shear")
    fig.tight_layout()
    fig.savefig(RESULTS / "figures/step7_sensitivity_capacity_factor.png", dpi=130)
    report.append(show("Saved", "results/wind_sensitivity.txt (committed), results/wind_sensitivity.csv "
                                "(git-ignored)\nresults/figures/step7_sensitivity_capacity_factor.png"))
    (RESULTS / "step7_sensitivity_report.txt").write_text("".join(report), encoding="utf-8")


def step8() -> None:
    """LSTM on the same information, split and CV as step 5."""
    import os
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import joblib

    report = []
    feat_all = pd.read_parquet(ROOT / "features/wind_features.parquet")
    tgt_all = pd.read_parquet(ROOT / "features/wind_target.parquet")
    feat, tgt, split, X, y, _ = load_step5_frame()   # same rows as the other models
    tr = (split["role"] == "train").to_numpy()
    te = (split["role"] == "test").to_numpy()
    cap = CONFIG["power_curve"]["rated_kw"] * CONFIG["step_hours"]
    seq, now = M.build_sequences(feat_all, tgt_all, X.index)
    yv = (y.to_numpy(dtype="float32") / cap)  # target scaled to [0, 1]
    seq_tr, now_tr, y_tr = seq[tr], now[tr], yv[tr]
    folds = M.blocked_cv_folds(split["sub_block"][tr], split["role"][tr], CONFIG["cv_folds"], CONFIG["buffer_steps"])

    report.append(show("LSTM setup", (
        f"History: {M.SEQ_LEN} past steps (3 h) of {M.SEQ_COLS}, taken only within the same block.\n"
        f"Current step: {M.NOW_COLS} (no wind speed, gust or energy at t).\n"
        "Network: LSTM(units) on history -> concat current-step inputs -> Dense(32, relu) -> Dense(1, linear), "
        "clipped to >= 0 (v2; v1 used a relu output that died, see step8_lstm_v1_report.txt). "
        "Inputs standardised with training-fold statistics; target divided by rated energy per step. "
        "MSE loss (matches RMSE). Tuning: same 5 blocked CV folds, early stopping on the validation fold "
        "(patience 8); the final model is trained on all training rows for the median best epoch. Seed 42. "
        f"Rows: train {tr.sum()}, test {te.sum()} (same as step 5).")))

    grid = [{"units": u, "lr": lr} for u in [16, 32] for lr in [1e-3, 3e-3]]
    cv_rows = []
    for g in grid:
        fold_rmse, epochs = [], []
        for a, b in folds:
            sc = M.SeqScaler().fit(seq_tr[a], now_tr[a])
            sa, na = sc.transform(seq_tr[a], now_tr[a])
            sb, nb = sc.transform(seq_tr[b], now_tr[b])
            m, ep = M.fit_lstm(sa, na, y_tr[a], g["units"], g["lr"], 80, SEED, sb, nb, y_tr[b])
            p_ = np.clip(m.predict([sb, nb], verbose=0).ravel(), 0, 1)
            fold_rmse.append(np.sqrt(np.mean((p_ - y_tr[b]) ** 2)) * cap)
            epochs.append(ep)
        cv_rows.append({**g, "cv_RMSE_kwh": np.mean(fold_rmse), "sd": np.std(fold_rmse),
                        "median_best_epoch": int(np.median(epochs))})
        print(f"  {g}: CV RMSE {np.mean(fold_rmse):.2f} kWh", flush=True)
    cv = pd.DataFrame(cv_rows)
    best = cv.loc[cv["cv_RMSE_kwh"].idxmin()]
    report.append(show("Blocked CV on training weeks (RMSE kWh; the other models are in "
                       "results/step5_cv_scores.txt)",
                       cv.assign(lr=cv["lr"].map("{:g}".format)).round(2).to_string(index=False)))

    sc = M.SeqScaler().fit(seq_tr, now_tr)
    s_all, n_all = sc.transform(seq, now)
    model, _ = M.fit_lstm(s_all[tr], n_all[tr], y_tr, int(best["units"]), float(best["lr"]),
                          int(best["median_best_epoch"]), SEED)
    model.save(ROOT / "models/lstm.keras")
    joblib.dump(sc, ROOT / "models/lstm_scaler.pkl")
    pred = np.clip(model.predict([s_all[te], n_all[te]], verbose=0).ravel(), 0, 1) * cap

    preds = pd.read_parquet(ROOT / "features/wind_test_predictions.parquet")
    preds["LSTM"] = pd.Series(pred, index=X.index[te]).reindex(preds.index).to_numpy()
    preds.to_parquet(ROOT / "features/wind_test_predictions.parquet")
    report.append(show("Chosen", f"units {int(best['units'])}, lr {best['lr']:g}, "
                                 f"{int(best['median_best_epoch'])} epochs; test predictions added to step 6"))
    (RESULTS / "step8_lstm_report.txt").write_text("".join(report), encoding="utf-8")
    print("\nRe-running step 6 with the LSTM included ...")
    step6()


def step9() -> None:
    """Per-sector wind table for the combined wind + solar placement step."""
    import copy
    import itertools
    import json

    feat = pd.read_parquet(ROOT / "features/wind_features.parquet")
    n = CONFIG["n_sectors"]
    stats_tab = F.sector_table(feat, n)
    tgt = F.build_energy_target(feat, CONFIG)
    hours = tgt["energy_kwh"].notna().sum() * CONFIG["step_hours"]

    out = pd.DataFrame(index=stats_tab.index)
    out["direction"] = V.COMPASS_16 if n == 16 else [f"{c:g}" for c in stats_tab["centre_deg"]]
    out["centre_deg"] = stats_tab["centre_deg"]
    out["frequency_pct"] = stats_tab["frequency_%"]
    out["mean_speed_ms_sensor"] = stats_tab["mean_speed"]
    out["weibull_k"] = stats_tab["weibull_k"]
    out["weibull_A_ms_sensor"] = stats_tab["weibull_A"]
    out["wind_power_density_wm2_sensor"] = stats_tab["mean_wpd_w_m2"]
    out["wind_energy_share_pct_sensor"] = stats_tab["energy_share_%"]
    g = tgt.groupby("sector")
    out["time_above_cut_in_pct"] = 100 * g["above_cut_in"].mean()
    e = g["energy_kwh"].sum().reindex(out.index, fill_value=0)
    out["turbine_energy_share_pct"] = 100 * e / e.sum()
    out["turbine_energy_mwh_per_year"] = e / 1000 / hours * 8760

    # range of each sector's turbine-energy share over the step-7 scenarios
    shares = []
    for (tname, tcfg), h, a in itertools.product(TURBINES.items(), SENSITIVITY["sensor_height_m"],
                                                 SENSITIVITY["shear_alpha"]):
        cfg = copy.deepcopy(CONFIG); cfg.update(copy.deepcopy(tcfg))
        cfg["sensor_height_m"], cfg["shear_alpha"] = h, a
        es = F.build_energy_target(feat, cfg).groupby("sector")["energy_kwh"].sum().reindex(out.index, fill_value=0)
        shares.append(100 * es / es.sum())
    shares = pd.concat(shares, axis=1)
    out["turbine_energy_share_pct_min"] = shares.min(axis=1)
    out["turbine_energy_share_pct_max"] = shares.max(axis=1)
    out = out.round(4)

    pc = CONFIG["power_curve"]
    meta = {
        "site": {"lat": CONFIG["site"]["lat"], "lon": CONFIG["site"]["lon"],
                 "elevation_m_assumed": CONFIG["site_elevation_m"]},
        "period": f"{feat.index.min()} to {feat.index.max()} (interval-end stamps, 5 blocks, 74.8% of 30-min slots)",
        "n_sectors": n, "sector_width_deg": 360 / n, "sector_0_centred_on": "north",
        "direction_convention": f"direction the wind blows FROM; logged value + {CONFIG['vane_turn_deg']:g} deg (vane mounted backwards, step 13)",
        "assumptions": {
            "sensor_height_m": f"{CONFIG['sensor_height_m']:g} (ASSUMED)",
            "hub_height_m": f"{CONFIG['hub_height_m']:g} (PLACEHOLDER)",
            "shear_alpha": round(CONFIG["shear_alpha"], 4),
            "turbine": f"{pc['name']}: cut-in {pc['v_cut_in']}, rated {pc['rated_kw']:g} kW at {pc['v_rated']}, "
                       f"cut-out {pc['v_cut_out']} m/s",
            "air_density": "station pressure from sea-level Bar (hypsometric), rho = P/(R_d T), dry air",
        },
        "columns": {
            "frequency_pct": "share of 30-min steps from this sector",
            "mean_speed_ms_sensor / weibull_*": "at sensor height; Weibull by interval-censored MLE on all data",
            "wind_power_density_wm2_sensor": "mean of 0.5 rho v^3 per step, at sensor height",
            "wind_energy_share_pct_sensor": "sector share of total wind power at the sensor (turbine-independent)",
            "time_above_cut_in_pct": "share of the sector's steps with hub speed >= cut-in (placeholder turbine)",
            "turbine_energy_*": "placeholder turbine; per year = record extrapolated to 8760 h (indicative)",
            "turbine_energy_share_pct_min/max": "range over the 8 step-7 scenarios",
        },
        "caveats": [
            "single site, single sensor, short record with one partial monsoon (Aug 2024 missing)",
            "very low wind: mean 2.4 m/s at the sensor",
            "energy depends on placeholder sensor height, hub height, shear and turbine (see step 7)",
            "logged directions turned 180 deg after comparison with ERA5 and NASA POWER; remaining alignment "
            "uncertainty about 20 deg (one sector)",
        ],
        "sectors": out.reset_index().to_dict(orient="records"),
    }
    (RESULTS / "wind_rose_export.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    out.to_csv(RESULTS / "wind_rose_export.csv")
    show("Wind rose export (results/wind_rose_export.json, committed; .csv copy git-ignored)", out.to_string())


def step11() -> None:
    """Plain-language accuracy: hit rates of the forecasts and the reliability
    of the energy wind rose. Writes results/wind_accuracy.json for the README
    and the web page."""
    import json

    report = []
    preds = pd.read_parquet(ROOT / "features/wind_test_predictions.parquet")
    models = [m for m in ["RandomForest", "XGBoost", "LSTM", "MLP", "SVR", "Persistence (extra)", "Weibull baseline"]
              if m in preds.columns]
    acc = E.accuracy_summary(preds, models)
    report.append(show(f"How often the forecast is close (test: {acc.attrs['n_steps']} half-hours in "
                       f"{acc.attrs['n_weeks']} weeks; {acc.attrs['n_producing']} with >= 5 kWh)", acc.round(2)))

    feat = pd.read_parquet(ROOT / "features/wind_features.parquet")
    tgt = pd.read_parquet(ROOT / "features/wind_target.parquet")
    split = pd.read_parquet(ROOT / "features/wind_split.parquet")
    names = V.COMPASS_16 if CONFIG["n_sectors"] == 16 else F.sector_labels(CONFIG["n_sectors"])
    rose_e = E.rose_bootstrap(split["sub_block"], feat["sector"], tgt["energy_kwh"], CONFIG["n_sectors"])
    rose_t = E.rose_bootstrap(split["sub_block"], feat["sector"], pd.Series(1.0, index=feat.index), CONFIG["n_sectors"])
    rose = pd.DataFrame({"direction": names,
                         "time_pct": rose_t["share_pct"], "time_p05": rose_t["p05"], "time_p95": rose_t["p95"],
                         "energy_pct": rose_e["share_pct"], "energy_p05": rose_e["p05"], "energy_p95": rose_e["p95"],
                         "energy_top_pct": rose_e["top_pct"]})
    report.append(show("Energy wind rose reliability (all 49 weeks resampled 2000x; 90% range)", rose.round(1).to_string()))

    per = np.where(feat.index < pd.Timestamp("2024-07-01"), "Nov 2023 - Jun 2024", "Jul 2024 - Feb 2025")
    halves = (pd.DataFrame({"p": per, "s": feat["sector"], "e": tgt["energy_kwh"]})
              .pivot_table(index="s", columns="p", values="e", aggfunc="sum", fill_value=0))
    halves = 100 * halves / halves.sum()
    halves.index = [names[int(i)] for i in halves.index]
    report.append(show("Energy share by period (does the rose hold in both halves?)", halves.round(1)))

    sens = pd.read_csv(RESULTS / "wind_sensitivity.csv") if (RESULTS / "wind_sensitivity.csv").exists() else None
    out = {
        "test": acc.attrs,
        "models": acc.round(2).reset_index().to_dict(orient="records"),
        "rose": rose.round(2).to_dict(orient="records"),
        "halves": {c: halves[c].round(2).to_dict() for c in halves.columns},
        "top_share_range_over_assumptions": (
            [round(float(sens["W_sector_share_%"].min()), 1), round(float(sens["W_sector_share_%"].max()), 1)]
            if sens is not None else None),
        "definitions": {
            "within_X": "|predicted - measured| <= max(X% of measured, a small kWh floor), per half-hour",
            "produce_or_not_correct": "predicted and measured agree on >= 5 kWh vs < 5 kWh",
            "producing_steps_within_25pct": "only half-hours with >= 5 kWh measured",
            "total_energy_accuracy": "100 - |% error| of the summed test energy",
            "rose interval": "5th-95th percentile over 2000 resamples of whole weeks; weeks treated as "
                             "independent, so a lower bound on the real uncertainty",
        },
    }
    (RESULTS / "wind_accuracy.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    report.append(show("Saved", "results/wind_accuracy.json (used by the README and web/index.html)"))
    (RESULTS / "step11_accuracy_report.txt").write_text("".join(report), encoding="utf-8")


def step10() -> None:
    """Refresh the data embedded in web/index.html (the browser calculator):
    counts and mean air density per month x sector x logged speed, plus the
    per-sector Weibull fits. The page computes everything else itself."""
    import json
    import re

    f = pd.read_parquet(ROOT / "features/wind_features.parquet")
    months = sorted(f.index.to_period("M").unique())
    mi = {m: i for i, m in enumerate(months)}
    d = pd.DataFrame({"m": f.index.to_period("M").map(mi), "s": f["sector"].fillna(-1).astype(int),
                      "v": f["wind_speed"].round(1), "r": f["rho"]})
    g = d.groupby(["m", "s", "v"])["r"].agg(["size", "mean"]).reset_index()
    tab = F.sector_table(f, CONFIG["n_sectors"])
    data = {"months": [str(m) for m in months], "slots": [m.days_in_month * 48 for m in months],
            "rec": [[int(a), int(b), float(c), int(n), round(float(r), 4)] for a, b, c, n, r in g.itertuples(index=False)],
            "weibull": [[round(k, 4), round(a, 4)] for k, a in zip(tab["weibull_k"], tab["weibull_A"])],
            "step_hours": CONFIG["step_hours"], "n_steps": int(len(f))}
    page = ROOT / "web/index.html"
    html = page.read_text(encoding="utf-8")
    blob = json.dumps(data, separators=(",", ":"))
    html, n = re.subn(r'(<script id="data" type="application/json">).*?(</script>)',
                      lambda m: m.group(1) + blob + m.group(2), html, flags=re.S)
    if n != 1:
        sys.exit("web/index.html: data block not found")
    acc_file = RESULTS / "wind_accuracy.json"
    if acc_file.exists():
        acc = json.dumps(json.loads(acc_file.read_text(encoding="utf-8")), separators=(",", ":"))
        html, n = re.subn(r'(<script id="acc" type="application/json">).*?(</script>)',
                          lambda m: m.group(1) + acc + m.group(2), html, flags=re.S)
        if n != 1:
            sys.exit("web/index.html: accuracy block not found")
    page.write_text(html, encoding="utf-8")
    show("Web calculator data refreshed", f"{len(data['rec'])} cells, {len(blob)} bytes -> web/index.html")


def step12() -> None:
    """MLP on the same inputs, split and CV as step 5; von Mises wind directions."""
    import warnings
    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    report = []
    feat, tgt, split, X, y, _ = load_step5_frame()
    tr, te = (split["role"] == "train").to_numpy(), (split["role"] == "test").to_numpy()
    folds = M.blocked_cv_folds(split["sub_block"][tr], split["role"][tr], CONFIG["cv_folds"], CONFIG["buffer_steps"])
    est, grid = M.make_mlp(SEED)
    model, best, rmse, cv = M.tune_and_fit("MLP", est, grid, X[tr], y[tr], folds, SEED)
    joblib.dump(model, ROOT / "models/mlp.pkl")
    cv["RMSE"] = -cv["mean_test_score"]
    report.append(show("MLP: blocked CV on training weeks (RMSE kWh)", cv.assign(
        params=cv["params"].map(lambda p: {k.split("__")[-1]: v for k, v in p.items()}))[["params", "RMSE", "std_test_score"]]
        .sort_values("RMSE").round(2).to_string(index=False)))
    report.append(show("   Other models' CV scores", (RESULTS / "step5_cv_scores.txt").read_text(encoding="utf-8")))
    preds = pd.read_parquet(ROOT / "features/wind_test_predictions.parquet")
    preds["MLP"] = pd.Series(clip_energy(model.predict(X[te])), index=X.index[te]).reindex(preds.index).to_numpy()
    preds.to_parquet(ROOT / "features/wind_test_predictions.parquet")
    names = ["Weibull baseline", "Persistence (extra)", "SVR", "RandomForest", "XGBoost", "LSTM", "MLP"]
    e = preds[names].sub(preds["y_true"], axis=0)
    report.append(show("Test weeks", pd.DataFrame({"RMSE_kwh": (e ** 2).mean() ** 0.5, "MAE_kwh": e.abs().mean(),
                                                   "r2": 1 - (e ** 2).sum() / ((preds["y_true"] - preds["y_true"].mean()) ** 2).sum(),
                                                   "total_err_%": 100 * e.sum() / preds["y_true"].sum()}).round(3)))

    # Is the MLP really better than the forest? Same folds, several seeds, and weeks resampled.
    from sklearn.base import clone
    def fold_rmse(m):
        out = []
        for a, b in folds:
            f_ = clone(m).fit(X[tr].iloc[a], y[tr].iloc[a])
            out.append(float(np.sqrt(np.mean((clip_energy(f_.predict(X[tr].iloc[b])) - y[tr].to_numpy()[b]) ** 2))))
        return out
    cvs = {"RandomForest": fold_rmse(joblib.load(ROOT / "models/randomforest.pkl")),
           "XGBoost": fold_rmse(joblib.load(ROOT / "models/xgboost.pkl"))}
    for s_ in range(SEED, SEED + 5):
        cvs[f"MLP seed {s_}"] = fold_rmse(clone(model).set_params(regressor__mlpregressor__random_state=s_))
    cvs = pd.DataFrame(cvs, index=[f"fold {i + 1}" for i in range(len(folds))]).T
    cvs.insert(0, "mean", cvs.mean(axis=1))
    report.append(show("Same training folds, RMSE kWh (predictions clipped the same way)", cvs.round(2)))
    wk = (preds[["MLP", "RandomForest"]].sub(preds["y_true"], axis=0) ** 2).groupby(preds["sub_block"]).agg(["sum", "size"])
    sq = np.stack([wk["MLP"]["sum"], wk["RandomForest"]["sum"], wk["MLP"]["size"]], axis=1).astype(float)
    pick = np.random.default_rng(SEED).integers(0, len(sq), (2000, len(sq)))
    t_ = sq[pick].sum(axis=1)
    gap = np.sqrt(t_[:, 0] / t_[:, 2]) - np.sqrt(t_[:, 1] / t_[:, 2])
    report.append(show("Test weeks resampled 2000x: MLP RMSE minus random forest RMSE (kWh)",
                       f"90% range {np.percentile(gap, 5):.2f} to {np.percentile(gap, 95):.2f}; MLP better in {100 * (gap < 0).mean():.0f}% of resamples"))

    # von Mises: number of curves chosen on held-out training weeks, then fitted to the whole record
    n = CONFIG["n_sectors"]
    feat = pd.read_parquet(ROOT / "features/wind_features.parquet")
    split = pd.read_parquet(ROOT / "features/wind_split.parquet")
    blow = (feat["sector"].notna() & (feat["wind_speed"] > 0)).to_numpy()
    sec = feat["sector"].fillna(-1).astype(int).to_numpy()
    count = lambda m, w=None: np.bincount(sec[m & blow], weights=None if w is None else w[m & blow], minlength=n).astype(float)
    fold = split["cv_fold"].to_numpy()
    train = (split["role"] == "train").to_numpy()
    rows = []
    for k in range(1, 6):
        ll = []
        for f in range(CONFIG["cv_folds"]):
            q = F.fit_von_mises(count(train & (fold != f)), k, SEED)
            c = count(train & (fold == f))
            ll.append(float(np.sum(c * np.log(F._vm_bins(q, k, n))) / c.sum()))
        rows.append({"curves": k, "held_out_log_likelihood": np.mean(ll)})
    ks = pd.DataFrame(rows).set_index("curves")
    k = int(ks["held_out_log_likelihood"].idxmax())
    report.append(show("von Mises mixture: how many curves? (held-out training weeks; higher is better)", ks.round(4)))
    report.append(f"Evenly spread directions would score {-np.log(n):.4f}. Chosen: {k} curve(s).\n")
    en = pd.read_parquet(ROOT / "features/wind_target.parquet")["energy_kwh"].fillna(0).to_numpy()
    every = np.ones(len(feat), bool)
    fits, fig = {}, plt.figure(figsize=(11, 5.2))
    for i, (name, w) in enumerate([("time", None), ("energy", en)]):
        c = count(every, w)
        q = F.fit_von_mises(c, k, SEED)
        p, share = F._vm_bins(q, k, n), c / c.sum()
        fits[name] = F.von_mises_table(q, k)
        report.append(show(f"Direction by {name}: fitted peaks (whole record)", fits[name].round(1)))
        report.append(f"Largest gap between fit and data in any sector: {100 * np.abs(p - share).max():.1f} points of share\n")
        ax = fig.add_subplot(1, 2, i + 1, projection="polar")
        ax.bar(np.arange(n) * 2 * np.pi / n, 100 * share, width=0.36, color="#4C78A8", alpha=0.75, label="measured")
        th = np.linspace(0, 2 * np.pi, 361)
        fine = np.interp(th, np.arange(n + 1) * 2 * np.pi / n, 100 * np.append(p, p[0]))
        ax.plot(th, fine, color="#F58518", lw=2.5, label="von Mises fit")
        ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
        ax.set_xticks(np.arange(0, n, 2) * 2 * np.pi / n, V.COMPASS_16[::2] if n == 16 else None)
        ax.set_title(f"Share of {name} by direction (%)", pad=16)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncols=2, frameon=False)
    fig.savefig(RESULTS / "figures/step12_von_mises.png", dpi=130, bbox_inches="tight")
    report.append("Directions are logged in 16 steps of 22.5 deg, so the fit uses the probability of each step, not exact angles.\n"
                  "A spread narrower than one step (about 11 deg) only means 'nearly all in one sector': kappa is capped at 148.\n"
                  "Five curves was the most tried; four fit held-out weeks almost as well, so the small peaks are not firm.\n")
    (RESULTS / "step12_mlp_von_mises_report.txt").write_text("".join(report), encoding="utf-8")


def step13() -> None:
    """Is the wind vane mounted the right way round? Compared with public weather
    data for the same hours. A check only: nothing here is used for training."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Download once (no key needed), both for 12.894 N, 77.6757 E, 2023-11-28 to 2025-02-18, hourly, UTC:
    #   data/raw/era5_wind.json   archive-api.open-meteo.com/v1/archive, models=era5, wind_speed_unit=ms,
    #                             hourly=wind_speed_10m,wind_direction_10m
    #   data/raw/power_wind.json  power.larc.nasa.gov/api/temporal/hourly/point, community=RE, WS10M,WD10M, time-standard=UTC
    refs = V.load_reanalysis(DATA / "raw/era5_wind.json", DATA / "raw/power_wind.json")
    c = pd.read_parquet(DATA / "clean/wind_clean.parquet").sort_values("ts_corrected").set_index("ts_corrected")
    speed, direction = c["Wind Speed"].astype(float), c["Wind Dir"].astype(float)
    report = ["Reference data are model-based averages over tens of km, so they can settle a reversed vane but not a few degrees.\n"]
    rows, months = [], {}
    rng = np.random.default_rng(SEED)
    for name, ref in refs.items():
        j = V.compare_direction(speed, direction, ref)
        turn, agree = V.mean_angle(j["turn"])
        wk = [g["turn"].to_numpy() for _, g in j.groupby(j.index.to_period("W"))]
        bs = [V.mean_angle(np.concatenate([wk[i] for i in rng.integers(0, len(wk), len(wk))]))[0] for _ in range(1000)]
        rows.append({"reference": name, "hours": len(j), "within_45_as_logged_%": 100 * (j["turn"].abs() <= 45).mean(),
                     "within_45_if_turned_180_%": 100 * (np.abs(V.wrap(j["turn"] - 180)) <= 45).mean(),
                     "best_turn_deg": turn, "p05": np.percentile(bs, 5), "p95": np.percentile(bs, 95), "agreement_0_to_1": agree,
                     "speed_correlation": j["st_speed"].corr(j["ref_speed"])})
        g = j.groupby(j.index.to_period("M"))
        months[name] = pd.DataFrame({"hours": g.size(), "logged": g["st_dir"].apply(lambda q: V.mean_angle(q)[0]),
                                     "reference": g["ref_dir"].apply(lambda q: V.mean_angle(q)[0]),
                                     "turn_needed": g["turn"].apply(lambda q: V.mean_angle(q)[0]),
                                     "agreement": g["turn"].apply(lambda q: V.mean_angle(q)[1])})
        strong = j[(j["st_speed"] > 3) & (j["ref_speed"] > 3)]
        rows[-1]["best_turn_strong_wind"] = V.mean_angle(strong["turn"])[0]
    report.append(show("Logged wind direction against public weather data (hours with both above 1 m/s)", pd.DataFrame(rows).round(2).set_index("reference").T.to_string()))
    for name, m in months.items():
        report.append(show(f"By month, {name}: mean directions (deg) and the turn needed", m.round(2)))
    a = refs["ERA5"].join(refs["NASA POWER"], rsuffix="_n").dropna()
    a = a[(a["speed"] > 1) & (a["speed_n"] > 1)]
    report.append(show("The two references against each other", f"mean difference {V.wrap(V.mean_angle(a['dir_n'] - a['dir'])[0]):.0f} deg, "
                       f"within 45 deg {100 * (np.abs(V.wrap(a['dir_n'] - a['dir'])) <= 45).mean():.0f}% of hours"))
    j = V.compare_direction(speed, direction, refs["ERA5"])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    ax[0].hist(j["turn"] % 360, bins=np.arange(0, 361, 10), color="#4C78A8")
    ax[0].axvline(180, color="#F58518", lw=2, label="vane exactly backwards")
    ax[0].set(xlabel="turn needed to match ERA5 (deg)", ylabel="hours", title="0 would mean the vane is right", xticks=range(0, 361, 45))
    ax[0].legend(frameon=False)
    m = months["ERA5"]
    x = np.arange(len(m))
    ax[1].plot(x, m["logged"], "o", color="#F58518", label="as logged")
    ax[1].plot(x, (m["logged"] + 180) % 360, "o", color="#4C78A8", label="turned 180 deg")
    ax[1].plot(x, m["reference"], "_", color="black", ms=16, mew=2, label="ERA5")
    ax[1].set_xticks(x, [str(i) for i in m.index], rotation=60)
    ax[1].set_yticks([0, 90, 180, 270, 360], ["N", "E", "S", "W", "N"])
    ax[1].set(title="Mean wind direction by month", ylim=(-5, 365)); ax[1].legend(frameon=False, loc="upper center", ncols=3, bbox_to_anchor=(0.5, -0.28))
    fig.tight_layout()
    fig.savefig(RESULTS / "figures/step13_vane_check.png", dpi=130)
    (RESULTS / "step13_vane_check_report.txt").write_text("".join(report), encoding="utf-8")


LATE_START, EARLY_END = "2024-09-01", "2024-08-01"  # the record has no August 2024


def step14() -> None:
    """Train on the earlier months, test on the later ones: the closest this
    record allows to a holdout year. Settings are tuned on the early months only."""
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    feat, tgt, split, X, y, _ = load_step5_frame()
    early, late = X.index < EARLY_END, X.index >= LATE_START
    role = pd.Series("train", index=X.index)
    folds = M.blocked_cv_folds(split["sub_block"][early], role[early], CONFIG["cv_folds"], CONFIG["buffer_steps"])
    p = pd.DataFrame({"y": y[late]})
    _, p["Weibull baseline"] = M.weibull_fit_predict(feat, np.flatnonzero(early), np.flatnonzero(late), CONFIG, F)
    p["Persistence (extra)"] = X["energy_lag1"][late]
    rows = {}
    for name, est, grid in [e for e in M.make_estimators(SEED) if e[0] != "SVR"] + [("MLP", *M.make_mlp(SEED))]:
        model, _, cv, _ = M.tune_and_fit(name, est, grid, X[early], y[early], folds, SEED)
        p[name] = clip_energy(model.predict(X[late]))
        rows[name] = cv
        print("  done", name, flush=True)
    names = [c for c in p.columns if c != "y"]
    def score(q):
        e = q[names].sub(q["y"], axis=0)
        return pd.DataFrame({"RMSE_kwh": (e ** 2).mean() ** 0.5, "MAE_kwh": e.abs().mean(),
                             "r2": 1 - (e ** 2).sum() / ((q["y"] - q["y"].mean()) ** 2).sum(), "total_err_%": 100 * e.sum() / q["y"].sum()})
    s = score(p)
    s["RMSE_vs_persistence_%"] = 100 * (s["RMSE_kwh"] / s.loc["Persistence (extra)", "RMSE_kwh"] - 1)
    report = [show("Setup", f"Train: {X.index[early].min():%d %b %Y} to {X.index[early].max():%d %b %Y} ({early.sum()} half-hours, "
                            f"{y[early].sum() / 1000:.0f} MWh). Test: {X.index[late].min():%d %b %Y} to {X.index[late].max():%d %b %Y} "
                            f"({late.sum()} half-hours, {y[late].sum() / 1000:.1f} MWh).\nThis is five and a half months, not a year, and "
                            "mostly the calm season. Most of these rows were also used earlier for training the main models, so it is a "
                            "second look at the same record, not new data."),
              show("Later months", s.round(3)), show("CV RMSE on the early months (kWh)", pd.Series(rows).round(2)),
              show("RMSE by month (kWh)", p.groupby(p.index.to_period("M")).apply(lambda q: score(q)["RMSE_kwh"]).round(1)),
              show("Measured energy by month (MWh)", (p["y"].groupby(p.index.to_period("M")).sum() / 1000).round(2))]
    (RESULTS / "step14_later_months_report.txt").write_text("".join(report), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--step", type=int, required=True, choices=list(range(1, 15)))
    args = p.parse_args()
    set_seeds()
    pd.set_option("display.width", 160)
    {1: step1, 2: step2, 3: step3, 4: step4, 5: step5, 6: step6, 7: step7, 8: step8, 9: step9, 10: step10, 11: step11, 12: step12, 13: step13, 14: step14}[args.step]()


if __name__ == "__main__":
    main()

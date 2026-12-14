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

from src import features as F  # noqa: E402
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
    # --- decisions pending from the user -------------------------------
    "sensor_height_m": None,
    "hub_height_m": None,
    "power_curve": None,        # None -> stop and ask; "generic_1.5MW" -> placeholder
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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--step", type=int, required=True, choices=[1, 2])
    args = p.parse_args()
    set_seeds()
    pd.set_option("display.width", 160)
    {1: step1, 2: step2}[args.step]()


if __name__ == "__main__":
    main()

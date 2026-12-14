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

from src import validate as V  # noqa: E402

SEED = 42

CONFIG = {
    "raw_xlsx": ROOT / "data/raw/Updated_Solar_Wind_Data_Polycrystalline_1.xlsx",
    "sheet": "Sheet1",
    "site": {"lat": 12.894, "lon": 77.6757},
    # --- decisions pending from the user -------------------------------
    "timestamp_source": None,   # "ts_datetime" or "ts_date_time" (or a correction rule)
    "sensor_height_m": None,
    "hub_height_m": None,
    "power_curve": None,        # None -> stop and ask; "generic_1.5MW" -> placeholder
    "n_sectors": 12,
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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--step", type=int, required=True, choices=[1])
    args = p.parse_args()
    set_seeds()
    pd.set_option("display.width", 160)
    {1: step1}[args.step]()


if __name__ == "__main__":
    main()

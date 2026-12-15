"""Step 1: load, validate and clean the weather-station wind record.

Nothing here picks between the two timestamp columns. Both are parsed and
kept, and the choice is left to the user (see config TIMESTAMP_SOURCE).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Columns used by the wind model. The sheet spells pressure as "Bar  "
# (two trailing spaces); names are stripped on load.
WIND_COLUMNS = [
    "Date", "Time", "Datetime", "Latitude", "Longitude", "Wind Speed",
    "Wind Dir", "Hi Speed", "Hi Dir", "Temp Out", "Bar", "Wind Samp",
    "Solar Rad.",  # used here only to check the logger clock against the sun
]

# 16-point compass rose: N=0, NNE=22.5, ..., NNW=337.5.
COMPASS_16 = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
              "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
COMPASS_TO_DEG = {name: i * 22.5 for i, name in enumerate(COMPASS_16)}

# Plausibility ranges. A value outside its range is set to NaN and flagged.
# Temperature and pressure limits are for this site (Bengaluru, ~900 m a.s.l.);
# the station reports pressure in mmHg (mean ~755 mmHg ~ 1007 hPa).
RANGES = {
    "Wind Speed": (0.0, 50.0),   # m/s, per project spec
    "Hi Speed": (0.0, 75.0),     # m/s, gusts may exceed the mean-speed limit
    "Wind Dir": (0.0, 360.0),    # degrees
    "Hi Dir": (0.0, 360.0),      # degrees
    "Temp Out": (0.0, 45.0),     # deg C, Bengaluru record low ~8, high ~39
    "Bar": (700.0, 800.0),       # mmHg, ~933-1067 hPa
}

SLOT = pd.Timedelta(minutes=30)


def load_sheet(path: str, sheet: str = "Sheet1") -> pd.DataFrame:
    """Read the workbook and keep only the wind-model columns, names stripped."""
    df = pd.read_excel(path, sheet_name=sheet)
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in WIND_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"Missing expected columns: {missing}")
    df = df[WIND_COLUMNS].copy()
    df.insert(0, "row_id", np.arange(len(df)))  # index into the original sheet
    return df


def parse_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    """Add ts_datetime (the Datetime column) and ts_datetime_from_parts
    (Date as dd-mm-yyyy + Time). Neither is chosen here."""
    out = df.copy()
    out["ts_datetime"] = pd.to_datetime(out["Datetime"], errors="coerce")
    parts = out["Date"].astype("string").str.strip() + " " + out["Time"].astype("string").str.strip()
    out["ts_date_time"] = pd.to_datetime(parts, format="%d-%m-%Y %H:%M:%S", errors="coerce")
    out["ts_offset"] = out["ts_datetime"] - out["ts_date_time"]
    return out


# Logger clock faults, found by comparing daylight with the sun's position.
# (first row_id, last row_id, logged stamp of the first row, hours to add, reason)
CLOCK_FIXES = [
    (300, 2558, "2023-12-06 00:30", 8 * 24 + 11,
     "clock stopped during an outage and resumed 8 d 11 h slow; reset on 30 Jan 2024"),
    (5465, 12455, "2024-03-31 03:00", -1,
     "daylight-saving setting (European dates), 1 h fast"),
]


def correct_clock(df: pd.DataFrame) -> pd.DataFrame:
    """Add ts_corrected: Date + Time with CLOCK_FIXES applied (local standard
    time, UTC+5:30). Rows are fixed positions in this one source file, so the
    logged stamp at the start of each fix is checked first."""
    out = df.copy()
    ts = out["ts_date_time"].copy()
    for first, last, stamp, hours, _ in CLOCK_FIXES:
        found = out.loc[out["row_id"] == first, "ts_date_time"].iloc[0]
        if found != pd.Timestamp(stamp):
            raise ValueError(f"clock fix at row {first}: expected {stamp}, file has {found}")
        ts[out["row_id"].between(first, last)] += pd.Timedelta(hours=hours)
    out["ts_corrected"] = ts
    if not ts.dropna().is_monotonic_increasing or ts.dropna().duplicated().any():
        raise ValueError("corrected timestamps are not strictly increasing")
    return out


def clock_check(df: pd.DataFrame, ts_col: str, lon: float, tz_hours: float = 5.5) -> pd.DataFrame:
    """Daylight midpoint minus solar noon, in hours, for each clock period.
    Daylight runs are found in row order, so the clock itself is not trusted."""
    d = df.dropna(subset=[ts_col]).reset_index(drop=True)
    lit = pd.to_numeric(d["Solar Rad."], errors="coerce").gt(0)
    run = lit.ne(lit.shift()).cumsum()
    rows = []
    for _, g in d[lit].groupby(run[lit]):
        if len(g) < 18:  # under 9 h: partial day
            continue
        mid = g[ts_col].iloc[0] + (g[ts_col].iloc[-1] - g[ts_col].iloc[0]) / 2 - SLOT / 2
        a = 2 * np.pi * (mid.dayofyear - 1) / 365
        eot = 229.18 * (0.000075 + 0.001868 * np.cos(a) - 0.032077 * np.sin(a)
                        - 0.014615 * np.cos(2 * a) - 0.040849 * np.sin(2 * a))
        noon = 12 + (60 * tz_hours - 4 * lon - eot) / 60
        rows.append({"row_id": g["row_id"].iloc[0],
                     "off": (mid.hour + mid.minute / 60 - noon + 12) % 24 - 12})
    r = pd.DataFrame(rows)
    edges = [-1, 299, 2558, 5464, 12455, len(df) + 1]
    names = ["29 Nov - 5 Dec 2023", "clock-stopped period", "30 Jan - 30 Mar 2024",
             "daylight-saving period", "27 Oct 2024 onward"]
    r["period"] = pd.cut(r["row_id"], edges, labels=names)
    return (r.groupby("period", observed=True)["off"]
             .agg(days="size", median_h="median", min_h="min", max_h="max").round(2))


def offset_table(df: pd.DataFrame) -> pd.DataFrame:
    """Counts of (Datetime - (Date+Time)) offsets."""
    off = df["ts_offset"]
    t = off.value_counts(dropna=False).rename("rows").to_frame()
    t.index = [("NaT (unparseable)" if pd.isna(i) else str(i)) for i in t.index]
    t.index.name = "Datetime - (Date+Time)"
    t["share_%"] = (100 * t["rows"] / len(df)).round(2)
    return t


def offset_examples(df: pd.DataFrame, per_group: int = 3) -> pd.DataFrame:
    """A few example rows for each offset value, to judge which stamp is right."""
    cols = ["row_id", "Date", "Time", "Datetime", "ts_offset"]
    return (df.dropna(subset=["ts_offset"])
              .groupby("ts_offset", group_keys=False)
              .head(per_group)[cols]
              .sort_values(["ts_offset", "row_id"]))


def compass_to_degrees(s: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Map 16-point labels to degrees. Returns (degrees, unknown-label mask);
    '---', blanks and anything else unrecognised become NaN."""
    labels = s.astype("string").str.strip().str.upper()
    deg = labels.map(COMPASS_TO_DEG).astype("float64")
    unknown = deg.isna() & s.notna()
    return deg, unknown


def apply_checks(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert directions, apply range checks, flag rather than delete.

    Returns (cleaned frame, per-check summary). Each failed check sets the
    value to NaN and a boolean flag column `flag_<check>`.
    """
    out = df.copy()
    summary = []

    for col in ["Wind Dir", "Hi Dir"]:
        deg, unknown = compass_to_degrees(out[col])
        out[f"{col} label"] = out[col]
        out[col] = deg
        out[f"flag_{col}_label"] = unknown
        summary.append({"check": f"{col}: unknown label (e.g. '---')",
                        "rows_flagged": int(unknown.sum())})

    for col, (lo, hi) in RANGES.items():
        v = pd.to_numeric(out[col], errors="coerce")
        bad = v.notna() & ((v < lo) | (v > hi))
        out[col] = v.mask(bad)
        out[f"flag_{col}_range"] = bad
        summary.append({"check": f"{col} outside [{lo}, {hi}]",
                        "rows_flagged": int(bad.sum())})

    # A gust below the mean speed is physically inconsistent.
    gust_bad = out["Hi Speed"] < out["Wind Speed"]
    out["flag_gust_below_mean"] = gust_bad
    summary.append({"check": "Hi Speed < Wind Speed (flag only, values kept)",
                    "rows_flagged": int(gust_bad.sum())})

    for name in ["ts_datetime", "ts_date_time", "ts_corrected"]:
        dup = out[name].duplicated(keep=False) & out[name].notna()
        out[f"flag_dup_{name}"] = dup
        summary.append({"check": f"duplicate {name} (flag only)",
                        "rows_flagged": int(dup.sum())})

    flag_cols = [c for c in out.columns if c.startswith("flag_")
                 and not c.startswith("flag_dup") and c != "flag_gust_below_mean"]
    out["valid_wind"] = (out["Wind Speed"].notna() & out["Wind Dir"].notna())
    out["any_flag"] = out[flag_cols].any(axis=1)
    return out, pd.DataFrame(summary)


def drop_blank_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop rows with every sensor field blank. Returns (kept, dropped)."""
    sensors = ["Wind Speed", "Wind Dir", "Hi Speed", "Hi Dir", "Temp Out", "Bar", "Wind Samp"]
    blank = df[sensors].isna().all(axis=1)
    return df[~blank].copy(), df[blank].copy()


def monthly_coverage(df: pd.DataFrame, ts_col: str) -> pd.DataFrame:
    """Rows per calendar month against the 48 slots/day expected."""
    ts = df[ts_col].dropna()
    per = ts.dt.to_period("M").value_counts().sort_index()
    idx = pd.period_range(per.index.min(), per.index.max(), freq="M")
    per = per.reindex(idx, fill_value=0)
    expected = pd.Series([p.days_in_month * 48 for p in idx], index=idx)
    t = pd.DataFrame({"rows": per, "expected": expected})
    t["coverage_%"] = (100 * t["rows"] / t["expected"]).round(1)
    t.index = t.index.astype(str)
    t.index.name = "month"
    return t


def find_blocks(ts: pd.Series) -> pd.DataFrame:
    """Contiguous runs of 30-min slots. Returns one row per block."""
    ts = ts.dropna().drop_duplicates().sort_values().reset_index(drop=True)
    new_block = ts.diff().ne(SLOT)
    bid = new_block.cumsum() - 1
    g = ts.groupby(bid)
    return pd.DataFrame({"start": g.min(), "end": g.max(), "rows": g.size()}).rename_axis("block")


def recovery_rate(df: pd.DataFrame, ts_col: str) -> dict:
    """Data recovery rate (valid records / possible records).

    Two denominators: the rows actually logged, and every 30-min slot
    between the first and last timestamp.
    """
    ts = df[ts_col].dropna()
    possible = int((ts.max() - ts.min()) / SLOT) + 1
    valid = int(df["valid_wind"].sum())
    return {
        "timestamp": ts_col,
        "span": f"{ts.min()} -> {ts.max()}",
        "rows_logged": len(df),
        "valid_wind_rows": valid,
        "possible_slots": possible,
        "recovery_vs_logged_%": round(100 * valid / len(df), 2),
        "recovery_vs_span_%": round(100 * valid / possible, 2),
    }


def wind_samp_summary(df: pd.DataFrame) -> pd.Series:
    """Wind sample counts per 30-min record. Davis ISS sends ~every 2.5 s,
    so a full interval has ~700 samples; fewer means lost packets."""
    s = df["Wind Samp"].dropna()
    full = s.max()
    return pd.Series({
        "max_samples": full,
        "median": s.median(),
        "rows_below_50%_of_max": int((s < 0.5 * full).sum()),
        "rows_below_80%_of_max": int((s < 0.8 * full).sum()),
    })


# Trend checks, in the spirit of the NREL handbook's tables: (column, steps, limit, text).
TREND_LIMITS = [
    ("Wind Speed", 2, 5.0, "wind speed changes by more than 5 m/s in 1 hour"),
    ("Temp Out", 2, 5.0, "temperature changes by more than 5 deg C in 1 hour"),
    ("Bar", 6, 7.5, "pressure changes by more than 1 kPa (7.5 mmHg) in 3 hours"),
]
# (column, rows with the same value, text); wind rows count only while the wind blows
STUCK_LIMITS = [
    ("Wind Speed", 12, "wind speed (not calm) unchanged for 6 hours"),
    ("Wind Dir", 48, "wind direction unchanged for 24 hours while the wind blows"),
    ("Temp Out", 12, "temperature unchanged for 6 hours"),
    ("Bar", 12, "pressure unchanged for 6 hours"),
]


def trend_checks(df: pd.DataFrame, ts_col: str, speed_to_ms: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sudden jumps and stuck sensors, checked only across rows that are really
    consecutive in time. Returns (summary, flagged rows). Nothing is changed:
    a weather front can trip these limits, so they are for review."""
    d = df.sort_values(ts_col).reset_index(drop=True)
    ts = d[ts_col]
    num = {c: pd.to_numeric(d[c], errors="coerce") for c in ["Wind Speed", "Wind Dir", "Temp Out", "Bar"]}
    num["Wind Speed"] = num["Wind Speed"] * speed_to_ms
    summary, hits = [], []

    def add(text, mask, value):
        summary.append({"check": text, "rows_flagged": int(mask.sum())})
        hits.append(pd.DataFrame({"time": ts[mask], "check": text, "value": value[mask]}))

    for col, k, limit, text in TREND_LIMITS:
        real = (ts - ts.shift(k)) == k * SLOT
        change = num[col] - num[col].shift(k)
        add(text, real & (change.abs() > limit), change.round(2))
    for col, n, text in STUCK_LIMITS:
        v = num[col]
        new = (v != v.shift()) | (ts.diff() != SLOT) | v.isna()
        if col.startswith("Wind"):
            blowing = num["Wind Speed"] > 0
            new |= ~blowing | ~blowing.shift(fill_value=False)
        run = new.cumsum()
        size = run.groupby(run).transform("size")
        add(text, (size >= n) & v.notna(), v.round(2))
    return pd.DataFrame(summary), pd.concat(hits, ignore_index=True)


# ---------------------------------------------------------------- vane check
def wrap(deg):
    """Angle difference in -180..180."""
    return (np.asarray(deg) + 180) % 360 - 180


def load_reanalysis(era5_json, power_json) -> dict[str, pd.DataFrame]:
    """Public hourly 10 m wind for the site's grid cell (UTC): ERA5 and NASA POWER (MERRA-2)."""
    import json
    h = json.loads(Path(era5_json).read_text(encoding="utf-8"))["hourly"]
    era = pd.DataFrame({"speed": h["wind_speed_10m"], "dir": h["wind_direction_10m"]}, index=pd.to_datetime(h["time"])).astype(float)
    q = json.loads(Path(power_json).read_text(encoding="utf-8"))["properties"]["parameter"]
    nasa = pd.DataFrame({"speed": q["WS10M"], "dir": q["WD10M"]})
    nasa.index = pd.to_datetime(nasa.index, format="%Y%m%d%H")
    return {"ERA5": era, "NASA POWER": nasa.where(nasa > -900)}


def compare_direction(speed: pd.Series, direction: pd.Series, ref: pd.DataFrame, min_speed: float = 1.0) -> pd.DataFrame:
    """Hourly station wind (vector mean) beside a reference. `turn` is how many
    degrees must be added to the logged direction to match it."""
    ok = (speed > 0) & direction.notna()
    utc = (speed.index - pd.Timedelta(minutes=15) - pd.Timedelta(hours=5.5)).round("h")
    z = pd.Series((speed * np.exp(1j * np.radians(direction))).to_numpy(), index=utc)[ok.to_numpy()]
    z = z.groupby(level=0).mean()
    r = ref.reindex(z.index)
    out = pd.DataFrame({"st_speed": np.abs(z), "st_dir": np.degrees(np.angle(z)) % 360, "ref_speed": r["speed"], "ref_dir": r["dir"]}).dropna()
    out = out[(out["st_speed"] > min_speed) & (out["ref_speed"] > min_speed)]
    out["turn"] = wrap(out["ref_dir"] - out["st_dir"])
    return out


def mean_angle(deg) -> tuple[float, float]:
    """Circular mean (0-360) and agreement (1 = all equal, 0 = random)."""
    m = np.mean(np.exp(1j * np.radians(np.asarray(deg, dtype=float))))
    return float(np.degrees(np.angle(m)) % 360), float(abs(m))

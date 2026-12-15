"""Combined wind + solar model. Run one step at a time:

    python run_combined.py --step 1

Needs run_wind.py steps 1-4 and run_solar.py steps 1-2 to have been run.
"""
from __future__ import annotations

import argparse
import copy

import numpy as np
import pandas as pd

from run_solar import PANEL
from run_wind import CONFIG, DATA, RESULTS, ROOT, SEED, SENSITIVITY, TURBINES, set_seeds, show
from src import features as F
from src import solar as S

TURBINE = "10 kW @ 20 m"      # ASSUMED small turbine (user decision), not a real model
BEST_PANEL = (180.0, 15.0)    # azimuth, tilt: best fixed panel from run_solar.py step 3
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def wind_per_kw(feat: pd.DataFrame, sensor_m: float, alpha: float) -> pd.Series:
    """Energy per half-hour from 1 kW of the assumed turbine, kWh."""
    cfg = copy.deepcopy(CONFIG)
    cfg.update(copy.deepcopy(TURBINES[TURBINE]))
    cfg["sensor_height_m"], cfg["shear_alpha"] = sensor_m, alpha
    return F.build_energy_target(feat, cfg)["energy_kwh"] / cfg["power_curve"]["rated_kw"]


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Wind and solar energy per installed kW on the same half-hours, with the
    weight that makes the record stand for one average year."""
    d = pd.read_parquet(DATA / "clean/solar_clean.parquet")
    t = pd.read_parquet(ROOT / "features/solar_target.parquet")
    feat = pd.read_parquet(ROOT / "features/wind_features.parquet")
    if not d.index.equals(feat.index):
        raise ValueError("wind and solar rows do not line up")
    ms = feat["wind_speed"].fillna(feat["wind_speed"].median())
    solar = S.orientation_energy(t["ghi"], d, ms, PANEL, CONFIG["step_hours"],
                                 np.array([BEST_PANEL[0]]), np.array([BEST_PANEL[1]]))[:, 0, 0]
    df = pd.DataFrame({"wind": wind_per_kw(feat, CONFIG["sensor_height_m"], CONFIG["shear_alpha"]),
                       "solar": solar.astype(float)}, index=d.index)
    df = df[df.notna().all(axis=1)]
    df["w"] = S.month_weights(df.index)
    mid = df.index - pd.Timedelta(minutes=15)
    df["month"], df["hour"], df["date"], df["week"] = mid.month, mid.hour, mid.normalize(), mid.to_period("W").astype(str)
    df["daylight"] = d["sun_elevation"].reindex(df.index) > 0
    return df, feat.reindex(df.index), d.reindex(df.index)


def step1() -> None:
    """Do wind and solar produce at different times?"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = []
    df, feat, _ = load()
    yr = {k: float((df[k] * df["w"]).sum()) for k in ("wind", "solar")}
    report.append(show("Same basis: kWh per year from 1 kW installed (months weighted by length; August = mean of Jul and Sep)",
                       pd.DataFrame({"kwh_per_year": yr, "capacity_factor_%": {k: v / 87.66 for k, v in yr.items()}}).round(1)))
    report.append(f"Turbine: {TURBINE} (assumed). Panel: south, {BEST_PANEL[1]:g} deg, shadow corrected.\n")

    m = df.groupby("month")[["wind", "solar"]].mean() * 48
    rel = 100 * m / (df.groupby("month")["w"].sum().pipe(lambda w: (m.mul(w, axis=0)).sum() / w.sum()))
    mt = m.join(rel, rsuffix="_%_of_average")
    mt.index = [MONTHS[i - 1] for i in mt.index]
    report.append(show("By month: kWh per day per kW, and % of each source's yearly average", mt.round(2)))

    h = pd.DataFrame({k: (df[k] * df["w"]).groupby(df["hour"]).sum() for k in ("wind", "solar")})
    h = 100 * h / h.sum()
    night = ~df["daylight"]
    share = {k: 100 * (df[k] * df["w"])[night].sum() / yr[k] for k in ("wind", "solar")}
    report.append(show("Share of each source's energy by hour of day (%)", h.round(1).T))
    report.append(show("Share of energy produced at night (%)", pd.Series(share).round(1)))

    n = df.groupby("date").size()
    day = df[df["date"].isin(n.index[n == 48])].groupby("date").agg(
        wind=("wind", "sum"), solar=("solar", "sum"), month=("month", "first"), week=("week", "first"))
    an = day[["wind", "solar"]] - day.groupby("month")[["wind", "solar"]].transform("mean")
    rng = np.random.default_rng(SEED)
    groups = {k: g.index for k, g in day.groupby("week")}
    names = list(groups)
    bs = []
    for _ in range(2000):
        ix = np.concatenate([groups[names[i]] for i in rng.integers(0, len(names), len(names))])
        bs.append([day.loc[ix, "wind"].corr(day.loc[ix, "solar"], method="spearman"),
                   an.loc[ix, "wind"].corr(an.loc[ix, "solar"], method="spearman")])
    lo, hi = np.nanpercentile(bs, [5, 95], axis=0)
    cor = pd.DataFrame({"spearman": [day["wind"].corr(day["solar"], method="spearman"),
                                     an["wind"].corr(an["solar"], method="spearman")], "p05": lo, "p95": hi},
                       index=["daily totals", "daily totals, season removed"])
    cor.loc["monthly means"] = [m["wind"].corr(m["solar"], method="spearman"), np.nan, np.nan]
    report.append(show("Do they move together? (-1 = perfect opposites, 0 = unrelated, +1 = together; weekly resampling)",
                       cor.round(2)))

    q = pd.qcut(day["solar"], 4, labels=["dullest quarter", "2nd", "3rd", "sunniest quarter"])
    tab = day.groupby(q, observed=True)[["solar", "wind"]].mean()
    tab["wind_%_of_its_average"] = 100 * tab["wind"] / day["wind"].mean()
    tab["days_with_almost_no_wind_%"] = 100 * (day["wind"] < 0.1).groupby(q, observed=True).mean()
    report.append(show("Wind on dull and sunny days (kWh per day per kW; almost no wind = under 0.1 kWh)", tab.round(2)))

    rows = []
    for s in SENSITIVITY["sensor_height_m"]:
        for a in SENSITIVITY["shear_alpha"]:
            e = wind_per_kw(feat, s, a)
            dd = e.groupby(df["date"]).sum().reindex(day.index)
            rows.append({"sensor_m": s, "shear": round(a, 2), "wind_kwh_per_kw_year": (e * df["w"]).sum(),
                         "night_share_%": 100 * (e * df["w"])[night].sum() / (e * df["w"]).sum(),
                         "Jun_to_Sep_share_%": 100 * (e * df["w"])[df["month"].isin([6, 7, 9])].sum() / (e * df["w"]).sum(),
                         "daily_corr_with_solar": dd.corr(day["solar"], method="spearman")})
    report.append(show("Does the answer depend on the wind assumptions?", pd.DataFrame(rows).round(2).to_string(index=False)))

    df[["wind", "solar", "w"]].to_parquet(ROOT / "features/combined_energy.parquet")
    (RESULTS / "combined/figures").mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    x = np.arange(len(mt))
    ax[0].bar(x - 0.2, mt["solar_%_of_average"], 0.4, color="#F58518", label="solar")
    ax[0].bar(x + 0.2, mt["wind_%_of_average"], 0.4, color="#4C78A8", label="wind")
    ax[0].axhline(100, color="#888888", lw=1)
    ax[0].set_xticks(x, mt.index)
    ax[0].set(ylabel="% of own yearly average", title="By month (August not recorded)")
    ax[0].legend(frameon=False)
    ax[1].plot(h.index + 0.5, h["solar"], color="#F58518", label="solar")
    ax[1].plot(h.index + 0.5, h["wind"], color="#4C78A8", label="wind")
    ax[1].set(xlabel="hour of day", ylabel="% of own yearly energy", title="By hour", xlim=(0, 24), ylim=(0, None))
    ax[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "combined/figures/step1_timing.png", dpi=130)
    (RESULTS / "combined/step1_timing_report.txt").write_text("".join(report), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--step", type=int, required=True, choices=[1])
    args = p.parse_args()
    set_seeds()
    pd.set_option("display.width", 200)
    {1: step1}[args.step]()


if __name__ == "__main__":
    main()

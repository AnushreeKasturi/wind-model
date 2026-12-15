"""Solar model pipeline. Run one step at a time:

    python run_solar.py --step 1

Shares the source file, site and corrected clock with run_wind.py.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from run_wind import CONFIG, DATA, RESULTS, set_seeds, show
from src import solar as S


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

    b = pd.cut(d["sun_azimuth"], np.arange(45, 316, 30))
    el = pd.cut(d["sun_elevation"], [10, 20, 30, 45, 90])
    shade = d["clear_index"].groupby([el, b], observed=True).quantile(0.9).unstack().round(2)
    report.append(show("Shading check: 90th pct of measured / clear-sky by sun elevation (rows) and compass "
                       "direction (columns); low cells = something blocks the sun", shade))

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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--step", type=int, required=True, choices=[1])
    args = p.parse_args()
    set_seeds()
    pd.set_option("display.width", 170)
    {1: step1}[args.step]()


if __name__ == "__main__":
    main()

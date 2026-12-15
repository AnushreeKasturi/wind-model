"""Solar model pipeline. Run one step at a time:

    python run_solar.py --step 1

Shares the source file, site and corrected clock with run_wind.py.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from run_wind import CONFIG, DATA, RESULTS, ROOT, SEED, set_seeds, show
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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--step", type=int, required=True, choices=[1, 2, 3])
    args = p.parse_args()
    set_seeds()
    pd.set_option("display.width", 170)
    {1: step1, 2: step2, 3: step3}[args.step]()


if __name__ == "__main__":
    main()

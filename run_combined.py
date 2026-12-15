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


def lab_timetable() -> tuple[pd.Series, pd.DataFrame]:
    """The lab demand file holds one daily timetable repeated every day, on the
    corrupted dates, so only its shape by time of day is used: median total
    demand (kW) per half-hour of the day. Also returns evidence per half-hour."""
    r = pd.read_csv(DATA / "raw/lab_demand.csv", parse_dates=["Datetime"])
    slot = r["Datetime"].dt.hour * 2 + r["Datetime"].dt.minute // 30
    day = r.groupby([slot, r["Datetime"].dt.dayofweek])["TotalDemand_kW"].median().unstack()
    g = r.groupby(slot)["TotalDemand_kW"]
    return g.median(), pd.DataFrame({"median_kw": g.median(), "p05": g.quantile(0.05), "p95": g.quantile(0.95),
                                     "spread_of_weekday_medians": day.max(axis=1) - day.min(axis=1)})


def run_battery(gen: np.ndarray, load: np.ndarray, block: np.ndarray, size: float, eff: float = 0.9) -> np.ndarray:
    """Demand met per half-hour (kWh). Columns of gen are separate systems. The
    battery starts each recorded block half full; eff is the round trip, taken
    on charging. No limit on charge or discharge power."""
    out = np.minimum(gen, load[:, None])
    if size <= 0:
        return out
    soc = np.full(gen.shape[1], size / 2)
    for i in range(len(gen)):
        if i and block[i] != block[i - 1]:
            soc[:] = size / 2
        extra = gen[i] - load[i]
        soc = np.minimum(soc + np.maximum(extra, 0) * eff, size)
        use = np.minimum(soc, np.maximum(-extra, 0))
        soc -= use
        out[i] += use
    return out


SHARES = np.arange(0, 101, 5) / 100
BATTERY_DAYS = [0, 0.25, 0.5, 1.0]  # battery size in days of average demand


def step2() -> None:
    """Which wind / solar mix covers most of the demand?"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = []
    df, feat, _ = load()
    w, block = df["w"].to_numpy(), feat["block_id"].to_numpy()
    prof, ev = lab_timetable()
    slot = df["hour"].to_numpy() * 2 + (df.index - pd.Timedelta(minutes=15)).minute // 30
    lab = prof.to_numpy()[slot] * CONFIG["step_hours"]
    flat = np.full(len(df), (lab * w).sum() / w.sum())
    yearly = float((lab * w).sum())
    ev.index = [f"{i // 2:02d}:{30 * (i % 2):02d}" for i in ev.index]
    report.append(show("Lab demand by time of day, kW (same every day of the week: a timetable, not a measurement)",
                       ev.iloc[[0, 14, 16, 20, 22, 23, 30, 31, 36, 38, 46]].round(3)))
    report.append(show("Demand used", f"{yearly:.0f} kWh per year, {yearly / 365.25:.1f} kWh per day, average "
                                      f"{yearly / 8766:.2f} kW (0.75 kW of it a motor running non-stop)"))

    unit = {k: df[k].to_numpy() / (df[k] * w).sum() * yearly for k in ("wind", "solar")}  # each = a year's demand
    per_kw = {k: float((df[k] * w).sum()) for k in ("wind", "solar")}
    pct = lambda served, load_: 100 * (served * w[:, None]).sum(axis=0) / (load_ * w).sum()
    mixes = lambda u, scale=1.0: scale * (u["wind"][:, None] * SHARES + u["solar"][:, None] * (1 - SHARES))
    cover = {}
    for name, ld in [("lab timetable", lab), ("constant", flat)]:
        cover[name] = pd.DataFrame({b: pct(run_battery(mixes(unit), ld, block, b * yearly / 365.25), ld)
                                    for b in BATTERY_DAYS}, index=(100 * SHARES).astype(int))
        report.append(show(f"A. Equal yearly energy (generation = demand), {name}: % of demand covered, by wind's share of "
                           "the energy (rows) and battery size in days of demand (columns)", cover[name].iloc[::2].round(1)))
        report.append(show(f"   Best wind share of energy, % ({name})", cover[name].idxmax()))

    kw = yearly / per_kw["solar"]
    per = {k: df[k].to_numpy() for k in ("wind", "solar")}
    eq = pd.DataFrame({b: pct(run_battery(mixes(per, kw), lab, block, b * yearly / 365.25), lab) for b in BATTERY_DAYS},
                      index=(100 * SHARES).astype(int))
    report.append(show(f"B. Equal installed power ({kw:.1f} kW in total), lab timetable: % of demand covered, by wind's share "
                       "of the installed kW", eq.iloc[::2].round(1)))
    report.append(show("   Best wind share of installed kW, %", eq.idxmax()))

    rows = []
    for s_m in SENSITIVITY["sensor_height_m"]:
        for a in SENSITIVITY["shear_alpha"]:
            e = wind_per_kw(feat, s_m, a).to_numpy()
            u = {"wind": e / (e * w).sum() * yearly, "solar": unit["solar"]}
            for b in (0, 0.5):
                ca = pd.Series(pct(run_battery(mixes(u), lab, block, b * yearly / 365.25), lab), index=(100 * SHARES).astype(int))
                cb = pd.Series(pct(run_battery(mixes({"wind": e, "solar": per["solar"]}, kw), lab, block, b * yearly / 365.25), lab),
                               index=ca.index)
                rows.append({"sensor_m": s_m, "shear": round(a, 2), "battery_days": b, "wind_kwh_per_kw": (e * w).sum(),
                             "A_best_energy_share_%": ca.idxmax(), "A_gain_vs_all_solar_pts": ca.max() - ca[0],
                             "B_best_kw_share_%": cb.idxmax(), "B_gain_vs_all_solar_pts": cb.max() - cb[0]})
    report.append(show("Does the best mix depend on the wind assumptions? (lab timetable)",
                       pd.DataFrame(rows).round(1).to_string(index=False)))

    # reliability of the best share: resample weeks inside each calendar month
    rng = np.random.default_rng(SEED)
    key, names = pd.factorize(df["week"] + "|" + df["month"].astype(str))
    mon = np.array([int(n.split("|")[1]) for n in names])
    boot = []
    for b in (0, 0.5):
        srv = run_battery(mixes(unit), lab, block, b * yearly / 365.25)
        sums = np.stack([srv[key == k].sum(axis=0) for k in range(len(names))])
        n = np.bincount(key)
        wt = np.array([w[key == k].sum() for k in range(len(names))])
        best, gain = [], []
        for _ in range(1000):
            tot = np.zeros(len(SHARES))
            for m in np.unique(mon):
                g = np.flatnonzero(mon == m)
                pick = rng.choice(g, len(g))
                tot += wt[g].sum() * sums[pick].sum(axis=0) / n[pick].sum()
            best.append(100 * SHARES[tot.argmax()]); gain.append(100 * (tot.max() - tot[0]) / yearly)
        boot.append({"battery_days": b, "best_share_p05": np.percentile(best, 5), "p50": np.median(best),
                     "p95": np.percentile(best, 95), "gain_pts_p05": np.percentile(gain, 5), "gain_pts_p95": np.percentile(gain, 95)})
    report.append(show("Best wind share of energy under weekly resampling (case A, lab timetable)",
                       pd.DataFrame(boot).round(1).to_string(index=False)))

    top = int(cover["lab timetable"][0.5].idxmax())
    cols = [0, list((100 * SHARES).round().astype(int)).index(top)]
    srv = run_battery(mixes(unit)[:, cols], lab, block, 0.5 * yearly / 365.25)
    mt = pd.DataFrame(srv, index=df.index).groupby(df["month"]).sum().div(pd.Series(lab, index=df.index).groupby(df["month"]).sum(), axis=0) * 100
    mt.columns, mt.index = ["all solar", f"{top}% wind"], [MONTHS[i - 1] for i in mt.index]
    report.append(show("Demand covered by month with a half-day battery, % (case A)", mt.round(1)))

    sizes = pd.DataFrame([{"wind_energy_share_%": s, "solar_kw": yearly * (1 - s / 100) / per_kw["solar"],
                           "wind_kw": yearly * s / 100 / per_kw["wind"]} for s in sorted({0, 10, 20, top})])
    report.append(show("What those mixes mean in installed kW for the lab (case A)", sizes.round(1).to_string(index=False)))

    grid = np.arange(kw, 4 * kw, 0.1)
    rows = []
    for b in BATTERY_DAYS:
        t = cover["lab timetable"][b]
        share = int(t.idxmax())
        c = pct(run_battery(per["solar"][:, None] * grid, lab, block, b * yearly / 365.25), lab)
        hit = np.flatnonzero(c >= t.max())
        rows.append({"battery_days": b, "best_mix_%wind": share, "covered_%": t.max(),
                     "mix_solar_kw": kw * (1 - share / 100), "mix_wind_kw": yearly * share / 100 / per_kw["wind"],
                     "solar_only_kw_for_same_cover": grid[hit[0]] if len(hit) else np.nan})
    report.append(show("How much solar alone would cover as much as the best mix? (lab timetable)",
                       pd.DataFrame(rows).round(1).to_string(index=False)))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for a, t, title, lab_x in [(ax[0], cover["lab timetable"], "A. Same yearly energy", "wind's share of the energy (%)"),
                               (ax[1], eq, f"B. Same installed power ({kw:.1f} kW)", "wind's share of the installed kW (%)")]:
        for b, c in zip(BATTERY_DAYS, ["#9ecae1", "#6baed6", "#3182bd", "#08519c"]):
            a.plot(t.index, t[b], color=c, label="no battery" if b == 0 else f"{b:g}-day battery")
            a.plot(t[b].idxmax(), t[b].max(), "o", color=c)
        a.set(title=title, xlabel=lab_x, ylim=(0, 100))
    ax[0].set_ylabel("% of lab demand covered"); ax[1].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(RESULTS / "combined/figures/step2_mix.png", dpi=130)
    (RESULTS / "combined/step2_mix_report.txt").write_text("".join(report), encoding="utf-8")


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
    p.add_argument("--step", type=int, required=True, choices=[1, 2])
    args = p.parse_args()
    set_seeds()
    pd.set_option("display.width", 200)
    {1: step1, 2: step2}[args.step]()


if __name__ == "__main__":
    main()

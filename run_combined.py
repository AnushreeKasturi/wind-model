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
from src import layout as L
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


# ASSUMED sizes for the layout (user decision): no real turbine or site plan exists.
LAYOUT = {"hub_height_m": 20.0, "rotor_diameter_m": 8.0, "tower_width_m": 0.4, "rotor_solidity": 0.10,
          "field_east_west_m": 12.0, "field_north_south_m": 6.0}  # ground for about 7 kW of panels


def step3() -> None:
    """Where to put the panels around a turbine, and turbines around each other."""
    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = [show("Assumed sizes (flat open ground)", "\n".join(f"{k}: {v:g}" for k, v in LAYOUT.items()))]
    df, feat, d = load()
    t = pd.read_parquet(ROOT / "features/solar_target.parquet").reindex(df.index)
    w = df["w"].to_numpy()
    az, tilt = BEST_PANEL
    total = S.panel_irradiance(t["ghi"], t[["dhi", "bhi"]], d, tilt, az, PANEL["albedo"])
    xs = ys = np.arange(-60, 61, 1.0)
    lo, hi = L.shadow_map(d, t["bhi"], total, w, CONFIG["site"], PANEL, tilt, az, LAYOUT, xs, ys)

    ew, ns = LAYOUT["field_east_west_m"], LAYOUT["field_north_south_m"]
    rows = []
    for gap in [2, 5, 10, 15, 20, 30, 40]:
        row = {"gap_m": gap}
        for name, cx, cy in [("south", 0, -(gap + ns / 2)), ("north", 0, gap + ns / 2),
                             ("east", gap + ew / 2, 0), ("west", -(gap + ew / 2), 0)]:
            row[name] = f"{L.array_loss(lo, xs, ys, cx, cy, ew, ns):.1f} - {L.array_loss(hi, xs, ys, cx, cy, ew, ns):.1f}"
        rows.append(row)
    report.append(show(f"Yearly panel energy lost to the turbine's shadow, % (shaded area only - worst case), for a {ew:g} x {ns:g} m "
                       "panel field on each side of the tower; gap = tower to nearest panel edge", pd.DataFrame(rows).to_string(index=False)))

    pc = copy.deepcopy(TURBINES[TURBINE]["power_curve"])
    curve = F.generic_power_curve(pc["rated_kw"], pc["v_cut_in"], pc["v_rated"], pc["v_cut_out"])
    has = feat["sector"].notna().to_numpy()
    sec = feat["sector"].to_numpy(dtype=float)
    rep_, pairs = [], []
    for s_m in SENSITIVITY["sensor_height_m"]:
        for a in SENSITIVITY["shear_alpha"]:
            v = (feat["wind_speed"] * F.shear_factor(s_m, LAYOUT["hub_height_m"], a) * F.density_factor(feat["rho"])).to_numpy()
            e = curve(v)
            share = pd.Series((e * w)[has]).groupby(sec[has]).sum().reindex(range(16), fill_value=0)
            share = 100 * share / share.sum()
            rep_.append({"sensor_m": s_m, "shear": round(a, 2), "E_side (ENE, E, ESE)": share[[3, 4, 5]].sum(),
                         "W_side (WSW, W, WNW)": share[[11, 12, 13]].sum(), "N_side (NNW, N, NNE)": share[[15, 0, 1]].sum(),
                         "S_side (SSE, S, SSW)": share[[7, 8, 9]].sum()})
            sub = np.linspace(-9, 9, 5)  # spread each 22.5 deg sector over five directions
            for label, b in [("north-south line", 0), ("NE-SW line", 45), ("east-west line", 90), ("NW-SE line", 135)]:
                for flip in (0, 180):
                    pairs.append({"sensor_m": s_m, "shear": round(a, 2), "pair": label, "vane": "corrected" if not flip else "as logged",
                                  **{f"{n}D": np.mean([L.wake_loss(v[has], sec[has] * 22.5 + flip + o, w[has], curve, b, n,
                                                                   LAYOUT["rotor_diameter_m"]) for o in sub]) for n in (3, 5, 8, 10)}})
    report.append(show("Share of turbine energy by the side the wind comes from, %", pd.DataFrame(rep_).round(1).to_string(index=False)))
    pw = pd.DataFrame(pairs)
    base = pw[(pw["sensor_m"] == 10) & (pw["shear"] == 0.14)].drop(columns=["sensor_m", "shear"])
    report.append(show("If there are two turbines: % of the pair's energy lost to wakes, by line and spacing in rotor diameters "
                       f"(1D = {LAYOUT['rotor_diameter_m']:g} m)", base.round(1).to_string(index=False)))
    rng_ = pw[pw["vane"] == "corrected"].groupby("pair", sort=False)[["3D", "5D", "8D", "10D"]].agg(["min", "max"])
    report.append(show("   Range over the four wind assumptions", rng_.round(1)))

    half = ns / 2
    gaps = np.arange(0, 41, 1.0)
    lim = {}
    for side, sg in [("south", -1), ("north", 1)]:
        worst = np.array([L.array_loss(hi, xs, ys, 0, sg * (g + half), ew, ns) for g in gaps])
        ok = np.flatnonzero(worst < 1)
        lim[side] = float(gaps[ok[0]]) if len(ok) else None
    report.append(show("Smallest gap keeping the worst-case loss under 1%, m (None = not within 40 m)", lim))
    pick = 10.0
    cy = -(pick + half)
    final = {"panels": f"south of the turbine, {pick:g} m gap, facing south at {tilt:g} deg",
             "shadow_loss_%": [round(L.array_loss(lo, xs, ys, 0, cy, ew, ns), 2), round(L.array_loss(hi, xs, ys, 0, cy, ew, ns), 2)],
             "open_sides": "east and west", "if_space_is_tight": "5 m gap", "more_turbines": "north of the first one, 5 rotor diameters (40 m) apart",
             "assumed_sizes": LAYOUT, "note": "flat open ground; no site plan, buildings or trees known"}
    report.append(show("Suggested layout", json.dumps(final, indent=1)))
    (RESULTS / "combined/layout.json").write_text(json.dumps(final, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.2), width_ratios=[1.15, 1])
    lev = [0, 0.5, 1, 2, 4, 8, 16, 100]
    from matplotlib.colors import BoundaryNorm
    cm = ax[0].pcolormesh(xs, ys, hi, cmap="Greys", norm=BoundaryNorm(lev, 256), shading="nearest")
    fig.colorbar(cm, ax=ax[0], label="worst-case yearly loss (%)", ticks=lev[:-1])
    ax[0].plot(0, 0, "^", color="#4C78A8", ms=11)
    ax[0].annotate("turbine", (0, 0), (4, 2), color="#2F5597", weight="bold",
                   bbox={"fc": "white", "ec": "none", "pad": 1.5})
    ax[0].add_patch(plt.Rectangle((-ew / 2, cy - half), ew, ns, fc="#F58518", ec="black", alpha=0.9))
    ax[0].annotate("panels", (ew / 2, cy), (ew / 2 + 2, cy - 2), color="#B85C00", weight="bold")
    ax[0].set(xlim=(-45, 45), ylim=(-45, 45), aspect="equal", xlabel="metres east of the turbine", ylabel="metres north",
              title="Turbine shadow on the ground, whole year")
    g = np.array([2, 5, 10, 15, 20, 30, 40])
    for side, c, fx, fy in [("north", "#333333", 0, 1), ("east", "#4C78A8", 1, 0), ("west", "#72B7B2", -1, 0), ("south", "#F58518", 0, -1)]:
        pos = [(fx * (q + ew / 2), fy * (q + ns / 2)) for q in g]
        a_, b_ = ([L.array_loss(m, xs, ys, x, y, ew, ns) for x, y in pos] for m in (lo, hi))
        ax[1].fill_between(g, a_, b_, color=c, alpha=0.2)
        ax[1].plot(g, b_, color=c, label=f"panels {side} of turbine")
    ax[1].set(xlabel="gap between tower and panels (m)", ylabel="yearly panel energy lost (%)", ylim=(0, None),
              title="Loss by side (line = worst case)")
    ax[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "combined/figures/step3_layout.png", dpi=130)
    (RESULTS / "combined/step3_layout_report.txt").write_text("".join(report), encoding="utf-8")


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


# Grid for the web page's battery table: yearly panel and turbine energy as a
# multiple of yearly demand, battery in days of demand, and hub / sensor wind
# speed ratio. The page interpolates between these.
PAGE_AXES = {
    "k": [1.0, 1.3, 1.7],
    "battery": [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1, 1.5, 3],
    "wind": [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 2, 4],
    "solar": [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.1, 1.25, 1.5, 2, 3, 6],
}


def step4() -> None:
    """Refresh the solar and combined summaries in web/index.html. Only monthly
    totals, average daily profiles and pre-calculated battery results go into
    the page: no half-hourly readings, because the repo and page are public."""
    import json
    import re

    df, feat, d = load()
    t = pd.read_parquet(ROOT / "features/solar_target.parquet").reindex(df.index)
    w, month, block = df["w"].to_numpy(), df["month"].to_numpy(), feat["block_id"].to_numpy()
    months = sorted(set(month.tolist()))
    by_month = lambda x: np.stack([x[month == m].mean(axis=0) for m in months])

    # Solar tab. Energy = 0.5 h x (light - tc x heat) x (1 - losses) / 1000 per kW, so the
    # monthly means of light and heat are enough for any temperature coefficient and losses.
    ms = feat["wind_speed"].to_numpy()
    sun, solar = {}, {}
    for key, g in [("1", t["ghi"]), ("0", d["ghi"])]:
        parts = S.split_diffuse(g, d)
        light, heat = [], []
        for az in np.arange(16) * 22.5:
            for tilt in range(0, 91, 5):
                p = S.panel_irradiance(g, parts, d, tilt, az, PANEL["albedo"]).to_numpy()
                cell = d["temp_c"].to_numpy() + p / (PANEL["faiman_u0"] + PANEL["faiman_u1"] * ms)
                light.append(by_month(p) * 24)
                heat.append(by_month(p * (cell - 25)) * 24)
        sun[key] = {"light": np.stack(light, axis=1).round().astype(int).tolist(),
                    "heat": np.stack(heat, axis=1).round().astype(int).tolist()}
        poa = S.panel_irradiance(g, parts, d, BEST_PANEL[1], BEST_PANEL[0], PANEL["albedo"])
        solar[key] = S.panel_energy(poa, d["temp_c"], feat["wind_speed"], PANEL, CONFIG["step_hours"])["energy_kwh"].to_numpy()

    # Wind + solar tab: demand covered per month for every point of the grid.
    prof, _ = lab_timetable()
    slot = df["hour"].to_numpy() * 2 + (df.index - pd.Timedelta(minutes=15)).minute // 30
    year = lambda x: float((x * w).sum())
    unit = lambda x: x / year(x)
    pc = TURBINES[TURBINE]["power_curve"]
    curve = F.generic_power_curve(pc["rated_kw"], pc["v_cut_in"], pc["v_rated"], pc["v_cut_out"])
    rho = F.density_factor(feat["rho"]).to_numpy()
    wind = [unit(curve(ms * k * rho)) for k in PAGE_AXES["k"]]
    loads = {"lab": unit(prof.to_numpy()[slot]), "flat": unit(np.ones(len(df)))}
    a_w, a_s = (np.array(x, float).ravel() for x in np.meshgrid(PAGE_AXES["wind"], PAGE_AXES["solar"], indexing="ij"))
    sun_unit = unit(solar["1"])
    abc = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
    cover = {}
    for name, ld in loads.items():
        text = []
        for e in wind:
            gen = sun_unit[:, None] * a_s + e[:, None] * a_w
            for b in PAGE_AXES["battery"]:
                met = by_month(run_battery(gen, ld, block, b / 365.25)) / by_month(ld)[:, None]
                for v in np.clip((met.T * 4095).round(), 0, 4095).astype(int).ravel():
                    text.append(abc[v >> 6] + abc[v & 63])
        cover[name] = "".join(text)

    seasons = {"all": months, "wet": [6, 7, 9], "dry": [10, 11, 12, 1, 2, 3, 4]}
    day = {}
    for s, ms_ in seasons.items():
        on = np.isin(month, ms_)
        prof_ = lambda x: [round(float(np.average(x[on & (slot == i)], weights=w[on & (slot == i)])) * 2000, 4) for i in range(48)]
        day[s] = {"sun": {k: prof_(unit(v)) for k, v in solar.items()}, "wind": [prof_(e) for e in wind]}

    sums = {"months": months, "sun": sun, "axes": PAGE_AXES, "cover": cover, "day": day,
            "lab": [round(float(v), 3) for v in prof]}
    acc = json.loads((RESULTS / "solar/solar_accuracy.json").read_text(encoding="utf-8"))
    page = ROOT / "web/index.html"
    html = page.read_text(encoding="utf-8")
    for k, blob in {"sums": sums, "sacc": acc}.items():
        txt = json.dumps(blob, separators=(",", ":"))
        html, n = re.subn(rf'(<script id="{k}" type="application/json">).*?(</script>)',
                          lambda m: m.group(1) + txt + m.group(2), html, flags=re.S)
        if n != 1:
            raise ValueError(f"web/index.html: block {k} not found")
    page.write_text(html, encoding="utf-8")
    show("Web page data refreshed", f"summaries only; page is {len(html) / 1024:.0f} KB")


# Step 5 prices, rupees per kW (per kWh for the battery): ASSUMED, from public ranges, before any subsidy.
# Solar 40-70 thousand and 1 kW wind 80-100 thousand: CSTEP, "The forgotten case of small wind turbines";
# wind hybrids 2-3 lakh: pv-tech, quoting the ministry; lithium battery 20-35 thousand: 2026 Indian retail listings.
PRICES = {"middle": {"solar": 55_000, "wind": 100_000, "battery": 25_000},
          "kind to wind": {"solar": 70_000, "wind": 80_000, "battery": 35_000},
          "hard on wind": {"solar": 40_000, "wind": 250_000, "battery": 20_000}}
UNITS = {"solar": 0.5, "wind": 1.0, "battery": 5.0}  # one panel, 1 kW of turbine, one battery pack
BUDGETS = [200_000, 400_000, 600_000, 800_000, 1_000_000]
WIND_CASES = {"base wind": (10, 1 / 7), "strongest wind case": (3, 0.25)}


def step5() -> None:
    """Join the two roses: weighted sum by direction, and the best system for a budget (MILP)."""
    import itertools
    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src import planner as P

    report = []
    wr = pd.DataFrame(json.loads((RESULTS / "wind_accuracy.json").read_text(encoding="utf-8"))["rose"])
    sr = pd.DataFrame(json.loads((RESULTS / "solar/sun_rose_export.json").read_text(encoding="utf-8"))["sectors"])
    if list(wr["direction"]) != list(sr["direction"]):
        raise ValueError("the two roses use different sectors")
    rose = pd.DataFrame({"wind": wr["energy_pct"].to_numpy(), "sun": sr["direct_sunlight_share_pct"].to_numpy()}, index=wr["direction"])
    for a in (0.25, 0.5, 0.75):
        rose[f"score, wind weight {a:g}"] = a * rose["wind"] + (1 - a) * rose["sun"]
    report.append(show("Weighted sum of the two roses: % of energy ARRIVING from each direction (how much an obstacle there would cost)", rose.round(1)))
    report.append("Wind = turbine energy by the direction it blows from. Sun = direct sunlight by the direction it shines from.\n"
                  "The weight is a choice, not a result, so three are shown.\n")

    df, feat, _ = load()
    block = feat["block_id"].to_numpy()
    w = df["w"].to_numpy()
    prof, _ = lab_timetable()
    slot = df["hour"].to_numpy() * 2 + (df.index - pd.Timedelta(minutes=15)).minute // 30
    ld = prof.to_numpy()[slot] * CONFIG["step_hours"]
    total = float((ld * w).sum())
    report.append(show("Planner setup", f"Demand: lab timetable, {total:,.0f} kWh a year.\nUnits: {UNITS}\nPrices (assumed, Rs per kW or kWh): {PRICES}\n"
                       "The planner sees one typical week per recorded month; every answer is then re-scored on the whole record."))
    weeks = P.typical_weeks(df, block)
    mw = df.groupby("month")["w"].sum()
    W = np.array([np.full(336, mw[df["month"].iloc[k[0]]] / 336) for k in weeks])

    # every combination on the whole record, to check the planner's answers
    ns, nt_, nb = np.arange(0, 51), np.arange(0, 13), np.arange(0, 21)
    rows, curves = [], {}
    for case, (sm, al) in WIND_CASES.items():
        wind = wind_per_kw(feat, sm, al).to_numpy()
        gen = df["solar"].to_numpy()[:, None] * np.repeat(ns, len(nt_)) * UNITS["solar"] + wind[:, None] * np.tile(nt_, len(ns)) * UNITS["wind"]
        cov = np.stack([100 * (run_battery(gen, ld, block, b * UNITS["battery"]) * w[:, None]).sum(0) / total for b in nb], axis=-1)
        cov = cov.reshape(len(ns), len(nt_), len(nb))
        curves[case] = cov
        print("  table ready:", case, flush=True)
        for (pn, pr), bud in itertools.product(PRICES.items(), BUDGETS):
            if case != "base wind" and pn == "hard on wind":
                continue
            r = P.plan(df["solar"].to_numpy()[np.array(weeks)], wind[np.array(weeks)], ld[np.array(weeks)], W, UNITS, pr, bud)
            cost = (ns[:, None, None] * UNITS["solar"] * pr["solar"] + nt_[None, :, None] * UNITS["wind"] * pr["wind"]
                    + nb[None, None, :] * UNITS["battery"] * pr["battery"])
            ok = np.where(cost <= bud, cov, -1)
            q = np.unravel_index(ok.argmax(), ok.shape)
            i, j, k = r["n"]
            real = cov[i, j, k] if i < len(ns) and j < len(nt_) and k < len(nb) else np.nan
            rows.append({"wind": case, "prices": pn, "budget_lakh": bud / 1e5, "panels_kw": i * UNITS["solar"], "turbine_kw": j * UNITS["wind"],
                         "battery_kwh": k * UNITS["battery"], "cost_lakh": r["cost"] / 1e5, "planner_%": r["covered"], "full_record_%": real,
                         "best_possible_%": ok.max(), "best_possible": f"{ns[q[0]] * UNITS['solar']:g} / {nt_[q[1]] * UNITS['wind']:g} / {nb[q[2]] * UNITS['battery']:g}",
                         "solved": r["finished"]})
            print("  ", {a: b for a, b in rows[-1].items() if a in ("wind", "prices", "budget_lakh", "panels_kw", "turbine_kw", "battery_kwh", "full_record_%", "best_possible_%", "solved")}, flush=True)
    res = pd.DataFrame(rows)
    report.append(show("Best system for each budget (best_possible = panels / turbine / battery from trying every combination on the whole record)",
                       res.round(1).to_string(index=False)))
    report.append(f"Planner within {(res['best_possible_%'] - res['full_record_%']).max():.1f} points of the best possible in every case.\n")

    be = []
    for case, cov in curves.items():
        for bud in BUDGETS:
            pr = PRICES["middle"]
            top = 0
            for x in range(5_000, 250_001, 5_000):
                cost = (ns[:, None, None] * UNITS["solar"] * pr["solar"] + nt_[None, :, None] * x + nb[None, None, :] * UNITS["battery"] * pr["battery"])
                ok = np.where(cost <= bud, cov, -1)
                if ok[:, 1:].max() > ok[:, 0].max() + 0.05:
                    top = x
            be.append({"wind": case, "budget_lakh": bud / 1e5, "turbine_worth_it_up_to_Rs_per_kW": top})
    report.append(show("How cheap would a turbine have to be? (middle solar and battery prices, whole record)",
                       pd.DataFrame(be).pivot(index="budget_lakh", columns="wind", values="turbine_worth_it_up_to_Rs_per_kW")))

    (RESULTS / "combined/budget_plan.json").write_text(json.dumps({"units": UNITS, "prices_assumed": PRICES, "plans": res.round(2).to_dict(orient="records")},
                                                                  indent=1, default=float), encoding="utf-8")
    fig = plt.figure(figsize=(12, 4.8))
    ax = fig.add_subplot(1, 2, 1, projection="polar")
    th = np.arange(16) * np.pi / 8
    ax.bar(th, rose["sun"] / 2, width=0.36, color="#F58518", label="sun (half weight)")
    ax.bar(th, rose["wind"] / 2, width=0.36, bottom=rose["sun"] / 2, color="#4C78A8", label="wind (half weight)")
    ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
    ax.set_xticks(th[::2], rose.index[::2]); ax.set_title("Where the energy arrives from (%)", pad=16)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.25), ncols=2, frameon=False)
    ax = fig.add_subplot(1, 2, 2)
    for pn, c in zip(PRICES, ["#4C78A8", "#72B7B2", "#F58518"]):
        g = res[(res["wind"] == "base wind") & (res["prices"] == pn)]
        ax.plot(g["budget_lakh"], g["full_record_%"], "o-", color=c, label=f"{pn} prices")
    ax.set(xlabel="budget (lakh rupees)", ylabel="lab demand covered (%)", title="Best system for each budget", ylim=(0, 100))
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(RESULTS / "combined/figures/step5_combine.png", dpi=130, bbox_inches="tight")
    (RESULTS / "combined/step5_combine_report.txt").write_text("".join(report), encoding="utf-8")


def step6() -> None:
    """Rank candidate positions around the station with spacing and shading rules."""
    import json

    report = []
    df, feat, d = load()
    t = pd.read_parquet(ROOT / "features/solar_target.parquet").reindex(df.index)
    w = df["w"].to_numpy()
    az, tilt = BEST_PANEL
    xs = ys = np.arange(-110, 111, 2.0)
    total = S.panel_irradiance(t["ghi"], t[["dhi", "bhi"]], d, tilt, az, PANEL["albedo"])
    _, hi = L.shadow_map(d, t["bhi"], total, w, CONFIG["site"], PANEL, tilt, az, LAYOUT, xs, ys)
    ew, ns = LAYOUT["field_east_west_m"], LAYOUT["field_north_south_m"]
    D = LAYOUT["rotor_diameter_m"]
    kw_s, kw_w = RANK["panels_kw"], RANK["turbine_kw"]
    sun_year = kw_s * float((df["solar"] * w).sum())
    sec = feat["sector"].to_numpy(dtype=float)
    has = feat["sector"].notna().to_numpy()
    pc = copy.deepcopy(TURBINES[TURBINE]["power_curve"])
    curve = F.generic_power_curve(pc["rated_kw"], pc["v_cut_in"], pc["v_rated"], pc["v_cut_out"])
    names = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    loss_at = lambda x, y: L.array_loss(hi, xs, ys, x, y, ew, ns)
    report.append(show("Rules (assumed)", "\n".join(f"{k}: {v}" for k, v in RANK.items())))
    report.append("Every position sees the same wind and sun (one station), so this ranks positions around this site, not different sites.\n")

    cases = [(s_m, a, flip) for s_m in SENSITIVITY["sensor_height_m"] for a in SENSITIVITY["shear_alpha"] for flip in (0, 180)]
    speed, energy, side = {}, {}, {}
    for s_m, a, flip in cases:
        v = (feat["wind_speed"] * F.shear_factor(s_m, LAYOUT["hub_height_m"], a) * F.density_factor(feat["rho"])).to_numpy()
        e = wind_per_kw(feat, s_m, a).to_numpy() * w
        speed[(s_m, a, flip)], energy[(s_m, a, flip)] = v, kw_w * e.sum()
        frm = (sec * 22.5 + flip) % 360
        side[(s_m, a, flip)] = [100 * e[has & (np.abs((frm - b + 180) % 360 - 180) <= 22.5)].sum() / e[has].sum() for b in range(0, 360, 45)]
    share = np.max([side[c] for c in cases], axis=0)

    rows = []
    for i, b in enumerate(range(0, 360, 45)):
        for gap in RANK["panel_gaps_m"]:
            u, v_ = np.sin(np.radians(b)), np.cos(np.radians(b))
            reach = gap + min(ew / 2 / max(abs(u), 1e-9), ns / 2 / max(abs(v_), 1e-9))
            q = loss_at(u * reach, v_ * reach)
            why = [x for x, bad in [("shadow", q > RANK["max_shadow_loss_%"]), ("blocks wind side", share[i] > RANK["max_wind_share_%"])] if bad]
            rows.append({"panels_on_side": names[i], "gap_m": gap, "shadow_loss_%": q, "wind_from_that_side_%": share[i],
                         "panel_kwh_year": sun_year * (1 - q / 100), "allowed": "yes" if not why else "no: " + ", ".join(why)})
    a_ = pd.DataFrame(rows)
    a_["_l"] = a_["shadow_loss_%"].round(1)
    a_["_ok"] = a_["allowed"] == "yes"
    a_ = a_.sort_values(["_ok", "_l", "gap_m", "wind_from_that_side_%"], ascending=[False, True, True, True]).drop(columns=["_l", "_ok"]).reset_index(drop=True)
    a_.index += 1
    report.append(show("Panel positions ranked: allowed first, then least worst-case shadow loss (to 0.1%), then shortest gap (cable)", a_.round(2).to_string()))

    best = a_.iloc[0]
    b = names.index(best["panels_on_side"]) * 45
    u, v_ = np.sin(np.radians(b)), np.cos(np.radians(b))
    reach = best["gap_m"] + min(ew / 2 / max(abs(u), 1e-9), ns / 2 / max(abs(v_), 1e-9))
    px, py = u * reach, v_ * reach
    sub, rows, full = np.linspace(-9, 9, 5), [], {}
    for i, bb in enumerate(range(0, 360, 45)):
        for n in RANK["turbine_spacing_D"]:
            tx, ty = n * D * np.sin(np.radians(bb)), n * D * np.cos(np.radians(bb))
            if abs(tx - px) < ew / 2 + RANK["panel_gaps_m"][0] and abs(ty - py) < ns / 2 + RANK["panel_gaps_m"][0]:
                continue  # would stand in the panel field
            q = loss_at(px - tx, py - ty)
            tot, wk = [], []
            for c in cases:
                wl = np.mean([L.wake_loss(speed[c][has], sec[has] * 22.5 + c[2] + o, w[has], curve, bb, n, D) for o in sub])
                wk.append(wl)
                tot.append(2 * energy[c] * (1 - wl / 100) + sun_year * (1 - q / 100))
            full[(names[i], n)] = tot
            rows.append({"second_turbine": names[i], "spacing_D": n, "metres": n * D, "wake_loss_%_base": wk[0], "wake_loss_%_worst": max(wk),
                         "extra_shadow_loss_%": q, "total_kwh_year_base": tot[0],
                         "allowed": "yes" if n >= RANK["min_spacing_D"] and q <= RANK["max_shadow_loss_%"] else "no"})
    f = pd.DataFrame(full)
    ok = [(r["second_turbine"], r["spacing_D"]) for r in rows if r["allowed"] == "yes"]
    rk = f[ok].rank(axis=1, ascending=False)
    b_ = pd.DataFrame(rows).set_index(["second_turbine", "spacing_D"])
    b_["mean_rank_8_cases"], b_["worst_rank"] = rk.mean(), rk.max()
    b_ = b_.sort_values(["mean_rank_8_cases", "metres"]).reset_index()
    b_.index += 1
    report.append(show(f"Second turbine positions ranked, panels {best['panels_on_side']} of the first at {best['gap_m']:g} m (8 cases: sensor height, shear, vane corrected or as logged)",
                       b_.round(2).to_string()))
    rep = {"rules_assumed": RANK, "panels": a_.round(2).reset_index(names="rank").to_dict(orient="records"),
           "second_turbine": b_.round(2).reset_index(names="rank").to_dict(orient="records"),
           "note": "positions around one station, not different sites"}
    (RESULTS / "combined/position_ranking.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    (RESULTS / "combined/step6_ranking_report.txt").write_text("".join(report), encoding="utf-8")


# Step 6 rules: ASSUMED. Spacing follows common practice; nothing here comes from a site plan.
RANK = {"panels_kw": 7.0, "turbine_kw": 4.7, "panel_gaps_m": [5, 10, 15, 20, 30], "max_shadow_loss_%": 1.0, "max_wind_share_%": 15.0,
        "turbine_spacing_D": [3, 5, 8], "min_spacing_D": 5}


# Step 7 classes, kWh per half-hour: ASSUMED limits; other limits give other percentages.
CLASSES = {"wind": ([5.0], ["Not producing", "Producing"]), "solar": ([0.1, 0.3], ["Low", "Medium", "High"])}


def step7() -> None:
    """Confusion matrices: the predicted energy amounts grouped into classes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src import evaluate as E

    report = ["The models predict amounts, so this is an extra view; R2 and RMSE are the main results.\n"]
    fig, ax = plt.subplots(2, 2, figsize=(11, 9.5))
    for r, (src, guess) in enumerate([("wind", "Persistence (extra)"), ("solar", "Same cloudiness")]):
        p = pd.read_parquet(ROOT / f"features/{src}_test_predictions.parquet")
        limits, names = CLASSES[src]
        for c, (col, label) in enumerate([("RandomForest", "random forest"), ("MLP", "MLP"), (guess, "simple guess")]):
            m = E.confusion(p["y_true"], p[col], limits)
            right = 100 * np.trace(m) / m.sum()
            per = pd.DataFrame({"precision_%": 100 * np.diag(m) / m.sum(axis=0), "recall_%": 100 * np.diag(m) / m.sum(axis=1)}, index=names)
            report.append(show(f"{src}, {label}: {right:.1f}% correct of {m.sum()} (rows actual, columns predicted)",
                               pd.DataFrame(m, names, names).join(per.round(1))))
            if c == 2:
                continue
            q, a = 100 * m / m.sum(axis=1, keepdims=True), ax[r, c]
            a.imshow(q, cmap="Blues", vmin=0, vmax=100)
            for i, j in np.ndindex(m.shape):
                a.text(j, i, f"{m[i, j]:,}\n({q[i, j]:.0f}%)", ha="center", va="center", fontsize=13, color="white" if q[i, j] > 55 else "black")
            a.set_xticks(range(len(m)), names)
            a.set_yticks(range(len(m)), names, rotation=90, va="center")
            a.set(xlabel="Predicted", ylabel="Actual", title=f"{src.capitalize()}, {label}: {right:.0f}% correct")
    fig.text(0.5, 0.005, "10 held-out test weeks. % = share of each actual class (row). Wind: producing = at least 5 kWh per half-hour (1.5 MW turbine).\n"
             "Solar, 1 kW panel, daylight: low < 0.1, medium 0.1 to 0.3, high 0.3 kWh or more per half-hour.", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(RESULTS / "combined/figures/step7_confusion.png", dpi=130)
    (RESULTS / "combined/step7_confusion_report.txt").write_text("".join(report), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--step", type=int, required=True, choices=[1, 2, 3, 4, 5, 6, 7])
    args = p.parse_args()
    set_seeds()
    pd.set_option("display.width", 200)
    {1: step1, 2: step2, 3: step3, 4: step4, 5: step5, 6: step6, 7: step7}[args.step]()


if __name__ == "__main__":
    main()

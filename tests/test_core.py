"""Quick checks of the core formulas. No data files needed: python -m pytest"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_combined import run_battery
from run_wind import CONFIG
from src import evaluate as E
from src import features as F
from src import layout as L
from src import models as M
from src import planner as P
from src import solar as S
from src import validate as V

CURVE = F.generic_power_curve(1500, 3.5, 12, 25)


def test_compass_labels():
    deg, bad = V.compass_to_degrees(pd.Series(["N", "nne", "E", "NNW", "---"]))
    assert deg[:4].tolist() == [0, 22.5, 90, 337.5]
    assert bad.tolist() == [False] * 4 + [True]


def test_sectors_wrap_at_north():
    assert F.sector_of(pd.Series([0.0, 355.0, 90.0, 270.0]), 16).tolist() == [0, 0, 4, 12]


def test_vane_turn_is_applied_once():
    n = 4
    raw = pd.DataFrame({"Wind Speed": 3.0, "Hi Speed": 5.0, "Wind Dir": [90.0, 270.0, 0.0, np.nan], "Temp Out": 25.0, "Bar": 756.0,
                        "Wind Samp": 700, "block_id": 0, "any_flag": False}, index=pd.date_range("2024-06-01", periods=n, freq="30min"))
    raw["ts_date_time"] = raw.index
    f = F.build_step_features(raw, {**CONFIG, "vane_turn_deg": 180.0})
    assert f["wind_dir_deg"][:3].tolist() == [270, 90, 180]
    assert f["wind_dir_logged_deg"][:3].tolist() == [90, 270, 0]
    assert f["sector"][:3].tolist() == [12, 4, 8] and pd.isna(f["sector"].iloc[3])


def test_vane_check_finds_a_backwards_vane():
    i = pd.date_range("2024-06-01 00:30", periods=200, freq="30min")
    ref = pd.DataFrame({"speed": 4.0, "dir": 260.0}, index=pd.date_range("2024-05-31", periods=300, freq="h"))
    j = V.compare_direction(pd.Series(4.0, index=i), pd.Series(80.0, index=i), ref)
    assert V.mean_angle(j["turn"])[0] == pytest.approx(180)


def test_power_curve():
    assert CURVE(np.array([0, 3.4, 12, 24.9, 25, 30])).tolist() == [0, 0, 1500, 1500, 0, 0]
    assert np.all(np.diff(CURVE(np.linspace(3.5, 12, 50))) > 0)


def test_shear_and_density():
    assert F.shear_factor(10, 80, 1 / 7) == pytest.approx(1.346, abs=1e-3)
    assert F.density_factor(1.225) == pytest.approx(1)


def test_buffer_separates_train_and_test():
    i = pd.date_range("2024-01-01 00:30", periods=48 * 70, freq="30min")
    sub = M.weekly_sub_blocks(i, pd.Series(0, index=i))
    role = M.assign_roles(sub, 5, 2, 48)
    test, train = i[role == "test"], i[role == "train"]
    assert len(test) and min(abs(train - t).min() for t in test[::48]) > pd.Timedelta(days=1) - pd.Timedelta(minutes=30)


def test_sun_and_flat_panel():
    noon = S.sun_position(pd.DatetimeIndex(["2024-03-20 12:27"]), 12.894, 77.6757)
    assert noon["elevation"].iloc[0] == pytest.approx(90 - 12.894, abs=0.7)
    d = pd.DataFrame({"ghi_ext": [1300.0], "sun_elevation": [70.0], "sun_azimuth": [180.0]})
    ghi = pd.Series([800.0])
    parts = S.split_diffuse(ghi, d)
    assert parts.sum(axis=1).iloc[0] == pytest.approx(800)
    assert S.panel_irradiance(ghi, parts, d, 0, 180, 0.2).iloc[0] == pytest.approx(800)  # flat panel sees the horizontal light


def test_wake_only_when_in_line():
    v, w = np.full(10, 8.0), np.ones(10)
    assert L.wake_loss(v, np.full(10, 270.0), w, CURVE, 90, 5, 8) > 5
    assert L.wake_loss(v, np.full(10, 270.0), w, CURVE, 0, 5, 8) == pytest.approx(0)


def test_battery_never_creates_energy():
    rng = np.random.default_rng(0)
    gen, load = rng.uniform(0, 2, (500, 1)), np.full(500, 1.0)
    none, some = run_battery(gen, load, np.zeros(500), 0), run_battery(gen, load, np.zeros(500), 5)
    assert np.all(some <= load[:, None] + 1e-9) and some.sum() >= none.sum()
    assert some.sum() <= gen.sum() + 2.5


def test_planner_matches_trying_everything():
    day = np.clip(np.sin(np.linspace(0, 2 * np.pi, 48, endpoint=False) - np.pi / 2), 0, None) * 0.4
    sun, wind, load = day[None], np.full((1, 48), 0.02), np.full((1, 48), 0.3)
    unit, price = {"solar": 0.5, "wind": 1.0, "battery": 5.0}, {"solar": 50e3, "wind": 100e3, "battery": 20e3}
    r = P.plan(sun, wind, load, np.ones((1, 48)), unit, price, 400e3)
    best = 0
    for s in range(17):
        for t in range(5):
            for b in range(5):
                if s * 25e3 + t * 100e3 + b * 100e3 > 400e3:
                    continue
                g = np.tile(s * 0.5 * sun[0] + t * wind[0], 20)[:, None]  # repeat until the battery settles
                m = run_battery(g, np.tile(load[0], 20), np.zeros(960), b * 5.0)[-48:]
                best = max(best, 100 * m.sum() / load.sum())
    assert r["cost"] <= 400e3 and r["covered"] == pytest.approx(best, abs=0.2)


def test_confusion_counts():
    assert E.confusion([0, 5, 9, 1], [0, 4, 9, 6], [5]).tolist() == [[1, 1], [1, 1]]


def test_pinball_and_interval_scores():
    from src import dsm as D
    y = np.array([1.0, 2.0, 3.0])
    q = np.array([[0.5, 1.0, 1.5], [1.0, 2.0, 3.0], [3.5, 4.0, 4.5]])
    s = D.interval_scores(y, q)
    assert s["MAE"] == pytest.approx(1 / 3)
    assert s["coverage_10_90_%"] == pytest.approx(200 / 3)
    assert D.pinball(y, np.repeat(y[:, None], 3, axis=1)) == 0.0
    assert D.pinball(np.array([1.0]), np.array([[0.0, 0.0, 0.0]])) == pytest.approx((0.1 + 0.5 + 0.9) / 3)


def test_schedule_meets_windows_and_operation_balances():
    from src import dsm as D
    apps = [{"name": "a", "kw": 3.0, "hours": 2, "window": (9, 15), "preferred_start": 9},
            {"name": "b", "kw": 2.0, "hours": 3, "window": (0, 24), "preferred_start": 18}]
    bat = {"capacity_kwh": 10.0, "power_kw": 4.0, "efficiency": 0.95, "soc_min_kwh": 1.0, "soc_start_kwh": 5.0}
    cost = {"lambda_peak": 10.0, "mu_curtail": 1.0, "rho_discomfort": 0.1, "soc_value_per_kwh": 6.0}
    h = np.arange(24)
    pv = np.clip(8 * np.sin(np.pi * (h - 6) / 12), 0, None)
    dem = np.full(24, 2.0)
    price = np.where((h >= 18) & (h < 22), 10.0, 6.0)
    p = D.plan_day(pv, dem, [1.0], price, apps, bat, cost)
    for a, app in enumerate(apps):
        assert p["x"][a].sum() == app["hours"]
        assert p["x"][a][~D.allowed(app)].sum() == 0
    assert p["x"][0][9:15].sum() == 2 and p["x"][0][(h >= 9) & (h < 15) & (pv > 0)].sum() == 2
    r = D.operate_day(pv, dem, p["x"], apps, bat, price, cost, p["soc"][0], p["peak_limit"])
    assert r["violation_hours"] == 0
    assert (r["grid"] >= -1e-9).all() and (r["curtail"] >= -1e-9).all()
    base = D.operate_day(pv, dem, D.no_dsm_schedule(apps), apps, bat, price, cost)
    assert r["cost"] <= base["cost"] + 1e-6


def test_conformal_offset_reaches_target_coverage():
    from src import dsm as D
    rng = np.random.default_rng(0)
    y = rng.normal(size=4000)
    lo, hi = np.full_like(y, -0.5), np.full_like(y, 0.5)  # too narrow: covers about 38%
    off = D.conformal_offset(D.conformity_scores(y[:2000], lo[:2000], hi[:2000]), 0.8)
    covered = (y[2000:] >= lo[2000:] - off) & (y[2000:] <= hi[2000:] + off)
    assert off > 0 and abs(covered.mean() - 0.8) < 0.03


def test_physics_timexer_is_zero_at_night_and_ordered():
    from src import timexer as TX
    m = TX.build(48, 24, 3, d=16, heads=2, blocks=1, physics=True)
    rng = np.random.default_rng(0)
    cap = np.tile(np.r_[np.zeros(6), np.linspace(0.1, 0.8, 12), np.zeros(6)], (4, 1)).astype("float32")
    q = m.predict([rng.random((4, 48), dtype="float32"), rng.random((4, 3, 72), dtype="float32"), cap], verbose=0)
    assert q.shape == (4, 24, 3)
    assert np.all(q[:, :6] == 0) and np.all(q[:, -6:] == 0)          # no solar at night
    assert np.all(np.diff(q, axis=-1) >= -1e-6)                     # q10 <= q50 <= q90
    assert np.all(q[..., 1] <= 1.3 * cap + 1e-6)                    # median never above 1.3 x clear-sky


def test_pinball_loss_keeps_one_value_per_hour_for_weights():
    from src import timexer as TX
    y = np.zeros((2, 24), "float32")
    p = np.ones((2, 24, 3), "float32")
    loss = np.asarray(TX.pinball_loss(y, p))
    assert loss.shape == (2, 24)
    assert np.allclose(loss, np.mean([0.9, 0.5, 0.1]))               # over-forecast by 1: (1 - tau) each


def test_web_clear_sky_is_zero_at_night_and_peaks_near_noon():
    import run_novel as N
    idx = pd.date_range("2024-03-20", periods=24, freq="h")
    c = N.clear_sky_hourly(idx, 12.894, 77.6757, 5.5)
    assert np.all(c[:5] == 0) and np.all(c[20:] == 0)
    assert 11 <= int(np.argmax(c)) <= 12 and 900 < c.max() < 1100


def test_iced_conformal_band_covers_validation_and_never_goes_negative():
    import run_iced as I
    rng = np.random.default_rng(0)
    y = rng.uniform(0.1, 0.3, 200)
    q = np.column_stack([y * 0.95, y, y * 1.05]) + rng.normal(0, 0.03, (200, 1))
    band = I.conformal(q, y, q)
    assert np.mean((y >= band[:, 0]) & (y <= band[:, 2])) >= 0.8
    assert band[:, 0].min() >= 0

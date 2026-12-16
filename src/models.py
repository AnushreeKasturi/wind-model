"""Steps 4-5: block-wise train/test split, blocked CV, and the models."""
from __future__ import annotations

import numpy as np
import pandas as pd

STEPS_PER_DAY = 48


# ---------------------------------------------------------------- step 4: split
def weekly_sub_blocks(index: pd.DatetimeIndex, block_id: pd.Series, min_rows: int = STEPS_PER_DAY) -> pd.Series:
    """Cut each contiguous block at calendar-week boundaries (weeks start
    Monday 00:00). A piece shorter than min_rows is merged into the previous
    piece of the same block (or the next one if it is the block's first)."""
    week = index.to_period("W-SUN").start_time
    key = pd.DataFrame({"block": block_id.to_numpy(), "week": week}, index=index)
    sub = key.groupby(["block", "week"], sort=True).ngroup().to_numpy()
    sub = pd.Series(sub, index=index)

    # merge short fragments within the same block
    sizes = sub.value_counts()
    for s in sorted(sizes.index):
        if sizes.get(s, 0) >= min_rows:
            continue
        rows = sub == s
        blk = block_id[rows].iloc[0]
        same_blk = sorted(sub[block_id == blk].unique())
        others = [o for o in same_blk if o != s]
        if not others:
            continue
        before = [o for o in others if o < s]
        target = before[-1] if before else others[0]
        sub[rows] = target
        sizes = sub.value_counts()
    # renumber 0..n-1 in time order
    order = {old: new for new, old in enumerate(pd.unique(sub.sort_index()))}
    return sub.map(order).rename("sub_block")


def assign_roles(sub_block: pd.Series, every: int = 5, offset: int = 2,
                 buffer_steps: int = STEPS_PER_DAY) -> pd.Series:
    """Every `every`-th sub-block (starting at `offset`) is test. Rows within
    `buffer_steps` of a test sub-block in time, but outside it, become
    'buffer' and are used for nothing. The rest is 'train'."""
    test_ids = set(range(offset, sub_block.max() + 1, every))
    role = pd.Series(np.where(sub_block.isin(test_ids), "test", "train"), index=sub_block.index, name="role")
    return _purge(role, "test", buffer_steps)


def _purge(role: pd.Series, held: str, buffer_steps: int) -> pd.Series:
    """Mark as 'buffer' any non-held row within buffer_steps * 30 min of a held row."""
    out = role.copy()
    held_ts = role.index[role == held]
    if len(held_ts) == 0:
        return out
    gap = pd.Timedelta(minutes=30 * buffer_steps)
    ts = role.index.to_numpy()
    h = np.sort(held_ts.to_numpy())
    pos = np.searchsorted(h, ts)
    prev_h = h[np.clip(pos - 1, 0, len(h) - 1)]
    next_h = h[np.clip(pos, 0, len(h) - 1)]
    dist = np.minimum(np.abs(ts - prev_h), np.abs(next_h - ts))
    near = (dist <= gap.to_timedelta64()) & (role.to_numpy() != held)
    out[near & (role.to_numpy() == "train")] = "buffer"
    return out


def blocked_cv_folds(sub_block: pd.Series, role: pd.Series, n_folds: int = 5,
                     buffer_steps: int = STEPS_PER_DAY) -> list[tuple[np.ndarray, np.ndarray]]:
    """Blocked CV inside the training rows. Training sub-blocks, in time order,
    go to fold (rank % n_folds), the same interleaved pattern as the test set.
    For each fold, training rows within buffer_steps of the validation weeks
    are dropped. Returns positional (train_idx, val_idx) into the train rows."""
    tr = role == "train"
    sb = sub_block[tr]
    ranks = {s: i for i, s in enumerate(sorted(sb.unique()))}
    fold_of = sb.map(lambda s: ranks[s] % n_folds)
    folds = []
    for f in range(n_folds):
        r = pd.Series(np.where(fold_of == f, "val", "train"), index=sb.index)
        r = _purge(r, "val", buffer_steps)
        folds.append((np.flatnonzero(r.to_numpy() == "train"), np.flatnonzero(r.to_numpy() == "val")))
    return folds


def cv_fold_ids(sub_block: pd.Series, role: pd.Series, n_folds: int = 5) -> pd.Series:
    """Fold number per training sub-block (NaN for test and buffer rows)."""
    tr = role == "train"
    ranks = {s: i for i, s in enumerate(sorted(sub_block[tr].unique()))}
    return sub_block.where(tr).map(lambda s: ranks.get(s, np.nan) % n_folds if pd.notna(s) else np.nan)


def split_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per sub-block: span, rows by role, energy, CV fold."""
    g = df.groupby("sub_block")
    t = pd.DataFrame({
        "block_id": g["block_id"].first(),
        "start": g.apply(lambda d: d.index.min()),
        "end": g.apply(lambda d: d.index.max()),
        "rows": g.size(),
        "role": g["role"].agg(lambda r: "test" if (r == "test").any() else "train"),
        "train_rows": g["role"].agg(lambda r: int((r == "train").sum())),
        "buffer_rows": g["role"].agg(lambda r: int((r == "buffer").sum())),
        "cv_fold": g["cv_fold"].agg(lambda f: f.dropna().iloc[0] if f.notna().any() else np.nan),
        "energy_mwh": g["energy_kwh"].sum() / 1000,
        "share_above_cut_in_%": 100 * g["above_cut_in"].mean(),
    })
    return t


# ---------------------------------------------------------------- step 5: inputs
LAGS = [1, 2, 3, 4, 6]  # 30-min steps back (30 min .. 3 h)


def lagged_within_block(s: pd.Series, block_id: pd.Series, lag: int) -> pd.Series:
    """s shifted by `lag` steps, NaN where that would cross a block gap."""
    out = s.shift(lag)
    return out.where(block_id.shift(lag) == block_id)


def build_model_inputs(feat: pd.DataFrame, tgt: pd.DataFrame) -> pd.DataFrame:
    """Forecast inputs for step t. No wind speed, gust or power density from
    step t itself: past wind (t-1 .. t-6, same block only), plus same-step
    time, temperature, pressure, density and direction."""
    b = feat["block_id"]
    X = pd.DataFrame(index=feat.index)
    for k in LAGS:
        X[f"speed_lag{k}"] = lagged_within_block(feat["wind_speed"], b, k)
    X["gust_lag1"] = lagged_within_block(feat["gust_speed"], b, 1)
    X["energy_lag1"] = lagged_within_block(tgt["energy_kwh"], b, 1)
    X["speed_mean_3h"] = pd.concat([lagged_within_block(feat["wind_speed"], b, k) for k in range(1, 7)],
                                   axis=1).mean(axis=1, skipna=False)
    rad = np.deg2rad(feat["wind_dir_deg"])
    X["dir_sin"], X["dir_cos"] = np.sin(rad), np.cos(rad)
    rad1 = np.deg2rad(lagged_within_block(feat["wind_dir_deg"], b, 1))
    X["dir_lag1_sin"], X["dir_lag1_cos"] = np.sin(rad1), np.cos(rad1)
    for c in ["hour_sin", "hour_cos", "month_sin", "month_cos", "temp_c", "p_station_hpa", "rho"]:
        X[c] = feat[c]
    return X


# ---------------------------------------------------------------- step 5: models
def weibull_baseline_fit(speed: pd.Series, sector: pd.Series, n_sectors: int, fit_fn) -> pd.DataFrame:
    """Per-sector Weibull (k, A) at sensor height, fitted on the given rows only."""
    rows = []
    for s in range(n_sectors):
        v = speed[sector == s].dropna().to_numpy()
        k, a = fit_fn(v) if len(v) >= 30 else (np.nan, np.nan)
        rows.append({"sector": s, "n": len(v), "weibull_k": k, "weibull_A": a})
    return pd.DataFrame(rows).set_index("sector")


def weibull_baseline_predict(params: pd.DataFrame, sector: pd.Series, rho: pd.Series, cfg: dict,
                             expected_power_fn, curve, shear: float, density_fn) -> pd.Series:
    """Expected energy per step = mean power of the step's sector Weibull,
    scaled to hub height and the step's density, times the step length.
    Steps with no sector get the all-sector mean."""
    rho_grid = np.round(rho, 3)
    cache: dict = {}
    out = np.full(len(sector), np.nan)
    for i, (s, r) in enumerate(zip(sector.to_numpy(), rho_grid.to_numpy())):
        if pd.isna(s) or pd.isna(r):
            continue
        key = (int(s), float(r))
        if key not in cache:
            k, a = params.loc[int(s), ["weibull_k", "weibull_A"]]
            cache[key] = expected_power_fn(k, a * shear * density_fn(r), curve) if np.isfinite(k) else np.nan
        out[i] = cache[key]
    pred = pd.Series(out * cfg["step_hours"], index=sector.index)
    return pred.fillna(pred.mean())


def make_estimators(seed: int):
    """(name, estimator, param grid). SVR scales X and y; trees are scale-free."""
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR
    from xgboost import XGBRegressor

    svr = TransformedTargetRegressor(
        regressor=make_pipeline(StandardScaler(), SVR(kernel="rbf", cache_size=1000)),
        transformer=StandardScaler())
    rf = RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=-1)
    xgb = XGBRegressor(n_estimators=400, random_state=seed, n_jobs=-1, tree_method="hist")
    return [
        ("SVR", svr, {"regressor__svr__C": [1, 10], "regressor__svr__epsilon": [0.05, 0.2],
                      "regressor__svr__gamma": ["scale"]}),
        ("RandomForest", rf, {"max_depth": [8, None], "min_samples_leaf": [5, 20],
                              "max_features": [0.5, 1.0]}),
        ("XGBoost", xgb, {"max_depth": [3, 5], "learning_rate": [0.03, 0.1],
                          "subsample": [0.8], "colsample_bytree": [0.8], "min_child_weight": [1, 10]}),
    ]


def tune_and_fit(name, est, grid, X, y, folds, seed: int):
    """Grid search over the blocked folds (neg RMSE), refit on all train rows."""
    from sklearn.model_selection import GridSearchCV
    gs = GridSearchCV(est, grid, cv=folds, scoring="neg_root_mean_squared_error", n_jobs=1, refit=True)
    gs.fit(X, y)
    cv = pd.DataFrame(gs.cv_results_)[["params", "mean_test_score", "std_test_score"]]
    cv["model"] = name
    return gs.best_estimator_, gs.best_params_, -gs.best_score_, cv


# ---------------------------------------------------------------- step 7: sensitivity
def weibull_fit_predict(feat: pd.DataFrame, fit_rows: np.ndarray, pred_rows: np.ndarray, cfg: dict, F) -> tuple:
    """Fit per-sector Weibull on fit_rows and predict expected step energy for
    pred_rows (positional), under the turbine/height settings in cfg."""
    pc = cfg["power_curve"]
    curve = F.generic_power_curve(pc["rated_kw"], pc["v_cut_in"], pc["v_rated"], pc["v_cut_out"])
    shear = F.shear_factor(cfg["sensor_height_m"], cfg["hub_height_m"], cfg["shear_alpha"])
    f_fit, f_pred = feat.iloc[fit_rows], feat.iloc[pred_rows]
    params = weibull_baseline_fit(f_fit["wind_speed"], f_fit["sector"], cfg["n_sectors"], F.fit_weibull_binned)
    pred = weibull_baseline_predict(params, f_pred["sector"], f_pred["rho"], cfg,
                                    F.weibull_expected_power, curve, shear, F.density_factor)
    return params, pred.to_numpy()


# ---------------------------------------------------------------- step 8: LSTM
SEQ_LEN = 6  # 30-min steps of history (3 h), same window as the tree models
SEQ_COLS = ["wind_speed", "gust_speed", "energy_kwh", "dir_sin", "dir_cos",
            "hour_sin", "hour_cos", "temp_c", "p_station_hpa", "rho"]
NOW_COLS = ["dir_sin", "dir_cos", "hour_sin", "hour_cos", "month_sin", "month_cos",
            "temp_c", "p_station_hpa", "rho"]


def build_sequences(feat: pd.DataFrame, tgt: pd.DataFrame, rows: pd.Index) -> tuple[np.ndarray, np.ndarray]:
    """For each timestamp in `rows`: past SEQ_LEN steps (t-6..t-1) of SEQ_COLS
    and the current step's NOW_COLS (no wind speed, gust or energy at t).
    Rows must have SEQ_LEN steps of history inside the same block."""
    base = feat.copy()
    base["energy_kwh"] = tgt["energy_kwh"]
    rad = np.deg2rad(base["wind_dir_deg"])
    base["dir_sin"], base["dir_cos"] = np.sin(rad).fillna(0.0), np.cos(rad).fillna(0.0)
    pos = base.index.get_indexer(rows)
    if (pos < SEQ_LEN).any():
        raise ValueError("row without enough history")
    blk = base["block_id"].to_numpy()
    if not all((blk[p - SEQ_LEN:p] == blk[p]).all() for p in pos):
        raise ValueError("history crosses a block gap")
    vals = base[SEQ_COLS].to_numpy(dtype="float32")
    seq = np.stack([vals[p - SEQ_LEN:p] for p in pos])
    now = base[NOW_COLS].to_numpy(dtype="float32")[pos]
    return seq, now


class SeqScaler:
    """Standardise sequence and current-step inputs with train statistics."""
    def fit(self, seq, now):
        flat = seq.reshape(-1, seq.shape[-1])
        self.sm, self.ss = flat.mean(0), flat.std(0) + 1e-6
        self.nm, self.ns = now.mean(0), now.std(0) + 1e-6
        return self

    def transform(self, seq, now):
        return (seq - self.sm) / self.ss, (now - self.nm) / self.ns


def make_lstm(seq_shape, now_dim: int, units: int, lr: float):
    import keras
    from keras import layers
    s_in = keras.Input(shape=seq_shape, name="history")
    n_in = keras.Input(shape=(now_dim,), name="now")
    h = layers.LSTM(units)(s_in)
    x = layers.Concatenate()([h, n_in])
    x = layers.Dense(32, activation="relu")(x)
    # linear output; predictions are clipped to >= 0 afterwards. (v1 used relu
    # here and collapsed to 0 for whole regimes: a dead output unit.)
    out = layers.Dense(1)(x)
    m = keras.Model([s_in, n_in], out)
    m.compile(optimizer=keras.optimizers.Adam(lr), loss="mse")
    return m


def fit_lstm(seq_tr, now_tr, y_tr, units, lr, epochs, seed, seq_val=None, now_val=None, y_val=None):
    """Train one LSTM (y scaled to [0, 1] by the caller). With validation data,
    stops early on val loss and returns the best epoch."""
    import keras
    keras.utils.set_random_seed(seed)
    m = make_lstm(seq_tr.shape[1:], now_tr.shape[1], units, lr)
    cb, val = [], None
    if seq_val is not None:
        cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)]
        val = ([seq_val, now_val], y_val)
    hist = m.fit([seq_tr, now_tr], y_tr, validation_data=val, epochs=epochs, batch_size=128,
                 shuffle=True, verbose=0, callbacks=cb)
    best_epoch = int(np.argmin(hist.history["val_loss"]) + 1) if val is not None else epochs
    return m, best_epoch


# ---------------------------------------------------------------- step 12: MLP
def make_mlp(seed: int):
    """Small feed-forward network and its grid. Training length is fixed, since
    sklearn's early stopping would hold out random rows of a time series."""
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    net = MLPRegressor(random_state=seed, early_stopping=False, batch_size=128, tol=0, n_iter_no_change=10_000)
    est = TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), net), transformer=StandardScaler())
    p = "regressor__mlpregressor__"
    return est, {p + "hidden_layer_sizes": [(32,), (64, 32)], p + "alpha": [0.01, 1.0], p + "max_iter": [20, 60]}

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

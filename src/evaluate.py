"""Step 6: score test-week predictions per sector and overall, and plot roses."""
from __future__ import annotations

import numpy as np
import pandas as pd


def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    e = np.asarray(y_pred, float) - np.asarray(y_true, float)
    tot = float(np.sum(y_true))
    return {
        "n_steps": len(e),
        "MAE_kwh": float(np.mean(np.abs(e))) if len(e) else np.nan,
        "RMSE_kwh": float(np.sqrt(np.mean(e ** 2))) if len(e) else np.nan,
        "measured_mwh": tot / 1000,
        "predicted_mwh": float(np.sum(y_pred)) / 1000,
        "total_err_%": 100 * (float(np.sum(y_pred)) / tot - 1) if tot > 0 else np.nan,
    }


def metrics_table(preds: pd.DataFrame, models: list[str], sector_labels: list[str],
                  baseline: str = "Weibull baseline") -> pd.DataFrame:
    """Long table: one row per (model, scope), scope = 'overall' or a sector
    centre. Adds RMSE skill vs the baseline in the same scope."""
    rows = []
    for m in models:
        rows.append({"model": m, "scope": "overall", **score(preds["y_true"], preds[m])})
        for s, lab in enumerate(sector_labels):
            d = preds[preds["sector"] == s]
            rows.append({"model": m, "scope": lab, **score(d["y_true"], d[m])})
    t = pd.DataFrame(rows)
    base = t[t["model"] == baseline].set_index("scope")["RMSE_kwh"]
    base = base.where(base >= 0.01)  # baseline ~0 (sector with no energy): ratio is meaningless
    base_tot = t[t["model"] == baseline].set_index("scope")["total_err_%"].abs()
    t["RMSE_vs_baseline_%"] = 100 * (t["RMSE_kwh"] / t["scope"].map(base) - 1)
    t["abs_total_err_vs_baseline_pp"] = t["total_err_%"].abs() - t["scope"].map(base_tot)
    return t


def sector_energy(preds: pd.DataFrame, cols: list[str], n_sectors: int) -> pd.DataFrame:
    """Energy (MWh) per sector for measured and each model."""
    g = preds.dropna(subset=["sector"]).groupby("sector")[cols].sum() / 1000
    return g.reindex(range(n_sectors), fill_value=0.0)


def plot_roses(sec: pd.DataFrame, models: list[str], centres: np.ndarray, path, title: str) -> None:
    """Left: wind rose, measured bars with each model as a closed line.
    Right: same numbers per sector on a log axis, so small sectors are visible."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#E45756", "#9D755D", "#54A24B", "#4C78A8", "#B279A2", "#F58518"]
    markers = ["o", "s", "^", "D", "v", "P"]
    n = len(centres)
    theta = np.deg2rad(centres)
    ring = np.append(theta, theta[0])
    fig = plt.figure(figsize=(15, 6))
    ax = fig.add_subplot(1, 2, 1, projection="polar")
    ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
    ax.bar(theta, sec["y_true"], width=2 * np.pi / n * 0.85, color="#c9c9c9", edgecolor="white", label="measured")
    for m, c in zip(models, colors):
        ax.plot(ring, np.append(sec[m].to_numpy(), sec[m].iloc[0]), color=c, lw=1.4, label=m)
    ax.set_title("Energy per sector (MWh)", pad=16)
    ax.legend(loc="upper left", bbox_to_anchor=(1.05, 1.0), frameon=False, fontsize=9)

    bx = fig.add_subplot(1, 2, 2)
    x = np.arange(n)
    floor = 1e-3
    bx.bar(x, np.maximum(sec["y_true"], floor), color="#c9c9c9", label="measured")
    for i, (m, c, mk) in enumerate(zip(models, colors, markers)):
        bx.scatter(x + (i - (len(models) - 1) / 2) * 0.12, np.maximum(sec[m], floor), color=c, marker=mk, s=22, label=m, zorder=3)
    bx.set_yscale("log")
    bx.set_xticks(x, [f"{c:g}" for c in centres], rotation=90)
    bx.set(xlabel="sector centre (deg)", ylabel="energy (MWh, log scale)", title="Same, log scale (values below 0.001 MWh drawn at 0.001)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)

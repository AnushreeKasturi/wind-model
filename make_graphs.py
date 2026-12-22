"""Summary graphs for the report: python make_graphs.py -> results/summary_figures/*.png
Reads the saved results; numbers from text reports are copied below with their source."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

OUT = Path("results/summary_figures")
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9a9a9a"
TEXT, TEXT2 = "#191919", "#666666"
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": "#cccccc", "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 12,
    "figure.dpi": 150, "savefig.bbox": "tight",
})
BASELINES = {"Persistence (extra)", "Weibull baseline", "Same cloudiness",
             "Same as last half-hour", "Average weather", "Simple guess"}
NAMES = {"Persistence (extra)": "Simple guess\n(same as last half-hour)",
         "Weibull baseline": "Weibull baseline", "RandomForest": "Random forest",
         "Same cloudiness": "Simple guess\n(same cloudiness)",
         "Same as last half-hour": "Same as last half-hour", "Average weather": "Average weather"}


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)
    print("saved", OUT / name)


def hbars(ax, labels, values, colors, fmt, xlabel, xmax=None):
    y = range(len(labels))
    ax.barh(y, values, color=colors, height=0.6, edgecolor="white", linewidth=2)
    ax.set_yticks(list(y), labels)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color="#eeeeee")
    ax.set_axisbelow(True)
    span = (xmax or max(values)) - min(0, min(values))
    for i, v in enumerate(values):
        ax.text(v + (span * 0.01 if v >= 0 else -span * 0.01), i, fmt(v), va="center",
                ha="left" if v >= 0 else "right", color=TEXT, fontsize=10)
    if xmax:
        ax.set_xlim(min(0, min(values)) * 1.25, xmax)


# Data from saved results
wind = pd.read_csv("results/wind_metrics.csv").query("scope == 'overall'").set_index("model")
wind_acc = {m["model"]: m for m in json.load(open("results/wind_accuracy.json"))["models"]}
solar = pd.DataFrame(json.load(open("results/solar/solar_accuracy.json"))).set_index("model")
wind_order = ["MLP", "RandomForest", "XGBoost", "LSTM", "SVR", "Persistence (extra)", "Weibull baseline"]
solar_order = ["SVR", "MLP", "RandomForest", "XGBoost", "LSTM", "Same cloudiness",
               "Same as last half-hour", "Average weather"]
col = lambda ms: [GRAY if m in BASELINES else BLUE for m in ms]
lab = lambda ms: [NAMES.get(m, m) for m in ms]

# 1. R2 by model
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
hbars(axes[0], lab(wind_order), [wind_acc[m]["r2"] for m in wind_order], col(wind_order),
      lambda v: f"{v:.2f}", "R² (higher is better)", 1.05)
axes[0].set_title("Wind: next half-hour forecast")
hbars(axes[1], lab(solar_order), [solar.loc[m, "r2"] for m in solar_order], col(solar_order),
      lambda v: f"{v:.2f}", "R² (higher is better)", 1.05)
axes[1].set_title("Solar: next half-hour forecast")
fig.suptitle("How much of the change in energy each model explains (10 unseen test weeks)\n"
             "Blue = ML models, gray = simple reference methods", color=TEXT2, fontsize=11, y=1.02)
fig.tight_layout()
save(fig, "1_r2_by_model.png")

# 2. RMSE by model (own units, so two panels)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
hbars(axes[0], lab(wind_order), [wind.loc[m, "RMSE_kwh"] for m in wind_order], col(wind_order),
      lambda v: f"{v:.1f}", "RMSE, kWh per half-hour (lower is better)", 45)
axes[0].set_title("Wind (turbine of about 1,500 kW)")
hbars(axes[1], lab(solar_order), [solar.loc[m, "RMSE_kwh"] for m in solar_order], col(solar_order),
      lambda v: f"{v:.4f}", "RMSE, kWh per half-hour (lower is better)", 0.07)
axes[1].set_title("Solar (1 kW of panels)")
fig.suptitle("Typical forecast error (10 unseen test weeks). Units differ, so compare within each panel",
             color=TEXT2, fontsize=11, y=1.0)
fig.tight_layout()
save(fig, "2_rmse_by_model.png")

# 3. Error vs simple guess, main test and later months
# Later months: results/step14_later_months_report.txt and results/solar/step7_later_months_report.txt
models = ["RandomForest", "XGBoost", "MLP"]
p = wind.loc["Persistence (extra)", "RMSE_kwh"]
wind_main = [100 * (1 - wind.loc[m, "RMSE_kwh"] / p) for m in models]
wind_later = [11.1, 12.3, 11.7]
solar_main = [-solar.loc[m, "RMSE_vs_Same_cloudiness_%"] for m in models]
solar_later = [8.5, 8.6, 7.2]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for ax, main, later, title in [(axes[0], wind_main, wind_later, "Wind"),
                               (axes[1], solar_main, solar_later, "Solar")]:
    x = range(len(models))
    b1 = ax.bar([i - 0.2 for i in x], main, 0.38, color=BLUE, edgecolor="white", linewidth=2,
                label="Test weeks (Nov 2023 – Feb 2025)")
    b2 = ax.bar([i + 0.2 for i in x], later, 0.38, color=ORANGE, edgecolor="white", linewidth=2,
                label="Later months (Sep 2024 – Feb 2025)")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.2, f"{b.get_height():.0f}%",
                    ha="center", color=TEXT, fontsize=10)
    ax.set_xticks(list(x), lab(models))
    ax.set_title(title)
    ax.grid(axis="y", color="#eeeeee")
    ax.set_axisbelow(True)
axes[0].set_ylabel("Error lower than simple guess (%)")
axes[0].set_ylim(0, 14)
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.06))
fig.suptitle("How much the ML models beat a simple guess (RMSE)", color=TEXT2, fontsize=11)
fig.tight_layout(rect=(0, 0.05, 1, 1))
save(fig, "3_gain_over_simple_guess.png")

# 4. Classification accuracy (results/combined/step7_confusion_report.txt)
cls = {"Wind\n(producing or not)": [90.9, 90.4, 91.9], "Solar\n(low / medium / high)": [89.5, 89.7, 88.8]}
names, colors = ["Random forest", "MLP", "Simple guess"], [BLUE, ORANGE, GRAY]
fig, ax = plt.subplots(figsize=(8, 4.2))
for j, (n, c) in enumerate(zip(names, colors)):
    xs = [i + (j - 1) * 0.26 for i in range(len(cls))]
    vals = [v[j] for v in cls.values()]
    ax.bar(xs, vals, 0.25, color=c, edgecolor="white", linewidth=2, label=n)
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.4, f"{v:.1f}%", ha="center", fontsize=9, color=TEXT)
ax.set_xticks(range(len(cls)), list(cls))
ax.set_ylim(0, 105)
ax.set_ylabel("Half-hours in the right class (%)")
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15))
ax.set_title("Confusion-matrix accuracy: models and a simple guess are about equal")
ax.grid(axis="y", color="#eeeeee")
ax.set_axisbelow(True)
save(fig, "4_class_accuracy.png")

# 5. Wind forecast closeness: all half-hours vs producing ones
order = ["MLP", "RandomForest", "XGBoost", "SVR", "LSTM", "Persistence (extra)", "Weibull baseline"]
fig, ax = plt.subplots(figsize=(10, 4.5))
x = range(len(order))
a = [wind_acc[m]["within_25pct_or_10kwh"] for m in order]
b = [wind_acc[m]["producing_steps_within_25pct"] for m in order]
ax.bar([i - 0.2 for i in x], a, 0.38, color=BLUE, edgecolor="white", linewidth=2,
       label="All half-hours (70% have zero energy)")
ax.bar([i + 0.2 for i in x], b, 0.38, color=ORANGE, edgecolor="white", linewidth=2,
       label="Only half-hours when the turbine produces")
for i in x:
    ax.text(i - 0.2, a[i] + 1, f"{a[i]:.0f}%", ha="center", fontsize=9, color=TEXT)
    ax.text(i + 0.2, b[i] + 1, f"{b[i]:.0f}%", ha="center", fontsize=9, color=TEXT)
ax.set_xticks(list(x), [n.replace("\n", " ").replace(" (same as last half-hour)", "") for n in lab(order)],
              fontsize=9)
ax.set_ylim(0, 100)
ax.set_ylabel("Forecasts within 25% (%)")
ax.set_title("Wind: forecasts within 25% of the measured energy")
ax.legend(frameon=False, loc="upper right", fontsize=9)
ax.grid(axis="y", color="#eeeeee")
ax.set_axisbelow(True)
save(fig, "5_wind_within_25pct.png")

# 6. Energy per kW (results/solar/step6_pvlib_mlp_report.txt, results/combined/step2_mix_report.txt)
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.barh([0, 1], [1423, 235.5], color=[BLUE, ORANGE], height=0.55, edgecolor="white", linewidth=2)
ax.plot([235.5, 852], [1, 1], color=ORANGE, lw=2)
ax.plot([852, 852], [0.85, 1.15], color=ORANGE, lw=2)
ax.text(1423 + 15, 0, "1,423 kWh", va="center", color=TEXT)
ax.text(235.5 + 15, 0.8, "235 kWh (base)", va="center", color=TEXT, fontsize=9)
ax.text(852 + 15, 1, "up to 852 with other\nsensor height and shear", va="center", color=TEXT2, fontsize=9)
ax.set_yticks([0, 1], ["Solar panels\n(south, 15° tilt)", "Small wind turbine"])
ax.invert_yaxis()
ax.set_xlim(0, 1650)
ax.set_xlabel("Energy per year for each 1 kW installed (kWh)")
ax.set_title("Solar gives far more energy than wind at this site")
ax.grid(axis="x", color="#eeeeee")
ax.set_axisbelow(True)
save(fig, "6_energy_per_kw.png")

# 7. Wind: time vs energy by direction (results/step11_accuracy_report.txt)
dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
time = [0.9, 1.1, 2.2, 2.2, 14.3, 8.3, 25.3, 13.6, 0.9, 2.0, 2.7, 1.4, 16.0, 5.4, 1.2, 2.4]
energy = [0.7, 0.8, 0.9, 0.1, 3.9, 0.8, 4.0, 1.7, 0.0, 0.0, 0.2, 0.3, 70.0, 13.7, 1.3, 1.4]
fig, ax = plt.subplots(figsize=(11, 4.5))
x = range(len(dirs))
ax.bar([i - 0.2 for i in x], time, 0.38, color=GRAY, edgecolor="white", linewidth=2,
       label="Share of time the wind blows from here")
ax.bar([i + 0.2 for i in x], energy, 0.38, color=BLUE, edgecolor="white", linewidth=2,
       label="Share of wind energy from here")
for i, (t, e) in enumerate(zip(time, energy)):
    if dirs[i] in ("SE", "W", "WNW", "E"):
        ax.text(i - 0.2, t + 1, f"{t:.0f}%", ha="center", fontsize=9, color=TEXT2)
        ax.text(i + 0.2, e + 1, f"{e:.0f}%", ha="center", fontsize=9, color=TEXT)
ax.set_xticks(list(x), dirs)
ax.set_ylabel("%")
ax.set_xlabel("Direction the wind comes from")
ax.set_title("Wind is most often from the SE, but most energy comes from the W")
ax.legend(frameon=False, loc="upper left")
ax.grid(axis="y", color="#eeeeee")
ax.set_axisbelow(True)
save(fig, "7_wind_time_vs_energy.png")

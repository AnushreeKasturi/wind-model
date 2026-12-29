# wind-model

Wind, solar and combined energy model for a student project. It turns weather-station data from one fixed site (12.894 N, 77.6757 E, Bengaluru) into an energy rose for wind and one for sun, then combines them to suggest how to size and arrange panels, a turbine and a battery there.

**Live calculator:** https://anushreekasturi.github.io/wind-model/web/

## Summary

- **The wind is weak.** The mean speed is 2.4 m/s at the sensor. A placeholder 1.5 MW turbine at 80 m would run at a capacity factor of about 2% (2–14% across the assumptions tested).
- **The site suits solar.** 1 kW of panels gives about 1,420 kWh a year and 1 kW of small turbine about 235 kWh. The best fixed panel faces south at about 15°.
- **Most of the wind energy comes from the west.** West gives about 70% of the turbine energy (likely range 57–78%), mainly in May–September. The wind blows most often from the south-east, but those winds carry little energy.
- **The station's wind vane is mounted backwards.** Two public weather datasets match the logged directions only after a 180° turn, which is applied everywhere. See [Wind vane](#wind-vane-corrected).
- **Forecasting the next half-hour of wind.** MLP and random forest are too close to separate (R² 0.82 and 0.80 on 10 held-out weeks). Their RMSE is 42–44% lower than the Weibull baseline's, but only 7–11% lower than simply repeating the last half-hour.
- **Demand-side management (S6 plan).** Day-ahead 10/50/90% forecasts and flexible-load scheduling cut the assumed daily cost by about 11% and the peak by 35–40%. Planning for forecast uncertainty almost removes the hours above the planned peak (from 41–44% of days to 14% when the weather turns out worse than forecast). Calibrating the forecast ranges cuts that further, to about 6%. See [Demand-side management](#demand-side-management-s6-plan).
- **Novel model.** A physics-guided TimeXer transformer, plus a forecast percentile chosen by the scheduler for the risks it expects. With one forecast, this cuts the days over the planned peak in an unforecast heat event from 56% to 4% and saves more, at the price of a smaller peak cut on normal days. See [Novel model](#novel-model-physics-guided-timexer-and-a-risk-aware-forecast-percentile).
- **Main caveats.** One station, about 15 months with gaps, and an assumed sensor height, turbine, panel and prices. See [Limits](#limits).

![Measured wind rose: how often the wind blows from each direction, and each direction's share of wind energy](results/figures/step2_wind_rose_measured.png)

*Left: how often the wind blows from each direction. Right: each direction's share of the wind energy at sensor height, where west has 53%. Its share rises to 70% for the turbine, because the power curve ignores winds below cut-in.*

## Run

```
pip install -r requirements.txt
# put the source files in data/raw/ (see Data), then:
python run_all.py                  # every step in the right order, about two hours
python run_all.py run_wind.py 7    # resume from a given step
python run_wind.py --step 5        # or run one step (run_wind 1-14, run_solar 1-7, run_combined 1-7, run_dsm 1-4, run_novel 1-4, run_iced 1-3)
python -m pytest                   # quick checks of the formulas, no data needed
python make_graphs.py              # summary graphs from saved results, in results/summary_figures/
```

Each step stops so its output can be reviewed. Choices not yet made sit as `None` in `CONFIG` in `run_wind.py`, and any step that needs one stops instead of guessing.

## Data

All files go in `data/raw/`, which is git-ignored.

| File | Used for |
|---|---|
| `Updated_Solar_Wind_Data_Polycrystalline_1.xlsx` (`Sheet1`, 16,013 half-hourly rows) | all wind and solar results |
| `lab_demand.csv` (lab demand file, renamed) | the demand timetable in the combined model |
| `era5_wind.json`, `power_wind.json` | the wind vane check only, never training. The download settings are in `step13` of `run_wind.py` |

Step 1 writes `data/raw/wind_raw.parquet` (as loaded) and `data/clean/wind_clean.parquet` (checked and flagged).

## Status

| Step | Status |
|---|---|
| 1 Load and validate | done |
| 2 Features | done |
| 3 Target | done (on placeholder assumptions) |
| 4 Block split | done |
| 5 Models | done |
| 6 Evaluate | done |
| 7 Sensitivity to assumptions | done |
| 8 LSTM | done |
| 9 Export for placement | done |
| 10 Web calculator | done |
| 11 Accuracy summary | done |
| 12 MLP and von Mises | done |
| 13 Wind vane check | done |
| 14 Later-months test | done |

## Assumptions and findings so far

- **Timestamps (decided).** The model uses `Date + Time` (read as `dd-mm-yyyy`), keeping the logger's interval-end label, with two clock faults corrected (next point). `Datetime` is not used: it equals the *previous row's* `Date + Time` (16,011 of 16,012 rows), with day and month swapped whenever the day is 12 or less. The corrected record is 5 contiguous blocks (2023-11-29 to 2025-02-17) covering 74.8% of the 30-min slots, below the 90% guideline. August 2024 is missing.
- **Logger clock faults (corrected).** The sunlight sensor (`Solar Rad.`) showed that the station clock itself was wrong in two periods. The fixes are in `CLOCK_FIXES` in `src/validate.py`:
  - *Logged 6 Dec 2023 – 22 Jan 2024: +8 days 11 hours.* The clock stopped during an outage and resumed where it had stopped. The size of the fix comes from the reset on 30 Jan 2024, where the sensor readings run straight through. Daylight confirms the hours, to about ±30 min; the number of days rests on that continuity.
  - *Logged 31 Mar – 27 Oct 2024: −1 hour.* The station had a daylight-saving setting on, with European switch dates.
  - After the fixes, the middle of the day is within about 15 minutes of solar noon (median) in every period. Before, it was up to 11 hours out. Total energy and the overall wind rose don't use the time of day, so they did not change.
- **Directions.** The 16-point compass labels are mapped to degrees (N=0, NNE=22.5, ..., NNW=337.5). The 7 rows marked `---` (all with wind speed 0, i.e. calm) are set to NaN and flagged.
- **Range checks** (values set to NaN, rows kept): wind speed 0-50 m/s, gust 0-75 m/s, direction 0-360, temperature 0-45 °C, pressure 700-800 mmHg. No values fell outside these ranges.
- **Sectors (decided).** 16 sectors of 22.5°, centred on N, matching the 16-point compass labels. Other counts would distort the frequencies. The count is `CONFIG["n_sectors"]`.
- **Air density (decided).** `Bar` is sea-level-reduced pressure in mmHg (≈1007 hPa). It is converted back to station pressure with the hypsometric equation at an assumed site elevation of **900 m** (approximate, `CONFIG["site_elevation_m"]`; ±20 m changes density by about ±0.25%). Then rho = P / (R_d · T_K) with R_d = 287.05 J/(kg·K), T = `Temp Out`, dry air (humidity ignored, ≈1% effect). Mean rho ≈ 1.065 kg/m³. The station's own `In Air Density` (~1.15) is computed from the sea-level value and is not used.
- **Wind power density** is 0.5·rho·v³ for each time step, at sensor height. The mean of the steps is about 2× the value computed from the mean speed.
- **Weibull** k and A per sector are fitted by interval-censored maximum likelihood. Speeds are logged in 1 mph (0.447 m/s) steps, so each reading is treated as its 1 mph bin, and calms count as the bin [0, 0.22 m/s].
- **Turbulence.** The file has no speed standard deviation, and `Wind Samp` is only a packet count, so measured TI is not possible. Computed instead: the gust factor G = Hi Speed / Wind Speed, and an approximate TI = (G − 1) / g with Gaussian peak factor g ≈ 3.79 (720 samples of 2.5 s in 30 min), for v ≥ 3 m/s only. Use it to compare sectors, not as an IEC TI.
- **Leakage rule.** The per-sector statistics in step 2 describe all blocks and are not model inputs. Anything aggregated across rows is refitted on the training blocks only.
- **Wind directions (corrected).** 180° is added to every logged direction (`CONFIG["vane_turn_deg"]`); the logged value is kept beside it. See [Wind vane](#wind-vane-corrected).
- One fully blank row (row 16012) is dropped and reported.

### Wind vane (corrected)

As logged, the monsoon wind came from the east and the winter wind from the north-west, the reverse of Bengaluru's usual pattern. Step 13 compares the logged directions with two public datasets, ERA5 and NASA POWER (MERRA-2), over about 7,000 hours.

| | ERA5 | NASA POWER |
|---|---|---|
| Hours within 45°, as logged | 1% | 1% |
| Hours within 45°, turned 180° | 90% | 84% |
| Best-fitting turn (90% range) | 162° (161–164°) | 161° (159–163°) |
| Wind speed correlation | 0.79 | 0.68 |

- **Correction.** Exactly 180°, since a backwards vane is a simple fault. The last 18° may be a crooked mount or the datasets themselves, which average over tens of km, so it is left as an uncertainty of about one sector.
- **Not a stuck sensor.** During the longest steady spells the gust direction kept moving as usual (step 1 report).
- **Effect.** The rose turns round. Yearly energy, forecasts and the layout barely change or do not change. A look at the vane on site would confirm it.
- Report: `results/step13_vane_check_report.txt`; figure: `results/figures/step13_vane_check.png`.

### Step 3 placeholders (no sensor or turbine data exists for this project)

Change these in `CONFIG` when real values are known. Every energy number depends on them.

- **Sensor height: 10 m, ASSUMED** (WMO standard). The real anemometer height is unknown.
- **Turbine: generic 1.5 MW, PLACEHOLDER**, not a manufacturer curve. Cut-in 3.5 m/s, rated 1,500 kW at 12 m/s, cut-out 25 m/s, cubic ramp between cut-in and rated.
- **Hub height: 80 m, PLACEHOLDER.** Speeds are scaled from 10 m with a power law, alpha = 1/7 (×1.346). That is an eightfold height extrapolation on an urban site, so it is highly uncertain.
- **Density.** Hub speed is normalised as v·(rho/1.225)^(1/3) (IEC 61400-12-1, pitch-regulated turbine).
- **No direction veer.** Hub direction is taken equal to sensor direction.
- **Target A** is the power curve applied to each 30-min step: 71% of steps give zero energy, and the capacity factor is 2.2%.
- **Target B** is Weibull energy per sector: the hub-scaled Weibull is integrated over the power curve and multiplied by sector frequency × steps × 0.5 h. Step 3 shows it on all blocks for description only. The models' baseline refits it on training blocks.
- **Rounding near cut-in.** Speeds are logged in 1 mph steps, and the 2.7 m/s bin scales to 3.47 m/s at the hub, just under the cut-in. Moving the cut-in from 3.5 to 3.4 m/s raises the time above cut-in from 29% to 41% but energy by only 3%. Read per-sector time above cut-in with that in mind.

### Step 4 split (decided: weekly sub-blocks)

- The brief suggested testing on the 2024 blocks. That would hold out ~68% of the rows and nearly all the energy, and training would never see the westerly monsoon wind. So instead:
- **Weeks.** Each of the 5 contiguous blocks is cut into calendar weeks, Monday to Sunday (49 sub-blocks). Fragments shorter than a day are merged into the previous week.
- **Test set.** Every 5th week in time order, starting with the 3rd, is test: 10 weeks, 20.6% of rows. The choice is fixed and nothing is shuffled. The test set includes 2 monsoon weeks, which hold 61.6 of its 69.9 MWh.
- **Buffer.** Rows within 1 day of a test week (5.7% of rows) are dropped from training. Weeks are cut on the logged clock, so the clock correction left the held-out rows unchanged; the buffer uses the corrected time.
- **Tuning.** Cross-validation runs on the training weeks only: 5 folds using the same every-5th-week pattern, with the same 1-day buffer around validation weeks.
- **Record.** Which week went to train, test or which CV fold is listed in `results/step4_split.txt`, with the role of each row in `features/wind_split.parquet`.

### Step 5 models (decided: short-term forecast)

- **Task.** Predict energy for step t from the past wind only. The inputs never include step t's wind speed, gust or power density: the target is a fixed function of those, so a model would just relearn the power curve.
- **Inputs.** Speed 30 min to 3 h back (lags 1, 2, 3, 4 and 6 steps, plus the mean over the last 6), gust and energy one step back, and direction now and one step back (sin/cos; calm steps with no direction are encoded as 0, 0). Plus hour and month (sin/cos), temperature, station pressure and air density. Lags are taken only within the same contiguous block, so the 30 rows at block starts are dropped.
- **Weibull baseline.** Per-sector Weibull fitted on training rows only, scaled to hub height and each step's density, then integrated over the power curve. It predicts the expected energy for the step's sector.
- **Persistence (extra reference).** Energy at t = energy at t−1, the standard benchmark for a short-term forecast.
- **Models.** SVR (RBF, X and y standardised), random forest (sklearn) and XGBoost, tuned by grid search on the 5 blocked CV folds and scored by RMSE. Predictions are clipped to [0, rated × 0.5 h]. Seed 42.

### Step 6 evaluation

- **Metrics.** MAE and RMSE of per-step energy and % error in total energy, per sector and overall, on the 10 test weeks. Each model is compared against the Weibull baseline in the same scope. Sectors where the baseline's RMSE is about 0 get no ratio.
- **Files.** `results/wind_metrics.csv` is written but git-ignored by the `*.csv` rule. The same table is committed as `results/wind_metrics.txt`. The full report is `results/step6_evaluation_report.txt`, and the figure is `results/figures/wind_rose_test_pred_vs_measured.png`.

### Step 7 sensitivity (no sensor or turbine data exists, so the assumptions are varied)

- **Scenarios.** Sensor height 10 m or 3 m × shear alpha 1/7 or 0.25 × turbine (generic 1.5 MW at 80 m, or generic 10 kW at 20 m, both PLACEHOLDERS). That makes 8 scenarios on the same data and split.
- **Capacity factor** ranges from **2.2% to 14.1%** for the 1.5 MW turbine and from **1.8% to 6.9%** for the 10 kW. The assumptions move energy by up to 6×, so treat every energy figure as a range.
- **What holds in all 8 scenarios.** West is the largest energy sector (55–70% of energy) and WNW is second (12–14%). The best tree model beats the Weibull baseline by 42–52% RMSE but persistence only by 7–8%, and it undercounts total test energy by 5–6%. The Weibull baseline undercounts by 20–29%.
- **Not varied.** Site elevation: ±50 m changes energy by under 1%.
- **Per-year energy** extrapolates the record (74.8% of slots, one partial monsoon) to 8,760 h, so it is indicative only.

### Step 8 LSTM

- **Inputs.** The same information as the other models: 6 past steps (3 h) of speed, gust, energy, direction, time, temperature, pressure and density, taken only within the same block. Plus the current step's direction, time, month, temperature, pressure and density. Never the current step's wind speed.
- **Network.** LSTM, then dense layers, with a linear output clipped to ≥ 0.
- **Training.** The same 5 blocked CV folds with early stopping. The final model is trained on all training weeks. Seed 42.
- **v1 failed.** It used a relu output that died and predicted 0 for whole sectors and weeks. That was visible on CV (worse than persistence), but v1 had already been scored on the test weeks; its numbers are kept in `results/step8_lstm_v1_report.txt`. v2 changed only the output layer and was judged on CV before its test result was read.
- **Result.** Test RMSE 24.38 kWh, about the same as persistence (24.60) and worse than the tree models; total energy +8.5%. It spreads small amounts of energy into calm sectors, so its MAE is the highest of the models after Weibull.

### Step 9 export

`results/wind_rose_export.json` (committed; a `.csv` copy is git-ignored) holds one row per sector:
- frequency, mean speed and Weibull k/A (sensor height);
- wind power density and the turbine-independent energy share;
- time above cut-in and the placeholder turbine's energy share and MWh per year;
- the min–max of the energy share over the 8 step-7 scenarios.

It also carries the site, the period, every assumption, column definitions and caveats, ready for the combined wind + solar placement step.

### Web calculator (`web/index.html`)

Use the [live version](https://anushreekasturi.github.io/wind-model/web/), or open the file in a browser; it needs no server. It has four tabs: Wind, Solar, Wind + solar, and Predict (upload weather data, get hourly generation; see [Step 4](#step-4-predict-tab-on-the-web-page)). On the Wind tab, enter sensor height, site elevation, wind shear, a vane correction and a turbine (the generic 1.5 MW or 10 kW, or your own speed/power table) with its hub height. The page recomputes:
- energy per year, capacity factor, mean hub speed and time above cut-in;
- the energy wind rose against direction frequency;
- the power curve over the site's hub-speed histogram;
- energy by month and a per-direction table, which can be copied as CSV.

It holds the station record aggregated per month × sector × logged speed (counts and mean air density), so the results match the Python pipeline. With the default settings it gives 291 MWh per year and a 2.2% capacity factor, as in step 7. Other elevations rescale density with a standard-atmosphere approximation (T ≈ 297 K). The trained models are not run in the page; their test accuracy is shown for the base settings. `python run_wind.py --step 10` refreshes the embedded data after the pipeline changes.

## Accuracy

Two different things can be "accurate" here:
- **The calculator and the energy wind rose** add up measured wind. They are exact for this record if the inputs (sensor height, turbine and so on) are right.
- **The forecasting models** predict the next half-hour, so they have hit rates.

All figures below are on the 10 held-out test weeks (3,296 half-hours, 981 of them producing at least 5 kWh), with the base settings. They come from `python run_wind.py --step 11`, in `results/wind_accuracy.json`.

**How often the forecast is close** ("within 25%" = within 25% of the measured energy, or 10 kWh when the measured value is small):

| Model | Right about producing or not | Within 25% | Producing half-hours within 25% | Total energy accuracy | R² |
|---|---|---|---|---|---|
| MLP | 90% | 85% | 37% | 100% | 0.82 |
| Random forest | 91% | 84% | 33% | 94% | 0.80 |
| XGBoost | 91% | 85% | 37% | 93% | 0.79 |
| LSTM | 70% | 71% | 31% | 92% | 0.77 |
| SVR | 91% | 84% | 31% | 86% | 0.76 |
| Persistence (next = now) | 92% | 83% | 36% | 100%* | 0.77 |
| Weibull baseline | 78% | 72% | 9% | 71% | 0.41 |

\*Persistence repeats the previous half-hour, so its total matches by construction, not by skill.

- **The headline numbers flatter the models.** 70% of half-hours have zero energy, which is easy to predict. When the turbine actually produces, the best models are within 25% only about 37% of the time.
- **Persistence does as well per half-hour.** The models add little over it, but they are much better than the Weibull climatology.
- **Weekly totals.** The random forest's weekly total is within 20% in 5 of the 10 test weeks, and the MLP's in 4.
- **MLP or random forest?** The MLP has the lower test error, but the 90% range of the gap includes zero (-1.8 to +0.1 kWh), so they count as tied.

**Later-months test.** Trained up to July 2024 and tested on 22 Sep 2024 to 17 Feb 2025, with settings tuned on the early months only:

| | Wind: RMSE vs persistence | Solar: RMSE vs same cloudiness |
|---|---|---|
| Random forest | 11% lower | 8% lower |
| XGBoost | 12% lower | 9% lower |
| MLP | 12% lower | 7% lower |

- The gain over the simple guess holds in months the models never saw.
- Wind energy is overestimated by 22–25%, because the training months were windier, and R² falls to about 0.69.
- It covers five months, not a year, and most of these rows had already been used to train the main models, so it is a second look at the same record.
- Reports: `results/step14_later_months_report.txt`, `results/solar/step7_later_months_report.txt`.

**Confusion matrices.** The models predict amounts, so their output is grouped into classes here. Wind is split into producing (at least 5 kWh per half-hour) or not; solar into low (below 0.1 kWh), medium (0.1–0.3) and high (0.3 or more).

![Confusion matrices for the wind and solar forecasts, random forest and MLP](results/combined/figures/step7_confusion.png)

| Share of half-hours in the right class | Random forest | MLP | Simple guess* |
|---|---|---|---|
| Wind | 91% | 90% | 92% |
| Solar | 90% | 90% | 89% |

\*Wind: same energy as the last half-hour. Solar: same cloudiness.

- **The simple guess does about as well here**, because the class rarely changes within half an hour. The models' gain is in the amount, so R² and RMSE are the main results.
- **The class limits are a choice**, and other limits give other percentages.
- From `python run_combined.py --step 7`; report: `results/combined/step7_confusion_report.txt`.

**How sure the energy wind rose is.** The ranges are 90% intervals from resampling the 49 weeks 2,000 times. Weeks are treated as independent, so real uncertainty is larger.

| Direction | Share of energy | Likely range |
|---|---|---|
| W | 70.0% | 57–78% |
| WNW | 13.7% | 9–19% |
| SE | 4.0% | 2–8% |
| E | 3.9% | 2–7% |

- **West leads every time:** it is the top sector in 100% of resamples, and in both halves of the record (65% in Nov 2023 – Jun 2024, 78% in Jul 2024 – Feb 2025).
- **The assumptions change the share, not the ranking:** across the step-7 scenarios, west's share is 55–70%.
- **Not covered:** the exact vane alignment, uncertain by about 20° (one sector) after the 180° correction.

## Summary graphs

Made by `python make_graphs.py` from the saved results (run after `run_all.py`).

![R² by model, wind and solar](results/summary_figures/1_r2_by_model.png)
![RMSE by model, wind and solar](results/summary_figures/2_rmse_by_model.png)
![RMSE gain over the simple guess, test weeks and later months](results/summary_figures/3_gain_over_simple_guess.png)
![Share of half-hours in the right class](results/summary_figures/4_class_accuracy.png)
![Wind forecasts within 25 percent, all half-hours and producing ones](results/summary_figures/5_wind_within_25pct.png)
![Yearly energy per kW, solar and wind](results/summary_figures/6_energy_per_kw.png)
![Wind time share and energy share by direction](results/summary_figures/7_wind_time_vs_energy.png)

- The wind RMSE is for a turbine of about 1,500 kW and the solar RMSE is per 1 kW of panels, so compare them only within each panel.

## All other graphs

Made by the run steps (`run_all.py`).

**Wind**

![Power curve of the placeholder 1.5 MW turbine over the site's speeds, and energy per direction, measured and Weibull](results/figures/step3_power_curve_and_sector_energy.png)
*Step 3. Most hub speeds sit below the turbine's cut-in speed, and the 270° (west) sector gives most of the energy. The Weibull estimate matches the measured energy per sector.*

![Capacity factor for each sensor height and shear assumption, large and small turbine](results/figures/step7_sensitivity_capacity_factor.png)
*Step 7. The unknown sensor height and shear change the capacity factor from 2.2% to 14.1% (1.5 MW turbine) and 1.8% to 6.9% (10 kW turbine).*

![Measured test-week energy per direction against each model's prediction, polar and log scale](results/figures/wind_rose_test_pred_vs_measured.png)
*Step 6. On the test weeks every model finds west as the main energy direction. The log scale shows the small sectors, where the models differ most.*

![von Mises fit of wind direction against the measured time and energy shares](results/figures/step12_von_mises.png)
*Step 12. A von Mises curve fitted to the directions follows the SE, E and W peaks of time and the W peak of energy.*

![Turn needed to match ERA5, and monthly mean direction as logged, turned 180 degrees, and from ERA5](results/figures/step13_vane_check.png)
*Step 13. The logged directions need a turn of about 180° to match ERA5. After the turn, the monthly mean directions line up with ERA5.*

**Solar**

![Average day of measured and clear-sky sunlight, and sunlight per day by month](results/solar/figures/step1_sunlight.png)
*Step 1. Measured sunlight against the calculated clear sky. The dip after midday in the average day is the shadow on the sensor.*

![Shadow correction on an average winter day, and panel energy per day by month before and after the correction](results/solar/figures/step2_energy.png)
*Step 2. The shadow is filled in from clear-sky values, which raises panel energy most in the winter months.*

![Panel energy by direction and tilt, and where direct sunlight comes from](results/solar/figures/step3_sun_rose.png)
*Step 3. The sun rose: panels facing south at a low tilt get the most energy (darkest red), and a vertical wall gets about half.*

![Random forest solar forecast against energy from measured sunlight, and one test week](results/solar/figures/step4_forecast.png)
*Step 4. The random forest's solar forecasts sit close to the 1:1 line and follow the daily curve in a test week.*

**Wind + solar**

![Wind and solar energy by month and by hour of day](results/combined/figures/step1_timing.png)
*Step 1. Wind peaks in June and July, when solar is lower, and blows through the night, while solar only covers the day.*

![Share of lab demand covered for each wind share, with different battery sizes](results/combined/figures/step2_mix.png)
*Step 2. For the same yearly energy a little wind helps (best at 10–30%). For the same installed kW, all solar is best.*

![Turbine shadow on the ground over a year, and panel energy lost for each side and gap](results/combined/figures/step3_layout.png)
*Step 3. Panels 10 m south of the turbine lose almost nothing to its shadow. Panels to the north lose the most when close.*

![Combined sun and wind rose, and share of lab demand covered for each budget](results/combined/figures/step5_combine.png)
*Step 5. Wind energy comes mainly from the west, while sunlight arrives from the east, south and west. The second panel shows the lab demand covered by the best system for each budget, under three price sets.*

## Limits

- **One site, one sensor, short record.** 5 blocks from Nov 2023 to Feb 2025, 74.8% of slots, one partial monsoon. The 10 test weeks get most of their energy from 2 monsoon weeks.
- **Very low wind.** Mean speed is 2.4 m/s at the sensor, 71% of steps produce zero energy, and the capacity factor is about 2% on the placeholder turbine.
- **Placeholder assumptions.** Every energy figure depends on the assumed sensor height, hub height, shear and power curve. Directions rest on the 180° vane correction.
- **Forecasts, not climatology.** The models forecast 30 min ahead from past wind. They do not give a long-term energy rose by themselves.

## Solar model

Run with `python run_solar.py --step N` (1-7), after `run_wind.py` steps 1-4. It shares the source file, the corrected clock and the test weeks with the wind model.

- **Step 1, load and validate (done).** `Solar Rad.` is the measured sunlight. It has no impossible values: no light in full darkness and nothing more than 20% above clear sky. The mean as measured is 4.69 kWh/m² per day over 328 full days, 67% of clear sky.
- **A fixed object shades the sensor around midday.** On clear days the reading falls to 10–50% of normal when the sun is roughly south to south-southwest (about 185–215°) and below about 76° elevation. That is mostly 12:30–14:00, from November to mid-March; in April and May the sun passes above it. The readings are therefore too low in those months (see the report for the estimated loss).
- **Calculated columns are not used.** `GHI`, `DNI`, `DHI`, `Total Irradiance Nominal`, `Cell Temperature` and `PV Actual Power` are calculated from the corrupted `Datetime`. They show up to 1,020 W/m² of sunlight and 245 of PV power in full darkness.
- **No measured panel output exists**, so solar energy will rest on an assumed panel, as the wind side rests on an assumed turbine.
- **Step 2, shadow correction and panel energy (done).**
  - *Correction.* 708 shaded half-hours are replaced by an estimate from the readings before and after them. Shaded sun positions are learned from clear days in the training weeks only. Every estimated value is marked, and the as-measured result is kept beside the corrected one.
  - *Test of the estimate.* With the same hours hidden on 125 days without shadow, the estimate came out 2.5-4% below the measurement. The typical error is about 100 W/m² for one half-hour and 11% for a day's hidden hours.
  - *Assumed panel.* Generic 1 kW polycrystalline: -0.41% per °C, 14% other losses, 13° tilt, facing south. These are assumptions, not a real product.
  - *Result.* About 1,420 kWh per year per kW installed with the correction and 1,350 as measured (monthly means weighted by month length; August 2024 is missing and filled with the mean of July and September). Heat costs about 7.5%.
  - Beam and diffuse light are estimated from total sunlight with a standard formula (Erbs), because the station does not measure them separately.
- **Step 3, sun rose (done).** Energy for 16 panel directions and tilts from 0° to 90°, weighted to one average year.
  - *Best fixed panel.* Facing south at about 15° tilt: 1,423 kWh per year per kW, only 1.6% more than lying flat (1,400).
  - *Direction matters little at low tilt.* Anything from south-east to south-south-west at up to 20° is within 2% of the best. Steep panels lose much more: a vertical south wall gives about half.
  - *Reliability.* South is best in 96% of 1,000 weekly resamples and south-south-east in the rest, with a best tilt of 10-15°. This covers the weather in this record only, not other years or the assumed panel and light-splitting formula.
  - Figure: `results/solar/figures/step3_sun_rose.png`; data: `results/solar/sun_rose.json`.
- **Step 4, forecast of the next half-hour (done).** Same test weeks, cross-validation and model types as the wind model. Only daylight is scored (1,482 test half-hours), and shadow-estimated half-hours are neither trained on nor scored.

  | Model | RMSE (kWh) | R² | Within 25% * | Total energy accuracy |
  |---|---|---|---|---|
  | **Random forest (chosen by cross-validation)** | 0.0320 | 0.93 | 85% | 99% |
  | SVR | 0.0315 | 0.93 | 84% | 100% |
  | XGBoost | 0.0320 | 0.93 | 84% | 99% |
  | LSTM | 0.0346 | 0.91 | 82% | 94% |
  | MLP (added in step 6) | 0.0317 | 0.93 | 84% | 100% |
  | Same cloudiness as the last half-hour | 0.0352 | 0.91 | 79% | 100% |
  | Same energy as the last half-hour | 0.0465 | 0.84 | 62% | 99% |
  | Average weather | 0.0614 | 0.73 | 60% | 92% |

  \* Half-hours with at least 10% of rated energy.
  - *Gain.* The random forest's RMSE is 9% lower than the "same cloudiness" baseline (90% range over the test weeks: 6-12%). R² looks high for every model because the sun's daily path is predictable, so the gain over this baseline is the fairer measure.
  - *Inputs.* Only readings from before the forecast half-hour, plus the sun's position. The step-2 shadow estimates also use later readings, so the forecast inputs use a past-only version instead.
  - *What it is checked against.* The energy calculated from measured sunlight for the assumed panel, not real panel output.
- **Step 5, export (done).** `results/solar/sun_rose_export.json` has the same 16 sectors and layout as `results/wind_rose_export.json`.
  - *What-if check.* South at 10-15° stays the best fixed panel in all 12 scenarios (shadow correction on or off, two sky models, 10-20% other losses). Its yearly energy ranges from 1,251 to 1,489 kWh per kW.
  - *Before adding wind and solar.* The two exports scale to a year differently (the wind export stretches the recorded hours to 8,760; the solar one weights months by length), so both must be put on one basis first.
- **Step 6, pvlib, Perez and MLP (done).** pvlib gives the same yearly energy within about 0.1%. The Perez sky model gives 0.5% more and the same best panel. The MLP ties with the random forest.
- **Step 7, later-months test (done).** See [Accuracy](#accuracy).
- Reports: `results/solar/step1_validation_report.txt`, `step2_energy_report.txt`, `step3_sun_rose_report.txt`, `step4_forecast_report.txt`, `step5_export_report.txt` (same folder).

## Combined wind + solar model

Run with `python run_combined.py --step N` (1-7), after `run_wind.py` steps 1-4 and `run_solar.py` steps 1-2. Both sources are per 1 kW installed and on the same yearly basis. Turbine: the assumed 10 kW at 20 m, closer in scale to a campus than the 1.5 MW one. Panel: south, 15° tilt.

- **Step 1, timing (done).**
  - *Yearly energy.* 1 kW of solar gives about 1,420 kWh and 1 kW of wind about 235 kWh.
  - *Season.* About 84% of wind energy comes in June-September (August filled in from July and September), when solar is at or below its average. From October to April there is almost no wind.
  - *Night.* 43% of wind energy comes at night, when solar gives nothing.
  - *Day to day.* Daily wind and solar are close to unrelated (rank correlation -0.10, 90% range -0.25 to 0.07). Wind is stronger on dull days mainly because both follow the monsoon, so it does not reliably fill in for a cloudy day.
  - The four wind assumptions change the amount of wind (235-852 kWh), not this pattern.
  - Report: `results/combined/step1_timing_report.txt`.
- **Step 2, best mix (done).**
  - *Demand.* The lab demand file is a fixed daily timetable repeated every day (including weekends) on the corrupted dates, not a measurement. Only its shape by time of day is used: 30.1 kWh per day, of which 18 kWh is a motor running non-stop. Constant demand is run as a check.
  - *If wind and solar are sized to make the same yearly energy as the demand*, some wind helps: the best share of energy from wind is 30% without a battery (64% of demand covered, against 56% for solar alone) and 10% with a half-day battery (91% against 88%).
  - *If the installed kW is fixed*, solar alone is best at every battery size with the base wind assumptions. With a half-day battery, 8.4 kW of solar alone covers as much as 7.0 kW of solar plus 4.7 kW of wind.
  - *Reliability.* The 10% share is stable under all four wind assumptions and weekly resampling (gain 1.2-4.3 points). The fixed-kW answer is not fully stable: in the windiest scenario, wind's best share is 35% of the kW without a battery and 10% with one.
  - *Simplifications.* 90% battery round trip, no power limit, no costs, and any turbine size allowed.
  - Report: `results/combined/step2_mix_report.txt`.
- **Step 3, layout (done).** Assumed sizes: 20 m tower, 8 m rotor, a 12 x 6 m panel field (about 7 kW), flat open ground.
  - *Panels go south of the turbine.* With a 10 m gap the turbine's shadow costs practically nothing; with 5 m it costs 0.1-1.3% of the year's energy. On the north side the same 5 m gap costs 1.1-7.1%. The low figure counts only the shaded area; the high one assumes any shade stops all direct light.
  - *Keep the east and west sides open.* 82-88% of turbine energy comes with wind from the west side.
  - *A second turbine goes north of the first*, about 40 m (5 rotor diameters) away: 0.2% lost to wakes, against 17% for an east-west line.
  - *The vane correction does not change this.* The same layout came out before the 180° turn.
  - Report: `results/combined/step3_layout_report.txt`; figure: `results/combined/figures/step3_layout.png`; data: `results/combined/layout.json`.

- **Step 4, web page (done).** Refreshes the Solar and Wind + solar tabs of `web/index.html`.
  - *Solar tab.* Panel size, direction, tilt and losses give yearly energy, the sun rose and the forecast accuracy.
  - *Wind + solar tab.* Panels, turbine, battery and daily demand give the share of demand covered, read from a pre-calculated table. Over 63 test systems it was typically within 0.1 points of the full calculation, and 1.1 points off at worst.
  - The page holds only summaries (monthly totals, average days and table results), not the half-hourly readings.

- **Step 5, both roses together (done).**
  - *Weighted sum.* Wind and direct sunlight arriving from each direction, at three weights. West scores highest at equal weights (39 of 100), so keep the west side clear.
  - *Budget planner (MILP).* Picks whole numbers of 0.5 kW panels, 1 kW turbine units and 5 kWh batteries. Trying every combination on the whole record shows its picks are within 2.7 points of the best possible.

    | Budget (middle prices) | Panels | Turbine | Battery | Lab demand covered |
    |---|---|---|---|---|
    | Rs 2 lakh | 3.5 kW | none | none | 41% |
    | Rs 4 lakh | 5 kW | none | 5 kWh | 60% |
    | Rs 6 lakh | 6 kW | none | 10 kWh | 74% |
    | Rs 8 lakh | 7.5 kW | none | 15 kWh | 87% |
    | Rs 10 lakh | 11 kW | none | 15 kWh | 97% |

  - With the base wind settings it never buys a turbine, at any of the three price sets. With the most generous wind assumptions (3 m sensor, shear 0.25) it buys 1-3 kW in some cases.
  - **The prices are assumptions** taken from public ranges (listed in `run_combined.py`), not quotes. Replace them before using these figures for a purchase.
- **Step 6, ranked positions (done).** 40 panel positions and 24 second-turbine positions around the station, ranked by shadow, wake and spacing rules. Best: panels 10 m south of the turbine. A second turbine does best to the north or south, 64 m away (40 m is nearly as good). This ranks positions around one site; with one station it cannot rank different sites.

### Methodology checklist

| Planned | Status |
|---|---|
| Range, relational and trend checks | Done. Trend checks flag rows only; the vane was not stuck, but it is mounted backwards and is corrected by 180° |
| Wind: Weibull, SVR, random forest, XGBoost, MLP, LSTM | Done. MLP and random forest are a statistical tie (test RMSE 21.8 and 22.8 kWh) |
| Wind direction: von Mises | Done. 82% of energy in one narrow peak near 277 deg (west) |
| Solar: clear-sky, Erbs, isotropic, Perez, pvlib | Done. Our formulas match pvlib within about 0.1% on yearly energy; Perez gives 0.5% more and the same best panel |
| Solar: SVR, random forest, XGBoost, MLP, LSTM | Done. MLP and random forest are a statistical tie |
| Combine: weighted sum, MILP | Done, with assumed prices |
| Rank candidate sites | Positions around one station only |
| Holdout year | Not possible with about 15 months of data; 10 held-out weeks, plus a test on the later months |
| Sensitivity checks | Done |

The MLPs were added after the test weeks had already been used for the other models.

### Overall recommendation

Mostly solar: panels facing south at 10-15° tilt. Wind is optional and useful mainly in the monsoon: about 10% of the energy if there is a half-day battery. If a turbine is built, put the panels about 10 m south of it and keep its west side open first, then its east side. All of this rests on one station, a short record and assumed equipment, and it cannot say which location is best.

## Demand-side management (S6 plan)

`run_dsm.py` adds the part of the S6 execution plan ("Forecast-uncertainty-aware demand-side management") that the wind and solar models did not cover: day-ahead forecasts with 10th, 50th and 90th percentiles, and a flexible-load scheduler that compares a deterministic plan with an uncertainty-aware one.

**What is assumed.** The demand, tariff and appliances are placeholders until real values are given:
- *Demand.* The lab demand file's dates are corrupted, so only its daily shape is used, scaled to the plan's 5–20 kW. At weekends the part above 5 kW is halved, and occupied hours add 0.7 kW for each °C above 26 °C (cooling). So demand changes only with the hour, the weekday and the measured temperature.
- *Tariff.* ₹6/kWh at night (22–06 h), ₹8 by day (06–18 h), ₹10 in the evening peak (18–22 h), plus a demand charge of ₹12 per kW of each day's peak.
- *Flexible loads (6).* EV charging (7 kW, 3 h, 8–18 h), water pumping (3 kW, 2 h, 6–18 h), lab oven (5 kW, 2 h, 9–17 h), washing (2 kW, 1 h, 7–22 h), batch computing (3 kW, 4 h, any time) and chiller pre-cooling (4 kW, 2 h, 10–17 h), each with a usual start time.
- *System (plan section 4).* 20 kW of panels (the reference panel scaled up), a 30 kWh battery (10 kW, 95% efficiency each way) and no export, so unused solar is wasted.

**Step 1, data.** Hourly steps. The weather forecasts are Open-Meteo's archived forecasts issued the day before (`*_previous_day1`), so no future observed weather is used, as the plan asks. Chronological split: train on 149 days (21 Jan – 17 Jun 2024), validate on 38 (18 Jun – 30 Sep 2024), test on 95 (1 Oct 2024 – 16 Feb 2025).

**Step 2, day-ahead forecasts.** Issued at midnight for the next 24 hours. The models are persistence, XGBoost, GRU and LSTM, each predicting the 10th, 50th and 90th percentiles with the quantile (pinball) loss. The model for scheduling is chosen on the validation days.

| Test days | MAE | RMSE | 10–90% coverage (aim 80%) | Interval width |
|---|---|---|---|---|
| Solar, XGBoost (chosen) | 1.31 kW | 1.93 kW | 62% | 2.9 kW |
| Solar, GRU | 1.51 | 2.13 | 62% | 3.0 |
| Solar, LSTM | 1.79 | 2.40 | 62% | 3.4 |
| Solar, persistence | 1.70 | 2.80 | 74% | 4.0 |
| Demand, XGBoost (chosen) | 0.22 kW | 0.50 kW | 88% | 0.7 kW |
| Demand, LSTM | 0.53 | 0.77 | 64% | 0.9 |
| Demand, GRU | 1.98 | 2.68 | 65% | 3.2 |
| Demand, persistence | 0.29 | 0.69 | 96% | 1.5 |

*Solar: 20 kW array, daylight hours only.*

- XGBoost has the lowest error for both solar and demand.
- **The solar intervals are too narrow.** They cover only 62% of actual values instead of 80%, because the models were trained on January–September and tested on October–February. Step 4 calibrates them.
- Demand is easy to forecast here because the assumed demand depends only on the calendar and temperature.

![Day-ahead solar and demand forecasts with 10-90% bands for one test week](results/dsm/figures/step2_forecast_bands.png)

**Step 3, scheduling.** For each test day, a plan is made the day before (MILP, 1-hour steps, 24-hour horizon). The plan chooses when each flexible load runs, within its window and for its required hours, and a grid peak limit. It minimises tariff cost + λ·peak + μ·wasted solar + ρ·discomfort, with battery state of charge and power balance as constraints. The day is then run hour by hour with the actual solar and demand. The battery follows the planned state of charge and discharges more if the grid would go above the planned peak.
- *No DSM:* every load at its usual time, with the battery only storing surplus solar.
- *Deterministic:* plans with the median forecast.
- *Uncertainty-aware:* plans over three scenarios (low solar + high demand, median, high solar + low demand) weighted 0.3/0.4/0.3, sharing one load schedule and peak limit.
- *Perfect forecast:* plans with the actual values, as a best case.

| Test case | Method | Cost saving vs no DSM | Peak reduction | Hours above planned peak, per day | Days with a violation |
|---|---|---|---|---|---|
| Normal (95 days) | Deterministic | 10.6% | 40% | 0.16 | 4% |
| | Uncertainty-aware | 10.7% | 35% | 0 | 0% |
| | Perfect forecast | 11.2% | 40% | 0 | 0% |
| Cloudy days (32) | Deterministic | 10.3% | 45% | 0.47 | 12.5% |
| | Uncertainty-aware | 10.8% | 40% | 0 | 0% |
| Sunny days (32) | Deterministic | 11.2% | 38% | 0 | 0% |
| | Uncertainty-aware | 11.0% | 34% | 0 | 0% |
| Heat event (+5 °C, not forecast) | Deterministic | 8.1% | 41% | 1.28 | 44% |
| | Uncertainty-aware | 9.1% | 43% | 0.25 | 14% |
| Sudden PV drop (70% for 11–14 h) | Deterministic | 11.6% | 56% | 1.29 | 41% |
| | Uncertainty-aware | 12.4% | 55% | 0.32 | 14% |
| High tariff (prices ×2) | Deterministic | 8.4% | 28% | 0 | 0% |
| | Uncertainty-aware | 8.8% | 24% | 0 | 0% |

- **Main result.** Planning for uncertainty leaves a little more grid headroom (average daily peak 9.9 kW against 9.15 kW) but almost removes the hours when the planned peak is broken: from 4% of days to none in normal weather, and from 41–44% of days to 14% when the weather turns out worse than forecast. The cost is the same or slightly lower.
- **Sunny days.** The median forecast is enough, and the deterministic plan does as well.
- **Both plans cut cost by about 11% and the daily peak by 35–40%** against running every load at its usual time, close to the best case (11.2%).
- **Solar use** is 99.8–100% for every method, because demand never drops below 5 kW and the battery takes most surplus. It is reported but does not separate the methods here.
- Full table: `results/dsm/step3_scheduling_report.txt` and `results/dsm/dsm_results.json`.

![Cost saving, peak reduction, violations and solar use for each test case and method](results/dsm/figures/step3_scheduling.png)

**Step 4, calibrated intervals and what they are worth.** This links forecast quality to scheduling, the plan's research question.
- *Method.* XGBoost is retrained on the training days only, so the validation and test days are both unseen. For each test day, the 10–90% interval is widened or narrowed by conformalised quantile regression on the previous 30 days, so only past days are used and the interval adapts to the season. Solar errors are divided by clear-sky sunlight, so the correction is smaller near dawn and dusk. The interval is calibrated to five target coverages (50–95%). Each version is then used as the low and high scenarios of the uncertainty-aware plan. The median forecast is not changed, so the deterministic plan is the same for every version.

| Solar interval (test days) | Actual coverage | Width | Heat event: days above planned peak | Sudden PV drop: days above planned peak | Normal: peak reduction |
|---|---|---|---|---|---|
| Deterministic plan (no interval) | – | – | 56% | 49% | 42% |
| Uncalibrated 10–90% | 62% | 3.1 kW | 19% | 11% | 36% |
| Calibrated to 50% | 50% | 2.4 kW | 26% | 18% | 38% |
| Calibrated to 65% | 65% | 3.2 kW | 16% | 9% | 36% |
| **Calibrated to 80%** | **81%** | **4.4 kW** | **6%** | **6%** | **33%** |
| Calibrated to 90% | 90% | 5.9 kW | 5% | 2% | 29% |
| Calibrated to 95% | 94% | 7.0 kW | 3% | 2% | 26% |

- **Calibration works.** Solar coverage matches the target within 1 point (62% becomes 81% for an 80% target). Demand matches from 80% up. Below that it stays a little high, because the interval is never allowed to shrink past the median.
- **Better-calibrated intervals cut peak violations.** When the weather turns out worse than forecast, days above the planned peak fall from 19% (uncalibrated) to 6% (calibrated to 80%) in a heat event, and from 11% to 6% for a sudden PV drop. This is against 49–56% for the deterministic plan.
- **They also save money in those cases.** Cost saving rises from 9.0% to 9.3% in a heat event and from 12.3% to 12.7% for a PV drop, because fewer emergency peaks are paid for. In normal weather cost hardly changes (10.4–10.7%).
- **The price is a smaller planned peak reduction**, from 36% to 33% at 80% and 26% at 95%, because the plan keeps more grid headroom. A coverage of about 80–90% is a good balance here.
- These numbers come from a model trained without the validation days, so they differ slightly from step 3. Report: `results/dsm/step4_calibration_report.txt`.

![Calibration of the intervals, and how interval coverage changes violations and cost](results/dsm/figures/step4_calibration.png)

**How the S6 plan maps to the project**

| Plan item | Where |
|---|---|
| PV model with temperature coefficient | `src/solar.py` `panel_energy` (with Faiman cell temperature) |
| Weather, PV and demand data, preprocessing and time alignment | `run_solar.py` steps 1–2 (clock and shadow fixes), `run_dsm.py` step 1 |
| Demand forecasting with an LSTM or GRU | `run_dsm.py` step 2 (GRU, LSTM, XGBoost, persistence) |
| 10th, 50th and 90th percentiles with quantile loss | `run_dsm.py` step 2 |
| Prediction intervals and scenarios | step 2 (coverage, width), step 3 (three weighted scenarios), step 4 (calibration) |
| Flexible-load scheduling (on/off, windows, run hours) and the cost objective | `src/dsm.py` `plan_day` |
| Battery state of charge and power balance | `src/dsm.py` `plan_day` and `operate_day` |
| Deterministic, then uncertainty-aware scheduling | `run_dsm.py` step 3 |
| Sunny, cloudy, heat, sudden PV drop, high tariff | `run_dsm.py` step 3 |
| MAE, RMSE, interval coverage and width, peak reduction, cost saving, solar use, violations | steps 2–3 reports |
| Archived forecasts at the real lead time (Open-Meteo) | `data/raw/openmeteo_dayahead.json` (git-ignored) |
| Chronological test split | `run_dsm.py` step 1 |

**Different from the plan**
- SciPy's MILP solver (HiGHS) is used instead of Pyomo, and matplotlib instead of Plotly.
- The demand is built from the lab's daily shape, not measured, because no campus demand data or SMART-DS feeder was available.
- The data covers about 13 months of complete days (January 2024 – February 2025), not several years.
- Hourly steps, not 15 minutes.
- To keep the plan fast, it does not rule out charging and discharging the battery in the same hour. The hour-by-hour run never does both.

## Novel model: physics-guided TimeXer and a risk-aware forecast percentile

`run_novel.py` adds a newer forecasting model and a new way of choosing what it should predict. It forecasts day-ahead solar on the same hourly data, test days and scheduler as the demand-side management steps.

**Main result.** The scheduler itself measures how much over- and under-forecasting solar cost at each hour, under the surprises the planner expects. From those costs it sets which percentile the forecast should aim at (the newsvendor rule, percentile = under-cost / (under-cost + over-cost)). With one forecast and no scenarios, this cuts the days over the planned peak in an unforecast heat event from 56% to 4%, and raises the cost saving from 7.6% to 9.7%. The price is a smaller peak cut on normal days (28% instead of 42%).

**Assumptions.** The planner's expected surprises are assumed: a normal day 80% of the time, an unforecast +5 °C heat event 10%, and a sudden 70% solar drop at midday 10%. The percentiles are measured on the training days only. The test days use the same kinds of events, so the chances set how cautious the plan is.

### Step 1: physics-guided TimeXer

TimeXer (NeurIPS 2024) is a transformer for forecasting one series from outside variables. The past solar output is cut into 6-hour patches, and each weather variable (archived day-ahead forecast of sunlight, cloud and temperature, clear-sky sunlight, calendar) becomes one token that the model reads through cross-attention. The change made here is the output: the model predicts a clear-sky fraction between 0 and 1.3 for each percentile, and power = fraction × the clear-sky estimate. So it never predicts solar at night, and its 10th, 50th and 90th percentiles never cross. It is built in Keras (`src/timexer.py`), uses 48 hours of history, and averages 3 training runs.

| Model (91 test days, 20 kW array) | MAE (kW) | Pinball | 10–90% coverage | Range width (kW) | Solar predicted at night |
| --- | --- | --- | --- | --- | --- |
| XGBoost (current best) | **0.68** | **0.220** | 80% | **1.52** | 0 |
| **TimeXer, physics-guided** | 0.79 | 0.253 | 78% | 1.81 | **0** |
| Persistence | 0.87 | 0.318 | 87% | 2.07 | 0 |
| TimeXer, plain | 0.89 | 0.327 | 83% | 2.60 | 80 kWh |

- The physics guidance helps: compared with plain TimeXer, it cuts the MAE by 11% and the pinball loss by 23%, and makes the range 30% narrower.
- XGBoost is still about 15% more accurate. With about 13 months of data this is expected; transformers usually need more.
- Both TimeXer versions were trained on the same days as XGBoost (training + validation), with the number of epochs chosen on the validation days. Report: `results/novel/step1_timexer_report.txt`.

![Day-ahead solar forecast for one test week, XGBoost and physics-guided TimeXer](results/novel/figures/step1_timexer_week.png)

### Step 2: decision-weighted training

Each hour's errors were weighted by how much a solar shortfall in that hour costs the scheduler, measured on the training days. The weights came out almost flat (0.90–1.11), because the battery absorbs most shortfalls on a normal day, so this changed little (MAE 0.69 to 0.69 for XGBoost). It did show one thing clearly. XGBoost over-predicts midday solar by about 0.4 kW, while TimeXer under-predicts it by about 0.8 kW. As a result, TimeXer's plans break the peak far less often in bad weather (1.1% of heat-event days against 6.6% with calibrated 80% ranges), but they also cut the peak less on normal days. Report: `results/novel/step2_decision_report.txt`.

### Step 3: risk-aware percentile chosen by the scheduler

On every training day and every daylight hour, the plan is made with solar 30% too high, then 30% too low, for a 3-hour block. Each plan is operated on the real day and on the same day with an unforecast heat event or solar drop, and the extra cost per kWh of error is averaged with the chances above. Measured on normal days only, the best percentile is close to the median (0.48–0.63), so it changes little. With the expected surprises included, over-forecasting becomes clearly costly, and the scheduler picks the 10th percentile from 9:00 to 17:00. Each test day's forecast of that percentile is the model's median plus that percentile of its errors over the previous 30 days.

| Single-forecast plan, 91 test days | Days over planned peak, heat event | Cost saving, heat event | Days over planned peak, solar drop | Peak reduction, normal days |
| --- | --- | --- | --- | --- |
| XGBoost median | 56% | 7.6% | 51% | **42%** |
| **XGBoost, risk-aware percentile** | **4.4%** | **9.7%** | **2.2%** | 28% |
| TimeXer physics median | 34% | 8.3% | 35% | 38% |
| **TimeXer physics, risk-aware percentile** | **2.2%** | **9.6%** | 5.5% | 27% |
| *For comparison: XGBoost, calibrated 80% range with 3 scenarios* | 6.6% | 9.3% | 6.6% | 33% |

- With one forecast, the risk-aware percentile gives fewer violations and more saving in bad weather than the 3-scenario plan with calibrated ranges.
- It works with both models, so it is a method for any probabilistic forecaster, not a feature of one model.
- Adding a penalty of ₹12 per kWh above the planned peak barely changes it, because the percentile is already at the cautious limit of 0.1.
- Report: `results/novel/step3_decision_quantile_report.txt`.

![Risk-aware percentile against the median and the calibrated 3-scenario plan](results/novel/figures/step3_risk_aware.png)

### Step 4: Predict tab on the web page

The [live page](https://anushreekasturi.github.io/wind-model/web/#predict) has a **Predict** tab. You upload or paste a weather CSV for any period and get the hourly solar generation: the median, a calibrated 10–90% range, and the risk-aware value from step 3 (plan flexible loads on this one). It also gives the wind generation if the file has wind speed, using the turbine set on the Wind tab. Everything runs in the browser, and the results download as a CSV.

- **Inputs.** A time column and sunlight (W/m²) or cloud cover (%); temperature and wind speed are optional. Columns are detected from their names and can be changed. Any time step works and is averaged to hours. Common units are converted (kW/m², cloud as a fraction, kelvin, km/h). Day-first dates and timestamps at the end of a step are handled.
- **Model.** TimeXer needs past generation, which a weather file does not have, so the tab uses a weather-only network with the same physics-guided output: a clear-sky fraction for each percentile × a clear-sky estimate computed for the entered location, time zone and panel size. There are three versions, for sunlight + cloud, sunlight only and cloud only.

| Inputs (95 test days, 20 kW array) | MAE (kW) | RMSE (kW) | Coverage after calibration |
| --- | --- | --- | --- |
| Sunlight + cloud | 0.76 | 1.55 | 80% |
| Sunlight only | 0.77 | 1.59 | 80% |
| Cloud only | 0.77 | 1.61 | 80% |

- These are close to TimeXer (0.79) and XGBoost (0.68), which both also use the previous day's generation.
- The model was trained on the training and validation days. The test days set the 80% calibration and the risk-aware offsets, so the coverage on them is 80% by construction.
- `python run_novel.py --step 4` retrains it and writes it into `web/index.html`. Use this to retrain on another site's data.
- The page's clear-sky formula matches the Python one, and the browser's predictions for the sample week match the Python model exactly.

### Related work and what is new

TimeXer has been applied to solar forecasting before, and so have physics-guided transformers, conformal calibration of solar ranges, conformal ranges in scheduling, and training forecasts on scheduling cost (for single-number forecasts). What this project adds is letting the scheduler measure the cost of over- and under-forecasting, including the surprises the planner expects, and turning it into the percentile each hour's forecast should aim at. A short literature search found no paper doing this. A full search is still needed before claiming it.

## Karnataka generation from weather (ICED data)

`run_iced.py` predicts **Karnataka's daily solar and wind generation** from the day's weather. It is trained and tested on official data from the [India Climate & Energy Dashboard](https://iced.niti.gov.in) (NITI Aayog).

**Data** (in `data/iced/`, not committed):
- **From ICED:**
  - daily generation by source for Karnataka (CEA, MU), 20 Jun 2019 – 20 Jun 2025;
  - monthly installed solar and wind capacity;
  - Bengaluru monthly solar insolation (ISRO VEDAS).
- **Daily weather from [NASA POWER](https://power.larc.nasa.gov):** ICED's sunlight data is monthly and it has no daily wind, so the daily weather comes from NASA POWER at the main solar areas (Pavagada, Raichur, Kalaburagi, Vijayapura, Bengaluru) and wind areas (Chitradurga, Gadag, Davanagere, Koppal, Belagavi, Bagalkot). It matches ICED's monthly insolation at Bengaluru with r = 0.84, about 9% higher on average.
- **Target:** the daily capacity factor (generation ÷ installed capacity × 24 h), so new plants are not mistaken for better weather.
- **Split by time:**
  - train: Jun 2019 – Dec 2023;
  - validation: Jan – Jun 2024 (early stopping and the 80% calibration);
  - **test: Jul 2024 – Jun 2025**, never seen in training.

![Data check](results/iced/figures/step1_iced_data.png)

**Results on the test year** (355 days):

| Model | Solar R² | Solar daily error | Wind R² | Wind daily error |
| --- | --- | --- | --- | --- |
| Same month in past years (no weather) | 0.33 | 12.8% | 0.50 | 40.2% |
| Linear physics (2 weather inputs) | 0.79 | 8.0% | 0.77 | 27.2% |
| XGBoost quantile, weather only | 0.85 | 6.4% | 0.85 | 20.5% |
| Physics-guided quantile net, weather only | 0.84 | 6.6% | 0.87 | 18.9% |
| XGBoost quantile, + last 30 days' actuals | **0.90** | **5.3%** | 0.91 | 16.4% |
| **Physics-guided quantile net, + last 30 days' actuals** | 0.89 | 5.6% | **0.92** | **15.8%** |

- **Daily error** is the mean absolute error as a % of the mean day (41.9 MU solar, 28.5 MU wind).
- **Monthly totals** with the 30-day correction: within 2.2–2.6% (solar) and 6.2–7.4% (wind).
- **Physics-guided quantile net:** the same idea as the novel model above. It predicts ordered percentiles as a fraction of a physics cap: clear-sky sunlight for solar, a capped speed-cubed power curve for wind.
- **Why the 30-day correction:** since 2023 the plants produce less for the same weather, especially wind, probably because new capacity is counted before it runs fully and because of curtailment. Weather alone cannot see this, so every weather-only model predicts too high (+1.5 to +4 MU/day). Scaling each forecast by actual ÷ predicted over the previous 30 days removes the bias. Only days before the forecast day are used.
- **Ranges:** the calibrated 80% range covers 78–79% of test days.
- **Risk-aware value** (the 10th percentile rule from step 3): actual generation fell below it on about 11% of days.

![Test year](results/iced/figures/step2_iced_test_year.png)

**Fresh check on later months.** ICED has only monthly totals after 20 Jun 2025.
- **Setup:** step 3 retrains on all known days, predicts every day from Jul 2025 to Nov 2026 using NASA POWER weather, and sums the days into months.
- **Wind:** with the previous month's actual, monthly accuracy is 85.9% (R² 0.91).
- **Solar:** 86.4%, or 92.6% without two months that look like reporting spikes (Sep and Dec 2025, about 50% above what the weather allows).
- **Weather-only forecasts come out too low (−14% solar, −31% wind),** for two reasons:
  - the capacity added after June 2025 is not in the download;
  - the monthly report counts more wind than the daily report the model learned from.

![Fresh check](results/iced/figures/step3_iced_fresh_check.png)

Run: `python run_iced.py --step 1`, then `--step 2` and `--step 3`. Reports are in `results/iced/`.

## Next steps

1. Replace the assumed layout sizes with a real site plan (buildings, trees, available ground).
2. Look at the wind vane on site to confirm it is mounted backwards, and replace the assumed sensor height and turbine if real values become available.
3. Replace the assumed prices with real quotes.
4. Replace the assumed demand, tariff and flexible loads with real campus values.

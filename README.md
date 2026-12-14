# wind-model

Wind model for a student project. It turns weather-station data from one fixed site (12.894 N, 77.6757 E, Bengaluru) into a wind rose of energy per direction sector. Later it will be combined with a solar model to choose where to place turbines and panels.

## Run

```
pip install -r requirements.txt
# put the source workbook at data/raw/Updated_Solar_Wind_Data_Polycrystalline_1.xlsx
python run_wind.py --step 1
python run_wind.py --step 2
```

Each step stops so its output can be reviewed. Choices not yet made sit as `None` in `CONFIG` in `run_wind.py`, and any step that needs one stops instead of guessing.

## Data

- Source: `Updated_Solar_Wind_Data_Polycrystalline_1.xlsx`, `Sheet1`, 16,013 rows of 30-minute records. Only this file is used.
- `data/` is git-ignored. Step 1 writes `data/raw/wind_raw.parquet` (as loaded) and `data/clean/wind_clean.parquet` (checked and flagged).

## Status

| Step | Status |
|---|---|
| 1 Load and validate | done |
| 2 Features | done |
| 3 Target | waiting for sensor height and power curve |
| 4 Block split | not started |
| 5 Models | not started |
| 6 Evaluate | not started |

## Assumptions and findings so far

- **Timestamps (decided).** The model uses `Date + Time` (read as `dd-mm-yyyy`), keeping the logger's interval-end label. `Datetime` is not used: it equals the *previous row's* `Date + Time` (16,011 of 16,012 rows), with day and month swapped whenever the day is 12 or less. With `Date + Time` the record is 5 contiguous blocks (2023-11-29 to 2025-02-17) covering 74.8% of the 30-min slots, below the 90% guideline. August 2024 is missing.
- **Directions.** The 16-point compass labels are mapped to degrees (N=0, NNE=22.5, ..., NNW=337.5). The 7 rows marked `---` (all with wind speed 0, i.e. calm) are set to NaN and flagged.
- **Range checks** (values set to NaN, rows kept): wind speed 0-50 m/s, gust 0-75 m/s, direction 0-360, temperature 0-45 °C, pressure 700-800 mmHg. No values fell outside these ranges.
- **Sectors (decided).** 16 sectors of 22.5°, centred on N, matching the 16-point compass labels. Other counts would distort the frequencies. The count is `CONFIG["n_sectors"]`.
- **Air density (decided).** `Bar` is sea-level-reduced pressure in mmHg (≈1007 hPa). It is converted back to station pressure with the hypsometric equation at an assumed site elevation of **900 m** (approximate, `CONFIG["site_elevation_m"]`; ±20 m changes density by about ±0.25%). Then rho = P / (R_d · T_K) with R_d = 287.05 J/(kg·K), T = `Temp Out`, dry air (humidity ignored, ≈1% effect). Mean rho ≈ 1.065 kg/m³. The station's own `In Air Density` (~1.15) is computed from the sea-level value and is not used.
- **Wind power density** is 0.5·rho·v³ for each time step, at sensor height. The mean of the steps is about 2× the value computed from the mean speed.
- **Weibull** k and A per sector are fitted by interval-censored maximum likelihood. Speeds are logged in 1 mph (0.447 m/s) steps, so each reading is treated as its 1 mph bin, and calms count as the bin [0, 0.22 m/s].
- **Turbulence.** The file has no speed standard deviation, and `Wind Samp` is only a packet count, so measured TI is not possible. Computed instead: the gust factor G = Hi Speed / Wind Speed, and an approximate TI = (G − 1) / g with Gaussian peak factor g ≈ 3.79 (720 samples of 2.5 s in 30 min), for v ≥ 3 m/s only. Use it to compare sectors, not as an IEC TI.
- **Leakage rule.** The per-sector statistics in step 2 describe all blocks and are not model inputs. Anything aggregated across rows is refitted on the training blocks only.
- **Caution on direction.** In the data, almost all wind energy comes from E/ESE during May–September 2024, and winter winds are NW. Bengaluru's climate is normally the reverse (westerly monsoon, easterly winter), so the vane alignment should be checked. No correction is applied.
- One fully blank row (row 16012) is dropped and reported.

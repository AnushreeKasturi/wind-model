# wind-model

Wind model for a student project. It turns weather-station data from one fixed site (12.894 N, 77.6757 E, Bengaluru) into a wind rose of energy per direction sector. Later it will be combined with a solar model to choose where to place turbines and panels.

## Run

```
pip install -r requirements.txt
# put the source workbook at data/raw/Updated_Solar_Wind_Data_Polycrystalline_1.xlsx
python run_wind.py --step 1
```

Each step stops so its output can be reviewed. Choices not yet made sit as `None` in `CONFIG` in `run_wind.py`, and any step that needs one stops instead of guessing.

## Data

- Source: `Updated_Solar_Wind_Data_Polycrystalline_1.xlsx`, `Sheet1`, 16,013 rows of 30-minute records. Only this file is used.
- `data/` is git-ignored. Step 1 writes `data/raw/wind_raw.parquet` (as loaded) and `data/clean/wind_clean.parquet` (checked and flagged).

## Status

| Step | Status |
|---|---|
| 1 Load and validate | done, timestamp choice pending |
| 2 Features | not started |
| 3 Target | waiting for sensor height and power curve |
| 4 Block split | not started |
| 5 Models | not started |
| 6 Evaluate | not started |

## Assumptions and findings so far

- **Timestamps.** `Datetime` equals the *previous row's* `Date + Time` (16,011 of 16,012 rows), with day and month swapped whenever the day is 12 or less. `Date + Time` (read as `dd-mm-yyyy`) increases strictly through the file and has no duplicates. Which stamp to use is still pending user confirmation.
- **Directions.** The 16-point compass labels are mapped to degrees (N=0, NNE=22.5, ..., NNW=337.5). The 7 rows marked `---` (all with wind speed 0, i.e. calm) are set to NaN and flagged.
- **Range checks** (values set to NaN, rows kept): wind speed 0-50 m/s, gust 0-75 m/s, direction 0-360, temperature 0-45 °C, pressure 700-800 mmHg. No values fell outside these ranges.
- **Pressure** (`Bar`) is in mmHg, about 755 on average (≈1007 hPa). That is probably reduced to sea level, which matters for the air-density calculation in step 2.
- One fully blank row (row 16012) is dropped and reported.

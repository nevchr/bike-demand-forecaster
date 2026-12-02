# Bike Demand Forecaster

At 08:00 in Washington, DC, how many Capital Bikeshare rentals will start before 09:00? This Python and scikit-learn experiment predicts the next hour's total rentals across the system. It compares Ridge regression and boosted trees with a **same-hour-last-week baseline** that repeats the count from the same local hour seven days earlier.

![Actual versus predicted hourly rentals in the final quarter of 2012. Points below the diagonal are underpredictions. Boosted trees track the diagonal most closely, with larger misses at rush hour.](results/predicted_vs_actual.png)

**Held-out mean absolute error (MAE), in rentals per hour.** Each column compares all three methods on the same target hours in October–December 2012. Lower is better.

| Method | Overall · 2,089 hours | Rush · 348 hours | Off-peak · 1,741 hours |
| --- | ---: | ---: | ---: |
| Same-hour-last-week baseline | 69.67 | 120.00 | 59.61 |
| Ridge regression | 35.65 | 80.49 | 26.68 |
| Boosted trees | **28.24** | **53.47** | **23.20** |

Boosted trees reduced overall MAE by **41.43 rentals per hour (59.5%)** against the weekly baseline. They were the best of the three for this historical forecast. Rush hours **start** at 07:00, 08:00, 09:00, 16:00, 17:00 or 18:00 on weekdays excluding observed US federal holidays. All other eligible hours are off-peak.

Rush hour remains the hardest period. On workdays the tree model's MAE reached 81.60 at 08:00 and 73.03 at 17:00. Of the 232 test hours with at least 500 actual rentals, it underpredicted 69.8%. Peak staffing decisions would need validation on recent data. [MAE by segment](results/test_metrics.csv)

## Reproduce from a fresh checkout

Use 64-bit Python 3.13 and Git. Cloning the private repository requires a GitHub account with access. The input archive is bundled. After installing the pinned dependencies, tests, training, and plotting run offline.

**Windows PowerShell**

```powershell
git clone https://github.com/nevchr/bike-demand-forecaster.git
cd bike-demand-forecaster
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m bike_forecast
```

**macOS or Linux**

```sh
git clone https://github.com/nevchr/bike-demand-forecaster.git
cd bike-demand-forecaster
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m bike_forecast
```

The forecast command builds features, selects models, refits them, and scores the held-out quarter. It writes the plot, fold scores, coverage, selection details, and test metrics to `results/`. It also generates `results/test_predictions.csv` locally, with one row per eligible target and a prediction from each method. Pass `--output PATH` to save a separate run. [Pinned dependencies](requirements.txt) · [Tests](tests/test_forecast.py)

## Forecast and data availability

At the end of hour *t*, predict the total rentals (`cnt`) during *t+1*. For example, at 08:00 the 07:00–08:00 count is assumed complete. The target is 08:00–09:00. Saved rows identify the target start and the start of the last completed hour, each with its UTC offset.

- **Calendar.** Derive local hour, weekday, month and workday status from the target timestamp and the US federal holiday calendar.
- **Rental history.** For target start *s*, use totals from hours starting at *s* minus 1, 2 and 24 elapsed hours, plus the same local clock hour seven calendar days earlier. The weekly baseline uses that last value directly.
- **Input boundary.** The reader admits only `dteday`, `hr` and `cnt`. The target count is the training label. All rental inputs use explicit historical lookups. Weather and the source's `casual` and `registered` counts are excluded.
- **Clock changes and gaps.** Interpret source labels in `America/New_York`. On each fall clock change the CSV supplies a single 01:00 row with no offset. Discard those two ambiguous source rows and reindex onto a continuous elapsed-hour grid. A weekly lookup across a clock change can span 167 or 169 elapsed hours. An absent or ambiguous lookup stays missing.
- **Eligibility.** Score a target only if its actual count and all four historical inputs are known. Otherwise one method could score better simply by skipping a difficult hour. Unknown counts stay missing throughout, including overnight. In the test quarter, 42 of 2,209 elapsed hours lacked an unambiguous target and another 78 lacked required history. That left 2,089 eligible hours (94.6%). [Coverage by block](results/coverage.csv)

## Selection before test

Train first on 2011. Validate successively on the first three quarters of 2012, expanding the training window before each fold. Select by **pooled validation MAE**, weighting each eligible hour equally. The weekly baseline competes in the same ranking. The table shows the selected setting for each family.

| Validation targets | Earlier training hours | Eligible targets | Weekly MAE | Ridge MAE | Tree MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Jan–Mar 2012 | 8,213 | 2,147 | 55.15 | 28.37 | 27.75 |
| Apr–Jun 2012 | 10,360 | 2,174 | 61.55 | 38.22 | 40.80 |
| Jul–Sep 2012 | 12,534 | 2,208 | 56.00 | 40.52 | 33.70 |
| **Pooled** | | **6,529** | **57.57** | **35.76** | **34.10** |

- **Ridge.** One-hot encode hour by workday status, weekday and month. Standardize the four rental inputs. Fit the transformations on each training window. Compare regularization strengths 1 and 100. Validation selected 1.
- **Boosted trees.** Use scikit-learn's histogram gradient boosting with absolute-error loss, numeric calendar and rental features, 220 iterations and learning rate 0.08. Compare maximum leaf counts of 15 and 31. Validation selected 31. Early stopping is disabled and the seed is 42. Both fitted methods clip predictions at zero.

Ridge beat the selected tree in spring. The tree won the pooled comparison and was selected before final evaluation. Refit each selected estimator on all 14,742 eligible pre-October hours. Keep weights fixed across the final quarter. At each forecast boundary, an earlier test hour's realized count can enter history as soon as that hour ends. [All fold scores](results/validation.csv) · [Selection and source checksum](results/selection.json)

## Limitations

This historical backtest covers one system and one held-out quarter. The hourly totals describe observed rentals across all stations. Live station-level demand and bike availability are outside its scope. The scores apply to hours with complete history and immediate access to the latest completed count. Reporting delays, sudden weather changes, and local events can affect performance.

## Data source

Hadi Fanaee-T (2013), *Bike Sharing*, UCI Machine Learning Repository, DOI 10.24432/C5W894. The bundled ZIP is the original download under CC BY 4.0. The experiment uses its 17,379-row `hour.csv` for Capital Bikeshare in 2011–2012. The predictions and scores are derived from those counts. [Dataset record](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) · [Original archive](https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip) · [Data license](https://creativecommons.org/licenses/by/4.0/)

Every forecast run verifies the SHA-256 of `data/bike-sharing.zip` before reading it. The expected digest is `b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401`.

The accompanying publication is Hadi Fanaee-T and João Gama, “Event labeling combining ensemble detectors and background knowledge,” *Progress in Artificial Intelligence*. [Publisher DOI](https://doi.org/10.1007/s13748-013-0040-3)

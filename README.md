# Next-hour bike rental demand

**Boosted trees earned their place over the weekly baseline.** Across 2,089 eligible hours in October–December 2012, they reduced mean absolute error (MAE) from 69.67 to 28.24 rentals per hour, a 59.5% reduction. Ridge regression reached 35.65. For one-hour-ahead systemwide planning, use the tree model when recent counts are available. Before relying on it for peak staffing, check its rush-hour accuracy on recent local data.

## Held-out results

Every column uses the same target hours for all three methods. MAE is the average absolute difference between predicted and actual rentals. Lower is better.

| Method | Overall · 2,089 hours | Rush · 348 hours | Off-peak · 1,741 hours |
| --- | ---: | ---: | ---: |
| Same local hour last week | 69.67 | 120.00 | 59.61 |
| Ridge regression | 35.65 | 80.49 | 26.68 |
| Boosted trees | **28.24** | **53.47** | **23.20** |

Rush hours **start** at 07:00, 08:00, 09:00, 16:00, 17:00 or 18:00 on a Monday–Friday workday, excluding observed US federal holidays. All times are local to Washington, DC. Off-peak includes every other eligible hour.

![Three scatterplots comparing actual and predicted hourly rentals. Boosted trees cluster closest to the diagonal. Rush-hour points show wider errors, particularly at high demand.](results/predicted_vs_actual.png)

All three methods struggled during the commute. The tree model's largest rush-hour MAE occurred at 08:00 (81.60 rentals), followed by 17:00 (73.03). It underpredicted 69.8% of the 232 hours with at least 500 actual rentals, averaging 31.39 rentals below actual in that group. The baseline also made large misses in both directions. It repeats the previous week's count even when demand has already risen or fallen in the latest completed hour. [MAE by segment](results/test_metrics.csv)

## Forecast and data availability

At the end of hour *t*, predict the total rentals (`cnt`) during *t+1*. For example, at 08:00 the 07:00–08:00 count is assumed complete. The target is 08:00–09:00. Saved rows identify the target start and the start of the last completed hour, each with its UTC offset.

- **Calendar.** Derive local hour, weekday, month and workday status from the target timestamp and the US federal holiday calendar.
- **Rental history.** For target start *s*, use totals from hours starting at *s* minus 1, 2 and 24 elapsed hours, plus the same local clock hour seven calendar days earlier. The weekly baseline uses that last value directly.
- **Input boundary.** The reader admits only `dteday`, `hr` and `cnt`. The target count is the training label. All rental inputs use explicit historical lookups. Weather and the source's `casual` and `registered` counts are excluded.
- **Clock changes and gaps.** Interpret source labels in `America/New_York`. On each fall clock change the CSV supplies a single 01:00 row with no offset. Discard those two ambiguous source rows and reindex onto a continuous elapsed-hour grid. A weekly lookup across a clock change can span 167 or 169 elapsed hours. An absent or ambiguous lookup stays missing.
- **Eligibility.** Keep a target only if its actual count and all four historical inputs are known. This gives every method the same comparison set. Unknown counts stay missing throughout, including overnight. Of 17,544 elapsed hours, 17,377 have an unambiguous count and 16,831 are eligible. In the test quarter, 42 of 2,209 hours lack a known target and a further 78 lack required history. Coverage was 94.6%. [Coverage by block](results/coverage.csv)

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

## Reproduce

From the repository root, use 64-bit CPython 3.13. The original UCI archive is bundled and its SHA-256 is checked on every run. An internet connection is needed for the initial dependency installation.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m bike_forecast
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

On macOS or Linux, create the environment with `python3.13 -m venv .venv` and use `.venv/bin/python` for the remaining commands. The single `-m bike_forecast` command runs feature construction, validation, refitting, test scoring and plot generation. It reproduces the committed summaries and plot and writes the full hourly predictions to `results/test_predictions.csv` for local analysis. Use `--output PATH` to write a separate run.

A clean Windows environment reproduced all six result files byte for byte. All 11 tests passed, covering lag alignment across gaps and clock changes, target availability, expanding splits, selection weighting, baseline selection and scoring.

## Limitations

The experiment covers one historical bikeshare system and one held-out quarter. The scores apply to observed systemwide rentals with complete history. They do not estimate unmet demand or establish performance during reporting outages. The one-step forecast assumes immediate access to the completed hour's count. A reporting delay would change the available features. Sudden weather changes and local events can affect demand before they appear in recent counts. The experiment cannot attribute individual misses to either cause.

## Data source

Hadi Fanaee-T (2013), *Bike Sharing*, UCI Machine Learning Repository, DOI 10.24432/C5W894. The bundled ZIP is the original download under CC BY 4.0. The experiment uses its 17,379-row `hour.csv` for Capital Bikeshare in 2011–2012. The predictions and scores are derived from those counts. [Dataset record](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) · [Original archive](https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip) · [Data license](https://creativecommons.org/licenses/by/4.0/)

The accompanying publication is Hadi Fanaee-T and João Gama, “Event labeling combining ensemble detectors and background knowledge,” *Progress in Artificial Intelligence*. [Publisher DOI](https://doi.org/10.1007/s13748-013-0040-3)

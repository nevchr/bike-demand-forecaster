"""Map the source's local hour labels to elapsed time and build as-of features."""

import hashlib
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar


ZONE = "America/New_York"
ARCHIVE = Path(__file__).resolve().parents[1] / "data" / "bike-sharing.zip"
SHA256 = "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401"
HISTORY = ["lag_1h", "lag_2h", "lag_24h", "last_week_local"]


def load_counts():
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"UCI archive checksum mismatch: {ARCHIVE}")
    with ZipFile(ARCHIVE) as archive, archive.open("hour.csv") as hourly:
        raw = pd.read_csv(hourly, usecols=["dteday", "hr", "cnt"])
    return hourly_grid(raw)


def hourly_grid(raw):
    """Return a regular, timezone-aware series. Unknown or absent counts stay NaN."""
    labels = pd.DatetimeIndex(pd.to_datetime(raw["dteday"]) + pd.to_timedelta(raw["hr"], unit="h"))
    local = labels.tz_localize(ZONE, ambiguous="NaT", nonexistent="NaT")
    known = local.notna()
    observed = pd.Series(raw["cnt"].to_numpy()[known], index=local[known], name="actual").sort_index()
    if observed.index.has_duplicates:
        raise ValueError("Multiple rental counts for one unambiguous hour")
    counts = observed.asfreq("h")
    counts.index.name = "target_start"
    audit = {
        "source_rows": len(raw),
        "unresolvable_local_rows": int((~known).sum()),
        "elapsed_hours": len(counts),
        "observed_hours": int(counts.notna().sum()),
        "unknown_hours": int(counts.isna().sum()),
    }
    return counts, audit


def make_examples(counts):
    """Index by the start of the target hour. Each numeric lag ends by issue time."""
    counts = counts.asfreq("h")
    local = counts.index.tz_convert(ZONE)
    wall = local.tz_localize(None)
    previous_week = (wall - pd.Timedelta(days=7)).tz_localize(ZONE, ambiguous="NaT", nonexistent="NaT")

    examples = pd.DataFrame({"actual": counts})
    for lag in (1, 2, 24):
        examples[f"lag_{lag}h"] = counts.shift(lag)
    # Look up local clock time explicitly even when the UTC offset changed.
    examples["last_week_local"] = counts.reindex(previous_week).to_numpy()

    holidays = USFederalHolidayCalendar().holidays(wall.min().normalize(), wall.max().normalize())
    examples["hour"] = local.hour
    examples["weekday"] = local.dayofweek
    examples["month"] = local.month
    examples["workday"] = ((local.dayofweek < 5) & ~wall.normalize().isin(holidays)).astype(int)
    examples["workday_hour"] = 24 * examples["workday"] + examples["hour"]
    examples["rush"] = examples["workday"].eq(1) & local.hour.isin([7, 8, 9, 16, 17, 18])
    return examples


def eligible(examples):
    return examples.dropna(subset=["actual", *HISTORY])

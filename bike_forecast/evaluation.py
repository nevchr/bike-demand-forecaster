"""Chronological selection and rolling one-step evaluation, indexed by target hour."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import HISTORY, ZONE


VALIDATION_STARTS = tuple(pd.Timestamp(date, tz=ZONE) for date in ("2012-01-01", "2012-04-01", "2012-07-01"))
TEST_START = pd.Timestamp("2012-10-01", tz=ZONE)
LINEAR_CALENDAR = ["workday_hour", "weekday", "month"]
TREE_FEATURES = ["hour", "weekday", "month", "workday", *HISTORY]


@dataclass(frozen=True)
class Candidate:
    method: str
    setting: int | None = None

    @property
    def label(self):
        if self.method == "weekly":
            return "weekly"
        parameter = {"ridge": "alpha", "boosted_trees": "max_leaf_nodes"}[self.method]
        return f"{self.method}({parameter}={self.setting})"


CANDIDATES = (
    Candidate("weekly"),
    Candidate("ridge", 1), Candidate("ridge", 100),
    Candidate("boosted_trees", 15), Candidate("boosted_trees", 31),
)


def chronological_folds(development):
    if not development.index.is_monotonic_increasing or not development.index.is_unique:
        raise ValueError("Development target hours must be ordered and unique")
    if development.empty or development.index.max() >= TEST_START:
        raise ValueError("Selection requires nonempty, pre-test development data")
    for start, end in zip(VALIDATION_STARTS, (*VALIDATION_STARTS[1:], TEST_START), strict=True):
        train = development.loc[development.index < start]
        validation = development.loc[(development.index >= start) & (development.index < end)]
        if train.empty or validation.empty:
            raise ValueError(f"Empty training or validation block for {start.date()}")
        yield start, train, validation


def fit_predict(candidate, train, targets):
    if train.index.max() >= targets.index.min():
        raise ValueError("All training labels must precede the first target")
    if candidate.method == "weekly":
        return targets["last_week_local"].to_numpy()
    if candidate.method == "ridge":
        columns = [*LINEAR_CALENDAR, *HISTORY]
        transform = ColumnTransformer([
            ("calendar", OneHotEncoder(handle_unknown="ignore"), LINEAR_CALENDAR),
            ("history", StandardScaler(), HISTORY),
        ])
        model = make_pipeline(transform, Ridge(alpha=candidate.setting, solver="lsqr", tol=1e-8))
    elif candidate.method == "boosted_trees":
        columns = TREE_FEATURES
        model = HistGradientBoostingRegressor(
            loss="absolute_error", max_leaf_nodes=candidate.setting,
            learning_rate=0.08, max_iter=220, early_stopping=False, random_state=42,
        )
    else:
        raise ValueError(f"Unknown method: {candidate.method}")
    model.fit(train[columns], train["actual"])
    return np.maximum(0, model.predict(targets[columns]))


def select_models(development):
    records = []
    for start, train, validation in chronological_folds(development):
        for candidate in CANDIDATES:
            prediction = fit_predict(candidate, train, validation)
            records.append({
                "validation_start": start.date(), "training_hours": len(train),
                "eligible_hours": len(validation), "candidate": candidate.label,
                "mae": mean_absolute_error(validation["actual"], prediction),
            })
    scores = pd.DataFrame(records)
    pooled = {}
    for label, rows in scores.groupby("candidate"):
        pooled[label] = float(np.average(rows["mae"], weights=rows["eligible_hours"]))
    selected = {}
    for candidate in CANDIDATES:
        best = selected.get(candidate.method)
        if best is None or pooled[candidate.label] < pooled[best.label]:
            selected[candidate.method] = candidate
    winner = min(selected.values(), key=lambda candidate: pooled[candidate.label])
    return scores, pooled, selected, winner


def evaluate_test(development, test, selected):
    if test.empty or test.index.min() < TEST_START or development.index.max() >= TEST_START:
        raise ValueError("Final evaluation requires disjoint development and test blocks")
    predictions = test[["actual", "rush"]].copy()
    predictions.insert(0, "last_completed_hour_start", test.index - pd.Timedelta(hours=1))
    for method, candidate in selected.items():
        predictions[method] = fit_predict(candidate, development, test)
    metrics = []
    for segment, rows in (
        ("overall", predictions), ("rush", predictions.loc[predictions["rush"]]),
        ("off_peak", predictions.loc[~predictions["rush"]]),
    ):
        for method in selected:
            metrics.append({
                "segment": segment, "method": method, "eligible_hours": len(rows),
                "mae": mean_absolute_error(rows["actual"], rows[method]),
            })
    return predictions, pd.DataFrame(metrics)

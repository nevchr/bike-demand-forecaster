import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from threadpoolctl import threadpool_limits

from bike_forecast.data import HISTORY, ZONE, eligible, hourly_grid, make_examples
from bike_forecast.evaluation import (
    CANDIDATES, TEST_START, VALIDATION_STARTS, Candidate, chronological_folds,
    evaluate_test, fit_predict, select_models,
)


def fixture(start, periods):
    times = pd.date_range(start, periods=periods, freq="h")
    return pd.DataFrame({"dteday": times.normalize(), "hr": times.hour,
                         "cnt": np.arange(1, periods + 1)})


class TimeAlignmentTests(unittest.TestCase):
    def test_missing_hour_is_unknown_and_lags_keep_their_offsets(self):
        raw = fixture("2012-01-01", 220).drop(index=180).sample(frac=1, random_state=4)
        counts, audit = hourly_grid(raw)
        frame = make_examples(counts)
        self.assertEqual(audit["unknown_hours"], 1)
        self.assertTrue(pd.isna(frame.iloc[180]["actual"]))
        self.assertTrue(pd.isna(frame.iloc[181]["lag_1h"]))
        self.assertTrue(pd.isna(frame.iloc[182]["lag_2h"]))
        self.assertTrue(pd.isna(frame.iloc[204]["lag_24h"]))
        self.assertEqual(frame.iloc[181]["lag_2h"], 180)
        self.assertEqual(frame.iloc[181]["last_week_local"], 14)
        self.assertNotIn(frame.index[181], eligible(frame).index)
        self.assertTrue(frame["last_week_local"].iloc[:168].isna().all())
        self.assertEqual(frame.iloc[168]["last_week_local"], 1)

    def test_missing_weekly_source_disqualifies_target_for_every_method(self):
        counts, _ = hourly_grid(fixture("2012-01-01", 250).drop(index=5))
        frame = make_examples(counts)
        self.assertTrue(pd.isna(frame.iloc[173]["last_week_local"]))
        self.assertNotIn(frame.index[173], eligible(frame).index)
        self.assertIn(frame.index[174], eligible(frame).index)

    def test_dst_uses_elapsed_lags_and_same_local_hour_last_week(self):
        for target, separation in [("2012-03-12 08:00", 167), ("2012-11-05 08:00", 169)]:
            with self.subTest(target=target):
                end = pd.Timestamp(target, tz=ZONE)
                times = pd.date_range(end=end, periods=240, freq="h")
                frame = make_examples(pd.Series(np.arange(240), index=times))
                self.assertEqual(frame.loc[end, "last_week_local"], 239 - separation)
                self.assertEqual(frame.loc[end, "lag_24h"], 215)
                self.assertEqual(frame.loc[end, "lag_1h"], 238)

    def test_ambiguous_fall_hour_is_never_assigned_to_either_instant(self):
        counts, audit = hourly_grid(fixture("2012-11-03", 240))
        frame = make_examples(counts)
        self.assertEqual(audit["unresolvable_local_rows"], 1)
        self.assertTrue(counts.loc["2012-11-04"].iloc[1:3].isna().all())
        self.assertTrue(pd.isna(frame.loc["2012-11-11 01:00", "last_week_local"]))

    def test_rush_uses_target_start_and_observed_federal_holidays(self):
        counts, _ = hourly_grid(fixture("2012-01-01", 100))
        frame = make_examples(counts)
        self.assertFalse(frame.loc["2012-01-02 08:00", "rush"])  # New Year's observed
        for hour in range(24):
            self.assertEqual(frame.loc[f"2012-01-03 {hour:02}:00", "rush"],
                             hour in {7, 8, 9, 16, 17, 18})


class LeakageTests(unittest.TestCase):
    def test_forbidden_source_fields_cannot_affect_examples(self):
        raw = fixture("2012-02-01", 280)
        expected = make_examples(hourly_grid(raw)[0])
        for column in ("casual", "registered", "weathersit", "temp", "atemp", "hum", "windspeed"):
            raw[column] = raw["cnt"] * 100
        assert_frame_equal(expected, make_examples(hourly_grid(raw)[0]))

    def test_prediction_time_features_survive_target_and_future_intervention(self):
        counts, _ = hourly_grid(fixture("2012-02-01", 280))
        changed = counts.copy()
        changed.iloc[220:] += 10000
        features = make_examples(counts).drop(columns="actual")
        perturbed = make_examples(changed).drop(columns="actual")
        assert_frame_equal(features.iloc[:221], perturbed.iloc[:221])
        self.assertEqual(perturbed.iloc[221]["lag_1h"], changed.iloc[220])
        row = features.iloc[220]
        self.assertEqual(list(row[HISTORY]), list(counts.iloc[[219, 218, 196, 52]]))

    def test_estimator_inputs_exclude_held_out_labels(self):
        counts, _ = hourly_grid(fixture("2012-09-12", 600))
        frame = eligible(make_examples(counts))
        train, test = frame.loc[frame.index < TEST_START], frame.loc[frame.index >= TEST_START]
        altered = test.assign(actual=-99999, casual=-1000, registered=-2000, temp=9999)
        for candidate in (Candidate("weekly"), Candidate("ridge", 1), Candidate("boosted_trees", 15)):
            with self.subTest(candidate=candidate), threadpool_limits(limits=1):
                np.testing.assert_array_equal(fit_predict(candidate, train, test),
                                              fit_predict(candidate, train, altered))


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        index = pd.date_range("2011-12-30", "2012-10-02", freq="D", tz=ZONE)
        self.frame = pd.DataFrame({"actual": np.arange(len(index))}, index=index)
        self.dev = self.frame.loc[index < TEST_START]

    def test_expanding_windows_have_disjoint_targets_and_exclude_test(self):
        folds = list(chronological_folds(self.dev))
        self.assertEqual([start for start, _, _ in folds], list(VALIDATION_STARTS))
        previous = self.dev.iloc[:0]
        for start, train, validation in folds:
            self.assertTrue(previous.index.isin(train.index).all())
            self.assertLess(train.index.max(), validation.index.min())
            self.assertEqual(validation.index.min(), start)
            self.assertLess(validation.index.max(), TEST_START)
            previous = pd.concat([train, validation])
        validated = pd.concat([block for _, _, block in folds])
        self.assertTrue(validated.index.equals(self.dev.loc[self.dev.index >= VALIDATION_STARTS[0]].index))
        with self.assertRaisesRegex(ValueError, "pre-test"):
            list(chronological_folds(self.frame))

    def test_selection_weights_hours_and_can_choose_the_baseline(self):
        # One Q1 hour vs many Q2/Q3 hours. An unweighted mean would select ridge.
        dev = self.dev.loc[(self.dev.index <= VALIDATION_STARTS[0]) | (self.dev.index >= VALIDATION_STARTS[1])]

        def forecast(candidate, train, block):
            self.assertLess(train.index.max(), block.index.min())
            error = 100 if block.index.min() == VALIDATION_STARTS[0] else 0
            if candidate.method != "weekly":
                error = 10
            return block["actual"] + error

        with patch("bike_forecast.evaluation.fit_predict", side_effect=forecast):
            cv, pooled, selected, winner = select_models(dev)
        self.assertEqual(winner.label, "weekly")
        self.assertAlmostEqual(pooled["weekly"], 100 / (len(dev) - 2))
        self.assertEqual(len(cv), 3 * len(CANDIDATES))
        self.assertEqual(len(selected), 3)

    def test_scores_share_targets_and_report_segment_sizes(self):
        test = self.frame.loc[self.frame.index >= TEST_START].assign(rush=[True, False])
        test["last_week_local"] = test["actual"] + [2, -4]
        predictions, scores = evaluate_test(self.dev, test, {"weekly": Candidate("weekly")})
        self.assertTrue(predictions.index.equals(test.index))
        self.assertEqual(list(scores["eligible_hours"]), [2, 1, 1])
        self.assertEqual(list(scores["mae"]), [3, 2, 4])
        self.assertTrue((test.index - predictions["last_completed_hour_start"] == pd.Timedelta(hours=1)).all())


if __name__ == "__main__":
    unittest.main()

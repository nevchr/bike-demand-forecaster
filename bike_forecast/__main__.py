"""Run from the repository root with python -m bike_forecast."""

import argparse
import json
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from .data import SHA256, eligible, load_counts, make_examples
from .evaluation import TEST_START, VALIDATION_STARTS, evaluate_test, select_models
from .reporting import predicted_vs_actual


def coverage_table(examples):
    records = []
    starts = (examples.index[0], *VALIDATION_STARTS, TEST_START)
    ends = (*starts[1:], examples.index[-1] + pd.Timedelta(hours=1))
    for name, start, end in zip(("initial_training", "2012_Q1", "2012_Q2", "2012_Q3", "test"),
                                starts, ends, strict=True):
        block = examples.loc[(examples.index >= start) & (examples.index < end)]
        observed = int(block["actual"].notna().sum())
        usable = len(eligible(block))
        records.append({
            "block": name, "start_inclusive": start.isoformat(), "end_exclusive": end.isoformat(),
            "elapsed_hours": len(block), "unknown_target": len(block) - observed,
            "observed_target_missing_history": observed - usable, "eligible_hours": usable,
        })
    return pd.DataFrame(records)


def run(output):
    counts, audit = load_counts()
    development = eligible(make_examples(counts.loc[counts.index < TEST_START]))
    with threadpool_limits(limits=1):
        validation, pooled, selected, winner = select_models(development)
        # Generate rolling test features only after the choice is fixed. Past realized
        # test counts can be inputs for later forecasts, but never training labels.
        examples = make_examples(counts)
        test = eligible(examples.loc[examples.index >= TEST_START])
        predictions, metrics = evaluate_test(development, test, selected)

    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "source_zip_sha256": SHA256, "data": audit,
        "pooled_validation_mae": pooled,
        "selected_by_family": {method: candidate.label for method, candidate in selected.items()},
        "validation_winner": winner.label, "final_training_hours": len(development),
    }
    (output / "selection.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    validation.to_csv(output / "validation.csv", index=False)
    coverage_table(examples).to_csv(output / "coverage.csv", index=False)
    predictions.to_csv(output / "test_predictions.csv", index_label="target_start")
    metrics.to_csv(output / "test_metrics.csv", index=False)
    predicted_vs_actual(predictions, metrics, output / "predicted_vs_actual.png")
    print(f"Selected on validation: {winner.label} (pooled MAE {pooled[winner.label]:.2f})")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    print(f"Results saved to {output.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backtest hourly Capital Bikeshare demand")
    parser.add_argument("--output", type=Path, default=Path("results"), help="result directory")
    run(parser.parse_args().output)

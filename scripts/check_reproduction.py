"""Compare a fresh training run and retain complete numerical diagnostics."""

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROBABILITY_TOLERANCE = (
    2e-4  # 0.02 percentage points; see RUNBOOK cross-platform evidence.
)
METRIC_TOLERANCE = 2e-6


def read(folder, name):
    return json.loads((folder / name).read_text(encoding="utf-8"))


def compare(original, candidate):
    failures = []
    failure_count = 0

    def fail(message):
        nonlocal failure_count
        failure_count += 1
        if len(failures) < 20:
            failures.append(message)

    left, right = read(original, "model.json"), read(candidate, "model.json")
    for key in [
        "features",
        "classes",
        "source_sha256",
        "split_sha256",
        "training_records",
        "calibration_records",
        "C",
    ]:
        if left[key] != right[key]:
            fail(f"Model identity changed: {key}")
    for key in ["means", "scales", "minimum", "maximum"]:
        a, b = np.asarray(left[key]), np.asarray(right[key])
        if (
            a.shape != b.shape
            or not np.isfinite(b).all()
            or not np.allclose(a, b, rtol=1e-12, atol=1e-9)
        ):
            fail(f"Training preprocessing changed: {key}")
    temperature_delta = abs(left["temperature"] - right["temperature"])
    if not math.isfinite(temperature_delta) or temperature_delta > 1e-5:
        fail("Temperature difference exceeds 1e-5")
    a = [
        json.loads(line)
        for line in (original / "records.jsonl").read_text().splitlines()
    ]
    b = [
        json.loads(line)
        for line in (candidate / "records.jsonl").read_text().splitlines()
    ]
    if len(a) != len(b):
        fail(f"Record count changed: {len(a)} to {len(b)}")
    identity_changes = 0
    prediction_changes = 0
    summaries = {}
    for old, new in zip(a, b):
        row = old["source_record"]
        for key in [
            "source_record",
            "group",
            "source_records",
            "split",
            "truth",
            "x",
            "prediction",
        ]:
            if old[key] != new[key]:
                identity_changes += 1
                prediction_changes += key == "prediction"
                fail(f"Record {row} changed: {key}")
        for key in ["raw_probabilities", "probabilities"] + (
            ["forest_probabilities"] if old["split"] == "test" else []
        ):
            summary = summaries.setdefault(
                key,
                {
                    "rows": 0,
                    "maximum_absolute_difference": 0.0,
                    "worst_source_record": None,
                    "worst_split": None,
                    "rows_above_tolerance": 0,
                    "rows_above_previous_1e_5_tolerance": 0,
                },
            )
            summary["rows"] += 1
            values = np.asarray(new[key], dtype=float)
            previous = np.asarray(old[key], dtype=float)
            if values.shape != previous.shape or not np.isfinite(values).all():
                fail(f"Record {row} has malformed {key}")
                continue
            error = float(np.max(np.abs(values - previous)))
            if error > summary["maximum_absolute_difference"]:
                summary.update(
                    maximum_absolute_difference=error,
                    worst_source_record=row,
                    worst_split=old["split"],
                )
            summary["rows_above_previous_1e_5_tolerance"] += error > 1e-5
            if error > PROBABILITY_TOLERANCE:
                summary["rows_above_tolerance"] += 1
                fail(f"Record {row} {key} differs by {error:.12g}")
    old, new = read(original, "study.json"), read(candidate, "study.json")
    metric_deltas = {}
    if set(old["test_metrics"]) != set(new["test_metrics"]):
        fail("Comparator inventory changed")
    for model, metrics in old["test_metrics"].items():
        if model not in new["test_metrics"]:
            continue
        current = new["test_metrics"][model]
        if metrics["rows"] != current["rows"]:
            fail(f"Evaluation count changed: {model}")
        metric_deltas[model] = {}
        for key in ["accuracy", "macro_f1", "log_loss", "brier", "ece"]:
            delta = abs(metrics[key] - current[key])
            metric_deltas[model][key] = delta if math.isfinite(delta) else None
            if not math.isfinite(delta) or delta > METRIC_TOLERANCE:
                fail(f"Evaluation metric changed beyond tolerance: {model}/{key}")
    return {
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "passed": failure_count == 0,
        "records": len(a),
        "candidate_records": len(b),
        "identity_field_changes": identity_changes,
        "prediction_changes": prediction_changes,
        "failure_count": failure_count,
        "first_failures": failures,
        "probability_max_absolute_difference": max(
            (s["maximum_absolute_difference"] for s in summaries.values()), default=0.0
        ),
        "probability_tolerance": PROBABILITY_TOLERANCE,
        "probabilities": summaries,
        "temperature_absolute_difference": temperature_delta
        if math.isfinite(temperature_delta)
        else None,
        "metric_tolerance": METRIC_TOLERANCE,
        "metric_absolute_differences": metric_deltas,
        "baseline_environment": old.get("environment"),
        "candidate_environment": new.get("environment"),
        "baseline_manifest_sha256": hashlib.sha256(
            (original / "manifest.json").read_bytes()
        ).hexdigest(),
        "candidate_manifest_sha256": hashlib.sha256(
            (candidate / "manifest.json").read_bytes()
        ).hexdigest(),
        "scope": "Fresh training comparison; source, split, labels and every predicted class must match exactly. Numeric tolerances cover observed cross-platform BLAS/L-BFGS variation, not changed data or methods. Independent artifact reconciliation is a separate required check. All rows are examined even after a discrepancy; first 20 failure descriptions retained.",
    }


def main(candidate):
    report = compare(ROOT / "artifacts", candidate)
    (candidate / "reproduction.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    main(parser.parse_args().candidate)

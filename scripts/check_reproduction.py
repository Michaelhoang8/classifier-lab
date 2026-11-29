"""Compare an actually retrained study with retained artifacts semantically."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main(candidate):
    original = ROOT / "artifacts"
    left = json.loads((original / "model.json").read_text())
    right = json.loads((candidate / "model.json").read_text())
    for key in [
        "features",
        "classes",
        "source_sha256",
        "split_sha256",
        "training_records",
        "calibration_records",
        "C",
    ]:
        assert left[key] == right[key], key
    for key in ["means", "scales", "minimum", "maximum"]:
        np.testing.assert_allclose(left[key], right[key], rtol=1e-12, atol=1e-9)
    assert abs(left["temperature"] - right["temperature"]) <= 1e-5
    a = [
        json.loads(line)
        for line in (original / "records.jsonl").read_text().splitlines()
    ]
    b = [
        json.loads(line)
        for line in (candidate / "records.jsonl").read_text().splitlines()
    ]
    assert len(a) == len(b)
    maximum = 0.0
    for old, new in zip(a, b):
        for key in [
            "source_record",
            "group",
            "source_records",
            "split",
            "truth",
            "x",
            "prediction",
        ]:
            assert old[key] == new[key], (old["source_record"], key)
        for key in ["raw_probabilities", "probabilities"] + (
            ["forest_probabilities"] if old["split"] == "test" else []
        ):
            error = float(np.max(np.abs(np.array(old[key]) - np.array(new[key]))))
            maximum = max(maximum, error)
            assert error <= 1e-5, (old["source_record"], key, error)
    old = json.loads((original / "study.json").read_text())
    new = json.loads((candidate / "study.json").read_text())
    for model, metrics in old["test_metrics"].items():
        for key in ["accuracy", "macro_f1", "log_loss", "brier", "ece"]:
            assert abs(metrics[key] - new["test_metrics"][model][key]) <= 2e-6, (
                model,
                key,
            )
    report = {
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "passed": True,
        "records": len(a),
        "probability_max_absolute_difference": maximum,
        "probability_tolerance": 1e-5,
        "metric_tolerance": 2e-6,
        "scope": "Actual fresh-process training; source/splits/labels/predicted classes exact. Floating BLAS/optimizer differences allowed within stated tolerances; artifact timestamps/timings are not byte-reproducible.",
    }
    (candidate / "reproduction.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    main(parser.parse_args().candidate)

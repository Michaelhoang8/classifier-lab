"""Train/re-evaluate the fixed UCI study. Never serves arbitrary model binaries."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[name] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from study.data import read_source, prepare, FEATURES, CLASSES, SPLITS, sha
from study.evaluation import evaluate
from study.inference import predict, validate_model


def write(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def train(output):
    started = time.monotonic()
    rows, audit = prepare(read_source())
    if len(rows) != 13543 or audit["source_rows"] != 13611:
        raise ValueError("Qualified source counts changed.")
    x = np.array([r["x"] for r in rows], dtype=np.float64)
    y = np.array([CLASSES.index(r["truth"]) for r in rows], dtype=np.int64)
    indices = {
        split: np.array([i for i, r in enumerate(rows) if r["split"] == split])
        for split in SPLITS
    }
    fit, tune, cal, test = [indices[s] for s in SPLITS]
    scaler = StandardScaler().fit(x[fit])
    z = scaler.transform(x)
    candidates = []
    trained = []
    for regularization in [0.1, 1.0, 10.0]:
        estimator = LogisticRegression(
            C=regularization, solver="lbfgs", max_iter=3000, tol=1e-9, random_state=1729
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            estimator.fit(z[fit], y[fit])
        metrics = evaluate(y[tune].tolist(), estimator.predict_proba(z[tune]).tolist())
        candidates.append(
            {
                "C": regularization,
                "tuning_log_loss": metrics["log_loss"],
                "tuning_macro_f1": metrics["macro_f1"],
                "iterations": int(estimator.n_iter_[0]),
            }
        )
        trained.append(estimator)
    winner = min(
        range(len(candidates)),
        key=lambda i: (candidates[i]["tuning_log_loss"], candidates[i]["C"]),
    )
    estimator = trained[winner]
    logits = estimator.decision_function(z)

    def objective(log_temperature):
        values = logits[cal] / math.exp(log_temperature)
        return float(
            np.mean(logsumexp(values, axis=1) - values[np.arange(len(cal)), y[cal]])
        )

    optimization = minimize_scalar(
        objective,
        bounds=(math.log(0.25), math.log(4)),
        method="bounded",
        options={"xatol": 1e-10},
    )
    if not optimization.success:
        raise RuntimeError("Temperature optimization failed.")
    temperature = math.exp(float(optimization.x))
    raw = softmax(logits, axis=1)
    calibrated = softmax(logits / temperature, axis=1)
    # Interpretable logistic regression is the prespecified primary family.
    # Forest is an independently measured comparator, not retrospectively hidden.
    forest = RandomForestClassifier(
        n_estimators=200,
        max_depth=18,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=1729,
        n_jobs=1,
    )
    forest.fit(x[fit], y[fit])
    forest_prob = forest.predict_proba(x[test])
    priors = np.bincount(y[fit], minlength=7) / len(fit)
    model = {
        "format": "classifier-lab/multiclass-v2",
        "features": FEATURES,
        "classes": CLASSES,
        "source_sha256": sha(ROOT / "dataset/raw/Dry_Bean_Dataset.arff"),
        "split_sha256": audit["split_sha256"],
        "means": scaler.mean_.tolist(),
        "scales": scaler.scale_.tolist(),
        "minimum": x[fit].min(axis=0).tolist(),
        "maximum": x[fit].max(axis=0).tolist(),
        "weights": estimator.coef_.tolist(),
        "intercepts": estimator.intercept_.tolist(),
        "C": candidates[winner]["C"],
        "temperature": temperature,
        "training_records": [rows[i]["source_record"] for i in fit],
        "calibration_records": [rows[i]["source_record"] for i in cal],
    }
    validate_model(model)
    runtime_error = 0
    for i in test:
        result = predict(model, rows[i]["x"])
        runtime_error = max(
            runtime_error,
            max(abs(a - b) for a, b in zip(result["probabilities"], calibrated[i])),
        )
    if runtime_error > 1e-12:
        raise RuntimeError("Declarative inference differs from trained estimator.")
    evaluated = {
        "training_prior": evaluate(
            y[test].tolist(), np.tile(priors, (len(test), 1)).tolist()
        ),
        "logistic_raw": evaluate(y[test].tolist(), raw[test].tolist()),
        "logistic_calibrated": evaluate(y[test].tolist(), calibrated[test].tolist()),
        "random_forest": evaluate(y[test].tolist(), forest_prob.tolist()),
    }
    cohorts = []
    for feature in ["Area", "AspectRation", "Solidity"]:
        j = FEATURES.index(feature)
        edges = np.quantile(x[fit, j], [0.25, 0.5, 0.75])
        for bucket in range(4):
            ids = [
                i
                for i in test
                if int(np.searchsorted(edges, x[i, j], side="right")) == bucket
            ]
            metrics = evaluate(y[ids].tolist(), calibrated[ids].tolist())
            cohorts.append(
                {
                    "feature": feature,
                    "quartile": bucket + 1,
                    "train_edges": edges.tolist(),
                    "count": len(ids),
                    "accuracy": metrics["accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "log_loss": metrics["log_loss"],
                }
            )
    rng = np.random.default_rng(1729)
    draws = []
    truth = y[test]
    probs = calibrated[test]
    # Stratified bootstrap holds observed class composition fixed.
    class_ids = [np.flatnonzero(truth == label) for label in range(7)]
    for _ in range(300):
        chosen = np.concatenate(
            [rng.choice(ids, size=len(ids), replace=True) for ids in class_ids]
        )
        actual = truth[chosen]
        pred = np.argmax(probs[chosen], axis=1)
        matrix = np.bincount(actual * 7 + pred, minlength=49).reshape(7, 7)
        f1 = np.divide(
            2 * np.diag(matrix),
            matrix.sum(axis=0) + matrix.sum(axis=1),
            out=np.zeros(7),
            where=(matrix.sum(axis=0) + matrix.sum(axis=1)) != 0,
        )
        draws.append([float(np.mean(actual == pred)), float(np.mean(f1))])
    uncertainty = {
        "method": "300 deterministic stratified bootstrap resamples of held-out rows;95%percentile interval conditional on this corpus/class composition, not production generalization.",
        "accuracy": np.quantile(np.array(draws)[:, 0], [0.025, 0.975]).tolist(),
        "macro_f1": np.quantile(np.array(draws)[:, 1], [0.025, 0.975]).tolist(),
    }
    output.mkdir(parents=True, exist_ok=True)
    write(output / "model.json", model)
    with (output / "records.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for i, row in enumerate(rows):
            record = {
                **row,
                "probabilities": calibrated[i].tolist(),
                "raw_probabilities": raw[i].tolist(),
                "prediction": CLASSES[int(np.argmax(calibrated[i]))],
                "confidence": float(np.max(calibrated[i])),
            }
            if row["split"] == "test":
                pos = int(np.searchsorted(test, i))
                record["forest_probabilities"] = forest_prob[pos].tolist()
            stream.write(
                json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n"
            )
    report = {
        "format": "classifier-lab/study-v2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": audit,
        "features": FEATURES,
        "classes": CLASSES,
        "primary_family": "Prespecified standardized multinomial logistic regression for exact logit decomposition.",
        "selection": {
            "rule": "Minimum tuning-set log loss among C0.1/1/10; then fit scalar temperature on separate calibration split. No refit on tuning/calibration/test.",
            "candidates": candidates,
            "selected_C": model["C"],
        },
        "calibration": {
            "temperature": temperature,
            "bounds": [0.25, 4],
            "raw_calibration_loss": objective(0),
            "fitted_calibration_loss": objective(float(optimization.x)),
        },
        "test_metrics": evaluated,
        "cohorts": cohorts,
        "uncertainty": uncertainty,
        "training_priors": priors.tolist(),
        "feature_quartiles": np.quantile(
            x[fit], [0, 0.25, 0.5, 0.75, 1], axis=0
        ).T.tolist(),
        "runtime_probability_max_absolute_error": runtime_error,
        "limitations": [
            "No farm/batch/camera IDs are provided, so grouping addresses exact duplicates only; unseen acquisition-domain performance is unknown.",
            "Morphology features are correlated; linear contributions are not causal explanations.",
            "No photos are supplied; specimen ellipses are measurement schematics.",
            "No production deployment, monitoring or survey-weighting claims.",
        ],
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "dependencies": {
                name: importlib.metadata.version(name)
                for name in [
                    "numpy",
                    "scipy",
                    "scikit-learn",
                    "joblib",
                    "threadpoolctl",
                ]
            },
            "threads": 1,
        },
        "elapsed_seconds": time.monotonic() - started,
    }
    write(output / "study.json", report)
    write(
        output / "manifest.json",
        {
            "format": "classifier-lab/artifact-manifest-v2",
            "files": {
                name: sha(output / name)
                for name in ["model.json", "records.jsonl", "study.json"]
            },
            "source_sha256": model["source_sha256"],
            "split_sha256": audit["split_sha256"],
            "training_source_hashes": {
                name: sha(ROOT / name)
                for name in [
                    "scripts/train.py",
                    "study/data.py",
                    "study/evaluation.py",
                    "study/inference.py",
                    "requirements-training.txt",
                ]
            },
        },
    )
    print(
        json.dumps(
            {
                "counts": {s: len(indices[s]) for s in SPLITS},
                "C": model["C"],
                "temperature": temperature,
                "test": {
                    name: {
                        key: m[key]
                        for key in ["accuracy", "macro_f1", "log_loss", "brier", "ece"]
                    }
                    for name, m in evaluated.items()
                },
                "elapsed": report["elapsed_seconds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        train(args.output)

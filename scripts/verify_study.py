"""Independent SciPy/NumPy/sklearn reconciliation; imports no project helpers."""

from __future__ import annotations
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from scipy.io import arff
from scipy.special import softmax
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]


def verify(folder, report_path):
    provenance = json.loads((ROOT / "dataset/provenance.json").read_text())
    for name, metadata in provenance["files"].items():
        data = (ROOT / name).read_bytes()
        assert (
            len(data) == metadata["bytes"]
            and hashlib.sha256(data).hexdigest() == metadata["sha256"]
        ), name
    model = json.loads((folder / "model.json").read_text())
    study = json.loads((folder / "study.json").read_text())
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest.get("format") == "classifier-lab/artifact-manifest-v2"
    assert set(manifest.get("files", {})) == {
        "model.json",
        "records.jsonl",
        "study.json",
    }
    assert set(manifest.get("training_source_hashes", {})) == {
        "scripts/train.py",
        "study/data.py",
        "study/evaluation.py",
        "study/inference.py",
        "requirements-training.txt",
    }
    for name, digest in manifest["files"].items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest, name
    for name, digest in manifest["training_source_hashes"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    source_digest = hashlib.sha256(
        (ROOT / "dataset/raw/Dry_Bean_Dataset.arff").read_bytes()
    ).hexdigest()
    assert source_digest == model["source_sha256"] == manifest["source_sha256"]
    assert model["format"] == "classifier-lab/multiclass-v2"
    assert study["format"] == "classifier-lab/study-v2"
    source, metadata = arff.loadarff(ROOT / "dataset/raw/Dry_Bean_Dataset.arff")
    names = metadata.names()[:-1]
    assert names == model["features"] == study["features"]
    x = np.column_stack([source[name] for name in names])
    labels = np.array([value.decode("ascii") for value in source["Class"]])
    assert sorted(set(labels)) == model["classes"] == study["classes"]
    unique, first, inverse = np.unique(
        x, axis=0, return_index=True, return_inverse=True
    )
    assert len(x) == 13611 and len(unique) == 13543
    for group in range(len(unique)):
        assert len(set(labels[inverse == group])) == 1
    records = [
        json.loads(line) for line in (folder / "records.jsonl").read_text().splitlines()
    ]
    assert len(records) == 13543
    assert sorted(r["source_record"] for r in records) == sorted((first + 1).tolist())
    membership = {}
    for label in sorted(set(labels)):
        items = []
        for index in first[labels[first] == label]:
            key = hashlib.sha256(
                "|".join(float(v).hex() for v in x[index]).encode()
            ).hexdigest()
            order = hashlib.sha256(
                ("classifier-lab/uci602/v2/1729/" + key).encode()
            ).hexdigest()
            items.append((order, int(index) + 1, key))
        items.sort()
        cut = [
            int(len(items) * 0.6),
            int(len(items) * 0.75),
            int(len(items) * 0.85),
            len(items),
        ]
        start = 0
        for split, end in zip(["train", "tuning", "calibration", "test"], cut):
            for _, record, key in items[start:end]:
                membership[record] = (split, key)
            start = end
    for row in records:
        source_index = row["source_record"] - 1
        assert row["x"] == x[source_index].tolist()
        assert row["truth"] == labels[source_index]
        assert (row["split"], row["group"]) == membership[row["source_record"]]
        expected_members = (
            np.flatnonzero(inverse == inverse[source_index]) + 1
        ).tolist()
        assert row["source_records"] == expected_members
    split_digest = hashlib.sha256(
        "\n".join(
            f"{group}:{split}"
            for split, group in sorted(membership.values(), key=lambda pair: pair[1])
        ).encode()
    ).hexdigest()
    assert (
        split_digest
        == model["split_sha256"]
        == manifest["split_sha256"]
        == study["source"]["split_sha256"]
    )
    assert study["source"]["source_rows"] == len(x)
    assert study["source"]["unique_feature_groups"] == len(unique)
    assert study["source"]["duplicate_rows_excluded"] == len(x) - len(unique)
    expected_counts = {
        split: {
            label: sum(r["split"] == split and r["truth"] == label for r in records)
            for label in sorted(set(labels))
        }
        for split in ["train", "tuning", "calibration", "test"]
    }
    assert study["source"]["split_counts"] == expected_counts
    training = np.array(
        [r["source_record"] - 1 for r in records if r["split"] == "train"]
    )
    calibration = [r["source_record"] for r in records if r["split"] == "calibration"]
    assert sorted(model["training_records"]) == sorted((training + 1).tolist())
    assert sorted(model["calibration_records"]) == sorted(calibration)
    means = x[training].mean(axis=0)
    scales = x[training].std(axis=0)
    np.testing.assert_allclose(model["means"], means, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(model["scales"], scales, rtol=1e-12, atol=1e-10)
    np.testing.assert_array_equal(model["minimum"], x[training].min(axis=0))
    np.testing.assert_array_equal(model["maximum"], x[training].max(axis=0))
    matrix = np.array([r["x"] for r in records])
    logits = (
        (matrix - np.array(model["means"])) / np.array(model["scales"])
    ) @ np.array(model["weights"]).T + np.array(model["intercepts"])
    expected_raw = softmax(logits, axis=1)
    expected_probability = softmax(logits / model["temperature"], axis=1)
    actual_probability = np.array([r["probabilities"] for r in records])
    np.testing.assert_allclose(
        actual_probability, expected_probability, atol=2e-13, rtol=1e-10
    )
    np.testing.assert_allclose(
        [r["raw_probabilities"] for r in records], expected_raw, atol=2e-13, rtol=1e-10
    )
    classes = model["classes"]
    assert [r["prediction"] for r in records] == [
        classes[i] for i in np.argmax(expected_probability, axis=1)
    ]
    np.testing.assert_allclose(
        [r["confidence"] for r in records],
        np.max(expected_probability, axis=1),
        atol=2e-13,
        rtol=1e-10,
    )
    test = [r for r in records if r["split"] == "test"]
    truth = np.array([classes.index(r["truth"]) for r in test])
    priors = np.array(
        [
            np.count_nonzero(labels[training] == label) / len(training)
            for label in classes
        ]
    )
    models = {
        "training_prior": np.tile(priors, (len(test), 1)),
        "logistic_raw": np.array([r["raw_probabilities"] for r in test]),
        "logistic_calibrated": np.array([r["probabilities"] for r in test]),
        "random_forest": np.array([r["forest_probabilities"] for r in test]),
    }
    metric_errors = {}
    for name, p in models.items():
        prediction = np.argmax(p, axis=1)
        confidence = np.max(p, axis=1)
        cm = confusion_matrix(truth, prediction, labels=range(7))
        actual = study["test_metrics"][name]
        assert cm.tolist() == actual["confusion"]
        ece = 0.0
        for bucket in range(10):
            selected = np.minimum(9, (confidence * 10).astype(int)) == bucket
            if selected.any():
                ece += (
                    np.count_nonzero(selected)
                    * abs(
                        np.mean(prediction[selected] == truth[selected])
                        - np.mean(confidence[selected])
                    )
                    / len(truth)
                )
        expected = {
            "accuracy": accuracy_score(truth, prediction),
            "macro_f1": f1_score(
                truth, prediction, average="macro", labels=range(7), zero_division=0
            ),
            "log_loss": float(
                -np.mean(np.log(np.maximum(p[np.arange(len(truth)), truth], 1e-15)))
            ),
            "brier": float(np.mean(np.sum((p - np.eye(7)[truth]) ** 2, axis=1))),
            "ece": float(ece),
        }
        metric_errors[name] = {
            key: abs(float(value) - actual[key]) for key, value in expected.items()
        }
        assert max(metric_errors[name].values()) < 1e-12
        for item in actual["risk_coverage"]:
            selected = confidence >= item["threshold"]
            count = int(np.count_nonzero(selected))
            errors = int(np.count_nonzero(prediction[selected] != truth[selected]))
            assert item["retained"] == count and item["errors"] == errors
            assert abs(item["coverage"] - count / len(truth)) < 1e-12
            assert item["risk"] == (errors / count if count else None)
    for cohort in study["cohorts"]:
        j = names.index(cohort["feature"])
        edges = np.quantile(x[training, j], [0.25, 0.5, 0.75])
        np.testing.assert_allclose(cohort["train_edges"], edges)
        positions = [
            i
            for i, row in enumerate(test)
            if int(np.searchsorted(edges, row["x"][j], side="right")) + 1
            == cohort["quartile"]
        ]
        assert len(positions) == cohort["count"]
        p = models["logistic_calibrated"][positions]
        assert (
            abs(
                float(accuracy_score(truth[positions], np.argmax(p, axis=1)))
                - cohort["accuracy"]
            )
            < 1e-12
        )
    report = {
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "passed": True,
        "independence": "SciPy ARFF parser, NumPy numeric grouping/scaler/softmax, sklearn confusion/accuracy/F1. No project module imported.",
        "source_rows": len(x),
        "unique_rows": len(unique),
        "duplicate_rows": len(x) - len(unique),
        "test_rows": len(test),
        "split_memberships_checked": len(records),
        "stored_predictions_and_confidences_checked": len(records),
        "exact_artifact_and_training_source_inventory": True,
        "max_probability_absolute_error": float(
            np.max(np.abs(actual_probability - expected_probability))
        ),
        "metric_absolute_errors": metric_errors,
        "source_sha256": model["source_sha256"],
        "artifact_manifest_sha256": hashlib.sha256(
            (folder / "manifest.json").read_bytes()
        ).hexdigest(),
        "limits": "Independent numerical agreement on this frozen corpus, not production validation or unknown batch leakage exclusion.",
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument(
        "--report", type=Path, default=ROOT / "evidence/independent-reconciliation.json"
    )
    args = parser.parse_args()
    verify(args.artifacts, args.report)

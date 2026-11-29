"""Explicit multiclass metrics; independent verifier uses separate arithmetic."""

import math


def evaluate(labels, probabilities, classes=7):
    if not labels or len(labels) != len(probabilities):
        raise ValueError("Aligned non-empty evaluation rows required.")
    if any(
        len(row) != classes
        or any(not math.isfinite(p) or p < 0 or p > 1 for p in row)
        or abs(sum(row) - 1) > 1e-10
        for row in probabilities
    ):
        raise ValueError("Invalid probability distribution.")
    confusion = [[0] * classes for _ in range(classes)]
    predicted = [
        max(range(classes), key=lambda index: row[index]) for row in probabilities
    ]
    for actual, guess in zip(labels, predicted):
        if (
            isinstance(actual, bool)
            or not isinstance(actual, int)
            or not 0 <= actual < classes
        ):
            raise ValueError("Invalid class index.")
        confusion[actual][guess] += 1
    class_metrics = []
    for i in range(classes):
        support = sum(confusion[i])
        guessed = sum(row[i] for row in confusion)
        correct = confusion[i][i]
        class_metrics.append(
            {
                "support": support,
                "precision": correct / guessed if guessed else None,
                "recall": correct / support if support else None,
                "f1": 2 * correct / (support + guessed) if support + guessed else 0,
            }
        )
    confidence = [max(row) for row in probabilities]
    bins = []
    for index in range(10):
        ids = [i for i, c in enumerate(confidence) if min(9, int(c * 10)) == index]
        bins.append(
            {
                "lower": index / 10,
                "upper": (index + 1) / 10,
                "count": len(ids),
                "confidence": (
                    sum(confidence[i] for i in ids) / len(ids) if ids else None
                ),
                "accuracy": (
                    sum(labels[i] == predicted[i] for i in ids) / len(ids)
                    if ids
                    else None
                ),
            }
        )
    risk = []
    for threshold in [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]:
        ids = [i for i, c in enumerate(confidence) if c >= threshold]
        errors = sum(labels[i] != predicted[i] for i in ids)
        risk.append(
            {
                "threshold": threshold,
                "retained": len(ids),
                "coverage": len(ids) / len(labels),
                "errors": errors,
                "risk": errors / len(ids) if ids else None,
            }
        )
    return {
        "rows": len(labels),
        "accuracy": sum(a == b for a, b in zip(labels, predicted)) / len(labels),
        "macro_f1": sum(c["f1"] for c in class_metrics) / classes,
        "log_loss": -sum(
            math.log(max(row[label], 1e-15))
            for row, label in zip(probabilities, labels)
        )
        / len(labels),
        "brier": sum(
            sum((p - int(j == label)) ** 2 for j, p in enumerate(row))
            for row, label in zip(probabilities, labels)
        )
        / len(labels),
        "ece": sum(
            b["count"] * abs(b["accuracy"] - b["confidence"])
            for b in bins
            if b["count"]
        )
        / len(labels),
        "confusion": confusion,
        "per_class": class_metrics,
        "reliability_bins": bins,
        "risk_coverage": risk,
    }

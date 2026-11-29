"""Dependency-free inference from a declarative, non-executable JSON model."""

from __future__ import annotations

import math
import sys

from .data import FEATURES, CLASSES


def finite_number(value):
    # Bound integers before conversion: math.isfinite(10**1000) overflows.
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and -sys.float_info.max <= value <= sys.float_info.max
        and math.isfinite(value)
    )


def softmax(logits):
    peak = max(logits)
    values = [math.exp(value - peak) for value in logits]
    total = sum(values)
    return [value / total for value in values]


def validate_vector(values):
    if not isinstance(values, list) or len(values) != len(FEATURES):
        raise ValueError(
            "Exactly 16 feature values in the published order are required."
        )
    if any(
        isinstance(v, bool)
        or not isinstance(v, (int, float))
        or v <= 0
        or v > 1e8
        or not math.isfinite(v)
        for v in values
    ):
        raise ValueError(
            "Measurements must be positive finite numbers no greater than 100 million."
        )
    return values


def validate_model(model):
    if (
        not isinstance(model, dict)
        or model.get("format") != "classifier-lab/multiclass-v2"
    ):
        raise ValueError("Unsupported model format.")
    if model.get("features") != FEATURES or model.get("classes") != CLASSES:
        raise ValueError("Model feature/class order mismatch.")
    for name in ["means", "scales", "minimum", "maximum"]:
        vector = model.get(name)
        if (
            not isinstance(vector, list)
            or len(vector) != 16
            or any(not finite_number(v) for v in vector)
        ):
            raise ValueError("Invalid model preprocessing vector.")
    if any(value <= 0 for value in model["scales"]):
        raise ValueError("Invalid feature scale.")
    weights = model.get("weights")
    bias = model.get("intercepts")
    if (
        not isinstance(weights, list)
        or len(weights) != 7
        or not isinstance(bias, list)
        or len(bias) != 7
    ):
        raise ValueError("Invalid class coefficient shape.")
    for row in weights + [bias]:
        if (
            not isinstance(row, list)
            or len(row) != (7 if row is bias else 16)
            or any(not finite_number(v) for v in row)
        ):
            raise ValueError("Invalid model coefficient values.")
    temperature = model.get("temperature")
    if not finite_number(temperature) or not 0.25 <= temperature <= 4:
        raise ValueError("Invalid probability temperature.")
    return model


def predict(model, values, explain=False):
    validate_vector(values)
    normalized = [
        (value - mean) / scale
        for value, mean, scale in zip(values, model["means"], model["scales"])
    ]
    logits = [
        bias + math.fsum(w * x for w, x in zip(weights, normalized))
        for bias, weights in zip(model["intercepts"], model["weights"])
    ]
    raw = softmax(logits)
    probabilities = softmax([value / model["temperature"] for value in logits])
    ordered = sorted(range(7), key=lambda index: (-probabilities[index], index))
    result = {
        "prediction": CLASSES[ordered[0]],
        "probabilities": probabilities,
        "raw_probabilities": raw,
        "confidence": probabilities[ordered[0]],
        "outside_train_range": [
            FEATURES[i]
            for i, value in enumerate(values)
            if value < model["minimum"][i] or value > model["maximum"][i]
        ],
    }
    if explain:
        winner, runner = ordered[:2]
        intercept = (model["intercepts"][winner] - model["intercepts"][runner]) / model[
            "temperature"
        ]
        contributions = [
            (model["weights"][winner][i] - model["weights"][runner][i])
            * normalized[i]
            / model["temperature"]
            for i in range(16)
        ]
        result["explanation"] = {
            "winner": CLASSES[winner],
            "runner_up": CLASSES[runner],
            "intercept": intercept,
            "contributions": [
                {"feature": feature, "value": value}
                for feature, value in zip(FEATURES, contributions)
            ],
            "logit_margin": (logits[winner] - logits[runner]) / model["temperature"],
            "meaning": "Exact standardized linear logit-margin decomposition, not a causal feature attribution. Correlated morphology features share information.",
        }
    return result

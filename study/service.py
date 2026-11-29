"""Read-only study retrieval and bounded inference for the loopback adapter."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from urllib.parse import parse_qs, urlsplit

from .data import ROOT, FEATURES, CLASSES, SPLITS, sha, read_source, prepare
from .inference import predict, validate_model, finite_number

TRAINING_SOURCES = {
    "scripts/train.py",
    "study/data.py",
    "study/evaluation.py",
    "study/inference.py",
    "requirements-training.txt",
}


class StudyNotFound(LookupError):
    pass


class Study:
    def __init__(self, folder=None):
        folder = folder or ROOT / "artifacts"
        manifest = json.loads((folder / "manifest.json").read_text())
        expected = {"model.json", "records.jsonl", "study.json"}
        if (
            manifest.get("format") != "classifier-lab/artifact-manifest-v2"
            or set(manifest.get("files", {})) != expected
            or set(manifest.get("training_source_hashes", {})) != TRAINING_SOURCES
        ):
            raise ValueError("Unexpected artifact inventory.")
        for name, digest in manifest["files"].items():
            if sha(folder / name) != digest:
                raise ValueError(
                    "Artifact integrity check failed; regenerate the qualified study."
                )
        for name, digest in manifest["training_source_hashes"].items():
            if sha(ROOT / name) != digest:
                raise ValueError(
                    "Training implementation differs from the qualified study."
                )
        self.model = validate_model(json.loads((folder / "model.json").read_text()))
        self.report = json.loads((folder / "study.json").read_text())
        self.records = [
            json.loads(line)
            for line in (folder / "records.jsonl").read_text().splitlines()
        ]
        self.by_id = {r["source_record"]: r for r in self.records}
        self.training = [r for r in self.records if r["split"] == "train"]
        if len(self.by_id) != len(self.records) or len(self.records) != 13543:
            raise ValueError("Artifact record identity mismatch.")
        source_rows, source_audit = prepare(read_source())
        source_digest = sha(ROOT / "dataset/raw/Dry_Bean_Dataset.arff")
        if (
            manifest["source_sha256"] != source_digest
            or self.model["source_sha256"] != source_digest
            or self.model["split_sha256"] != source_audit["split_sha256"]
            or manifest["split_sha256"] != source_audit["split_sha256"]
            or self.report.get("source") != source_audit
            or self.report.get("format") != "classifier-lab/study-v2"
            or self.report.get("features") != FEATURES
            or self.report.get("classes") != CLASSES
        ):
            raise ValueError("Artifact source lineage mismatch.")
        for split, field in [
            ("train", "training_records"),
            ("calibration", "calibration_records"),
        ]:
            expected_ids = [
                r["source_record"] for r in source_rows if r["split"] == split
            ]
            if sorted(self.model.get(field, [])) != expected_ids:
                raise ValueError("Model split membership mismatch.")
        for source in source_rows:
            row = self.by_id.get(source["source_record"])
            if row is None or any(
                row.get(key) != value for key, value in source.items()
            ):
                raise ValueError("Artifact record differs from its source and split.")
            inferred = predict(self.model, row["x"])
            if row.get("prediction") != inferred["prediction"] or not finite_number(
                row.get("confidence")
            ):
                raise ValueError("Stored prediction metadata mismatch.")
            if abs(row["confidence"] - inferred["confidence"]) > 2e-12:
                raise ValueError("Stored prediction confidence mismatch.")
            for key in ["probabilities", "raw_probabilities"]:
                actual = row.get(key)
                if (
                    not isinstance(actual, list)
                    or len(actual) != len(CLASSES)
                    or any(
                        not finite_number(a) or abs(a - b) > 2e-12
                        for a, b in zip(actual, inferred[key])
                    )
                ):
                    raise ValueError(
                        "Stored probabilities differ from model inference."
                    )
        self.manifest = manifest

    def specimen(self, record):
        if record not in self.by_id:
            raise StudyNotFound("Unknown canonical source record.")
        row = self.by_id[record]
        result = {**row, **predict(self.model, row["x"], explain=True)}
        # Euclidean distance in train-standardized coordinates is inspectable,
        # not a learned similarity claim; exclude the same numeric group.
        neighbours = []
        for other in self.training:
            if other["group"] == row["group"]:
                continue
            distance = math.fsum(
                ((a - b) / s) ** 2
                for a, b, s in zip(row["x"], other["x"], self.model["scales"])
            )
            neighbours.append((distance, other["source_record"], other))
        result["neighbours"] = [
            {
                "source_record": other["source_record"],
                "truth": other["truth"],
                "distance": math.sqrt(distance),
            }
            for distance, _, other in sorted(neighbours, key=lambda item: item[:2])[:5]
        ]
        return result

    def query(self, path):
        parts = urlsplit(path)
        params = parse_qs(
            parts.query, keep_blank_values=True, strict_parsing=True, max_num_fields=12
        )
        if any(len(value) != 1 for value in params.values()):
            raise ValueError("Repeated query parameters are not accepted.")
        params = {key: value[0] for key, value in params.items()}
        if parts.path in {"/api/study", "/api/study/export"}:
            if params:
                raise ValueError("No query parameters are accepted.")
            return {
                **self.report,
                "manifest": self.manifest,
                "source_provenance": json.loads(
                    (ROOT / "dataset/provenance.json").read_text()
                ),
            }
        if parts.path == "/api/study/model":
            if params:
                raise ValueError("No query parameters are accepted.")
            return self.model
        if parts.path.startswith("/api/study/specimen/"):
            text = parts.path.removeprefix("/api/study/specimen/")
            if params or not text.isascii() or not text.isdigit() or len(text) > 5:
                raise ValueError("Invalid specimen identifier.")
            return self.specimen(int(text))
        allowed = {"split", "truth", "prediction", "errors", "offset", "limit", "sort"}
        if parts.path == "/api/study/plot":
            allowed = {"split", "x", "y"}
        elif parts.path != "/api/study/records":
            raise StudyNotFound("Unknown study route.")
        if set(params) - allowed:
            raise ValueError("Unknown query parameter.")
        split = params.get("split", "test")
        if split not in SPLITS:
            raise ValueError("Unknown split.")
        rows = [r for r in self.records if r["split"] == split]
        if parts.path == "/api/study/plot":
            x = params.get("x", "Area")
            y = params.get("y", "AspectRation")
            if x not in FEATURES or y not in FEATURES:
                raise ValueError("Unknown feature axis.")
            a, b = FEATURES.index(x), FEATURES.index(y)
            return {
                "split": split,
                "x": x,
                "y": y,
                "points": [
                    [
                        r["source_record"],
                        r["x"][a],
                        r["x"][b],
                        CLASSES.index(r["truth"]),
                        r["truth"] == r["prediction"],
                    ]
                    for r in rows
                ],
            }
        for key in ["truth", "prediction"]:
            if key in params:
                if params[key] not in CLASSES:
                    raise ValueError("Unknown cultivar.")
                rows = [r for r in rows if r[key] == params[key]]
        if params.get("errors", "false") not in ["true", "false"]:
            raise ValueError("Invalid errors filter.")
        if params.get("errors") == "true":
            rows = [r for r in rows if r["truth"] != r["prediction"]]
        if params.get("sort", "confidence") not in ["confidence", "record"]:
            raise ValueError("Invalid sorting field.")
        if params.get("sort", "confidence") == "confidence":
            rows.sort(key=lambda r: (-r["confidence"], r["source_record"]))
        offset = params.get("offset", "0")
        limit = params.get("limit", "30")
        if (
            not offset.isascii()
            or not offset.isdigit()
            or len(offset) > 5
            or not limit.isascii()
            or not limit.isdigit()
            or len(limit) > 3
            or not 1 <= int(limit) <= 100
        ):
            raise ValueError(
                "Offset and limit must be bounded non-negative integers; limit 1–100."
            )
        return {
            "total": len(rows),
            "offset": int(offset),
            "limit": int(limit),
            "items": [
                {
                    key: r[key]
                    for key in [
                        "source_record",
                        "truth",
                        "prediction",
                        "confidence",
                        "split",
                    ]
                }
                for r in rows[int(offset) : int(offset) + int(limit)]
            ],
        }


@lru_cache(maxsize=1)
def current():
    return Study()


def predict_request(data):
    if not isinstance(data, dict) or set(data) != {"features"}:
        raise ValueError("Provide exactly one features array.")
    return predict(current().model, data["features"], explain=True)

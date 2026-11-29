"""Strict source parsing and deterministic duplicate-aware split assignment."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FEATURES = [
    "Area",
    "Perimeter",
    "MajorAxisLength",
    "MinorAxisLength",
    "AspectRation",
    "Eccentricity",
    "ConvexArea",
    "EquivDiameter",
    "Extent",
    "Solidity",
    "roundness",
    "Compactness",
    "ShapeFactor1",
    "ShapeFactor2",
    "ShapeFactor3",
    "ShapeFactor4",
]
CLASSES = ["BARBUNYA", "BOMBAY", "CALI", "DERMASON", "HOROZ", "SEKER", "SIRA"]
SPLITS = ["train", "tuning", "calibration", "test"]
SEED = "classifier-lab/uci602/v2/1729"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(values):
    # Numeric equality, not formatting, defines an exact-feature duplicate.
    return hashlib.sha256("|".join(float(v).hex() for v in values).encode()).hexdigest()


def read_source(path=None, verify=True):
    path = Path(path) if path else ROOT / "dataset/raw/Dry_Bean_Dataset.arff"
    if verify:
        provenance = json.loads((ROOT / "dataset/provenance.json").read_text())
        expected = provenance["files"]["dataset/raw/Dry_Bean_Dataset.arff"]["sha256"]
        if sha(path) != expected:
            raise ValueError("Source digest differs from the qualified UCI archive.")
    attributes, records, in_data = [], [], False
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("%"):
            continue
        if line.lower().startswith("@attribute"):
            attributes.append(line.split()[1])
        elif line.lower() == "@data":
            if attributes != FEATURES + ["Class"]:
                raise ValueError("Source schema or attribute ordering changed.")
            in_data = True
        elif in_data:
            fields = next(csv.reader([line]))
            if len(fields) != 17 or fields[-1] not in CLASSES:
                raise ValueError("Invalid source row shape or label.")
            values = [float(v) for v in fields[:-1]]
            if any(not math.isfinite(v) or v <= 0 for v in values):
                raise ValueError("Source measurements must be positive finite numbers.")
            records.append(
                {
                    "source_record": len(records) + 1,
                    "x": values,
                    "truth": fields[-1],
                    "group": fingerprint(values),
                }
            )
    if not in_data or not records:
        raise ValueError("No source observations.")
    return records


def prepare(records):
    grouped = {}
    for row in records:
        group = row["group"]
        if group in grouped:
            if grouped[group]["truth"] != row["truth"]:
                raise ValueError(
                    "Equal numeric measurements have conflicting source labels."
                )
            grouped[group]["source_records"].append(row["source_record"])
        else:
            grouped[group] = {**row, "source_records": [row["source_record"]]}
    by_class = defaultdict(list)
    for row in grouped.values():
        by_class[row["truth"]].append(row)
    for label in CLASSES:
        rows = sorted(
            by_class[label],
            key=lambda row: hashlib.sha256(
                (SEED + "/" + row["group"]).encode()
            ).hexdigest(),
        )
        if len(rows) < 20:
            raise ValueError(
                "Every cultivar requires at least 20 distinct observations."
            )
        boundaries = [
            int(len(rows) * 0.60),
            int(len(rows) * 0.75),
            int(len(rows) * 0.85),
            len(rows),
        ]
        start = 0
        for split, end in zip(SPLITS, boundaries):
            for row in rows[start:end]:
                row["split"] = split
            start = end
    unique = sorted(grouped.values(), key=lambda row: row["source_record"])
    counts = {
        split: dict(Counter(row["truth"] for row in unique if row["split"] == split))
        for split in SPLITS
    }
    audit = {
        "source_rows": len(records),
        "unique_feature_groups": len(unique),
        "duplicate_rows_excluded": len(records) - len(unique),
        "duplicate_groups": [
            {
                "canonical_record": r["source_record"],
                "source_records": r["source_records"],
                "label": r["truth"],
                "group": r["group"],
            }
            for r in unique
            if len(r["source_records"]) > 1
        ],
        "split_counts": counts,
        "seed": SEED,
        "split_method": "Within each label, sort SHA256(seed/group); cumulative floor cutpoints 60/75/85/100 percent. One canonical earliest row per exact numeric-feature group. No optimization on holdout results.",
    }
    audit["split_sha256"] = hashlib.sha256(
        "\n".join(
            f"{r['group']}:{r['split']}"
            for r in sorted(unique, key=lambda r: r["group"])
        ).encode()
    ).hexdigest()
    return unique, audit

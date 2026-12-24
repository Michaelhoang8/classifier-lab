"""Run the study and pack it, with the page, into one file: python -m homevalue.build"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

from .value import ratio_study, read, tax_shift, tenths, value

HERE = Path(__file__).parent
METHODS = ("one_rate", "formula", "comparables")


def results() -> dict:
    known, homes = read()
    v, price = value(known, homes), homes.column("price")
    studies = {}
    for name in METHODS:
        values = getattr(v, name)
        study, group = ratio_study(values, price), tenths(values, price)
        extra = tax_shift(values, price)
        study["extra"] = [round(float(extra[group == k].mean())) for k in range(10)]
        studies[name] = {k: ([round(x, 4) for x in a] if isinstance(a, list) else round(a, 4)) for k, a in study.items()}
    used = sorted({int(i) for row in v.chosen[:, :5] for i in row})
    number = {k: i for i, k in enumerate(used)}

    def facts(r: dict) -> list:
        return [round(float(r["lat"]), 4), round(float(r["long"]), 4), int(r["price"]), int(r["sqft_living"]), int(r["bedrooms"]), float(r["bathrooms"]), int(r["yr_built"]), int(r["grade"]), int(r["date"])]  # fmt: skip

    return {
        "known": len(known), "homes": len(homes), "studies": studies,
        "tests": [
            [*facts(r), *(int(round(float(getattr(v, m)[i]), -2)) for m in METHODS), [number[int(k)] for k in v.chosen[i, :5]], [int(round(float(x), -2)) for x in v.adjusted[i, :5]]]
            for i, r in enumerate(homes.rows)
        ],
        "sales": [facts(known.rows[k]) for k in used],
    }  # fmt: skip


def main() -> None:
    data = results()
    text = json.dumps(data, separators=(",", ":"))
    (HERE / "study.json").write_text(json.dumps(data["studies"], indent=1) + "\n", encoding="utf-8", newline="\n")
    font = base64.b64encode((HERE / "page/text.woff2").read_bytes()).decode()
    page = (HERE / "page/source.html").read_text(encoding="utf-8").replace("@@TEXT@@", font).replace("@@DATA@@", text)
    (HERE / "index.html").write_text(page, encoding="utf-8", newline="\n")
    print(len(page) // 1024, "KB", len(data["sales"]))
    for name, s in data["studies"].items():
        print(name, {k: s[k] for k in ("median", "cod", "prd", "prb", "extra")})


if __name__ == "__main__":
    main()

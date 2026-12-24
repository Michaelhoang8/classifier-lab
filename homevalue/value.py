"""Value homes three ways, then test which way is fair.

A property tax starts with an assessed value for every home. The test compares each value with what the
home really sold for. The sales used to set values all come before March 2015. The ones used to test
them all come after, the way an assessor has to work.
"""

from __future__ import annotations

import csv
import gzip
import io
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
CUT = 20150301
COMPARABLES = 12


@dataclass
class Sales:
    rows: list[dict]

    def column(self, name: str) -> np.ndarray:
        return np.array([float(r[name]) for r in self.rows])

    def __len__(self) -> int:
        return len(self.rows)


def read(path: Path = HERE / "source/sales.csv.gz") -> tuple[Sales, Sales]:
    with gzip.open(path, "rb") as f:
        rows = list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8")))
    # One listing says 33 bedrooms in 1,620 square feet.
    rows = [r for r in rows if int(r["bedrooms"]) < 20]
    rows.sort(key=lambda r: (r["date"], r["id"], r["price"]))
    return Sales([r for r in rows if int(r["date"]) < CUT]), Sales([r for r in rows if int(r["date"]) >= CUT])


def features(sales: Sales, zips: list[str]) -> np.ndarray:
    """What a buyer pays for, on a scale where each effect is a percentage of the price."""
    c = sales.column
    days = np.array([(int(r["date"][:4]) - 2014) * 12 + int(r["date"][4:6]) - 5 + int(r["date"][6:8]) / 31 for r in sales.rows])
    age = 2015 - c("yr_built")
    place = np.array([[float(r["zipcode"] == z) for z in zips] for r in sales.rows])
    return np.column_stack([
        np.log(c("sqft_living")), np.log(c("sqft_lot")), c("grade"), c("condition"), c("view"), c("waterfront"), c("bathrooms"),
        age, age**2, c("yr_renovated") > 1990, np.log(c("sqft_living15")), days / 12, place,
    ])  # fmt: skip


def likeness(sales: Sales) -> np.ndarray:
    """Homes close together on these axes are good comparables. One unit is about one kilometre."""
    c = sales.column
    return np.column_stack([c("lat") * 111, c("long") * 75, 4 * np.log(c("sqft_living")), 0.8 * c("grade")])


@dataclass
class Values:
    one_rate: np.ndarray
    formula: np.ndarray
    comparables: np.ndarray
    chosen: np.ndarray  # for each home, the rows of its comparable sales, best first
    adjusted: np.ndarray  # what each comparable would have sold for if it were this home, sold today


def value(known: Sales, homes: Sales) -> Values:
    price, size = known.column("price"), known.column("sqft_living")
    one_rate = homes.column("sqft_living") * np.median(price / size)

    zips = sorted({r["zipcode"] for r in known.rows})
    x, y = features(known, zips), np.log(price)
    weights = np.linalg.lstsq(x, y, rcond=None)[0]
    fitted, guess = x @ weights, features(homes, zips) @ weights

    a, b = likeness(known), likeness(homes)
    chosen, near = np.empty((len(homes), COMPARABLES), int), np.empty((len(homes), COMPARABLES))
    for start in range(0, len(homes), 500):
        part = b[start : start + 500]
        far = np.sqrt(((part[:, None, :] - a[None]) ** 2).sum(2))
        order = np.argsort(far, axis=1, kind="stable")[:, :COMPARABLES]
        chosen[start : start + 500], near[start : start + 500] = order, np.take_along_axis(far, order, 1)
    # An appraiser's grid: change each sale by what the formula says its differences are worth.
    adjusted = y[chosen] + guess[:, None] - fitted[chosen]
    share = 1 / (near + 0.3)
    return Values(one_rate, np.exp(guess), np.exp((adjusted * share).sum(1) / share.sum(1)), chosen, np.exp(adjusted))


def tenths(values: np.ndarray, prices: np.ndarray) -> np.ndarray:
    """Which tenth of the market each home is in, 0 for the cheapest.

    Sorting by sale price alone makes any method look unfair, because a home that sold for a bargain
    lands in a cheap group with a high ratio. Averaging price and value takes most of that out.
    """
    size = (prices + values / np.median(values / prices)) / 2
    return np.argsort(np.argsort(size, kind="stable"), kind="stable") * 10 // len(prices)


def ratio_study(values: np.ndarray, prices: np.ndarray) -> dict:
    """The measures assessors' offices report (IAAO Standard on Ratio Studies)."""
    ratio = values / prices
    middle = float(np.median(ratio))
    size, group = (prices + values / middle) / 2, tenths(values, prices)
    return {
        "median": middle,
        "cod": float(100 * np.mean(np.abs(ratio - middle)) / middle),
        "prd": float(ratio.mean() / (values.sum() / prices.sum())),
        "prb": float(np.polyfit(np.log2(size), (ratio - middle) / middle, 1)[0]),
        "groups": [float(np.median(ratio[group == k]) / middle) for k in range(10)],
        "group_price": [float(np.median(prices[group == k])) for k in range(10)],
    }


def tax_shift(values: np.ndarray, prices: np.ndarray, rate: float = 0.01) -> np.ndarray:
    """Extra tax each home pays because of its value, if the total collected stays at `rate` of all prices."""
    return rate * prices.sum() * (values / values.sum() - prices / prices.sum())

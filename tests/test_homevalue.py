import json
import unittest
from pathlib import Path

try:
    import numpy as np

    from homevalue import value as hv
except ImportError:
    np = None

HERE = Path(__file__).resolve().parents[1] / "homevalue"


@unittest.skipIf(np is None, "needs NumPy")
class HomeValue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.known, cls.homes = hv.read()
        cls.values = hv.value(cls.known, cls.homes)
        cls.price = cls.homes.column("price")

    def test_nothing_from_the_future_sets_a_value(self):
        self.assertLess(max(int(r["date"]) for r in self.known.rows), hv.CUT)
        self.assertGreaterEqual(min(int(r["date"]) for r in self.homes.rows), hv.CUT)
        self.assertEqual((len(self.known), len(self.homes)), (16860, 4752))

    def test_measures_on_an_example_worked_by_hand(self):
        prices, values = np.array([100.0, 200, 300, 400, 1000]), np.array([110.0, 200, 300, 380, 800])
        s = hv.ratio_study(values, prices)
        # Ratios 1.1, 1, 1, .95, .8. Middle 1. Average distance .07. Mean .97, total 1790 / 2000 = .895.
        self.assertAlmostEqual(s["median"], 1)
        self.assertAlmostEqual(s["cod"], 7)
        self.assertAlmostEqual(s["prd"], 0.97 / 0.895)
        self.assertLess(s["prb"], 0)

    def test_perfect_values_are_perfectly_fair(self):
        s = hv.ratio_study(self.price * 0.8, self.price)
        self.assertAlmostEqual(s["cod"], 0, places=9)
        self.assertAlmostEqual(s["prd"], 1, places=9)
        np.testing.assert_allclose(hv.tax_shift(self.price * 0.8, self.price), 0, atol=1e-6)

    def test_random_misses_do_not_look_unfair(self):
        # Sale prices and values both miss a home's real worth by the same random amount.
        rng, worth = np.random.default_rng(1), self.price
        sold, valued = (worth * np.exp(rng.normal(0, 0.15, len(worth))) for _ in range(2))
        s = hv.ratio_study(valued, sold)
        self.assertLess(abs(s["prb"]), 0.01)
        self.assertLess(max(abs(g - 1) for g in s["groups"]), 0.03)
        # Sorting by sale price alone would have called those same values unfair to cheap homes.
        order = np.argsort(sold)[: len(sold) // 10]
        self.assertGreater(np.median(valued[order] / sold[order]), 1.05)

    def test_tax_only_moves_between_homes(self):
        for name in ("one_rate", "formula", "comparables"):
            self.assertAlmostEqual(hv.tax_shift(getattr(self.values, name), self.price).sum(), 0, places=4)

    def test_comparables_are_the_most_alike(self):
        a, b = hv.likeness(self.known), hv.likeness(self.homes)
        for i in range(0, len(b), 600):
            far = np.linalg.norm(a - b[i], axis=1)
            self.assertAlmostEqual(far[self.values.chosen[i]].max(), np.sort(far)[hv.COMPARABLES - 1])

    def test_published_results(self):
        saved = json.loads((HERE / "study.json").read_text(encoding="utf-8"))
        for name, s in saved.items():
            now = hv.ratio_study(getattr(self.values, name), self.price)
            for key in ("median", "cod", "prd", "prb"):
                self.assertAlmostEqual(now[key], s[key], delta=0.001)
        self.assertGreater(saved["one_rate"]["prd"], 1.03)
        self.assertLessEqual(saved["comparables"]["prd"], 1.03)
        self.assertLessEqual(saved["comparables"]["cod"], 15)


if __name__ == "__main__":
    unittest.main()

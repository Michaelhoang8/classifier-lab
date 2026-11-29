"""Mutation checks against the actual retained study, isolated in temporary copies."""

import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "reproduction", ROOT / "scripts/check_reproduction.py"
)
reproduction = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reproduction)


class ReproductionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.folder = Path(self.temporary.name)
        for name in ["model.json", "study.json", "records.jsonl", "manifest.json"]:
            shutil.copyfile(ROOT / "artifacts" / name, self.folder / name)
        self.addCleanup(self.temporary.cleanup)

    def mutate_records(self, action):
        rows = [
            json.loads(s)
            for s in (self.folder / "records.jsonl").read_text().splitlines()
        ]
        action(rows)
        (self.folder / "records.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
        )

    def result(self):
        return reproduction.compare(ROOT / "artifacts", self.folder)

    def test_identical_copy_passes(self):
        report = self.result()
        self.assertTrue(report["passed"])
        self.assertEqual(report["probability_max_absolute_difference"], 0)
        self.assertEqual(report["records"], 13543)

    def test_probability_drift_fails_and_later_rows_are_checked(self):
        def change(rows):
            rows[0]["probabilities"][0] += 0.001
            rows[-1]["probabilities"][0] += 0.003

        self.mutate_records(change)
        report = self.result()
        self.assertFalse(report["passed"])
        self.assertEqual(
            report["probabilities"]["probabilities"]["rows_above_tolerance"], 2
        )
        self.assertAlmostEqual(report["probability_max_absolute_difference"], 0.003)

    def test_changed_prediction_fails_even_with_unchanged_probabilities(self):
        self.mutate_records(lambda rows: rows[0].update(prediction="WRONG"))
        report = self.result()
        self.assertFalse(report["passed"])
        self.assertEqual(report["prediction_changes"], 1)

    def test_missing_rows_fail(self):
        self.mutate_records(lambda rows: rows.pop())
        self.assertFalse(self.result()["passed"])

    def test_nonfinite_probability_fails_with_serializable_report(self):
        self.mutate_records(
            lambda rows: rows[0]["probabilities"].__setitem__(0, float("nan"))
        )
        report = self.result()
        self.assertFalse(report["passed"])
        json.dumps(report, allow_nan=False)


if __name__ == "__main__":
    unittest.main()

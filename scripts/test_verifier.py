"""Mutation regressions for the independent scientific verifier.

Requires requirements-training.txt; kept separate from the standard-library suite.
Each mutation is rehashed, so rejection exercises semantic binding, not only bytes.
"""

import contextlib
import hashlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from verify_study import ROOT, verify


class VerifierMutationTests(unittest.TestCase):
    def check_mutation(self, name, mutate):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            for filename in [
                "model.json",
                "study.json",
                "records.jsonl",
                "manifest.json",
            ]:
                shutil.copyfile(ROOT / "artifacts" / filename, target / filename)
            path = target / name
            if name.endswith("jsonl"):
                value = [json.loads(line) for line in path.read_text().splitlines()]
                mutate(value)
                path.write_text(
                    "\n".join(json.dumps(row) for row in value) + "\n", encoding="utf-8"
                )
            else:
                value = json.loads(path.read_text())
                mutate(value)
                path.write_text(json.dumps(value), encoding="utf-8")
            if name != "manifest.json":
                manifest = json.loads((target / "manifest.json").read_text())
                manifest["files"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
                (target / "manifest.json").write_text(
                    json.dumps(manifest), encoding="utf-8"
                )
            report = target / "result.json"
            with self.assertRaises(AssertionError), contextlib.redirect_stdout(
                io.StringIO()
            ):
                verify(target, report)
            self.assertFalse(
                report.exists(), "A rejected study must not receive a passed report."
            )

    def test_empty_file_inventory(self):
        self.check_mutation("manifest.json", lambda value: value.update(files={}))

    def test_missing_training_implementation_inventory(self):
        self.check_mutation(
            "manifest.json", lambda value: value.update(training_source_hashes={})
        )

    def test_wrong_model_source_digest(self):
        self.check_mutation(
            "model.json", lambda value: value.update(source_sha256="0" * 64)
        )

    def test_wrong_model_split_digest(self):
        self.check_mutation(
            "model.json", lambda value: value.update(split_sha256="0" * 64)
        )

    def test_wrong_report_source_count(self):
        self.check_mutation(
            "study.json", lambda value: value["source"].update(source_rows=1)
        )

    def test_inconsistent_stored_prediction(self):
        self.check_mutation(
            "records.jsonl", lambda rows: rows[0].update(prediction="BOMBAY")
        )

    def test_inconsistent_stored_confidence(self):
        self.check_mutation("records.jsonl", lambda rows: rows[0].update(confidence=0))


if __name__ == "__main__":
    unittest.main(verbosity=2)

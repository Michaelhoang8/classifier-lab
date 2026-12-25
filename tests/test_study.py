import copy
import hashlib
import json
import math
import shutil
import statistics
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path

from workbench.db import initialize
from workbench.server import handler_for
from study.data import ROOT, FEATURES, CLASSES, read_source, prepare, fingerprint
from study.evaluation import evaluate
from study.inference import predict, validate_model, softmax
from study.service import Study, StudyNotFound, predict_request


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = Study()
        cls.model = cls.service.model
        cls.source = read_source()

    def test_original_source_counts_and_duplicate_memberships_are_conserved(self):
        rows, audit = prepare(self.source)
        self.assertEqual(
            (len(self.source), len(rows), audit["duplicate_rows_excluded"]),
            (13611, 13543, 68),
        )
        self.assertEqual(
            sorted(member for row in rows for member in row["source_records"]),
            list(range(1, 13612)),
        )
        self.assertEqual(
            {
                split: sum(r["split"] == split for r in rows)
                for split in ["train", "tuning", "calibration", "test"]
            },
            {"train": 8124, "tuning": 2031, "calibration": 1353, "test": 2035},
        )
        self.assertEqual(len({r["group"] for r in rows}), len(rows))

    def test_numeric_duplicates_share_identity_and_conflicting_labels_fail(self):
        self.assertEqual(fingerprint([1, 2.0]), fingerprint([1.0, 2]))
        bad = {**self.source[0], "source_record": 13612, "truth": "BOMBAY"}
        with self.assertRaisesRegex(ValueError, "conflicting"):
            prepare([*self.source, bad])

    def test_split_assignment_is_input_order_independent_for_qualified_groups(self):
        # Preserve canonical source ordering within a duplicate group deliberately.
        unique, _ = prepare(self.source)
        left, _ = prepare(unique)
        right, _ = prepare(list(reversed(unique)))
        self.assertEqual(
            {r["group"]: r["split"] for r in left},
            {r["group"]: r["split"] for r in right},
        )

    def test_preprocessing_equals_training_only_population_statistics(self):
        training = [r["x"] for r in self.service.training]
        for index in range(16):
            values = [row[index] for row in training]
            self.assertAlmostEqual(
                self.model["means"][index], statistics.mean(values), delta=1e-8
            )
            self.assertAlmostEqual(
                self.model["scales"][index], statistics.pstdev(values), delta=1e-8
            )
        train = set(self.model["training_records"])
        cal = set(self.model["calibration_records"])
        test = {
            r["source_record"] for r in self.service.records if r["split"] == "test"
        }
        self.assertFalse(train & cal or train & test or cal & test)

    def test_json_inference_and_logit_decomposition_match_heldout_predictions(self):
        for row in [r for r in self.service.records if r["split"] == "test"][::17]:
            actual = predict(self.model, row["x"], explain=True)
            self.assertEqual(actual["prediction"], row["prediction"])
            for a, b in zip(actual["probabilities"], row["probabilities"]):
                self.assertAlmostEqual(a, b, delta=2e-13)
            explanation = actual["explanation"]
            self.assertAlmostEqual(
                explanation["intercept"]
                + math.fsum(item["value"] for item in explanation["contributions"]),
                explanation["logit_margin"],
                delta=1e-11,
            )
            winner = CLASSES.index(explanation["winner"])
            runner = CLASSES.index(explanation["runner_up"])
            self.assertAlmostEqual(
                math.log(
                    actual["probabilities"][winner] / actual["probabilities"][runner]
                ),
                explanation["logit_margin"],
                delta=1e-11,
            )

    def test_inference_rejects_coercion_missing_extra_and_nonfinite_values(self):
        good = self.service.records[0]["x"]
        for bad in [
            None,
            {},
            good[:-1],
            good + [1],
            [True] + good[1:],
            ["3"] + good[1:],
            [float("nan")] + good[1:],
            [float("inf")] + good[1:],
            [0] + good[1:],
            [-1] + good[1:],
            [1e9] + good[1:],
            [10**1000] + good[1:],
        ]:
            with self.subTest(bad=str(bad)[:30]), self.assertRaises(ValueError):
                predict(self.model, bad)
        for body in [{}, [], {"features": good, "extra": 1}]:
            with self.assertRaises(ValueError):
                predict_request(body)

    def test_outside_training_range_is_explicit_without_probability_overflow(self):
        values = self.service.records[0]["x"].copy()
        values[0] = 100000000
        result = predict(self.model, values, explain=True)
        self.assertIn("Area", result["outside_train_range"])
        self.assertAlmostEqual(sum(result["probabilities"]), 1)
        self.assertTrue(all(math.isfinite(v) for v in result["probabilities"]))
        self.assertEqual(softmax([1000, 1000]), [0.5, 0.5])

    def test_model_contract_rejects_wrong_order_shape_scale_and_temperature(self):
        mutations = [
            ("classes", list(reversed(CLASSES))),
            ("features", list(reversed(FEATURES))),
            ("weights", []),
            ("scales", [0] * 16),
            ("temperature", True),
            ("temperature", 0),
            ("intercepts", [float("nan")] * 7),
            ("means", [10**1000] * 16),
        ]
        for key, value in mutations:
            model = copy.deepcopy(self.model)
            model[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_model(model)

    def test_known_multiclass_confusion_losses_and_empty_threshold(self):
        truth = [0, 1, 2, 2]
        p = [[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.1, 0.6, 0.3], [0.1, 0.1, 0.8]]
        m = evaluate(truth, p, classes=3)
        self.assertEqual(m["confusion"], [[1, 0, 0], [0, 1, 0], [0, 1, 1]])
        self.assertEqual(m["accuracy"], 0.75)
        self.assertAlmostEqual(m["macro_f1"], (1 + 2 / 3 + 2 / 3) / 3)
        self.assertAlmostEqual(
            m["log_loss"], -sum(math.log(v) for v in [0.8, 0.7, 0.3, 0.8]) / 4
        )
        self.assertIsNone(m["risk_coverage"][-1]["risk"])
        self.assertEqual(m["risk_coverage"][-1]["retained"], 0)
        self.assertEqual(sum(item["count"] for item in m["reliability_bins"]), 4)

    def test_probability_metric_validation_and_unit_confidence_bin(self):
        for values in [[], [[0.5, 0.6]], [[float("nan"), 0]], [[1.1, -0.1]]]:
            with self.assertRaises(ValueError):
                evaluate([0], values, classes=2)
        result = evaluate([0], [[1.0, 0]], classes=2)
        self.assertEqual(result["reliability_bins"][-1]["count"], 1)
        self.assertEqual(result["log_loss"], 0)

    def test_retained_calibration_result_is_reported_even_when_test_loss_worsens(self):
        study = self.service.report
        best = min(
            study["selection"]["candidates"],
            key=lambda c: (c["tuning_log_loss"], c["C"]),
        )
        self.assertEqual(best["C"], self.model["C"])
        self.assertLessEqual(
            study["calibration"]["fitted_calibration_loss"],
            study["calibration"]["raw_calibration_loss"],
        )
        self.assertGreater(
            study["test_metrics"]["logistic_calibrated"]["log_loss"],
            study["test_metrics"]["logistic_raw"]["log_loss"],
        )

    def test_specimen_neighbours_only_use_training_and_exclude_same_group(self):
        row = next(r for r in self.service.records if r["split"] == "test")
        result = self.service.specimen(row["source_record"])
        distances = []
        for other in result["neighbours"]:
            source = self.service.by_id[other["source_record"]]
            self.assertEqual(source["split"], "train")
            self.assertNotEqual(source["group"], row["group"])
            expected = math.sqrt(
                sum(
                    ((a - b) / scale) ** 2
                    for a, b, scale in zip(row["x"], source["x"], self.model["scales"])
                )
            )
            self.assertAlmostEqual(other["distance"], expected)
            distances.append(other["distance"])
        self.assertEqual(distances, sorted(distances))

    def test_queries_bound_rows_reject_duplicates_and_preserve_immutable_source(self):
        result = self.service.query(
            "/api/study/records?truth=DERMASON&prediction=SIRA&limit=2&errors=true"
        )
        self.assertLessEqual(len(result["items"]), 2)
        for row in result["items"]:
            self.assertEqual((row["truth"], row["prediction"]), ("DERMASON", "SIRA"))
        for path in [
            "/api/study/records?limit=0",
            "/api/study/records?limit=101",
            "/api/study/records?limit=1&limit=2",
            "/api/study/records?sort=x",
            "/api/study/records?errors=1",
            "/api/study/records?split=all",
            "/api/study/records?offset=-1",
            "/api/study/records?unknown=x",
            "/api/study/plot?x=__proto__",
        ]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.service.query(path)
        with self.assertRaises(StudyNotFound):
            self.service.query("/api/study/specimen/0")
        plot = self.service.query("/api/study/plot?split=test&x=Area&y=AspectRation")
        self.assertEqual(len(plot["points"]), 2035)

    def test_artifact_tampering_fails_before_model_or_record_use(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)
            for name in ["model.json", "study.json", "records.jsonl", "manifest.json"]:
                shutil.copyfile(ROOT / "artifacts" / name, target / name)
            with (target / "model.json").open("a") as stream:
                stream.write(" ")
            with self.assertRaisesRegex(ValueError, "integrity"):
                Study(target)

    def test_rehashed_mixed_artifacts_and_missing_inventory_fail_closed(self):
        mutations = [
            ("model.json", lambda value: value.update(source_sha256="0" * 64)),
            ("model.json", lambda value: value.update(split_sha256="0" * 64)),
            ("study.json", lambda value: value["source"].update(source_rows=1)),
            ("records.jsonl", lambda rows: rows[0].update(prediction="BOMBAY")),
            ("records.jsonl", lambda rows: rows[0].update(confidence=0)),
            ("records.jsonl", lambda rows: rows[0].update(split="test")),
            ("manifest.json", lambda value: value.update(files={})),
            ("manifest.json", lambda value: value.update(training_source_hashes={})),
        ]
        for name, mutate in mutations:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                target = Path(folder)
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
                        "\n".join(json.dumps(row) for row in value) + "\n",
                        encoding="utf-8",
                    )
                else:
                    value = json.loads(path.read_text())
                    mutate(value)
                    path.write_text(json.dumps(value), encoding="utf-8")
                if name != "manifest.json":
                    manifest = json.loads((target / "manifest.json").read_text())
                    manifest["files"][name] = hashlib.sha256(
                        path.read_bytes()
                    ).hexdigest()
                    (target / "manifest.json").write_text(
                        json.dumps(manifest), encoding="utf-8"
                    )
                with self.assertRaises(ValueError):
                    Study(target)


class StudyHTTPTests(unittest.TestCase):
    def test_real_http_query_and_prediction_contracts(self):
        with tempfile.TemporaryDirectory() as folder:
            database = str(Path(folder) / "app.db")
            initialize(database)
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(database))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                for path, expected in [
                    ("/api/study", 200),
                    ("/api/study/model", 200),
                    ("/api/study/export?invalid=1", 400),
                    ("/api/study/specimen/1", 200),
                    ("/api/study/specimen/0", 404),
                    ("/api/study/records?limit=2", 200),
                    ("/api/study/records?limit=1000", 400),
                    ("/api/study/records?split=test&split=train", 400),
                    ("/api/study/plot?x=Area&y=AspectRation", 200),
                    ("/artifacts/model.json", 404),
                    ("/dataset/raw/Dry_Bean_Dataset.arff", 404),
                    ("/trainer", 200),
                ]:
                    connection = HTTPConnection(*server.server_address, timeout=5)
                    connection.request("GET", path)
                    response = connection.getresponse()
                    response.read()
                    self.assertEqual(response.status, expected, path)
                    connection.close()
                exported = []
                for path in ["/api/study", "/api/study/export"]:
                    connection = HTTPConnection(*server.server_address, timeout=5)
                    connection.request("GET", path)
                    response = connection.getresponse()
                    exported.append(response.read())
                    self.assertEqual(response.status, 200)
                    self.assertEqual(
                        response.getheader("Content-Disposition"),
                        (
                            'attachment; filename="classifier-lab-study.json"'
                            if path.endswith("export")
                            else None
                        ),
                    )
                    connection.close()
                self.assertEqual(*exported)
                good = read_source()[0]["x"]
                payloads = [
                    (json.dumps({"features": good}).encode(), 200),
                    (b'{"features":[]}', 400),
                    (b'{"features":null}', 400),
                    (b'{"features":[],"features":[]}', 400),
                    (b'{"features":[]}{}', 400),
                    (json.dumps({"features": [True] + good[1:]}).encode(), 400),
                    (json.dumps({"features": [10**1000] + good[1:]}).encode(), 400),
                ]
                for body, expected in payloads:
                    connection = HTTPConnection(*server.server_address, timeout=5)
                    connection.request(
                        "POST",
                        "/api/study/predict",
                        body,
                        {
                            "Content-Type": "application/json",
                            "X-Workbench-Client": "browser",
                        },
                    )
                    response = connection.getresponse()
                    result = json.loads(response.read())
                    self.assertEqual(response.status, expected, result)
                    if expected == 200:
                        self.assertAlmostEqual(sum(result["probabilities"]), 1)
                    connection.close()
            finally:
                server.shutdown()
                server.server_close()
                thread.join()

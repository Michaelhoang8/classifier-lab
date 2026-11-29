"""CI-only Chromium UI regression, screenshots and actual recording.

Local interactive browser use is performed through CUA by the parent agent.
"""

from __future__ import annotations
import json
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "runtime/browser"
URL = "http://127.0.0.1:8877"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    errors = []
    checks = []
    server = subprocess.Popen(
        [
            sys.executable,
            "run.py",
            "--port",
            "8877",
            "--database",
            str(OUTPUT / "browser.db"),
        ],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(100):
            if server.poll() is not None:
                raise RuntimeError("Preview exited early.")
            try:
                with urllib.request.urlopen(URL, timeout=1) as response:
                    if response.status == 200:
                        break
            except OSError:
                time.sleep(0.1)
        else:
            raise RuntimeError("Preview did not become ready.")
        with sync_playwright() as api:
            browser = api.chromium.launch()
            context = browser.new_context(
                viewport={"width": 1440, "height": 1000},
                record_video_dir=str(OUTPUT / "video"),
                record_video_size={"width": 1440, "height": 1000},
            )
            page = context.new_page()
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(URL)
            expect(page.locator("body")).to_have_attribute("data-ready", "true")
            expect(page.locator("#matrix button")).to_have_count(49)
            expect(page.locator("#test-summary")).to_contain_text("2,035")
            checks.append("qualified_matrix_49_cells_and2035_test_rows")
            page.screenshot(path=str(OUTPUT / "confusion-matrix.png"), full_page=True)
            page.get_by_role(
                "button", name="DERMASON predicted SIRA: 38 specimens", exact=True
            ).click()
            expect(page.locator("#row-count")).to_have_text("38")
            expect(page.locator("#specimen-name")).to_have_text("Dermason")
            expect(page.locator("#specimen-result")).to_contain_text(
                "Does not match reference"
            )
            expect(page.locator("#records tr")).to_have_count(15)
            checks.append(
                "actual38_record_error_cohort_and_reference_prediction_distinction"
            )
            page.get_by_text("Decision contributions", exact=True).click()
            expect(page.locator("#contributions .contribution")).to_have_count(16)
            expect(page.locator("#margin-check")).to_contain_text("logit margin")
            page.screenshot(
                path=str(OUTPUT / "decision-contributions.png"), full_page=True
            )
            checks.append("all16_exact_logit_contributions_visible")
            page.locator("#next").click()
            expect(page.locator("#page-info")).to_have_text("16–30 / 38")
            page.locator("#previous").click()
            expect(page.locator("#page-info")).to_have_text("1–15 / 38")
            checks.append("cohort_pagination_preserves_filter")

            page.get_by_role("button", name="Reliability", exact=True).click()
            expect(page.locator("#calibration-finding")).to_contain_text(
                "did not improve"
            )
            expect(page.locator("#model-metrics tr")).to_have_count(4)
            expect(page.locator("#risk-table tr")).to_have_count(8)
            page.screenshot(path=str(OUTPUT / "reliability.png"), full_page=True)
            checks.append("calibration_worsening_and_all_comparators_visible")
            page.get_by_role("button", name="Measurements", exact=True).click()
            expect(page.locator("#scatter")).to_be_visible()
            page.locator("#x-axis").select_option("Solidity")
            with page.expect_response(
                lambda r: "/api/study/plot?" in r.url and "split=train" in r.url
            ) as plot_response:
                page.locator("#plot-split").select_option("train")
            assert len(plot_response.value.json()["points"]) == 8124
            expect(page.locator("#view-split-label")).to_have_text("TRAINING SPLIT")
            expect(page.locator("#test-summary")).to_contain_text(
                "8,124 plotted specimens"
            )
            page.screenshot(path=str(OUTPUT / "measurements.png"), full_page=True)
            checks.append("actual_training_measurement_plot_has8124_points")

            page.locator("#try-values").click()
            expect(page.locator("#edit-fields input")).to_have_count(16)
            page.locator("#edit-form button[type=submit]").click()
            expect(page.locator("#edited-result")).to_contain_text(
                "Hypothetical prediction"
            )
            page.locator("input[name=Area]").fill("100000000")
            page.locator("#edit-form button[type=submit]").click()
            expect(page.locator("#edited-result")).to_contain_text(
                "Outside training range:"
            )
            page.screenshot(path=str(OUTPUT / "hypothetical.png"), full_page=True)
            checks.append("bounded_hypothetical_inference_and_outside_range_warning")

            # Deliberately delayed response tests only transport revision handling.
            pending = []
            page.route("**/api/study/predict", lambda route: pending.append(route))
            page.locator("#edit-form button[type=submit]").click()
            page.wait_for_timeout(100)
            assert len(pending) == 1
            page.locator("#close-edit").click()
            page.locator("#try-values").click()
            pending[0].fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps(
                    {
                        "prediction": "BOMBAY",
                        "confidence": 0.75,
                        "outside_train_range": [],
                    }
                ),
            )
            page.wait_for_timeout(100)
            expect(page.locator("#edited-result")).to_have_text("")
            page.unroute("**/api/study/predict")
            page.locator("#close-edit").click()
            checks.append("closed_and_reopened_form_ignores_old_delayed_response")

            # Hold an actual list result while the analyst makes a newer,
            # explicit specimen selection in another view. No invented rows.
            page.locator("[data-view=matrix]").click()
            delayed_lists = []
            page.route(
                "**/api/study/records?*", lambda route: delayed_lists.append(route)
            )
            page.get_by_role(
                "button", name="DERMASON predicted SIRA: 38 specimens", exact=True
            ).click()
            for _ in range(50):
                if delayed_lists:
                    break
                page.wait_for_timeout(20)
            assert len(delayed_lists) == 1
            page.locator("[data-view=measurements]").click()
            page.get_by_text("Nearest training specimens", exact=True).click()
            next_id = (
                page.locator("#neighbours button")
                .first.inner_text()
                .split("·")[0]
                .strip()
                .removeprefix("#")
            )
            page.locator("#neighbours button").first.click()
            expect(page.locator("#status")).to_contain_text(
                f"Source row {next_id} · train split"
            )
            held = delayed_lists[0]
            real_result = context.request.get(held.request.url)
            assert real_result.status == 200
            with page.expect_response(
                lambda response: response.url == held.request.url
            ):
                held.fulfill(
                    status=200, content_type="application/json", body=real_result.body()
                )
            page.wait_for_timeout(100)
            expect(page.locator("#status")).to_contain_text(
                f"Source row {next_id} · train split"
            )
            page.unroute("**/api/study/records?*")
            checks.append(
                "delayed_list_cannot_override_newer_explicit_specimen_in_another_view"
            )

            with page.expect_download() as downloaded:
                page.get_by_role("link", name="Download study").click()
            target = OUTPUT / "downloaded-study.json"
            downloaded.value.save_as(target)
            report = json.loads(target.read_text())
            assert report["test_metrics"]["logistic_calibrated"]["rows"] == 2035
            assert (
                report["manifest"]["source_sha256"]
                == "b2a4a76a2aedfb8ed415adfc1bfc70b5f202cb00cb72e500766e364c14834014"
            )
            checks.append("actual_download_saved_and_bound_to_qualified_source")
            for width in [390, 768, 1440]:
                page.set_viewport_size({"width": width, "height": 900})
                for name in ["matrix", "measurements", "reliability", "method"]:
                    page.locator(f"[data-view={name}]").click()
                    dimensions = page.evaluate(
                        "({viewport:innerWidth,document:document.documentElement.scrollWidth})"
                    )
                    assert dimensions["document"] <= dimensions["viewport"], (
                        width,
                        name,
                        dimensions,
                    )
                    checks.append(f"{width}px_{name}_no_document_overflow")
                if width == 390:
                    page.locator("[data-view=matrix]").click()
                    page.screenshot(path=str(OUTPUT / "mobile.png"), full_page=True)
            assert not errors, errors
            checks.append("zero_uncaught_browser_errors")
            context.close()
            browser.close()
        report = {
            "verified_at": datetime.now(timezone.utc).isoformat(),
            "passed": True,
            "checks": checks,
            "page_errors": errors,
            "scope": "Actual Chromium CI execution and viewport emulation; delayed-response fixture is separate from genuine model outputs.",
        }
        (OUTPUT / "results.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        print(json.dumps(report, indent=2))
    finally:
        server.terminate()
        server.wait(timeout=10)


if __name__ == "__main__":
    main()

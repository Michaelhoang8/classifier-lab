# Classifier Lab

Two studies that show where a model is wrong, and who that hurts. One values homes for property tax. The other sorts beans by shape.

## Who pays too much property tax?

<p align="center"><img src="docs/screenshots/homevalue.webp" alt="A night map of King County homes. Under one flat rate the south glows red and Seattle glows blue. With comparable sales most lights turn yellow" width="100%"></p>

Property tax is split by what each home is said to be worth. Get the values wrong and some people pay for others. **Download the repo and open [`homevalue/index.html`](homevalue/index.html) in a browser.** Nothing to install. Every light is a real home that sold in King County, Washington, and clicking one shows its tax and the sales it was compared with.

| How homes are valued | Typical miss (15 or less is good) | Tilt against cheap homes (0.98 to 1.03 is fair) |
|---|---|---|
| One price per square foot | 34.4 | 1.152 |
| A formula | 13.7 | 1.037 |
| **Comparable sales** | **12.6** | **1.025** |

With one flat rate, the cheapest tenth of homes is valued 19% too high and the dearest tenth 25% too low. Only comparable sales pass both tests.

<details>
<summary>How it works, and its limits</summary>

- 16,860 sales up to February 2015 set the values. 4,752 later sales test them, the way an assessor has to work.
- The formula is a regression on size, quality, age, view, area and date. The comparable method takes the 12 most similar sales nearby and adjusts each one for how it differs, as an appraiser's grid does.
- The two tests are the coefficient of dispersion and the price-related differential, which assessors' offices report. The tests also check both on examples worked by hand.
- `python -m homevalue.build` repeats the study in seconds with NumPy.
- These are this project's values, not the county's own assessments. Sales data: "House Sales in King County, USA", May 2014 to May 2015, public domain (CC0).
</details>

## Sorting beans

A reproducible multiclass study of **13,611 real dry-bean measurements** from UCI. Inspect the confusion matrix, individual errors, exact linear decision contributions, training neighbours and probability calibration. The browser runs against qualified, hash-bound artifacts; no model training or paid API is needed to explore them.

The interface uses a dark plum palette, Fraunces display type, Manrope text and JetBrains Mono measurements. All fonts are bundled locally with their [licences and exact upstream hashes](docs/font-provenance.json).

![Running confusion-matrix workbench](docs/screenshots/confusion-matrix.jpg)

## Run

```sh
python run.py --port 8899
```

Open <http://127.0.0.1:8899>. Python 3.11+; the app itself uses only the standard library. Node 22+ is needed for frontend checks; optional training dependencies are pinned separately. The original binary CSV trainer remains at **/legacy**, with its API and tests preserved.

## Inspect actual results

| Error cohort | Decision decomposition |
| --- | --- |
| ![Actual Dermason to Sira errors](docs/screenshots/error-cohort.jpg) | ![Exact linear contributions](docs/screenshots/decision-contributions.jpg) |

| Measurements | Calibration |
| --- | --- |
| ![Real morphology measurements](docs/screenshots/measurements.jpg) | ![Held-out reliability results](docs/screenshots/reliability.jpg) |

[Hypothetical input](docs/screenshots/hypothetical.jpg) · [Mobile measurements](docs/screenshots/mobile.jpg) · [Mobile inference](docs/screenshots/mobile-prediction.jpg). These are screenshots of the running app. The specimen outline is a **measured-axis schematic**, not an original bean photograph; the source archive contains tabular measurements, not photographs.

[Watch the running workflow](docs/recordings/workflow.webm). This unedited Chromium recording comes from the [successful browser CI run](https://github.com/Michaelhoang8/classifier-lab/actions/runs/46303666441), which passed 23 interaction, responsive-layout and delayed-response checks. It is an automated demonstration, with [capture provenance](evidence/recording.json) and [executed results](evidence/browser-ci.json).

- Click a matrix cell to inspect its exact held-out source rows. Dermason predicted as Sira contains 38 test errors.
- Select a specimen to compare its reference/predicted cultivar and all seven probabilities.
- Expand **Decision contributions** for an exact winner-versus-runner logit decomposition. It is not causal feature importance.
- Inspect nearest **training** specimens using standardized Euclidean distance, excluding the same numeric group.
- Change the scatter axes and split; plotted counts and headings follow the selected partition.
- Inspect raw/calibrated reliability, comparator metrics, confidence coverage and training-defined measurement cohorts.
- Edit all 16 measurements for a clearly labeled hypothetical prediction. Outside-training-range values are flagged; coupled geometric features can become physically inconsistent.

## Measured held-out results

Exact duplicate feature vectors are grouped before splitting. The earliest source row represents each group: **13,543 unique groups**, with 68 repeated rows excluded. All original rows and group membership remain traceable.

| Partition | Unique specimens | Use |
| --- | ---: | --- |
| Training | 8,124 | Fit scaler and model coefficients |
| Tuning | 2,031 | Select logistic C from 0.1, 1 and 10 by log loss |
| Calibration | 1,353 | Fit one positive temperature |
| Test | 2,035 | Frozen final evaluation only |

| Model | Accuracy | Macro F1 | Log loss | Brier |
| --- | ---: | ---: | ---: | ---: |
| Training-prior baseline | 26.14% | 0.0592 | 1.83448 | 0.82697 |
| Logistic, raw | **91.89%** | **0.9318** | **0.21183** | **0.11550** |
| Logistic, temperature calibrated | 91.89% | 0.9318 | 0.21239 | 0.11565 |
| Random forest comparator | 91.79% | 0.9277 | 0.25953 | 0.11659 |

The primary family was prespecified as interpretable multinomial logistic regression. C=10 won on tuning loss. Temperature 1.038 was fitted on the separate calibration partition. **Calibration slightly worsened held-out log loss and ECE**; this is retained and displayed, rather than selecting a new procedure after seeing the test result. Temperature scaling leaves the winning class unchanged.

The study reports ten-bin confidence ECE, per-class metrics, risk/coverage and 300 deterministic stratified bootstrap resamples. Intervals are conditional on this corpus/class composition. No farm, camera or acquisition-batch IDs are supplied, so exact-duplicate isolation does not establish performance on a new collection process. [Method and limitations](docs/METHOD.md).

## Evidence and reproducibility

- [Original UCI provenance and hashes](dataset/provenance.json), [source ARFF](dataset/raw/Dry_Bean_Dataset.arff), [publisher description](dataset/raw/Dry_Bean_Dataset.txt).
- [Model coefficients, scaler and training/calibration row IDs](artifacts/model.json), [complete study](artifacts/study.json), [all unique records and predictions](artifacts/records.jsonl), [artifact manifest](artifacts/manifest.json).
- [Independent reconciliation](evidence/independent-reconciliation.json): SciPy's ARFF parser, NumPy grouping/scaling/softmax and sklearn metrics; **no project helper imported**. All 13,543 memberships and predictions agree.
- [Fresh-process reproduction](evidence/reproduction.json): all probabilities reproduced exactly on the recorded local environment. CI allows small documented floating-point differences across platforms.
- [Linux reproduction](evidence/linux-reproduction.json): all 13,543 classifications agree, with a maximum probability difference of 0.000110505; [independent Linux verification](evidence/linux-independent.json) reconciles the retrained artifact set. The [runbook](docs/RUNBOOK.md) explains the measured cross-platform tolerance.
- [Actual browser review and saved report](evidence/browser-review.json), [screenshot provenance](evidence/screenshots.json), [independent boundary review](evidence/independent-review.json), [local validation](evidence/validation.json) and [file inventory](evidence/inventory.json).

```sh
python -m unittest discover -s tests -v
node --test
python check_js.py
python -m venv .venv
# Windows: .venv/Scripts/python; Linux/macOS: .venv/bin/python
.venv/Scripts/python -m pip install -r requirements-training.txt
.venv/Scripts/python scripts/verify_study.py
.venv/Scripts/python scripts/test_verifier.py
.venv/Scripts/python scripts/test_reproduction.py
.venv/Scripts/python scripts/train.py --output runtime/reproduced
.venv/Scripts/python scripts/check_reproduction.py runtime/reproduced
```

37 Python tests include 21 retained legacy checks and 16 study/HTTP checks. Seven additional scientific-verifier mutation tests reject rehashed inconsistent artifacts and missing inventories. Five retained Node tests cover legacy file-import behaviour. CI is configured to run core checks on Linux/Windows, retrain and independently reconcile the study, and run Chromium regression/capture with Playwright 1.58.0 on Ubuntu 24.04. Browser CI saves actual screenshots, downloads and WebM recording as workflow artifacts; its execution status is separate from local browser review. [Runbook](docs/RUNBOOK.md).

## Scope

This is a local research workbench, not a production classifier, deployment platform or agricultural certification. Original code uses [MIT](LICENSE); the UCI data and derived measurement records retain [CC BY 4.0](dataset/raw/CC-BY-4.0.txt), attributed to Murat Koklu and Ilker Ali Ozkan. [Provenance](docs/PROVENANCE.md) · [Architecture and trust boundaries](docs/ARCHITECTURE.md).

The retained legacy package name is `portfolio`. Its original extraction came from [Portfolio Lab](https://github.com/Michaelhoang8/portfolio-lab) commit `ce14f2cf297c6dfbd5895b9138626b7e69530ec0`; the existing repository history is preserved and has not been backdated.

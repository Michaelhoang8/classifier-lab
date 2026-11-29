# Runbook

## Explore

Run `python run.py --port 8899`, then open the loopback URL. The original binary CSV tool is at `/legacy`. The default view uses the frozen test split. Select an off-diagonal matrix cell, open a source row, inspect contributions and training neighbours, then compare calibration and raw model results. Scatter split selection changes both plotted points and its heading/count.

The local adapter creates an empty ignored SQLite file for legacy compatibility; no study tables are stored. `--database` changes that path. Stop the owned server with Ctrl+C after review.

## Reproduce without replacing published evidence

Create a virtual environment and install `requirements-training.txt`. On Windows use `.venv/Scripts/python`; on Linux/macOS use `.venv/bin/python`.

```sh
python scripts/verify_study.py
python scripts/test_verifier.py
python scripts/train.py --output runtime/reproduced
python scripts/check_reproduction.py runtime/reproduced
python scripts/verify_study.py --artifacts runtime/reproduced --report runtime/reproduced/independent.json
```

Use the virtual environment's Python for those commands. Training fixes BLAS/OpenMP thread counts to one and records dependency/platform versions. On the retained Windows/Python 3.13 environment, a fresh process reproduced probabilities exactly. Across environments, the check requires identical source/splits/classes/predictions, probabilities within 1e-5 and metrics within 2e-6. Timestamps and measured execution times differ by design.

The default training output is `artifacts/`. To intentionally replace it, stop the preview first, run the complete qualification, review changed results and hashes, then restart. Do not run a publisher overwrite concurrently with serving. Source updates require explicit provenance/license review and new qualification; source digest mismatches fail closed.

## Tests and CI

```sh
python -m unittest discover -s tests -v
node --test
python check_js.py
```

Core tests need no scientific packages. The independent/retraining CI job installs exact training requirements. Browser CI pins Ubuntu 24.04 and Playwright 1.58.0, starts its own server, exercises actual UI/downloads, tests delayed-response handling and records WebM. Its fixture response is used only for transport cancellation testing; screenshot model results come from genuine artifacts. Local CUA review and CI execution are recorded separately.

The scientific verifier has seven mutation regressions, including deliberately rehashed mixed-source/split/prediction/confidence artifacts and missing inventories. These checks ensure a malformed bundle cannot obtain a successful reconciliation report simply by updating its file hashes. The core HTTP suite also checks a 1,001-digit integer returns 400, and `/api/study/export` returns exactly the normal study body with an attachment filename.

## Failure handling

| Failure | Response |
| --- | --- |
| Source hash changed | Restore qualified bytes or deliberately qualify a new source; do not change expected hashes blindly |
| Duplicate features with conflicting labels | Stop; inspect source records before deciding a scientific treatment |
| Training convergence warning | Training fails; investigate scaling/solver behaviour and document any method change |
| Artifact integrity mismatch | Restore or retrain the complete artifact set while preview is stopped |
| Calibration worsens test scores | Report it; do not retune using the test split |
| Outside-range edited values | Treat as hypothetical/extrapolation; no physical consistency guarantee |
| Different platform probabilities | Compare stated tolerances and classifications; do not claim byte-reproducibility |
| Empty matrix cell/filtered page | An explicit empty result is valid; no rows are invented |

There are no paid APIs, credentials, production services or employer integrations to configure.

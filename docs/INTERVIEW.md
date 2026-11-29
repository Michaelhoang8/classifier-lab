# Interview walkthrough

“I built a reproducible multiclass classification study using real seed measurements from UCI. I separated training, tuning, calibration and final evaluation, and checked exact duplicates before splitting. The workbench lets you move from a confusion-matrix error to its original measurements, exact linear decision terms and nearest training examples. I also checked the complete results using a separate parser and metric implementation.”

## Show the evidence

1. The matrix evaluates 2,035 held-out rows, with 91.89% accuracy. Click Dermason predicted as Sira: 38 actual errors, not generated examples.
2. Inspect source row 13590. The reference is Dermason; the model predicts Sira at about 85.4%. Explain that a confident error is still an error.
3. Open Decision contributions. The terms sum to the standardized linear logit margin versus the runner-up. They do not establish causality, especially because shape features are correlated.
4. Open Reliability. Temperature calibration improved its fitting partition but **worsened test log loss** slightly. Keep that outcome visible rather than claiming every added technique helped.
5. Show `evidence/independent-reconciliation.json`: all original/retained rows, split memberships and model outputs were independently checked. Show the fresh-process reproduction report separately.

## Likely questions

**Was the data synthetic?** No. UCI supplies 13,611 measured feature vectors derived from bean images. The source archive contains the measurements, not those photographs. The displayed ellipse is a schematic of measured axes.

**How did you prevent leakage?** Exact numeric duplicates share one canonical group before a deterministic stratified split. Scaling and coefficients use training only; C uses tuning; temperature uses calibration; the test split remains untouched for selection. Unknown acquisition groups cannot be ruled out because those identifiers are absent.

**Why logistic regression?** It was the prespecified interpretable family. Three regularization values were evaluated on tuning loss. A fixed random forest and training-prior baseline remain visible. Logistic accuracy was slightly higher here; this is not a universal ranking.

**What does calibration mean here?** Adjusting probability confidence with a positive scalar temperature. It is different from the survey weighting/calibration mentioned in the Numeris role. Temperature does not change the winning class.

**Why can the prior baseline have low ECE?** Its most likely class occurs at roughly its predicted frequency, but it does not distinguish specimens. Calibration and discrimination are different properties; compare accuracy, log loss, Brier and per-class errors together.

**Can this run in production?** This is a local study, not a model registry, monitoring service or field-validated classifier. Deployment would require new-domain data, operational requirements and validation of acquisition dependencies. No production or employer-data experience is implied.

Describe the work you have reviewed and can explain accurately, including assistance and limitations; do not present it as employment history or claim to have collected the original UCI measurements.

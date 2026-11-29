# Method

## Observations and isolation

The original UCI ARFF contains 13,611 positive finite feature vectors, 16 morphology features and seven labels. Source bytes are hash-verified before parsing. `AspectRation` and `roundness` preserve the publisher's actual column spelling; the interface presents readable labels without changing the model order. Area counts image pixels; no physical millimetre scale is inferred.

Float values are canonicalized by exact hexadecimal representation for grouping. Equal numeric vectors with conflicting labels fail qualification. There are 13,543 groups and 68 repeated rows in this source. The earliest source row represents each group; all member row numbers remain in the artifacts. This is a conservative leakage guard, not proof that two matching vectors originated from one physical seed.

Within each cultivar, groups are sorted by SHA-256 of a fixed seed and group digest. Cumulative floor cutpoints at 60%, 75% and 85% assign training, tuning, calibration and test. Every group belongs to exactly one partition. Counts and a split digest are retained. No split is optimized after viewing outcomes. The source provides no batch/farm/camera grouping, so these unknown dependencies cannot be excluded.

## Training and selection

StandardScaler fits only the 8,124 training rows, using population variance. Three multinomial logistic models (C=0.1, 1, 10, L-BFGS, maximum 3,000 iterations) use those same training rows. Convergence warnings fail training. The minimum tuning log loss selects C=10; ties prefer lower C. No coefficients or scaling are refitted on tuning, calibration or test.

Logistic regression is the prespecified primary family because its decision margin can be decomposed exactly. A fixed 200-tree random forest (depth 18, minimum leaf 2, square-root feature sampling, seed 1729) is a comparator, not silently discarded based on results. The baseline uses training class frequencies. All four result rows evaluate the same 2,035 test specimens.

## Probability calibration

A single temperature T minimizes multinomial log loss on 1,353 separate calibration rows. Optimization occurs in log-temperature space, bounded to T=0.25–4. The fitted T=1.038238 leaves argmax predictions unchanged. Calibration loss improves, but test log loss increases from 0.2118299 to 0.2123935 and ECE from 0.0081343 to 0.0091921. The unchanged procedure and unsuccessful held-out improvement are reported explicitly. This is not survey weighting/calibration.

## Metrics

Confusion rows are reference labels; columns are predictions. Macro F1 averages all seven class F1 scores, assigning zero for a class with neither support nor predictions. Precision/recall are null when their denominator is zero. Log loss clips the true-class probability to at least 1e-15. Multiclass Brier is the mean **sum** of squared class probability errors, not divided by the number of classes.

ECE uses ten equal-width top-confidence bins, with confidence 1.0 in the final bin. It weights absolute confidence/accuracy gaps by bin count. Bin choice and sample size affect ECE; the prior baseline has low ECE but poor discrimination. Reliability plots show occupied bins and their counts, not continuous guarantees.

Confidence thresholds are fixed descriptive values, not a selected release policy. Empty retained sets have null risk. Cohort quartiles for Area, AspectRation and Solidity come only from training values; test rows are assigned against those fixed edges. Macro F1 in a small cohort still uses all seven labels.

The 95% accuracy/F1 intervals use 300 seeded stratified bootstrap resamples of test rows, holding observed class composition fixed. They express conditional resampling uncertainty, not uncertainty across farms, cameras, years or acquisition batches. Test outcomes were not used to choose a second model family or retune temperature.

## Decision inspection

For winning class a and runner-up b, the calibrated logit margin is `(bias[a]-bias[b])/T + Σ((weight[a,j]-weight[b,j])*z[j]/T)`. The UI shows every contribution and the intercept. Their sum equals the log probability ratio within floating-point tolerance. Correlated shape features share information; these are exact algebraic terms, not causal effects or SHAP values.

Nearest neighbours use Euclidean distance in the same training-standardized feature space. Candidates come only from training; the selected numeric group is excluded. Distance is a descriptive similarity measure, not calibrated evidence that the prediction is correct.

User-edited measurements are hypothetical. Positive finite limits and training-range warnings prevent obvious invalid inputs, but independent edits can violate geometric relationships. No photograph extraction, physical specimen validation or deployment suitability is claimed.

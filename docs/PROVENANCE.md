# Provenance and licenses

Fraunces, Manrope and JetBrains Mono are bundled as unchanged variable TrueType files from the Google Fonts repository, under SIL Open Font License 1.1. [Exact immutable source URLs, SHA-256 hashes and local licences](font-provenance.json) are retained. The dark study and original CSV route load the fonts locally; neither makes a font-service request.

The UCI **Dry Bean** dataset (DOI [10.24432/C50S4B](https://doi.org/10.24432/C50S4B)) was retrieved 2026-11-29 from the official archive. Creators: Murat Koklu and Ilker Ali Ozkan. Associated publication: *Multiclass Classification of Dry Beans Using Computer Vision and Machine Learning Techniques*, 2020, DOI 10.1016/j.compag.2020.105507. UCI explicitly assigns CC BY 4.0. The original archive's ARFF and description retain the publisher's citation text; the license text is included unchanged.

Archive: 4,738,776 bytes, SHA-256 `0a64eff5be87f48c3dbbfc0a12a56c5d5b5167ef8e61cd45d69b3e7c7130c06f`. Original ARFF: 3,813,205 bytes, SHA-256 `b2a4a76a2aedfb8ed415adfc1bfc70b5f202cb00cb72e500766e364c14834014`. [Machine-readable source record](../dataset/provenance.json) includes all downloaded file hashes. The ignored ZIP also contains an XLSX copy; no image dataset is bundled or claimed.

Changes/derivations: numeric parsing; conservative exact-feature grouping; deterministic partition assignment; training-only standardization; trained models; probabilities/metrics; measurement schematics. Original raw bytes remain unchanged. Derived measurement records remain attributed under CC BY 4.0. Original project code is MIT licensed. Scientific libraries retain their upstream licenses and are installed, not vendored.

The [Numeris job record](job-source.json) was verified using the official Lever API, which returned a live posting/application URL and an October 23, 2026 creation timestamp. The hosted page returned 403 to the web reader; this access difference is recorded rather than called a successful page fetch. No employer contact or employer data was used.

The actual running-app JPEGs in `docs/screenshots/` are captured through the parent agent's CUA browser review. Their hashes/dimensions/descriptions are recorded in a manifest after capture. They are not generated mockups. The ellipse represents measured major/minor axes and is explicitly labeled as a schematic. CI separately produces actual screenshots and WebM recordings; no local automated-browser execution is claimed.

Training/evaluation artifacts expose exact feature/class ordering, source/split hashes, model parameters, dependency versions and all retained predictions. The independent verifier imports no project module. Fresh-process reproduction is semantic rather than byte-identical across platforms; measured times and generation timestamps differ.

Primary technical references: [scikit-learn logistic regression](https://scikit-learn.org/1.7/modules/linear_model.html#logistic-regression), [probability calibration](https://scikit-learn.org/1.7/modules/calibration.html), and [source UCI page](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset). The code pins scikit-learn 1.7.2 rather than relying on an unversioned latest dependency.

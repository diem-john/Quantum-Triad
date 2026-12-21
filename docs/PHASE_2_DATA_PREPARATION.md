# Phase 2 — Data preparation and validation

Phase 2 implementation was authorized on 2026-12-21. The generated dataset
is a **candidate only**. Gate 3 (researcher approval of source assumptions,
label definition, dataset identity, and frozen partitions) is mandatory
before final model training, feature selection, optimization, or calibration.

## A–B. Source audit and harmonization

The two originals in `data/raw/` remain read-only:

| Input | Required source columns | Role |
|---|---|---|
| `typhoon_data.csv` | Date, seq_id, lat, lng, wind | Historical multi-event training/validation/calibration/testing source |
| `typhoon_danas.csv` | Date & Time (UTC), Lat (°N), Lon (°E), USA Wind (kts) | Independent 2025 Danas case study |

The historical schema was confirmed from the repository. Its Date examples
are day/month/year plus hour/minute. UTC and knots are **working assumptions**
inherited from the existing pipeline and must be confirmed with the original
source/data documentation at Gate 3. Danas explicitly specifies UTC and
knots. The complete historical CSV was not transferred through the connector
in the inspection environment; the full audit runs on the checked-out
repository (CI and workstation).

Convert wind from knots to m/s using 0.51444. Valid coordinates are WGS84.
Audit invalid date, identity, latitude, longitude, nonfinite/missing wind,
nonpositive wind (including ambiguous zero in historical records), and
wind exceeding the explicit quality ceiling of 250 knots. Reject invalid
rows rather than fill. Collapse identical canonical observations; drop
all conflicting observations at a storm/timestamp. Align both sources to
the existing UTC three-hour time grid without creating interpolated values.
The historical source has an `intp` flag; its original flag distribution is
recorded, and source-provided interpolated observations may still be present.
The runner does not fill gaps. All rejections and cadence exclusions are
accounted for in the source audit. Pressure, wind radii, grade, and other
unselected source metadata are not secretly added to predictor features.

Event IDs are prefixed with source identity. Danas is a single reserved event
and the historical pool conservatively excludes whole historical events with
a valid native time range overlapping Danas' valid lifetime. This protects
against duplicate event inclusion without requiring storm names.

## C. Geography and topology

`src/grid_geometry.py` extracts the existing branch data and coordinates
into one deterministic shared component. Bus 1 is anchored at longitude
120.4400, latitude 23.4800, preserving the actual previous mapper rather than
a different remembered Chiayi centroid. Arms interpolate between the same
five anchors with no random coordinate jitter. Bus IDs 1–33 define tensor
and graph index order. WGS84 coordinates and bounded coastal exposure are
validated. The existing 32 fixed edges constitute a connected radial tree;
the three documented switchable edges are normally open for this dataset.
The full traditional tie set and electrical feasibility are not asserted.
The legacy GUI retains its previous all-branch graph semantics; it now
shares deterministic geographic positions. The final tensor edge index
contains only the 32 active radial branches in both directions.

## D–E. Physical features and proxy target

At each origin in the previously used Taiwan bounding box (21–26°N,
118–123°E), require four consecutive aligned observations including origin
and two further consecutive observations. Thus the lookback spans nine
hours and the **forecast horizon is six hours**. This deliberately
harmonizes hourly historical source samples and three-hourly Danas records;
it is not equivalent to the earlier two native-record lead time. No windows
cross gaps or event boundaries. Full per-event history, including observations
outside the origin region, may establish fatigue and the lookback.

Inputs for each bus and lookback time:

1. Rankine local wind speed (m/s), radius 30 km, decay exponent 0.5.
2. Delta wind (last observed minus first observed local wind across the
   window, repeated across its four steps, matching the earlier design).
3. Haversine distance to the storm eye (km).
4. Static coastal exposure (dimensionless, clipped to [0,1]).

The physical tensor is `(snapshot,33,4,4)`. A separate same-shaped angle
tensor uses fixed bounds 0–70 m/s, −20–20 m/s, 0–500 km, and 0–1;
clip and map linearly to [−π,π]. The bounds are historical, not fitted
on held-out data. Count lower/upper clipping by feature and dataset.
Future observations, targets and risk scores are not predictor inputs.

The synthetic target at origin + 6 h is the existing vulnerability-curve
score of local target wind (with seeded Gaussian perturbation, sigma 3 m/s,
clamped nonnegative), plus 0.40 times coastal exposure, plus a capped fatigue
penalty. Fatigue increases/decreases by one step depending on whether local
wind is at least 17 m/s, resets after gaps, and contributes 0.05 per step up
to 0.30. Target noise is deterministic by storm ID, UTC time, and seed 42.
It is **not quantum noise**. This additive score can exceed 1 and is not a
calibrated probability. At the researcher's explicit request on 2026-12-21,
**candidate v3 uses score >= 0.43**. V1 used 0.45, v2 used 0.40; the legacy
GUI had defaulted to 0.38. Only the label threshold changes: retain the
original risk scores, input features, temporal settings and seed-based
event split. The GUI default reads the candidate configuration; its
extraction remains exploratory. Bus 18's unchanged calm-wind, no-fatigue
risk floor is 0.42 (0.02 + 0.40 × 1). At 0.40 this alone labels Bus 18
positive; at 0.43 the static floor alone is insufficient. Wind and fatigue
can still produce positive labels. This remains a modeled propensity,
not an observed outage or evidence of predicted failure; review label
validity at Gate 3. The audit also reports historical 0.38 and 0.45
threshold prevalences without changing candidate labels.
No real observed bus failures are available in these source tracks.

## F. Frozen event partitions

All eligible historical snapshots are retained, without a label-dependent
snapshot budget, simulated failures, or class resampling. Deterministic
SHA-256 seed ordering allocates whole eligible storms by event counts to
60% train, 15% validation, 10% calibration, and 15% test (integer allocation,
at least one event per set). This replaces the legacy label-stratified
search: the new split never reads labels or moves events to improve held-out
prevalence. Actual snapshot fractions may differ due to storm lengths.
If any historical partition lacks a class, the candidate fails the
acceptance check. Do not change seeds to seek favorable test results.
Review counts and adequacy at Gate 3. Danas is independently stored and is
not part of any of the four historical partitions.

## G–H. Execution and reproducibility

From the updated repo root in `barbeq_final` (CPU workload; no GPU needed):

```bash
python -m pytest tests/test_phase2_data.py -v -rs
python -m scripts.prepare_phase2 --output-dir artifacts/phase2/candidate-v3
python -m scripts.prepare_phase2 --verify artifacts/phase2/candidate-v3
```

Use a new output-directory name for a new run. Existing candidates are
never overwritten. The build publishes only after structural checks and
hash verification; exit 2 means the candidate was saved but acceptance
checks failed (inspect manifest); exit 1 indicates a build/verification error.
No final model training is performed. CI runs the same preparation on the
repository's tracked raw data. The legacy UI and old benchmark commands
are exploratory, not final consumers of this candidate; later phases must
use the frozen dataset identity and partition manifest.

Output:
- `manifest.json` — code SHA, source/config hashes, file hashes, unique
  dataset identity, shapes, class counts, warnings and gate status.
- `source_audit.json`, `event_audit.csv`, `partition_audit.csv` — audit
  of inputs, rejected rows, temporal windows, counts and class proportions.
- `partition_manifest.json` — immutable whole-event split.
- `historical.npz`, `danas.npz` — physical and angle tensors, binary
  labels, ordered bus IDs, active edges, input/origin/target UTC seconds
  and event/snapshot/partition IDs. Use only the designated feature arrays.
- `*_label_audit.npz` — target risk-score audit; never use as model input.
- `*_snapshots.csv`, `*_row_features.csv` — ID-aware snapshot and last-step
  row views; latter is a separate benchmark representation, not the graph
  tensor. Only the four named radian columns are model features.
- `grid_buses.csv`, `grid_branches.csv`, `config.json` — exact mapping
  and parameters.

## Initial validation

13 dependency-light regression tests passed on the inspection environment
(Python 3.12, NumPy 2.3.5, pandas 2.2.3), including chronological sorting,
invalid/duplicate records, no gap crossing, future-input leakage guard,
Danas isolation, deterministic labels/partitions, radial graph, output
hashes, repeat-run identity and tamper rejection. The checked-in Danas
source contains 39 valid three-hour observations (38 intervals), with
11 eligible snapshots, 363 modeled bus labels (136 positive, 227 negative)
under the original v1 candidate rule. Delta wind clips 216 of its 1452 temporal
feature values; this is reported rather than silently hidden. Do not infer
classification performance from generated labels. The complete historical CI run has now passed; see the recorded results
below. Target workstation regeneration still needs to be checked.

Gate 3 requires the generated audit and the researcher's explicit approval.


## Historical candidate v1 CI validation (threshold 0.45; 2026-12-21)

[BarbeQ Validation run 50757043131](https://github.com/diem-john/Quantum-Triad/actions/runs/50757043131)
on implementation commit `32cdff7ee622258355869c5a64ee66b6ddbec8f8`
succeeded in all three jobs: core, reference (53/53 tests), and Phase 2
(13/13 data tests, complete historical build and checksum verification).
The reference job also ran the existing small legacy-fixture smoke tests;
no final model was trained on the candidate. The compact CI audit
[artifact](https://github.com/diem-john/Quantum-Triad/actions/runs/50757043131/artifacts/17419470154)
was downloaded and its seven non-manifest files matched the manifest's
checksums. Exact original audit files (not model tensors) are preserved
under [ci-candidate-v1](validation/phase2/ci-candidate-v1/manifest.json).

Candidate ID: `4bde977a44cf326bc98d9fb2f7773527db9179c2d1bc122fb4749179b60e696a`.

### Source and exclusion audit

| Metric | Historical | Danas |
|---|---:|---:|
| Raw observations | 222,547 | 39 |
| Distinct raw event IDs | 1,099 | 1 |
| Invalid/ambiguous records rejected | 84,844 | 0 |
| Exact/conflicting duplicates | 0 | 0 |
| Valid but off three-hour grid | 91,798 | 0 |
| Aligned observations | 45,905 | 39 |
| Events with in-region origin candidates | 145 | 1 |
| Eligible event IDs | 137 | 1 |
| In-region origins | 1,138 | 11 |
| Boundary-window exclusions | 86 | 0 |
| Non-contiguous-window exclusions | 5 | 0 |
| Accepted complete snapshots | 1,047 | 11 |

Historical valid native observations span 1978-11-28 through 2022-12-12;
Danas observations span 2025-07-04 through 2025-07-08, with no overlapping
historical event. Nonexclusive rejection reasons include 84,758 nonpositive
wind records and 707 out-of-range longitudes. The wind-zero policy removes
a substantial fraction of the source, and possible alternate longitude
encoding should be reviewed with source provenance rather than silently
corrected. The original interpolation flag counts are 181,879 (flag 1)
and 40,668 (flag 0), so the historical series includes source-supplied
interpolation; no interpolation was introduced by our candidate generator.

### Storm-disjoint counts (threshold 0.45)

| Partition | Storms | Snapshots | Bus labels | Positive | Negative | Positive rate |
|---|---:|---:|---:|---:|---:|---:|
| Train | 82 | 665 | 21,945 | 3,207 | 18,738 | 14.61% |
| Validation | 21 | 143 | 4,719 | 615 | 4,104 | 13.03% |
| Calibration | 14 | 83 | 2,739 | 181 | 2,558 | 6.61% |
| Test | 20 | 156 | 5,148 | 658 | 4,490 | 12.78% |
| Total historical | 137 | 1,047 | 34,551 | 4,661 | 29,890 | 13.49% |
| Independent Danas | 1 | 11 | 363 | 136 | 227 | 37.47% |

All four partitions contain both modeled classes. Actual snapshot fractions
and class balance are unequal because partitioning is whole-event and
label-blind. The calibration set has fewer independent storms and a lower
positive rate; future conformal experiments must disclose this and account
for within-storm dependence. No test/calibration resampling or selection
of a more favorable seed is permitted.

Historical tensor shape is (1047,33,4,4); Danas shape is (11,33,4,4).
Historical feature clipping counts: delta wind 152 below and 112 above
bounds; distance 1,180 above bounds; no wind-speed or exposure clipping.
Danas delta wind clips 132 below and 84 above bounds. The physical tensors
preserve unclipped values. Bounds remain predeclared pending Gate 3 review.

Candidate structural and integrity checks passed with no acceptance issues.
The workstation must regenerate the candidate and verify the hashes and
partition identities before final training. The researcher must explicitly
approve the historical timezone/wind conventions, exclusion rules, six-hour
forecast target, synthetic label threshold, and frozen split. Source
provenance remains an assumption until confirmed. No predictive accuracy,
quantum robustness, or quantum speedup is established by this dataset audit.


## Workstation v1 replication and requested label revision (2026-12-21)

The [user terminal evidence](validation/phase2/workstation-candidate-v1.json)
reports 53/53 reference tests passed (22.51 seconds) and the build and
verification summaries match each other. Every partition and case-study
count matches CI v1. The workstation dataset ID
`9ce1d3167a002c7a1ef22cf16ea061d7aec90c690977f21c9ac0db821b8581a3`
differs from the CI v1 ID above. Aggregate agreement and local verification
do not establish cross-environment byte identity; exact source/config hashes
and event membership must be compared from the v2 manifests.

The researcher requested threshold 0.40 before final dataset approval.
Candidate v1 is preserved as historical audit evidence, not selected for
training. Candidate v2 changes only the label threshold, with a regression
asserting equal features, risk scores, split mapping and monotone label
changes. The real Danas source check yields 159 positives of 363 (43.80%)
with v2, versus 136 (37.47%) previously. Bus 18's always-positive static
floor is disclosed above. Full historical v2 CI regeneration has now passed (see below). V2 was subsequently superseded by v3 before Gate 3; no final training permitted.


## Revised candidate v2 full historical CI validation (threshold 0.40)

[BarbeQ Validation run 50758836478](https://github.com/diem-john/Quantum-Triad/actions/runs/50758836478)
on implementation commit `2602a3971cee0e339e797c355940438bfea0c971` passed
all three jobs: core, reference (54/54 tests), Phase 2 (14/14 tests and
full candidate build/verify). Reviewed compact evidence is preserved in
[ci-candidate-v2](validation/phase2/ci-candidate-v2/manifest.json); every
non-manifest audit file matches its manifest checksum.

Candidate v2 ID:
`e0c39b5f8df04e22a5056dad88b2f369cabb88d94afff36b077e194c7bf39c5d`.

| Partition | Storms | Snapshots | Labels | Positive at 0.45 (v1) | Positive at 0.40 (v2) | v2 positive rate |
|---|---:|---:|---:|---:|---:|---:|
| Train | 82 | 665 | 21,945 | 3,207 | 4,310 | 19.64% |
| Validation | 21 | 143 | 4,719 | 615 | 875 | 18.54% |
| Calibration | 14 | 83 | 2,739 | 181 | 322 | 11.76% |
| Test | 20 | 156 | 5,148 | 658 | 966 | 18.76% |
| Total historical | 137 | 1,047 | 34,551 | 4,661 | 6,473 | 18.73% |
| Independent Danas | 1 | 11 | 363 | 136 | 159 | 43.80% |

CI v1/v2 comparison: the configuration differs only at risk_threshold;
both source SHA-256 hashes, source audit, exact partition manifest,
historical/Danas snapshot metadata CSVs, grid CSVs, and feature clipping
counts agree. The audit rates at 0.38 and 0.45 also agree. The compressed
label-audit NPZ byte hashes differ across CI runs (full binary arrays
were not uploaded), so byte-level score/feature identity across those
runners is not established by aggregate agreement. The new unit regression
checks array equality on identical inputs within one process. On the
workstation, compare the v1 and v2 actual feature/risk arrays and confirm
the v2 labels equal score >= 0.40 before freezing v2. Do not infer a model
performance benefit merely from higher positive prevalence.

Both classes remain present in each historical partition. The original
v1 and revised v2 candidates are separate historical candidates, superseded by v3 before Gate 3.
Source documentation assumptions and the Bus 18 static risk floor require
researcher acknowledgment. No final models have been trained.


## Candidate v3 threshold revision (2026-12-21)

The researcher explicitly chose 0.43 after reviewing the Bus 18 static
risk floor of 0.42. V1 (0.45) and v2 (0.40) remain immutable historical
audit evidence. V3 retains the 0.40 coastal coefficient and all other
methodological parameters; only the decision threshold changes. The
new regression verifies unchanged risk/feature arrays and whole-event
assignments against both previous thresholds, with monotone label changes.
A dedicated calm-wind, zero-fatigue, zero-perturbation fixture proves that
Bus 18 is positive at 0.40 and negative at 0.43 without modifying the
candidate's perturbation model.

Local dependency-light regression tests: 15/15 passed. The real Danas
source at 0.43 produces 144 positive labels of 363 (39.67%); Bus 18 is
positive at 8 of 11 origins, rather than always positive. This does not
establish real-world outage prediction. Full historical CI v3 regeneration has passed (see below). Workstation replication has since passed; Gate 3 approval remains pending.


## Candidate v3 CI validation (threshold 0.43)

[BarbeQ Validation run 50759578323](https://github.com/diem-john/Quantum-Triad/actions/runs/50759578323)
on code commit `7ab280c077824248a51a3a4d1acf4bcb18c45bf4`.
Reference, core, and Phase 2 jobs all passed. The Phase 2 job completed the 15-test suite, full historical
build and checksum verification, with no candidate acceptance issues.
The reviewed exact audit is [ci-candidate-v3](validation/phase2/ci-candidate-v3/manifest.json).

Candidate v3 ID:
`16aafa918e8446cbf501dfddddf3b6942253a3982a6123de6e2b1d5bd40ac33f`.

| Partition | Storms | Snapshots | Labels | Positives (0.45) | Positives (0.40) | Positives (0.43) | v3 rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 82 | 665 | 21,945 | 3,207 | 4,310 | 3,450 | 15.72% |
| Validation | 21 | 143 | 4,719 | 615 | 875 | 673 | 14.26% |
| Calibration | 14 | 83 | 2,739 | 181 | 322 | 207 | 7.56% |
| Test | 20 | 156 | 5,148 | 658 | 966 | 732 | 14.22% |
| Total historical | 137 | 1,047 | 34,551 | 4,661 | 6,473 | 5,062 | 14.65% |
| Independent Danas | 1 | 11 | 363 | 136 | 159 | 144 | 39.67% |

All historical partitions retain both modeled classes. Across v1/v2/v3,
the source file hashes, exact event partition manifest, tensor shapes,
and feature clipping counts agree. The config differs only in
risk_threshold. Additionally, the entire historical and Danas label-audit
NPZ checksums are identical between v2 and v3, verifying unchanged
archived risk scores for that comparison. The prior v1 risk-audit byte
hash mismatch remains documented. All seven downloaded non-manifest
audit files match the v3 manifest checksums.

Candidate v3 is the current proposal for Gate 3. Workstation
regeneration/verification has since passed; researcher approval remains required. Do not infer observed failure prevalence or
predictive performance from these synthetic labels; no final training
has started.


## Candidate v3 workstation technical acceptance (2026-12-21)

The [workstation terminal evidence](validation/phase2/workstation-candidate-v3.json)
reports a fast-forward to implementation commit `7ab280c`, all 15 data
pytest cases passed in 0.73 seconds, and successful candidate generation
and manifest verification. Both printed reports match one another and
every printed CI candidate-v3 field, including the exact identity:

`16aafa918e8446cbf501dfddddf3b6942253a3982a6123de6e2b1d5bd40ac33f`

The identity binds the SHA-256 hashes of the source inputs, configuration
and generated candidate files. This resolves the previously documented
cross-environment identity discrepancy for the selected v3 candidate.
The original v1/v2 candidates remain unselected historical evidence.

Phase 2 technical acceptance: **passed**. CI core/reference/Phase 2 jobs
also passed (reference 55/55, Phase 2 15/15). The v3 dataset has 137
historical storms, 1,047 snapshots and 34,551 modeled bus labels,
of which 5,062 are positive at the 0.43 threshold; Danas is an isolated
11-snapshot case study. No acceptance issues were reported.
Gate 3 **awaits researcher approval** of the exact v3 identity, source
assumptions (historical UTC and knots), documented record-exclusion policy,
six-hour forecast lead time, synthetic proxy labels, and frozen event split.
No final training or simulated quantum-noise experiments have started.


## Gate 3 researcher approval (2026-12-21)

The researcher explicitly authorized Phase 3 with "Proceed" in response
to the Gate 3 acceptance request. Candidate v3 is frozen as recorded in
[approved_dataset.json](../configs/approved_dataset.json); its original
manifest and audit files remain immutable. The 0.43 threshold, chronology,
frozen event split, source assumptions and proxy label interpretation were
accepted for development. Historical source provenance remains unconfirmed;
acceptance is not evidence of actual outages. See
[Phase 3 classical baseline protocol](PHASE_3_CLASSICAL_BASELINES.md).
No held-out model evaluation is authorized yet.

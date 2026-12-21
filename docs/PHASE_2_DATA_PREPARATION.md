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
calibrated probability. Score >= 0.45 defines the binary proxy label.
The 0.45 choice reconciles the earlier documented threshold with the
legacy GUI default 0.38 (at 0.38 coastal exposure alone could label a
low-wind coastal location as failed). The threshold is a candidate
methodological choice, not chosen to maximize predictive metrics.
The audit also reports both threshold prevalences without changing labels.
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
python -m scripts.prepare_phase2 --output-dir artifacts/phase2/candidate-v1
python -m scripts.prepare_phase2 --verify artifacts/phase2/candidate-v1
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
under this candidate rule. Delta wind clips 216 of its 1452 temporal
feature values; this is reported rather than silently hidden. Do not infer
classification performance from generated labels. Complete historical
counts and target-environment regression results are pending CI/workstation.

Gate 3 requires the generated audit and the researcher's explicit approval.

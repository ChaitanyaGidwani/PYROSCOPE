# PYROSCOPE — Engine B Classifier Metrics

> **All figures are measured on synthetic, physically modelled data.**
> No real satellite imagery was used. The dataset is deterministic (seed 42)
> and reproducible via `make data && make train`.

---

## Dataset

| Property | Value |
|----------|-------|
| Source | `scripts/generate_demo_data.py` — physically modelled FRP profiles |
| Window | 2026-05-27 → 2026-08-24 (90 days) |
| Total detections | 4,169 |
| Incident detections | 212 (across 4 incidents) |
| Routine detections | 3,957 |
| Sites (OSM seed) | 18 known + 1 discovered by Engine A |
| Incidents injected | 4 (see below) |

### Incident Summary

| ID | Label | Site | Baseline FRP | Peak FRP | Signature |
|----|-------|------|-------------|----------|-----------|
| I1 | Flare blowout | FL03 (flare) | 12.1 MW | 140 MW | Step change, z-score trigger |
| I2 | Mine fire | *new site* | 0 MW | 18 MW | Persistent fire, Engine A discovery |
| I3 | Kiln collapse | BK02 (kiln) | 5.8 MW | 55 MW | Centroid drift 620 m |
| I4 | Smelter breach | ST01 (smelter) | 46 MW | 124 MW | SO₂ co-signal |

---

## Evaluation Scheme

**Leave-one-incident-out cross-validation, 4 folds.**

Each fold holds out all detections belonging to one incident. Routine
detections are split into 4 contiguous time blocks. The decision threshold
is selected on each fold's own training rows (max F1).

This is the most demanding evaluation: the model has *never seen a single
detection* from the incident it is asked to classify. It tests whether the
classifier generalises across incident types, not whether it memorises them.

---

## Out-of-Fold Results (Aggregated)

| Metric | Value |
|--------|-------|
| **Precision** | **0.7143** |
| **Recall** | **0.4481** |
| **F1** | **0.5507** |
| **ROC-AUC** | **0.8756** |

### Confusion Matrix

|  | Predicted Routine | Predicted Accident |
|--|------------------:|-------------------:|
| **Actual Routine** | TN = 3,919 | FP = 38 |
| **Actual Accident** | FN = 117 | TP = 95 |

- **38 false positives on 3,957 routine detections** (0.96% FPR)
- **0 false alerts on routine detections** in the final shipped model's
  full-replay audit (because the shipped model was trained on all incidents)

---

## Per-Fold Breakdown

| Fold | Held-out | Threshold | Test N | Precision | Recall | F1 |
|------|----------|-----------|--------|-----------|--------|-----|
| 1 | I1 (flare blowout) | 0.14 | 1,011 | 0.950 | 0.905 | 0.927 |
| 2 | I2 (mine fire) | 0.05 | 1,124 | 0.969 | 0.467 | 0.630 |
| 3 | I3 (kiln collapse) | 0.12 | 1,020 | 0.271 | 0.419 | 0.329 |
| 4 | I4 (smelter breach) | 0.11 | 1,014 | 0.000 | 0.000 | 0.000 |

### Interpretation

- **I1 (flare blowout)** is the easiest: large, sudden FRP step at a
  low-variance site. 90.5% of incident detections recalled.
- **I2 (mine fire)** has many detections (135) but the pattern — gradual
  FRP climb at an unknown location — is harder. 47% recall.
- **I3 (kiln collapse)** is caught partly by centroid drift (Engine C),
  but Engine B alone is weak (27% precision). This is correct: the
  collapse makes the FRP *drop* before the migrated fire spikes.
- **I4 (smelter breach)** is invisible to the tabular classifier because
  the smelter's high baseline absorbs the spike. The SO₂ co-signal
  (Engine C) is the intended detection path, not Engine B.

> [!NOTE]
> Fold 4 returning 0/0/0 is *expected behaviour*, not a bug. The smelter
> breach sits at a site with baseline FRP 46 MW. A spike to 124 MW is
> only z ≈ 3.8 at that site — below the Engine C threshold of 5.0 in
> the tabular features alone. The system is designed to catch I4 through
> the SO₂ co-signal path, which is wired through Engine C, not B.

---

## Feature Importance (LightGBM Gain)

| Rank | Feature | Gain |
|------|---------|-----:|
| 1 | `swir_nhi_delta` | 68,086 |
| 2 | `frp_ratio` | 2,969 |
| 3 | `dist_nearest_site_m` | 2,690 |
| 4 | `frp_mw` | 1,900 |
| 5 | `frp_delta` | 1,179 |
| 6 | `persistence` | 905 |
| 7 | `brightness_ti4` | 775 |
| 8 | `so2_anomaly_flag` | 349 |
| 9 | `brightness_ti5` | 278 |
| 10 | `day_of_week` | 140 |

---

## Shipped Model

The model served by the API was trained on **all detections including all
four incidents** (threshold = 0.10). The out-of-fold figures above describe
the **cross-validation models**, not the shipped one.

In full-replay audit, the shipped model produces **0 false alerts** on
3,957 routine detections — but this is because it has seen all four
incidents during training. The out-of-fold numbers are the honest estimate.

---

## Caveats

> [!IMPORTANT]
> 1. **Only four incidents exist.** Each fold's estimate rests on a single
>    event. With real multi-year FIRMS data, both the diversity and the
>    sample size would improve.
>
> 2. **Sentinel-2 and Sentinel-5P layers are synthetic.** They were
>    generated from the same ground truth as the labels, so their measured
>    feature importance (especially `swir_nhi_delta`) is optimistic by
>    construction. Real imagery would be noisier.
>
> 3. **The data is deterministic.** `make data` with `SEED=42` reproduces
>    these exact figures. A different seed produces a different dataset
>    and different metrics.

---

*Generated from `data/engine_b_metrics.json` and `data/incidents_truth.json`.*

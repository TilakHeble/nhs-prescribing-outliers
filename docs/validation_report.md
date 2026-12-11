# Validation report: NHS prescribing outliers

All tables are in `outputs/tables/`. Alert rate is the top 1% (61 of 6,080 practices) throughout.

## 1. Data checks (`data_checks.csv`, 11 of 11 pass)

* For September 2024, March 2025 and August 2026, the sum of our practice-level rows equals NHSBSA's national
  `SUM(items)` and `SUM(actual_cost)` exactly. This confirms the SQL aggregation and the schema handling.
* Items in profile sections never exceed practice totals.
* The list-size file sums to NHS England's published total of 62,878,777 registered patients (1 November 2026).
* The 6,080 kept practices account for 98.3% of 2025-26 items.
* **Unit tests** (`tests/test_core.py`, 21 pass):
  * query generation for both schemas;
  * CLR properties;
  * measure arithmetic;
  * the adjusted profile is invariant to doubling volume;
  * the change profile is zero for an unchanged mix;
  * every injection type alters counts;
  * the change detector catches a planted spike;
  * every detector ranks an obvious outlier above 99% of the data.

## 2. Synthetic anomalies (`synthetic_results.csv`, `synthetic_results_change.csv`)

Recall when 1% of practices are flagged (400 injected practices per type):

| Detector | x3 | x2 | New area | Substitution | 5 x 1.5 |
|---|---|---|---|---|---|
| **Different from others** | | | | | |
| PCA reconstruction error | 16% | 2% | 21% | 10% | 4% |
| One-class SVM | 10% | 7% | 8% | 9% | 8% |
| Ensemble | 2% | 2% | 3% | 3% | 3% |
| Others | 2-5% | 1-3% | 2-8% | 2-5% | 2-4% |
| **Changed from own previous year** | | | | | |
| Change ensemble (max z + PCA residual) | **92%** | **82%** | **74%** | **86%** | **93%** |
| PCA reconstruction error | 86% | 79% | 62% | 89% | 99% |
| Max robust z | 93% | 66% | 79% | 61% | 62% |
| Autoencoder | 33% | 16% | 32% | 17% | 90% |
| Robust z (RMS) | 26% | 9% | 27% | 26% | 78% |
| Isolation forest, LOF, k-NN | 5-20% | 2-6% | 13-24% | 1-7% | 22-48% |

False alarms on the same practices without injection are 0.8-2.0%.

**Interpretation.**
* **Cross-sectionally,** injected practices move up the ranking (AUC vs their clean selves 0.55-0.83) but rarely reach
  the top 1%, which is held by structurally different practices. The median between-practice spread of one section's
  log ratio is 0.40 (a factor of about 1.5) after adjustment.
* **Year on year,** the spread is 0.13, three times smaller. Detectors that target concentrated deviations (max z, PCA
  residual) then work very well. Averaging detectors (RMS z, isolation forest, LOF, k-NN) dilute a single-section
  change across 94 dimensions and do poorly.

## 3. Persistence of cross-sectional flags (`persistence.csv`)

| Detector | Rank correlation, Y1 vs Y2 | Top 1% flagged again | Top 1% within next year's top 5% |
|---|---|---|---|
| Robust z | 0.93 | 90% | 100% |
| Isolation forest | 0.92 | 87% | 100% |
| LOF | 0.85 | 84% | 100% |
| Ensemble | 0.92 | 80% | 98% |
| PCA residual | 0.86 | 74% | 100% |
| MCD | 0.80 | 56% | 77% |
| One-class SVM | 0.82 | 54% | 92% |
| Max z | 0.80 | 52% | 66% |

The high stability is consistent with structural causes: the population or model of care.

## 4. Agreement between detectors

* Rank correlations of scores range from 0.41 (one-class SVM vs PCA residual) to 0.95 (robust z vs isolation forest);
  see `detector_spearman.csv`.
* Jaccard overlap of top-1% lists is 0.04-0.72 (`detector_top1pct_jaccard.csv`). Max z is the most distinct (0.04-0.23).

## 5. External quality measures

**Cross-sectional** (`measure_concordance.csv`, `measure_lift_flagged.csv`):
* AUC for "worst 5% on 3 or more of 18 measures" is 0.54-0.59 across detectors (ensemble 0.58).
* Flagged practices average 1.34 worst-5% measures against 0.90 for others.
* Lift is highest for:
  * non-preferred NSAIDs (4.3x);
  * gabapentinoids (3.4x);
  * hypnotics (3.4x);
  * SABA overuse (2.7x);
  * gluten-free food (2.3x).
* Lift is 1 or below for several low-priority cost measures.

**Change** (`change_measure_lift.csv`). Practices flagged for change are more often among the largest 5% of
year-on-year measure moves for:
* gabapentinoids (4.4x);
* strong opioids (4.1x);
* hypnotics (3.7x);
* SABA (2.3x);
* trimethoprim (2.0x).

But an AUC for "2 or more large measure moves out of 19" is 0.49. Most measure moves happen in practices whose
overall section mix did not change much: many measures are within-section substitutions (brand vs generic, one NSAID
vs another) that a section-level profile cannot see. **Change detection on sections and measure monitoring are
complements, not substitutes.**

## 6. Who is flagged

* **Cross-sectional top 20:**
  * student health services (Bristol, Leeds, Sheffield, King's College);
  * care-home practices (Greater Manchester, Ealing, south-east London);
  * a homeless practice (Dr Hickey Surgery);
  * special-allocation schemes;
  * very small practices.
* **Cross-sectional anomaly types** (top 3%, k = 3 by silhouette):
  * mental-health-heavy with few vaccines (58);
  * cardiometabolic-heavy (102);
  * student practices (22).
* **Change top 20** (`top_changers.csv`), mostly ordinary practices with a large shift in one area:
  * HRT up by half (The Deepings, Humbleyard);
  * vitamins and minerals doubled (Litcham);
  * local anaesthetics and dressings up tenfold (Cleggs Lane);
  * vaccines moving onto or off prescriptions (Hereford, Grovehurst, Clapton).
* **Restructures:** 9.8% of change flags have total items moving by more than 30%, against 0.6% of all practices.
* **Overlap:** only 5 practices are flagged by both framings.

## 7. Known weaknesses and monitoring

1. Use a mid-period list-size snapshot when available. The November 2026 snapshot post-dates the data.
2. Section-level change misses within-section substitution. Pair it with chemical-level measures.
3. Recording changes (vaccines, dressings supply routes) should be filtered or annotated before alerts go out.
4. **Recommended operation:**
   * rerun the change framing quarterly on rolling 12-month windows;
   * track the share of flags that reviewers mark "explained" (population, merger, recording) or "actionable";
   * use that feedback as the first labels for a future semi-supervised model.

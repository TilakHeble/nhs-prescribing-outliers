# Model development document: NHS prescribing outliers

| | |
|---|---|
| **Purpose** | Flag GP practices whose prescribing is unusual compared with other practices, or changed compared with their own previous year, for medicines-optimisation review |
| **Model type** | Unsupervised anomaly detection: ten detectors on a demographically adjusted prescribing profile, plus a year-on-year change profile |
| **Population** | 6,080 English GP practices (at least 1,000 registered patients and 1,000 items a month in at least 10 of 12 months), 98% of all items |
| **Periods** | Y1 = September 2024 to August 2025; Y2 = September 2025 to August 2026 (main year) |
| **Alert rate** | Top 1% of practices (61) for each framing |
| **Code** | `src/prescribing_outliers/` (`download`, `build`, `detect`, `experiments`) |

## 1. Data

| Source | Use |
|---|---|
| NHSBSA English Prescribing Dataset with SNOMED codes, 24 monthly tables | Items and actual cost by practice, BNF section and measure |
| NHS England, Patients Registered at a GP Practice, November 2026 (quinary age by sex, and the practice mapping) | List size, 16 age-sex band shares, PCN and ICB, and the definition of a GP practice |
| OpenPrescribing measure definitions (github.com/ebmdatalab/openprescribing) | Basis for 20 validation measures |

**Extraction.** Each monthly EPD file is 7-8 GB. Its download is served from a storage domain that this workspace cannot
reach, so the aggregation runs inside NHSBSA's SQL API (BigQuery). One query per month returns one row per practice
with about 220 columns: `SUM(CASE WHEN section = ... THEN items END)` for 88 drug sections and 5 appliance chapters,
the numerators and denominators of 20 measures, and totals. This keeps the result under the API's 32,000-row inline
limit.

Two schema changes are handled:
* code columns were renamed in August 2025 (`BNF_CHEMICAL_SUBSTANCE` → `BNF_CHEMICAL_SUBSTANCE_CODE`, `BNF_CODE` →
  `BNF_PRESENTATION_CODE`), detected by a one-row query per month;
* numeric fields were stored as text in March 2025, handled with `SAFE_CAST`.

**Checks** (`scripts/validate.py`, 11 of 11 pass):
* practice rows sum exactly to NHSBSA's national item and cost totals in three test months;
* list sizes sum to the published England total (62,878,777).

## 2. Profile

**Sections.** 88 drug sections in BNF chapters 1-15 used by at least about 2,500 practices a month, 5 appliance and
preparation chapters (19-23), and an "other" bucket: 94 count columns in all.

**Demographic adjustment (`AdjustedProfile`):**
1. **Expected items.** For each section, a Poisson GLM of items per patient on the 16 age-sex band shares, weighted by
   list size (L2 penalty 1e-4). Expected items E_j = predicted rate x list size.
2. **Volume.** Volume = log(total observed / total expected): how much a practice prescribes overall for its population.
   This is one feature.
3. **Mix.** E is rescaled to the practice's observed total, and for each section L_j = log((O_j + 5) / (E_j + 5)). The
   pseudo-count 5 shrinks small sections towards "as expected", in the spirit of funnel-plot limits.
4. **Scaling.** Each of the 94 features is robustly standardised (median, MAD x 1.4826) across practices.

Age and sex explain up to 66% of between-practice variation in items per patient (sex hormones, anticoagulants,
glaucoma), and almost none for locally organised sections.

A demographics-blind **composition profile** (CLR of item shares, pseudo-count 0.5, robust standardisation) is kept for
comparison. Rank correlation of ensemble scores with the adjusted profile is 0.93. 19 of the 61 unadjusted top-1%
practices drop out after adjustment.

**Change profile (`ChangeProfile`).** For each section, the change in log share between Y1 and Y2, divided by its
Poisson standard error sqrt(1/(O1 + 2) + 1/(O2 + 2)). Each is then centred on the national median change (which
removes national trends) and divided by its robust spread across practices. The median spread is about 1.8 standard
errors: over-dispersion.

## 3. Detectors (`detect.py`)

All detectors share `fit(Z)` / `score(Z)` (higher = more unusual) and are fitted on the reference practices.

| Detector | Details |
|---|---|
| Robust z (RMS) | root-mean-square of robust z, clipped at 10 |
| Max robust z | largest |z| in any one section: for sparse anomalies |
| PCA reconstruction error | squared residual after 80% variance (42 components) |
| Robust Mahalanobis | MCD (support 0.75) on the first 20 principal components |
| Isolation forest | 500 trees, 512 samples per tree |
| Local outlier factor | k = 35, on 30 principal components, novelty mode |
| k-NN distance | mean distance to 10 neighbours, 30 principal components |
| One-class SVM | RBF, nu = 0.02, 30 standardised principal components |
| Autoencoder | MLP 94-48-12-48-94, tanh, early stopping |
| Ensemble | mean percentile rank of robust z, PCA residual, MCD, isolation forest, LOF |
| Change ensemble | mean percentile of max z and PCA residual on the change profile |

The change ensemble's members were chosen from the synthetic results (section 4), so its synthetic recall is slightly
optimistic. The individual members' rows are unbiased.

## 4. Evaluation design (`experiments.py`)

**1. Synthetic injection.**
* 400 practices are held out, and the profile and detectors are fitted on the rest.
* Five anomaly types are injected into the held-out practices' counts:
  * one section x3;
  * one section x2;
  * a new area at 4x the national median share;
  * 50% of one section substituted into another;
  * five sections x1.5.
* Metrics:
  * recall at the 99th percentile of reference scores;
  * false alarms on the same practices without injection;
  * AUC injected vs clean.
* The same design is used for the change framing, injecting into Y2 against the practice's real Y1.

**2. Persistence.** Detectors fitted separately on Y1 and Y2. Rank correlation between years, and the share of Y1's
top 1% that is in Y2's top 1% and top 5%.

**3. External measures.**
* Cross-sectional: the worst 5% on each of 18 usable measures (ratio measures need a denominator of 50 or more). Count
  per practice; AUC for 3 or more; lift per measure for flagged practices.
* Change: the largest 5% absolute year-on-year moves per measure; lift for practices flagged for change.

**4. Explanation.**
* For each flagged practice, the top three |z| drivers.
* For cross-sectional flags, the £ value of items above demographic expectation in sections with z > 3, at national
  cost per item.
* For change flags, the £ value of increases relative to the practice's Y1 mix.
* The top 3% of cross-sectional anomalies are clustered (k-means, k by silhouette) into recurring types.

## 5. Results summary

See the [validation report](validation_report.md). In short:
* **Cross-sectional detection:** finds stable special populations. It catches at most 21% of injected anomalies (best
  detector, best anomaly type).
* **Change detection:** catches 74-93% of injected anomalies with 1.5% false alarms. Its flags are about 4 times as
  likely to show the biggest moves in gabapentinoid, opioid and hypnotic prescribing.

## 6. Limitations

* **List sizes are a single November 2026 snapshot.** Practices that merged, split or grew fast during 2024-26 are
  mis-adjusted. Volume changes over 30% are flagged as "possible restructure".
* **Sections are coarse.** BNF sections hide changes within a section (one statin swapped for another). The measures
  partly cover this.
* **Recording changes look like clinical changes.** Examples are vaccines moving to or from prescriptions, and
  dressings moving to a formulary supply route.
* **No ground truth.** Synthetic anomalies are idealised. Real prescribing problems can be gradual, spread across many
  drugs, or invisible at section level.
* **Ecological data.** A flag describes a practice, not a prescriber or a patient.

## 7. Reproduction

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m prescribing_outliers.download     # 24 SQL queries to NHSBSA, ~15 min
# list sizes: download gp-reg-pat-prac-quin-age.zip and gp-reg-pat-prac-map.zip from NHS England's
# "Patients Registered at a GP Practice" page into data/raw/list_size/ and unzip
PYTHONPATH=src python -m prescribing_outliers.build
PYTHONPATH=src python -m prescribing_outliers.experiments  # ~6 min
python scripts/validate.py && python scripts/make_figures.py
```

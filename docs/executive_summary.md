# Which GP practices prescribe unusually, and which have changed?

*Executive summary. Details in the [model development document](model_development_document.md) and
[validation report](validation_report.md).*

## The question

English GP practices issue about **1.27 billion prescription items a year, costing £10.7bn**. Every Integrated Care
Board has a medicines-optimisation team that needs to know where to look:
* which practices prescribe in a way that stands out;
* which have recently changed course.

There is no list of "bad" practices to learn from, so this is an **anomaly-detection** problem. Can unsupervised models
find practices worth a conversation, and how would we know if they work?

## How it was tested

* **Data:**
  * every prescription from 6,080 GP practices, September 2024 to August 2026 (NHSBSA English Prescribing Dataset,
    about 18 million rows a month), aggregated in NHSBSA's own SQL API;
  * registered patients by age and sex (NHS England).
* **Profile:** items in 93 BNF sections, compared with what the practice's own population (16 age-sex bands) would
  receive at national rates, with shrinkage for small numbers.
* **Two framings:**
  1. **Different from others:** each practice against all practices;
  2. **Changed from itself:** each practice's 2025-26 mix against its own 2024-25 mix, scaled by Poisson noise and
     over-dispersion.
* **Ten detectors:**
  * robust z and max z;
  * PCA reconstruction error;
  * robust Mahalanobis (MCD);
  * isolation forest;
  * local outlier factor;
  * k-NN distance;
  * one-class SVM;
  * an autoencoder;
  * a rank ensemble.
* **Three tests without labels:**
  * synthetic anomalies injected into real practices;
  * year-to-year persistence;
  * 20 OpenPrescribing-style quality measures that the detectors never see.

## The answer

| Injected anomaly (400 practices, 1% of practices flagged) | Caught vs other practices (best detector) | Caught vs own previous year |
|---|---|---|
| One BNF section tripled | 16% | **92%** |
| One section doubled | 7% | **82%** |
| A new area of prescribing | 21% | **74%** |
| Half of one section switched to another | 10% | **86%** |
| Five sections each +50% | 8% | **93%** |

**Five findings:**

1. **Comparing a practice with others mostly finds special populations.** The most unusual practices, flagged year
   after year (90% again the next year for robust z), are:
   * student health services;
   * care-home practices;
   * homeless and special-allocation services;
   * very small practices.

   They are clinically explicable even after adjusting for age and sex. A medicines team knows them already.
2. **Practices differ so much that a doubling is invisible.** Between practices, a single section varies by a factor
   of about 1.5 even after demographic adjustment. A doubling of one drug area does not make a practice stand out.
3. **A practice is its own best control.** Year-on-year noise within a practice is about three times smaller than the
   variation between practices. Judged against its own history, the same injected anomalies are caught **74-93%** of
   the time, with 1.5% false alarms.
4. **Change flags line up with dependence-forming drugs.** Practices flagged for change are about **4 times** as likely
   to have had one of the biggest moves in gabapentinoid (4.4x), strong-opioid (4.1x) and hypnotic (3.7x) prescribing.
   These are quality measures the detector never saw.
5. **Not every change is clinical.** The top changers include:
   * genuine shifts: HRT up by half, vitamin and mineral prescribing doubled, dressings and local anaesthetics up tenfold;
   * operational changes: flu vaccines moving onto or off prescriptions;
   * likely mergers: 10% of flagged practices against 0.6% of all practices, marked for exclusion.

## How much to trust it

* **Detectors disagree on the details.** Rank correlations are 0.4-0.95, but the top-1% lists overlap far less (Jaccard
  0.04-0.72). The ensemble is a stable middle ground.
* **"Different" is weakly linked to "worse".** Flagged practices are 2-4 times more often in the worst 5% on NSAIDs,
  gabapentinoids, hypnotics and SABA inhalers. But overall agreement with quality measures is modest (AUC 0.54-0.59),
  because a homeless-health practice *should* prescribe differently.
* **The synthetic test is a controlled proxy.** Real problems may be subtler, or spread across many drugs.
* **The list sizes are a November 2026 snapshot**, after the study period. Practices that grew or shrank fast are adjusted less well.

## Recommendations

1. **Run two lists, for two purposes.**
   * A yearly *context* list ("different from others"): confirm each special population is known and commissioned for.
   * A quarterly *alert* list ("changed from itself"): practices where something new is happening.
2. **Use change detection as the alert.** It is far more sensitive, ignores stable populations, and links to
   dependence-forming drug moves.
3. **Exclude restructures and recording changes first.** Practices whose total items move by more than 30%, and changes
   confined to vaccines or appliances, are usually administrative.
4. **Explain every flag.** Each flagged practice comes with its top drivers (section, direction, items before and after)
   and the £ value of the largest increases, so a pharmacist can see within a minute whether to pick up the phone.

*Data: NHS Business Services Authority, English Prescribing Dataset (September 2024 to August 2026); NHS England,
Patients Registered at a GP Practice (November 2026). Open Government Licence v3.0. Quality-measure definitions adapted
from OpenPrescribing (Bennett Institute, University of Oxford).*

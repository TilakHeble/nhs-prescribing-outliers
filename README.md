# NHS prescribing outliers: which GP practices are different, and which have changed?

[![tests](https://github.com/TilakHeble/nhs-prescribing-outliers/actions/workflows/tests.yml/badge.svg)](https://github.com/TilakHeble/nhs-prescribing-outliers/actions/workflows/tests.yml)

**Live dashboard:** https://nhs-prescribing-outliers.streamlit.app/

English GP practices issue about **1.27 billion prescription items a year (£10.7bn)**. Every Integrated Care Board's
medicines-optimisation team has to decide which of its practices to talk to, with no labelled examples of "bad"
prescribing. This project applies **unsupervised anomaly detection** to every prescription from 6,080 practices
(September 2024 to August 2026), adjusted for each practice's registered population. It then asks the hard question:
**how do we know the detectors work?**

![Synthetic anomalies](outputs/figures/synthetic_recall.png)

## Key results

| Injected anomaly (1% of practices flagged) | Caught vs other practices (best of 10 detectors) | Caught vs its own previous year |
|---|---|---|
| One BNF section tripled | 16% | **92%** |
| One section doubled | 7% | **82%** |
| New area of prescribing | 21% | **74%** |
| Half of one section switched to another | 10% | **86%** |
| Five sections each +50% | 8% | **93%** |

* **Different-from-others finds special populations:** student health services, care-home practices, homeless and
  special-allocation services. They are flagged again 80-90% of the time the next year and are clinically explicable
  even after age-sex adjustment.
* **Practices differ so much that a doubling is invisible cross-sectionally.** One section varies by a factor of about
  1.5 between practices, but only by a third of that year on year within a practice.
* **A practice is its own best control.** Comparing each practice with its previous year, using Poisson-scaled change
  with over-dispersion, catches 74-93% of injected anomalies at a 1.5% false-alarm rate.
* **Change flags line up with dependence-forming drugs** the detector never saw. Flagged practices are about 4 times as
  likely to have had the biggest moves in gabapentinoid (4.4x), strong-opioid (4.1x) and hypnotic (3.7x) prescribing.
* **Honest about limits:**
  * "different" is only weakly linked to "worse" on quality measures (AUC 0.54-0.59);
  * section-level change misses within-section substitutions;
  * 10% of change flags are likely practice mergers. They are marked for exclusion.

Read the [executive summary](docs/executive_summary.md), the [model development document](docs/model_development_document.md)
and the [validation report](docs/validation_report.md).

## What makes it different

* **Big data without downloading it.** Each monthly file is 7.5 GB (18 million rows). The aggregation is pushed into
  NHSBSA's own SQL API: one wide `SUM(CASE ...)` query per month returns one row per practice with 94 BNF sections and 20
  quality measures. The pipeline handles two schema changes in the source (renamed columns, numbers stored as text), and
  matches NHSBSA's national totals exactly.
* **A fair profile:**
  * compositional (log-ratio) treatment of prescribing shares;
  * indirect standardisation by Poisson regression on 16 age-sex bands;
  * funnel-plot-style shrinkage, so small numbers can't look dramatic.
* **Ten detectors from five families:**
  * statistical: robust z, max z, PCA reconstruction error, MCD Mahalanobis;
  * tree: isolation forest;
  * density and distance: LOF, k-NN;
  * kernel: one-class SVM;
  * neural: autoencoder;
  * combined: rank ensembles.

  All share one interface, and are compared on agreement, stability, synthetic recall and external measures.
* **Evaluation without labels, done properly:**
  * synthetic anomalies of five kinds injected into real practices, with matched clean controls;
  * year-to-year persistence;
  * 20 OpenPrescribing-style quality measures held back entirely from the models.
* **Two framings for two jobs:**
  * a yearly *context* list (who is different);
  * a quarterly *alert* list (who changed), with drivers, before-and-after items and £ for every flag.

## Repository

```
src/prescribing_outliers/  download (NHSBSA SQL API), build (annual practice tables), detect (profiles + 10 detectors), experiments
scripts/                   figures, data checks, notebook builders
notebooks/                 01-05: data -> fair profiles -> who is different -> synthetic test -> who changed
app/                       Streamlit dashboard: change alerts, unusual profiles, practice explorer, evaluation
docs/                      executive summary, model development document, validation report
outputs/                   tables, figures, fitted detectors
tests/                     unit tests
```


## Reproduce

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m prescribing_outliers.download      # 24 SQL queries to NHSBSA (~15 min)
# list sizes: from NHS England "Patients Registered at a GP Practice", download gp-reg-pat-prac-quin-age.zip and
# gp-reg-pat-prac-map.zip into data/raw/list_size/ and unzip them
PYTHONPATH=src python -m prescribing_outliers.build
PYTHONPATH=src python -m prescribing_outliers.experiments   # ~6 min
python scripts/validate.py && python scripts/make_figures.py
python scripts/build_notebooks.py
pytest
streamlit run app/streamlit_app.py
```

The monthly practice aggregates (`data/raw/`) are not committed. `data/processed/` and `outputs/` are, so the notebooks,
documents and dashboard run without them.

## Data

* **NHS Business Services Authority:** *English Prescribing Dataset (EPD) with SNOMED code*, September 2024 to August 2026.
* **NHS England:** *Patients Registered at a GP Practice*, November 2026.
* Both are published under the Open Government Licence v3.0.
* Quality-measure definitions are adapted from [OpenPrescribing](https://openprescribing.net) (Bennett Institute for
  Applied Data Science, University of Oxford).

## Related projects

* [UK council financial resilience](https://github.com/TilakHeble/uk-council-financial-resilience): clustering councils into archetypes, tested against later bailouts.
* [MOT failure risk](https://github.com/TilakHeble/uk-mot-failure-risk): gradient-boosted trees on 39 million MOT tests.
* [England river health](https://github.com/TilakHeble/england-river-health): tree-based models of river ecological status.
* [Cancer drug response](https://github.com/TilakHeble/cancer-drug-response): regularised regression when genes outnumber samples.
* [UK GDP nowcast](https://github.com/TilakHeble/uk-gdp-nowcast): regularised regression in real time.
* [NHS readmission risk](https://github.com/TilakHeble/nhs-readmission-risk): logistic regression for 30-day readmissions.
* [UK credit stress engine](https://github.com/TilakHeble/uk-credit-stress-engine): linear regression for bank credit losses.

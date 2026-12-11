"""Build and execute the analysis notebooks in notebooks/.

    python scripts/build_notebooks.py            # all
    python scripts/build_notebooks.py 03 05      # selected
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nbtools import code, md, write_and_run  # noqa: E402

NB = Path(__file__).resolve().parents[1] / "notebooks"

SETUP = code("""
import sys, json, warnings
from pathlib import Path
ROOT = Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display
pd.set_option("display.width", 170); pd.set_option("display.max_columns", 30); pd.set_option("display.precision", 3)
pd.set_option("display.max_colwidth", 70)
T = ROOT / "outputs" / "tables"; FIG = ROOT / "outputs" / "figures"; PROC = ROOT / "data" / "processed"
meta = json.loads((T / "meta.json").read_text())
y1 = pd.read_parquet(PROC / "practices_Y1.parquet"); y2 = pd.read_parquet(PROC / "practices_Y2.parquet")
""")

N01 = [
    md("""
# 01. Data: every prescription written by English GP practices, 2024-2026

**Question for the project:** which GP practices prescribe in a way that stands out, and which have recently
*changed* how they prescribe? NHS medicines-optimisation teams in every Integrated Care Board (ICB) ask this.
They have about 6,000 practices, more than a billion items a year, and no list of "bad" practices to train on.
This is an **anomaly-detection** problem.

**Data:**
* **NHSBSA English Prescribing Dataset (EPD):** one row per practice x presentation x month, about 18 million rows
  (7.5 GB) a month. The file download is hosted on a storage domain this workspace cannot reach. Instead,
  `prescribing_outliers.download` pushes the aggregation into NHSBSA's SQL API. A single query per month returns one row
  per practice with items and cost in 93 BNF sections and appliance chapters, plus the numerators and denominators of
  20 quality measures. 24 months take about 15 minutes.
* **NHS England, Patients Registered at a GP Practice (November 2026):** list size by 5-year age band and sex. Used
  for demographic adjustment, per-1,000-patient measures, and to define which organisations are GP practices.

Two schema changes had to be handled:
* in August 2025 the code columns were renamed;
* in March 2025 the numbers were stored as text.
"""),
    SETUP,
    code("""
print(f"Y1 (Sep 2024 - Aug 2025): {len(y1):,} practices, {y1.items_total.sum()/1e6:,.0f}m items, £{y1.cost_total.sum()/1e9:.2f}bn")
print(f"Y2 (Sep 2025 - Aug 2026): {len(y2):,} practices, {y2.items_total.sum()/1e6:,.0f}m items, £{y2.cost_total.sum()/1e9:.2f}bn")
y2[["list_size", "items_total", "cost_total", "n_chemicals_mean"]].describe(percentiles=[.05, .5, .95]).T
"""),
    md("""
**Which organisations count as GP practices:** practices on NHS England's registered-patient list with at least 1,000
patients, prescribing in at least 10 of 12 months and averaging at least 1,000 items a month. About 10,200 prescribing
organisations appear in the EPD; the 6,080 practices kept account for 98% of items. The rest are out-of-hours services,
walk-in centres, community services and closing practices.

## Where the items go
"""),
    code("""
from prescribing_outliers.detect import PROFILE_COLS
names = pd.read_csv(ROOT / "data/reference/bnf_sections.csv", dtype=str).set_index("code").name
share = (y2[PROFILE_COLS].sum() / y2[PROFILE_COLS].sum().sum()).sort_values(ascending=False)
share.index = [names.get(c.replace("i_", ""), c) for c in share.index]
ax = (share.head(15)[::-1] * 100).plot.barh(color="#2a78d6", figsize=(7, 4.5))
ax.set_xlabel("% of all items, 2025-26"); ax.set_title("Top 15 of 94 profile sections", loc="left"); plt.show()
"""),
    md("""
## Quality measures (held back for validation)

These 20 measures are adapted from [OpenPrescribing](https://openprescribing.net)'s published definitions. Ratio
measures compare two groups of drugs (for example, trimethoprim against nitrofurantoin). Cost and item measures are per
1,000 patients. **None of them is used to build the anomaly profiles.** They are only used afterwards, to ask whether
flagged practices also look different on recognised quality indicators.
"""),
    code("""
from prescribing_outliers.download import MEASURES
pd.DataFrame([(k, v[3], "ratio" if v[1] else f"{v[2]} per 1,000 patients") for k, v in MEASURES.items()],
             columns=["measure", "description", "type"])
"""),
]

N02 = [
    md("""
# 02. Building a fair prescribing profile

Before asking "is this practice unusual?", we have to decide **what normal looks like for that practice**. There are
three problems.

1. **Prescribing is compositional.** A practice's items are shares of a whole. Ordinary distances between shares are
   distorted (Aitchison, 1986). The fix is log-ratios.
2. **Populations differ.** A practice with many retired patients *should* prescribe more anticoagulants and statins.
   The fix is to compare each practice with what the national age-sex prescribing rates predict for its own registered
   population (indirect standardisation by Poisson regression on 16 age-sex bands).
3. **Small numbers are noisy.** 3 items where 1 was expected is a 3x ratio but weak evidence. The fix is to shrink
   log ratios towards zero by adding 5 items to both sides, the same logic as a funnel plot.
"""),
    SETUP,
    code("""
from prescribing_outliers.detect import AdjustedProfile, Profile, PROFILE_COLS, ADJ_COLS, AGE_SEX
ap = AdjustedProfile().fit(y2)
E = ap.expected(y2); O = y2[PROFILE_COLS].values
names = pd.read_csv(ROOT / "data/reference/bnf_sections.csv", dtype=str).set_index("code").name
r2 = pd.Series([np.corrcoef(np.log(O[:, j] / y2.list_size + 1e-4), np.log(E[:, j] / y2.list_size + 1e-4))[0, 1] ** 2
                for j in range(len(PROFILE_COLS))], index=[names.get(c[2:], c) for c in PROFILE_COLS])
print("How much of the between-practice variation in items per patient is explained by age and sex (R²):")
r2.sort_values(ascending=False).head(10).round(2)
"""),
    md("""
Age and sex explain a lot for some sections and almost nothing for others:
* **Strongly explained (R² 0.5-0.66):** sex hormones (contraception and HRT), anticoagulants, glaucoma drugs, breast-cancer
  hormone antagonists, bone metabolism and thyroid drugs. These are prescribing tied to sex and older age.
* **Not explained at all (R² near 0):** rare or locally organised sections such as obesity drugs, sunscreens,
  mydriatics, general anaesthetics and "other preparations". Whether these appear depends on local services and
  pathways, not demographics.
"""),
    code("""
r2.sort_values().head(8).round(2)
"""),
    md("""
## Does adjustment change who looks unusual?

The same ensemble detector was run on the demographics-blind composition profile and on the adjusted profile:
"""),
    code("""
print("Spearman correlation of ensemble scores, adjusted vs unadjusted:", round(meta["spearman_adjusted_vs_composition"], 3))
pd.read_csv(T / "adjustment_comparison.csv")
"""),
    md("""
Overall rankings stay close (rank correlation 0.93), but 19 of the 61 practices in the unadjusted top 1% drop out
after adjustment. Those 19 had small lists and unusual age structures. Practices with many young adults (student
practices) remain unusual even after adjustment: students differ from other 18-24-year-olds in ways a national age
rate cannot capture.

## The shrinkage constant

Profiles use log((observed + 5) / (expected + 5)). The figure shows why: without shrinkage, small sections in small
practices produce the most extreme scores, purely from Poisson noise.
"""),
    code("""
O1 = O.astype(float); Ex = E * (O1.sum(1, keepdims=True) / E.sum(1, keepdims=True))
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True)
for ax, a in zip(axes, [0.5, 5]):
    L = np.log((O1 + a) / (Ex + a))
    ax.scatter(np.log10(Ex.ravel() + 1), L.ravel(), s=1, alpha=0.08, color="#2a78d6")
    ax.set_title(f"pseudo-count a = {a}", loc="left"); ax.set_xlabel("log10 expected items")
axes[0].set_ylabel("log(observed / expected)"); plt.tight_layout(); plt.show()
"""),
    md("""
With a = 0.5 the spread fans out at the left, where few items are expected: a funnel of pure noise. With a = 5 the
noise is damped, and the spread that remains is mostly real between-practice variation.
"""),
]

N03 = [
    md("""
# 03. Who is different? Ten anomaly detectors, compared

Each detector gives every practice an anomaly score from its 94-dimensional adjusted profile. The top 1% (61
practices) are flagged.

| Family | Detector | Idea |
|---|---|---|
| Statistical | Robust z (RMS), Max robust z | distance from the median in MAD units |
| Linear | PCA reconstruction error | breaks the usual co-prescribing pattern |
| Covariance | Robust Mahalanobis (MCD) | distance accounting for correlations, robust to masking |
| Tree | Isolation forest | few random splits needed to isolate the practice |
| Density | Local outlier factor, k-NN distance | sparse neighbourhood |
| Boundary | One-class SVM | outside a kernel boundary |
| Neural | Autoencoder | poorly reconstructed by a small network |
| Combined | Ensemble (mean rank of 5) | robust consensus |
"""),
    SETUP,
    code("""pd.read_csv(T / "detector_spearman.csv", index_col=0).round(2)"""),
    code("""pd.read_csv(T / "detector_top1pct_jaccard.csv", index_col=0).round(2)"""),
    md("""
Overall rankings largely agree (Spearman 0.4-0.95), but the 61 practices each detector flags overlap far less. The
*family* of detector decides *which kind* of unusual it notices.

## Persistence: are the same practices flagged next year?
"""),
    code("""
display(Image(FIG / "persistence.png"))
pd.read_csv(T / "persistence.csv")
"""),
    md("""
Cross-sectional anomalies are **very stable**:
* robust z and isolation forest flag about 90% of the same practices again the following year, and every one of last
  year's top 1% is in this year's top 5%;
* the max-z and MCD detectors are less stable, because a single extreme section fluctuates more.

Stability is good for trust, but it hints at the main finding: what these detectors find is **structural**, a
practice's population or model of care, not a recent problem.

## Who is flagged?
"""),
    code("""
top = pd.read_csv(T / "top_anomalies.csv")
top[["rank", "practice_name", "icb_name", "list_size", "driver_1", "driver_2", "driver_3"]].head(20)
"""),
    code("""
display(Image(FIG / "anomaly_types_map.png"))
pd.read_csv(T / "anomaly_types.csv")
"""),
    md("""
The flagged practices are mostly **special populations**:
* **student health services:** low cardiovascular drugs, high contraception, acne and mental health, and well below the
  volume expected for their age profile;
* **care-home practices;**
* **homeless and asylum-seeker services;**
* **practices for patients removed from other lists** (special allocation schemes, "SAS");
* very small practices.

Clustering the profiles of the most unusual 3% finds three recurring types:
* mental-health-heavy practices with few vaccines;
* cardiometabolic-heavy practices;
* student practices.

All are clinically explicable. A medicines team would recognise most of these names without a model.

## Do flagged practices look worse on quality measures?
"""),
    code("""
display(Image(FIG / "measure_lift.png"))
display(pd.read_csv(T / "measure_lift_flagged.csv").head(10))
pd.read_csv(T / "measure_concordance.csv")
"""),
    md("""
**Partly.** Flagged practices are 2-4 times more often in the worst 5% for:
* non-preferred NSAIDs;
* gabapentinoids;
* hypnotics;
* SABA overuse;
* gluten-free prescribing.

But the overall link is weak: AUC 0.54-0.59 for "3 or more measures in the worst 5%". Being *different* is not the
same as prescribing *badly*, and a practice for homeless patients *should* look different.
"""),
]

N04 = [
    md("""
# 04. A test with known answers: synthetic anomalies

Without labels, we create them. For 400 randomly chosen real practices, a known anomaly is injected into their
prescribing counts:

| Anomaly | What is changed |
|---|---|
| One section x3 / x2 | a mid-sized section (0.5-8% of items) tripled or doubled |
| New area | a section the practice barely uses raised to 4x the national median share |
| Substitution | half of one section's items moved to another section |
| Five sections x1.5 | five sections each up 50% |

Each detector is fitted on the other practices. Recall is the share of injected practices that land above the score
of the top 1% of real practices. The same practice without the injection gives the false-alarm rate.

Two framings are compared:
* **cross-sectional:** each practice against all other practices;
* **change:** each practice against its own previous year (notebook 05).
"""),
    SETUP,
    code("""
display(Image(FIG / "synthetic_recall.png"))
cs = pd.read_csv(T / "synthetic_results.csv")
cs.pivot_table(index="name", columns="anomaly", values="recall_at_1pct").round(3)
"""),
    code("""cs.pivot_table(index="name", columns="anomaly", values="auc_vs_same_practice_clean").round(3)"""),
    md("""
**Cross-sectionally, an injected anomaly is almost never caught.**
* Even tripling a whole section moves a practice into the top 1% at most 16% of the time (PCA reconstruction error).
  For the ensemble it is about 3%.
* AUCs are 0.55-0.83: the injected practice does score higher than its clean self, but not higher than the real
  special-population practices that occupy the top of the list.

**Why:** practices differ from each other so much that a doubling of one drug area is within normal variation. The
median spread between practices for a single section is about 0.4 on the log scale (a factor of 1.5), even after
adjusting for age and sex.
"""),
    code("""
ch = pd.read_csv(T / "synthetic_results_change.csv")
ch.pivot_table(index="name", columns="anomaly", values="recall_at_1pct").round(3)
"""),
    md("""
**Against its own previous year, the same anomalies are caught 74-93% of the time** by the change ensemble (max z +
PCA residual), with a false-alarm rate of 1.5% on the clean versions.

Year-on-year changes in a practice's mix are about three times smaller than differences between practices, so the
practice is its own best control.

*Caveat:* the two detectors in the change ensemble were picked because they did best in this synthetic test, so its
row is slightly optimistic. The individual max-z and PCA-residual rows are unbiased and nearly as good.
"""),
]

N05 = [
    md("""
# 05. Who changed? Year-on-year change detection

For each practice, the change in each section's share of items from 2024-25 to 2025-26 is divided by its Poisson
standard error, so a section with a handful of items cannot look dramatic by chance. Each change is then scaled by its
robust spread across practices (about 1.8 times the Poisson error, which is over-dispersion) and centred on the national
median change, which removes England-wide trends. Practices with a stable unusual population (students, care homes)
compare with themselves, so they no longer dominate.
"""),
    SETUP,
    code("""
top = pd.read_csv(T / "top_changers.csv")
top[["rank", "practice_name", "icb_name", "list_size", "possible_restructure", "driver_1", "driver_2", "cost_of_increases"]].head(25)
"""),
    md("""
The top of the list looks very different from notebook 03. It is mostly ordinary practices whose prescribing mix
moved sharply:
* **Litcham Health Centre:** vitamins up from 5% to 9% of items and minerals from almost none to 1.5%;
* **Cleggs Lane Medical Practice:** local anaesthetics from 34 to 4,943 items and dressings up tenfold;
* **The Deepings and Humbleyard practices:** sex hormones (HRT) up by half.

Some changes are *operational* rather than clinical. Vaccines moving on or off prescriptions (Hereford, Grovehurst,
Clapton) reflect how a practice records its flu programme.

About 10% of flagged practices changed their total items by more than 30%, so they **probably merged or split**
(against 0.6% of all practices).
"""),
    code("""
print(f"Flagged: {int(round(meta['alert_rate'] * meta['change_practices']))} practices; "
      f"possible restructure among flagged {meta['change_restructured_share_flagged']:.0%} vs all {meta['change_restructured_share_all']:.1%}")
pd.read_csv(T / "change_measure_lift.csv").head(10)
"""),
    md("""
**External check.** Practices flagged for change are about **4 times** as likely to show one of the biggest 5% of
year-on-year moves in three measures:
* gabapentinoid items;
* strong opioid items;
* hypnotics and anxiolytics.

These are dependence-forming drugs that medicines teams watch closely. The detector never saw these measures: it
noticed the change in BNF section mix.

## What a medicines-optimisation team would do with this

1. **Different from others (notebook 03):** a once-a-year context list. Confirm the special populations are known,
   and look for the few flagged practices with no population explanation.
2. **Changed from itself (this notebook):** a monthly or quarterly alert list. These are the practices where something
   new is happening (a new clinician, a care home taken on, a protocol change, a recording change, or a problem), and a
   conversation is worth having.
"""),
]

ALL = {"01": ("01_data_and_measures.ipynb", N01), "02": ("02_fair_profiles.ipynb", N02),
       "03": ("03_who_is_different.ipynb", N03), "04": ("04_synthetic_anomalies.ipynb", N04),
       "05": ("05_who_changed.ipynb", N05)}

if __name__ == "__main__":
    for k in (sys.argv[1:] or ALL):
        name, cells = ALL[k]
        write_and_run(cells, NB / name)

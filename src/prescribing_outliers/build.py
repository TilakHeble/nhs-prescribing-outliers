"""Turn monthly practice aggregates into two annual practice tables (profiles + measures).

    PYTHONPATH=src python -m prescribing_outliers.build

Years (12 months each): Y1 = Sep 2024 - Aug 2025, Y2 = Sep 2025 - Aug 2026 (the main year).
Outputs in data/processed/:
  practices_<Y>.parquet   one row per GP practice: totals, section items and costs, measure numerators/denominators
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from prescribing_outliers.download import CHAPTERS_OTHER, MEASURES, RAW, SECTIONS

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
YEARS = {"Y1": [f"2024{m:02d}" for m in range(9, 13)] + [f"2025{m:02d}" for m in range(1, 9)],
         "Y2": [f"2025{m:02d}" for m in range(9, 13)] + [f"2026{m:02d}" for m in range(1, 9)]}

# A GP practice: listed in NHS England's "Patients Registered at a GP Practice" (November 2026) with at least 1,000
# registered patients, prescribing in at least 10 of the 12 months and on average >= 1,000 items a month.
# This drops out-of-hours, walk-in, community, prison and closed practices.
GP_CODE = re.compile(r"^[A-Z]\d{5}$")
MIN_MONTHS, MIN_ITEMS_MONTH, MIN_LIST = 10, 1000, 1000
LIST_DIR = ROOT / "data" / "raw" / "list_size"
# Age-sex bands used for demographic adjustment (16 bands: 8 age groups x 2 sexes)
AGE_GROUPS = {"0_4": "00-04", "5_9": "05-14", "10_14": "05-14", "15_19": "15-24", "20_24": "15-24",
              "25_29": "25-44", "30_34": "25-44", "35_39": "25-44", "40_44": "25-44", "45_49": "45-64",
              "50_54": "45-64", "55_59": "45-64", "60_64": "45-64", "65_69": "65-74", "70_74": "65-74",
              "75_79": "75-84", "80_84": "75-84", "85_89": "85+", "90_94": "85+", "95+": "85+"}


def list_sizes() -> pd.DataFrame:
    """Registered patients by practice, with the share of patients in each of 16 age-sex bands."""
    q = pd.read_csv(LIST_DIR / "gp-reg-pat-prac-quin-age.csv", low_memory=False)
    q = q[(q.ORG_TYPE == "GP") & q.SEX.isin(["MALE", "FEMALE"]) & (q.AGE_GROUP_5 != "ALL")]
    q["band"] = q.SEX.str[0] + "_" + q.AGE_GROUP_5.map(AGE_GROUPS)
    w = q.pivot_table(index="ORG_CODE", columns="band", values="NUMBER_OF_PATIENTS", aggfunc="sum", fill_value=0)
    out = pd.DataFrame({"list_size": w.sum(axis=1)})
    out = out.join(w.div(w.sum(axis=1), axis=0).add_prefix("as_"))
    m = pd.read_csv(LIST_DIR / "gp-reg-pat-prac-map.csv")[["PRACTICE_CODE", "PCN_NAME", "SUB_ICB_LOCATION_NAME"]]
    out = out.join(m.set_index("PRACTICE_CODE"))
    return out.rename_axis("practice_code").reset_index()

ITEM_COLS = [f"i_{s}" for s in SECTIONS] + [f"i_ch{c}" for c in CHAPTERS_OTHER]
COST_COLS = [f"c_{s}" for s in SECTIONS] + [f"c_ch{c}" for c in CHAPTERS_OTHER]


def load_year(months) -> pd.DataFrame:
    frames = [pd.read_parquet(RAW / f"epd_practice_{m}.parquet") for m in months]
    d = pd.concat(frames, ignore_index=True)
    num = [c for c in d.columns if c.startswith(("i_", "c_", "mn_", "md_"))] + ["items_total", "cost_total", "nic_total"]
    d[num] = d[num].apply(pd.to_numeric, errors="coerce").fillna(0)
    meta = (d.sort_values("month").groupby("practice_code")
            [["practice_name", "icb_code", "icb_name", "postcode"]].last())
    agg = d.groupby("practice_code")[num].sum()
    agg["months_active"] = d.groupby("practice_code").month.nunique()
    agg["n_chemicals_mean"] = d.groupby("practice_code").n_chemicals.apply(lambda s: pd.to_numeric(s).mean())
    out = meta.join(agg).reset_index().copy()
    out["i_other"] = (out.items_total - out[ITEM_COLS].sum(axis=1)).clip(lower=0)
    out["c_other"] = (out.cost_total - out[COST_COLS].sum(axis=1)).clip(lower=0)
    return out


def is_gp(df: pd.DataFrame) -> pd.Series:
    return (df.practice_code.str.match(GP_CODE) & (df.months_active >= MIN_MONTHS)
            & (df.items_total / df.months_active >= MIN_ITEMS_MONTH) & (df.list_size >= MIN_LIST))


def measures(df: pd.DataFrame) -> pd.DataFrame:
    """Measure values. Ratio measures are numerator / denominator. Single-sided measures are per 1,000 registered
    patients a year (items or GBP), as OpenPrescribing does."""
    out = pd.DataFrame(index=df.index)
    for name, (num, den, val, _) in MEASURES.items():
        n = df[f"mn_{name}"]
        if den:
            d = df[f"md_{name}"]
            out[name] = np.where(d > 0, n / d.where(d > 0), np.nan)
            out[f"{name}__den"] = d
        else:
            out[name] = 1000 * n / df.list_size
    return out


def main():
    PROC.mkdir(parents=True, exist_ok=True)
    for y, months in YEARS.items():
        missing = [m for m in months if not (RAW / f"epd_practice_{m}.parquet").exists()]
        if missing:
            raise SystemExit(f"{y}: missing months {missing}; run prescribing_outliers.download first")
        d = load_year(months).merge(list_sizes(), on="practice_code", how="left")
        gp = is_gp(d)
        print(f"{y}: {len(d):,} prescribing organisations, {gp.sum():,} GP practices kept "
              f"({d[gp].items_total.sum() / d.items_total.sum():.1%} of items, "
              f"{d[gp].cost_total.sum() / d.cost_total.sum():.1%} of cost)")
        d = d[gp].reset_index(drop=True)
        d = pd.concat([d, measures(d).add_prefix("m_")], axis=1)
        d.to_parquet(PROC / f"practices_{y}.parquet", index=False)


if __name__ == "__main__":
    main()

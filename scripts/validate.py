"""Data checks: our aggregates against NHSBSA's own totals and NHS England's published list size.

    python scripts/validate.py      -> outputs/tables/data_checks.csv   (needs network for checks 1-2)
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prescribing_outliers.build import ITEM_COLS  # noqa: E402
from prescribing_outliers.download import API, RAW  # noqa: E402

T = ROOT / "outputs/tables"
rows = []


def check(name, ours, ref, tol=0.001, note=""):
    rows.append({"check": name, "ours": ours, "reference": ref,
                 "pass": abs(ours - ref) <= tol * max(abs(ref), 1), "note": note})


# 1-2. Monthly totals: a plain national SUM over the raw EPD table vs the sum of our practice-level rows
for m in ["202409", "202503", "202608"]:
    t = f"`EPD_SNOMED_{m}`"
    q = f"SELECT SUM(SAFE_CAST(items AS FLOAT64)) AS items, SUM(SAFE_CAST(actual_cost AS FLOAT64)) AS cost FROM {t}"
    r = requests.post(API, data={"resource_id": f"EPD_SNOMED_{m}", "sql": q}, timeout=300).json()["result"]
    rec = r.get("result", r)["records"][0]
    d = pd.read_parquet(RAW / f"epd_practice_{m}.parquet")
    check(f"EPD {m}: total items", float(pd.to_numeric(d.items_total).sum()), float(rec["items"]),
          note="national SUM in NHSBSA's API vs sum of practice rows")
    check(f"EPD {m}: total actual cost (GBP)", float(pd.to_numeric(d.cost_total).sum()), float(rec["cost"]))
    sec = d[[c for c in ITEM_COLS if c in d]].apply(pd.to_numeric).sum().sum()
    check(f"EPD {m}: items in profile sections <= total", float(sec <= pd.to_numeric(d.items_total).sum()), 1.0, tol=0)

# 3. Registered patients: practice rows in the list-size file sum to the published England total
q = pd.read_csv(ROOT / "data/raw/list_size/gp-reg-pat-prac-quin-age.csv", low_memory=False)
gp = q[(q.ORG_TYPE == "GP") & (q.SEX == "ALL") & (q.AGE_GROUP_5 == "ALL")].NUMBER_OF_PATIENTS.sum()
check("Registered patients, 1 Nov 2026", float(gp), 62_878_777.0, tol=0,
      note="NHS England headline figure, Patients Registered at a GP Practice, November 2026")

# 4. Coverage of the GP-practice filter
y2 = pd.read_parquet(ROOT / "data/processed/practices_Y2.parquet")
allm = pd.concat([pd.read_parquet(RAW / f"epd_practice_{m}.parquet")[["items_total"]] for m in
                  [f"2025{i:02d}" for i in range(9, 13)] + [f"2026{i:02d}" for i in range(1, 9)]])
share = y2.items_total.sum() / pd.to_numeric(allm.items_total).sum()
check("Share of 2025-26 items in kept GP practices (>= 97%)", float(share >= 0.97), 1.0, tol=0, note=f"{share:.1%}")

out = pd.DataFrame(rows)
out.to_csv(T / "data_checks.csv", index=False)
print(out.to_string())
print(f"\n{out['pass'].sum()} of {len(out)} checks pass")

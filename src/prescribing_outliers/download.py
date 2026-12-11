"""Pull practice-level prescribing aggregates from NHSBSA's English Prescribing Dataset (EPD).

    PYTHONPATH=src python -m prescribing_outliers.download            # 24 months, Sep 2024 - Aug 2026

Each monthly EPD file is about 7.5 GB (17-18 million rows). Rather than download it, the aggregation is pushed to
NHSBSA's open-data SQL API: one query per month returns ONE ROW PER PRACTICE (about 9,000 rows) with:
* items and cost in each BNF section (drug chapters 1-15) and each appliance chapter (19-23);
* numerators and denominators of 20 prescribing-quality measures, adapted from OpenPrescribing's definitions
  (github.com/ebmdatalab/openprescribing, measures/definitions);
* practice name, ICB and postcode.

The API returns at most 32,000 rows inline, so a wide one-row-per-practice result fits in a single call.
Data: NHS Business Services Authority, Open Government Licence v3.0.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "epd_monthly"
API = "https://opendata.nhsbsa.net/api/3/action/datastore_search_sql"
MONTHS = [f"{y}{m:02d}" for y, m in [(2024 + (8 + i) // 12, (8 + i) % 12 + 1) for i in range(24)]]  # 202409..202608

# BNF sections used as the prescribing profile: drug sections in chapters 1-15 with national use in at least
# ~2,500 practices a month (rarer sections are folded into their chapter's "other"), plus whole appliance chapters.
SECTIONS = [
    "0101", "0102", "0103", "0104", "0105", "0106", "0107", "0109",
    "0201", "0202", "0203", "0204", "0205", "0206", "0207", "0208", "0209", "0211", "0212",
    "0301", "0302", "0303", "0304", "0307", "0309",
    "0401", "0402", "0403", "0404", "0405", "0406", "0407", "0408", "0409", "0410", "0411",
    "0501", "0502", "0503", "0504", "0505",
    "0601", "0602", "0603", "0604", "0605", "0606", "0607",
    "0702", "0703", "0704",
    "0801", "0802", "0803",
    "0901", "0902", "0905", "0906", "0910", "0913", "0914",
    "1001", "1002", "1003",
    "1103", "1104", "1105", "1106", "1108",
    "1201", "1202", "1203",
    "1302", "1303", "1304", "1305", "1306", "1307", "1308", "1309", "1310", "1311", "1312", "1314",
    "1404", "1501", "1502",
]
CHAPTERS_OTHER = ["19", "20", "21", "22", "23"]   # other preparations, dressings, appliances, incontinence, stoma

# Prescribing-quality measures, adapted from OpenPrescribing. Each is (numerator SQL condition, denominator SQL
# condition, value: items or cost, what "high" means). Codes are matched on the BNF presentation code.
P = "{pres}"   # presentation-code column; its name changed in August 2025 (see `columns`)
MEASURES = {
    # antimicrobial stewardship
    "broad_spectrum_abx": (f"({P} LIKE '0501013K0%' OR {P} LIKE '050102%' OR {P} LIKE '050112%')",
                           f"({P} LIKE '0501%' AND {P} NOT LIKE '050109%' AND {P} NOT LIKE '050110%')", "items",
                           "Co-amoxiclav, cephalosporins and quinolones as a share of antibacterials"),
    "trimethoprim_vs_nitro": (f"{P} LIKE '0501080W0%'", f"({P} LIKE '0501080W0%' OR {P} LIKE '0501130R0%')", "items",
                              "Trimethoprim as a share of trimethoprim + nitrofurantoin"),
    "minocycline_cost": (f"{P} LIKE '0501030P0%'", None, "cost", "Minocycline spend (low priority)"),
    # pain, opioids and dependence-forming drugs
    "nsaids_non_preferred": (f"({P} LIKE '100101%' AND {P} NOT LIKE '1001010J0%' AND {P} NOT LIKE '1001010P0%')",
                             f"{P} LIKE '100101%'", "items", "NSAIDs other than ibuprofen and naproxen, share of NSAIDs"),
    "strong_opioids": (f"{P} LIKE '0407020%'", None, "items", "Strong opioid items"),
    "gabapentinoids": (f"({P} LIKE '0408010AE%' OR {P} LIKE '0408010G0%')", None, "items", "Pregabalin and gabapentin items"),
    "hypnotics_anxiolytics": (f"({P} LIKE '0401%' AND {P} NOT LIKE '0401010AD%')", None, "items",
                              "Hypnotic and anxiolytic items"),
    "oxycodone_naloxone_cost": (f"{P} LIKE '0407020AF%'", None, "cost", "Oxycodone + naloxone spend (low priority)"),
    "lidocaine_plaster_cost": (f"{P} LIKE '1502010J0%EL'", None, "cost", "Lidocaine plaster spend (low priority)"),
    # safety / generic-brand
    "methotrexate_10mg": (f"{P} LIKE '1001030U0%AC'", f"({P} LIKE '1001030U0%AB' OR {P} LIKE '1001030U0%AC')", "items",
                          "Methotrexate 10 mg tablets as a share of 2.5 + 10 mg (safety)"),
    "ciclosporin_tacrolimus_generic": (f"({P} LIKE '0802020G0AA%' OR {P} LIKE '0802020T0AA%')",
                                       f"({P} LIKE '0802020G0%' OR {P} LIKE '0802020T0%')", "items",
                                       "Ciclosporin/tacrolimus prescribed generically (should be by brand)"),
    "dosulepin_cost": (f"{P} LIKE '0403010J0%'", None, "cost", "Dosulepin spend (low priority, safety)"),
    "amiodarone_dronedarone_cost": (f"({P} LIKE '0203020D0%' OR {P} LIKE '0203020X0%')", None, "cost",
                                    "Amiodarone + dronedarone spend (low priority)"),
    # respiratory and cost
    "saba_vs_ics": (f"{P} LIKE '0301011%'", f"({P} LIKE '0301011%' OR {P} LIKE '0302%')", "items",
                    "Short-acting beta-agonist inhalers as a share of SABA + inhaled steroids"),
    "liothyronine_cost": (f"({P} LIKE '0602010M0%' OR {P} LIKE '0602010Z0%')", None, "cost", "Liothyronine spend (low priority)"),
    "omega3_cost": (f"({P} LIKE '0212000AB%' OR {P} LIKE '0212000V0%')", None, "cost", "Omega-3 spend (low priority)"),
    "gluten_free_cost": (f"({P} LIKE '091327%' OR {P} LIKE '091346%')", None, "cost", "Gluten-free food spend"),
    "rubefacients_cost": (f"{P} LIKE '1003020%'", None, "cost", "Rubefacients and topical NSAIDs spend (low priority)"),
    "silk_garments_cost": (f"{P} LIKE '2020%'", None, "cost", "Silk garment spend (low priority)"),
    "doxazosin_mr_cost": (f"({P} LIKE '0205040D0%AQ' OR {P} LIKE '0205040D0%AR')", None, "cost",
                          "Doxazosin modified-release spend (low priority)"),
}


def columns(month: str) -> dict:
    """EPD renamed its code columns in August 2025: BNF_CHEMICAL_SUBSTANCE (a code) became
    BNF_CHEMICAL_SUBSTANCE_CODE, and BNF_CODE became BNF_PRESENTATION_CODE."""
    r = requests.post(API, data={"resource_id": f"EPD_SNOMED_{month}",
                                 "sql": f"SELECT * FROM `EPD_SNOMED_{month}` LIMIT 1"}, timeout=120)
    res = r.json()["result"]
    cols = set(res.get("result", res)["records"][0])
    if "BNF_CHEMICAL_SUBSTANCE_CODE" in cols:
        return {"chem": "bnf_chemical_substance_code", "pres": "bnf_presentation_code"}
    return {"chem": "bnf_chemical_substance", "pres": "bnf_code"}


def build_query(month: str, cols_map: dict | None = None) -> str:
    cm = cols_map or {"chem": "bnf_chemical_substance_code", "pres": "bnf_presentation_code"}
    t = f"`EPD_SNOMED_{month}`"
    # numeric columns are stored as text in some months (e.g. March 2025), so cast explicitly
    it, ac, nic = ("SAFE_CAST(items AS FLOAT64)", "SAFE_CAST(actual_cost AS FLOAT64)", "SAFE_CAST(nic AS FLOAT64)")
    sec = f"SUBSTR({cm['chem']},1,4)"
    cols = ["practice_code", "MAX(practice_name) AS practice_name", "MAX(icb_code) AS icb_code",
            "MAX(icb_name) AS icb_name", "MAX(postcode) AS postcode",
            f"SUM({it}) AS items_total", f"SUM({ac}) AS cost_total", f"SUM({nic}) AS nic_total",
            f"COUNT(DISTINCT {cm['chem']}) AS n_chemicals"]
    for s in SECTIONS:
        cols.append(f"SUM(CASE WHEN {sec} = '{s}' THEN {it} ELSE 0 END) AS i_{s}")
        cols.append(f"SUM(CASE WHEN {sec} = '{s}' THEN {ac} ELSE 0 END) AS c_{s}")
    for c in CHAPTERS_OTHER:
        cols.append(f"SUM(CASE WHEN SUBSTR({cm['chem']},1,2) = '{c}' THEN {it} ELSE 0 END) AS i_ch{c}")
        cols.append(f"SUM(CASE WHEN SUBSTR({cm['chem']},1,2) = '{c}' THEN {ac} ELSE 0 END) AS c_ch{c}")
    for name, (num, den, val, _) in MEASURES.items():
        v = it if val == "items" else ac
        cols.append(f"SUM(CASE WHEN {num.format(pres=cm['pres'])} THEN {v} ELSE 0 END) AS mn_{name}")
        if den:
            cols.append(f"SUM(CASE WHEN {den.format(pres=cm['pres'])} THEN {v} ELSE 0 END) AS md_{name}")
    return f"SELECT {', '.join(cols)} FROM {t} GROUP BY practice_code"


def fetch(month: str, retries=4) -> pd.DataFrame:
    q = build_query(month, columns(month))
    for i in range(retries):
        try:
            r = requests.post(API, data={"resource_id": f"EPD_SNOMED_{month}", "sql": q}, timeout=900)
            r.raise_for_status()
            res = r.json()["result"]
            res = res.get("result", res)
            if res.get("records_truncated") in (True, "true"):
                raise RuntimeError(f"{month}: result truncated ({res.get('warning')})")
            df = pd.DataFrame(res["records"])
            if len(df) < 5000:
                raise RuntimeError(f"{month}: only {len(df)} practices returned")
            df.insert(0, "month", month)
            return df
        except (requests.RequestException, KeyError, ValueError) as e:
            if i == retries - 1:
                raise
            print(f"  {month}: retry after {e}", file=sys.stderr)
            time.sleep(10 * 2 ** i)


def main(months=None):
    RAW.mkdir(parents=True, exist_ok=True)
    for m in months or MONTHS:
        f = RAW / f"epd_practice_{m}.parquet"
        if f.exists():
            continue
        t = time.time()
        df = fetch(m)
        df.to_parquet(f, index=False)
        print(f"{m}: {len(df):,} practices, {df.items_total.sum():,.0f} items, {time.time() - t:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1:] or None)

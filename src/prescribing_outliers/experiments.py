"""All anomaly-detection experiments. Writes tables to outputs/tables and models to outputs/models.

    PYTHONPATH=src python -m prescribing_outliers.experiments          # about 10 minutes on 2 cores

Design
------
* Unit: English GP practices (about 6,100). Profile = prescription items in 93 BNF sections and appliance chapters
  (plus "other"), compared with what the practice's registered population (16 age-sex bands) would be expected to
  receive at national rates: log observed/expected, centred across sections, plus overall volume; robustly
  standardised. A demographics-blind composition profile (CLR of item shares) is kept for comparison.
* Main year Y2 = Sep 2025 - Aug 2026; Y1 = Sep 2024 - Aug 2025 is used for persistence.
* There are no labels of "bad" prescribing, so detectors are judged three ways:
  1. synthetic anomalies injected into real practices (known answer, controlled size);
  2. persistence: is a practice flagged in one year flagged again the next?
  3. concordance with 20 prescribing-quality measures (adapted from OpenPrescribing) that the detectors never see.
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score, silhouette_score

from prescribing_outliers.build import ITEM_COLS, PROC
from prescribing_outliers.detect import (ADJ_COLS, AGE_SEX, DETECTORS, PROFILE_COLS, AdjustedProfile, ChangeProfile,
                                         Profile)
from prescribing_outliers.download import MEASURES

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
T, MOD = ROOT / "outputs/tables", ROOT / "outputs/models"
SEED = 0
ALERT = 0.01          # flag the top 1% of practices
SECTION_NAMES = pd.read_csv(ROOT / "data/reference/bnf_sections.csv", dtype=str).set_index("code").name.to_dict()


def sec_name(col):
    if col == "volume":
        return "Overall prescribing volume"
    return SECTION_NAMES.get(col.replace("i_", ""), col)


def load():
    return pd.read_parquet(PROC / "practices_Y1.parquet"), pd.read_parquet(PROC / "practices_Y2.parquet")


def fit_all(Z, names=None):
    out = {}
    for k in names or DETECTORS:
        t = time.time()
        out[k] = DETECTORS[k]().fit(Z)
        out[k].fit_seconds = time.time() - t
    return out


# ----------------------------------------------------------------------------- synthetic anomalies
def inject(counts: np.ndarray, kind: str, rng, share_med: np.ndarray) -> np.ndarray:
    """Return a perturbed copy of one practice's section item counts."""
    c = counts.astype(float).copy()
    tot = c.sum()
    share = c / tot
    drug = np.arange(len(c) - 1)                          # exclude the "other" bucket
    if kind == "spike_3x":                                # one mid-sized section prescribed at three times its level
        cand = drug[(share[drug] > 0.005) & (share[drug] < 0.08)]
        j = rng.choice(cand); c[j] *= 3
    elif kind == "spike_2x":
        cand = drug[(share[drug] > 0.005) & (share[drug] < 0.08)]
        j = rng.choice(cand); c[j] *= 2
    elif kind == "new_area":                              # heavy use of a section the practice normally barely uses
        cand = drug[(share[drug] < 0.25 * share_med[drug]) & (share_med[drug] > 0.002)]
        if len(cand) == 0:
            cand = drug[share_med[drug] > 0.002]
        j = rng.choice(cand); c[j] += 4 * share_med[j] * tot
    elif kind == "substitution":                          # half of one section's items switched to another section
        cand = drug[share[drug] > 0.01]
        j, k = rng.choice(cand, 2, replace=False)
        moved = 0.5 * c[j]; c[j] -= moved; c[k] += moved
    elif kind == "diffuse_1.5x":                          # five sections each 50% higher
        cand = drug[share[drug] > 0.005]
        for j in rng.choice(cand, 5, replace=False):
            c[j] *= 1.5
    return np.round(c)


CROSS_DETECTORS = ["robust_z", "max_z", "pca_residual", "mcd", "iforest", "lof", "knn", "ocsvm", "autoencoder", "ensemble"]
KINDS = ["spike_3x", "spike_2x", "new_area", "substitution", "diffuse_1.5x"]


def synthetic(y2, n=400):
    rng = np.random.default_rng(SEED)
    src = rng.choice(len(y2), n, replace=False)
    ref = y2.drop(index=src).reset_index(drop=True)
    prof = AdjustedProfile().fit(ref)
    Zref = prof.transform(ref)
    models = fit_all(Zref, CROSS_DETECTORS)
    share_med = np.median(ref[PROFILE_COLS].values / ref[PROFILE_COLS].values.sum(1, keepdims=True), 0)
    clean = y2.iloc[src].reset_index(drop=True)
    Zclean = prof.transform(clean)
    rows = []
    for kind in KINDS:
        pert = clean.copy()
        pert[PROFILE_COLS] = np.vstack([inject(r, kind, rng, share_med) for r in clean[PROFILE_COLS].values])
        Zp = prof.transform(pert)
        for k, m in models.items():
            ref_s = m.score(Zref)
            thr = np.quantile(ref_s, 1 - ALERT)
            s_clean, s_pert = m.score(Zclean), m.score(Zp)
            y = np.r_[np.zeros(len(s_clean)), np.ones(len(s_pert))]
            rows.append({"detector": k, "name": m.name, "anomaly": kind,
                         "auc_vs_same_practice_clean": roc_auc_score(y, np.r_[s_clean, s_pert]),
                         "recall_at_1pct": float((s_pert > thr).mean()),
                         "false_alarm_clean": float((s_clean > thr).mean()),
                         "median_rank_change": float(np.median(
                             np.searchsorted(np.sort(ref_s), s_pert) - np.searchsorted(np.sort(ref_s), s_clean)) / len(ref_s))})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- quality measures
def measure_flags(df):
    """For each measure, flag practices in the worst 5% (high values are worse for every measure here).
    Ratio measures need a denominator of at least 50 items or GBP 500 a year to be scored."""
    flags = pd.DataFrame(index=df.index)
    for name, (num, den, val, _) in MEASURES.items():
        v = df[f"m_{name}"]
        if den:
            ok = df[f"m_{name}__den"] >= (50 if val == "items" else 500)
            v = v.where(ok)
        if v.notna().sum() < 500 or (v.fillna(0) > 0).mean() < 0.10:
            continue
        flags[name] = (v >= v.quantile(0.95)).astype(float).where(v.notna())
    return flags


# ----------------------------------------------------------------------------- explanations
def explain(df, Z, prof, scores, top=200, n_sections=3):
    """Top drivers (by |robust z|) for each of the most anomalous practices, and the cost of excess prescribing in
    sections more than 3 SD above expectation. Excess = observed items minus demographically expected items
    (scaled to the practice's own overall volume), valued at the national average cost per item of that section."""
    O = df[PROFILE_COLS].values.astype(float)
    E = prof.expected(df)
    E = E * (O.sum(1, keepdims=True) / E.sum(1, keepdims=True))
    cost_cols = [c.replace("i_", "c_", 1) for c in PROFILE_COLS]
    nat_cpi = df[cost_cols].sum().values / np.maximum(df[PROFILE_COLS].sum().values, 1)
    tot = O.sum(1)
    order = np.argsort(-scores)[:top]
    rows = []
    for rank, i in enumerate(order, 1):
        z = Z[i]
        idx = np.argsort(-np.abs(z))[:n_sections]
        excess_items = np.clip(O[i] - E[i], 0, None)
        high = z[:len(PROFILE_COLS)] > 3
        rows.append({
            "rank": rank, "practice_code": df.practice_code.iloc[i], "practice_name": df.practice_name.iloc[i],
            "icb_name": df.icb_name.iloc[i], "score": scores[i], "items": tot[i],
            "list_size": df.list_size.iloc[i],
            **{f"driver_{j + 1}": f"{sec_name(ADJ_COLS[k])} ({'+' if z[k] > 0 else ''}{z[k]:.1f} SD)"
               for j, k in enumerate(idx)},
            "excess_cost_high_sections": float((excess_items * nat_cpi)[high].sum()),
        })
    return pd.DataFrame(rows)


def anomaly_types(Z, idx, k_range=range(3, 9)):
    """Cluster the robust-z profiles of the flagged practices to find recurring kinds of 'unusual'."""
    X = np.clip(Z[idx], -8, 8)
    best = max(k_range, key=lambda k: silhouette_score(X, KMeans(k, n_init=50, random_state=SEED).fit_predict(X)))
    km = KMeans(best, n_init=200, random_state=SEED).fit(X)
    cen = pd.DataFrame(km.cluster_centers_, columns=[sec_name(c) for c in ADJ_COLS])
    desc = []
    for c in range(best):
        s = cen.iloc[c].sort_values()
        desc.append({"type": c, "practices": int((km.labels_ == c).sum()),
                     "highest": "; ".join(f"{n} ({v:+.1f})" for n, v in s.tail(4)[::-1].items()),
                     "lowest": "; ".join(f"{n} ({v:+.1f})" for n, v in s.head(3).items())})
    return km.labels_, pd.DataFrame(desc), best


# ----------------------------------------------------------------------------- change detection
CHANGE_DETECTORS = ["max_z", "robust_z", "pca_residual", "iforest", "lof", "knn", "autoencoder", "change_ensemble"]


def change_detection(y1, y2, meta, n_syn=400):
    """Who changed? Each practice's Y2 prescribing mix against its own Y1 mix."""
    common = sorted(set(y1.practice_code) & set(y2.practice_code))
    A = y1.set_index("practice_code").loc[common].reset_index()
    B = y2.set_index("practice_code").loc[common].reset_index()
    rng = np.random.default_rng(SEED + 1)
    src = rng.choice(len(B), n_syn, replace=False)
    keep = np.setdiff1d(np.arange(len(B)), src)
    cp = ChangeProfile().fit(A.iloc[keep], B.iloc[keep])
    Cref = cp.transform(A.iloc[keep], B.iloc[keep])
    models = fit_all(Cref, CHANGE_DETECTORS)
    share_med = np.median(B[PROFILE_COLS].values / B[PROFILE_COLS].values.sum(1, keepdims=True), 0)
    Asrc, Bsrc = A.iloc[src].reset_index(drop=True), B.iloc[src].reset_index(drop=True)
    C_clean = cp.transform(Asrc, Bsrc)
    rows = []
    for kind in KINDS:
        pert = Bsrc.copy()
        pert[PROFILE_COLS] = np.vstack([inject(r, kind, rng, share_med) for r in Bsrc[PROFILE_COLS].values])
        C_pert = cp.transform(Asrc, pert)
        for k, m in models.items():
            ref_s = m.score(Cref)
            thr = np.quantile(ref_s, 1 - ALERT)
            s_clean, s_pert = m.score(C_clean), m.score(C_pert)
            y = np.r_[np.zeros(n_syn), np.ones(n_syn)]
            rows.append({"detector": k, "name": m.name, "anomaly": kind,
                         "auc_vs_same_practice_clean": roc_auc_score(y, np.r_[s_clean, s_pert]),
                         "recall_at_1pct": float((s_pert > thr).mean()),
                         "false_alarm_clean": float((s_clean > thr).mean())})
    syn = pd.DataFrame(rows)
    syn.to_csv(T / "synthetic_results_change.csv", index=False)
    print("change detection, synthetic recall at 1%")
    print(syn.pivot_table(index="name", columns="anomaly", values="recall_at_1pct").round(2).to_string())

    # refit on all practices and score the real year-on-year change
    cp = ChangeProfile().fit(A, B)
    C = cp.transform(A, B)
    models = fit_all(C, CHANGE_DETECTORS)
    S = pd.DataFrame({k: m.score(C) for k, m in models.items()})
    score = S["change_ensemble"].values
    flagged = score >= np.quantile(score, 1 - ALERT)

    # external check: did the measures of flagged practices move more than others'?
    mrows = []
    for name, (num, den, val, desc) in MEASURES.items():
        a_, b_ = A[f"m_{name}"], B[f"m_{name}"]
        ok = a_.notna() & b_.notna()
        if den:
            ok &= (A[f"m_{name}__den"] >= 50) & (B[f"m_{name}__den"] >= 50)
        if ok.sum() < 500 or ((a_ > 0) | (b_ > 0))[ok].mean() < 0.10:
            continue
        delta = (b_ - a_)[ok]
        big = (delta.abs() >= delta.abs().quantile(0.95))
        f = pd.Series(flagged, index=A.index)[ok]
        mrows.append({"measure": name, "description": desc, "big_move_rate_flagged": big[f].mean(),
                      "big_move_rate_others": big[~f].mean()})
    mc = pd.DataFrame(mrows)
    mc["lift"] = mc.big_move_rate_flagged / mc.big_move_rate_others
    mc.sort_values("lift", ascending=False).to_csv(T / "change_measure_lift.csv", index=False)
    moves = np.zeros(len(A))
    for name in mc.measure:
        a_, b_ = A[f"m_{name}"], B[f"m_{name}"]
        d = (b_ - a_).abs()
        moves += (d >= d.quantile(0.95)).fillna(False).values
    meta["change_auc_vs_2plus_big_measure_moves"] = float(roc_auc_score(moves >= 2, score))
    meta["change_practices"] = len(common)

    # top changers with their drivers and the cost of the change
    O1, O2 = A[PROFILE_COLS].values.astype(float), B[PROFILE_COLS].values.astype(float)
    exp2 = O1 / O1.sum(1, keepdims=True) * O2.sum(1, keepdims=True)       # Y2 items if the Y1 mix had held
    cost_cols = [c.replace("i_", "c_", 1) for c in PROFILE_COLS]
    cpi = B[cost_cols].sum().values / np.maximum(B[PROFILE_COLS].sum().values, 1)
    sh1, sh2 = O1 / O1.sum(1, keepdims=True), O2 / O2.sum(1, keepdims=True)
    vol = O2.sum(1) / O1.sum(1)
    # a practice whose total items moved by more than 30% has probably merged, split or changed its population
    restructure = (vol > 1.3) | (vol < 1 / 1.3)
    meta["change_restructured_share_all"] = float(restructure.mean())
    meta["change_restructured_share_flagged"] = float(restructure[flagged].mean())
    rows = []
    for rank, i in enumerate(np.argsort(-score)[:300], 1):
        z = C[i]
        idx = np.argsort(-np.abs(z))[:3]
        d = O2[i] - exp2[i]
        rows.append({"rank": rank, "practice_code": B.practice_code.iloc[i], "practice_name": B.practice_name.iloc[i],
                     "icb_name": B.icb_name.iloc[i], "list_size": B.list_size.iloc[i], "score": score[i],
                     "items_y1": O1[i].sum(), "items_y2": O2[i].sum(), "possible_restructure": bool(restructure[i]),
                     **{f"driver_{j + 1}": f"{sec_name(PROFILE_COLS[k])}: {100 * sh1[i, k]:.2g}% -> {100 * sh2[i, k]:.2g}% "
                                            f"of items ({O1[i, k]:,.0f} -> {O2[i, k]:,.0f})" for j, k in enumerate(idx)},
                     "cost_of_increases": float((np.clip(d, 0, None) * cpi)[z > 3].sum())})
    pd.DataFrame(rows).to_csv(T / "top_changers.csv", index=False)
    out = B[["practice_code", "practice_name", "icb_name", "list_size"]].join(S)
    out["flagged"] = flagged
    out["possible_restructure"] = restructure
    out["items_ratio_y2_y1"] = vol
    out.to_parquet(T / "change_scores.parquet", index=False)
    zc = pd.DataFrame(np.round(C, 2), columns=PROFILE_COLS)
    zc.insert(0, "practice_code", B.practice_code.values)
    zc.to_parquet(T / "change_z.parquet", index=False)
    items = pd.DataFrame({"practice_code": B.practice_code.values})
    for c in PROFILE_COLS:
        items[f"{c}_y1"], items[f"{c}_y2"] = O1[:, PROFILE_COLS.index(c)], O2[:, PROFILE_COLS.index(c)]
    items.to_parquet(T / "section_items_y1_y2.parquet", index=False)
    joblib.dump({"change_profile": cp, "max_z": models["max_z"], "pca_residual": models["pca_residual"],
                 "change_ensemble": models["change_ensemble"]}, MOD / "change_detectors.joblib", compress=3)


def main():
    T.mkdir(parents=True, exist_ok=True); MOD.mkdir(parents=True, exist_ok=True)
    y1, y2 = load()
    meta = {"practices_Y1": len(y1), "practices_Y2": len(y2), "alert_rate": ALERT}

    # ---- fit on the main year
    prof = AdjustedProfile().fit(y2)
    Z2 = prof.transform(y2)
    models = fit_all(Z2, CROSS_DETECTORS)
    S = pd.DataFrame({k: m.score(Z2) for k, m in models.items()})
    S.insert(0, "practice_code", y2.practice_code.values)
    timing = pd.DataFrame([{"detector": k, "name": m.name, "fit_seconds": m.fit_seconds} for k, m in models.items()])
    timing.to_csv(T / "detector_timing.csv", index=False)
    print(timing.to_string())

    # agreement between detectors
    cols = list(models)
    rho = S[cols].corr(method="spearman")
    rho.to_csv(T / "detector_spearman.csv")
    top = {k: set(S.practice_code[S[k] >= S[k].quantile(1 - ALERT)]) for k in cols}
    jac = pd.DataFrame([[len(top[a] & top[b]) / len(top[a] | top[b]) for b in cols] for a in cols], index=cols, columns=cols)
    jac.to_csv(T / "detector_top1pct_jaccard.csv")

    # ---- 1. synthetic anomalies
    print("synthetic anomalies")
    syn = synthetic(y2)
    syn.to_csv(T / "synthetic_results.csv", index=False)
    print(syn.pivot_table(index="name", columns="anomaly", values="recall_at_1pct").round(2).to_string())

    # ---- 2. persistence across years
    print("persistence")
    common = y1.merge(y2[["practice_code"]], on="practice_code").practice_code
    a = y1.set_index("practice_code").loc[common].reset_index()
    b = y2.set_index("practice_code").loc[common].reset_index()
    p1 = AdjustedProfile().fit(y1)
    Z1 = p1.transform(a)
    Z1_all = p1.transform(y1)
    m1 = fit_all(Z1_all, CROSS_DETECTORS)
    Zb = prof.transform(b)
    prow = []
    for k in cols:
        s1, s2 = m1[k].score(Z1), models[k].score(Zb)
        f1, f2 = s1 >= np.quantile(s1, 1 - ALERT), s2 >= np.quantile(s2, 1 - ALERT)
        prow.append({"detector": k, "name": models[k].name, "spearman_y1_y2": spearmanr(s1, s2)[0],
                     "top1pct_flagged_again": f2[f1].mean(), "top1pct_y1_in_top5pct_y2": (s2[f1] >= np.quantile(s2, 0.95)).mean()})
    pers = pd.DataFrame(prow)
    pers.to_csv(T / "persistence.csv", index=False)
    print(pers.round(3).to_string())

    # ---- 3. quality-measure concordance (measures never enter the profile model)
    flags = measure_flags(y2)
    burden = flags.sum(1)
    concern = (burden >= 3).astype(int)
    meta.update({"measures_used": list(flags.columns), "practices_with_3plus_flags": int(concern.sum())})
    crow = []
    for k in cols:
        s = S[k].values
        flagged = s >= np.quantile(s, 1 - ALERT)
        crow.append({"detector": k, "name": models[k].name, "spearman_vs_flag_count": spearmanr(s, burden)[0],
                     "auc_3plus_flags": roc_auc_score(concern, s),
                     "mean_flags_top1pct": burden[flagged].mean(), "mean_flags_rest": burden[~flagged].mean(),
                     "share_top1pct_with_3plus": concern[flagged].mean()})
    conc = pd.DataFrame(crow)
    conc.to_csv(T / "measure_concordance.csv", index=False)
    print(conc.round(3).to_string())
    # which measures do flagged practices fail?
    ens = S["ensemble"].values
    fl = ens >= np.quantile(ens, 1 - ALERT)
    mrate = pd.DataFrame({"measure": flags.columns,
                          "description": [MEASURES[m][3] for m in flags.columns],
                          "worst5pct_rate_flagged": flags[fl].mean().values,
                          "worst5pct_rate_others": flags[~fl].mean().values})
    mrate["lift"] = mrate.worst5pct_rate_flagged / mrate.worst5pct_rate_others
    mrate.sort_values("lift", ascending=False).to_csv(T / "measure_lift_flagged.csv", index=False)

    # ---- explanations, anomaly types, value
    exp = explain(y2, Z2, prof, ens, top=300)
    exp.to_csv(T / "top_anomalies.csv", index=False)
    idx = np.argsort(-ens)[: int(round(ALERT * 3 * len(y2)))]          # top 3% for typing
    lab, types, k = anomaly_types(Z2, idx)
    types.to_csv(T / "anomaly_types.csv", index=False)
    typed = pd.DataFrame({"practice_code": y2.practice_code.values[idx], "anomaly_type": lab})
    meta["anomaly_types_k"] = int(k)

    # per-practice section z-scores (for the dashboard) and score table
    zdf = pd.DataFrame(np.round(Z2, 2), columns=ADJ_COLS)
    zdf.insert(0, "practice_code", y2.practice_code.values)
    zdf.to_parquet(T / "section_z_Y2.parquet", index=False)
    out = y2[["practice_code", "practice_name", "icb_code", "icb_name", "postcode", "list_size", "PCN_NAME",
              "items_total", "cost_total"]].merge(
        S, on="practice_code").merge(typed, on="practice_code", how="left")
    out["ensemble_pct"] = out.ensemble.rank(pct=True)
    out["flagged"] = out.ensemble >= out.ensemble.quantile(1 - ALERT)
    out = out.join(burden.rename("measure_flags"))
    out.to_parquet(T / "scores_Y2.parquet", index=False)
    flags.assign(practice_code=y2.practice_code.values).to_parquet(T / "measure_flags_Y2.parquet", index=False)

    # PCA view and what the residual detector sees
    pr = models["pca_residual"]
    meta["pca_components_80pct"] = int(pr.pca.n_components_)
    loadings = pd.DataFrame(pr.pca.components_[:3].T, index=[sec_name(c) for c in ADJ_COLS], columns=["PC1", "PC2", "PC3"])
    loadings.to_csv(T / "pca_loadings.csv")
    P = pr.pca.transform(np.clip(Z2, -10, 10))[:, :2]
    pd.DataFrame({"practice_code": y2.practice_code.values, "pc1": P[:, 0], "pc2": P[:, 1]}).to_parquet(
        T / "pca_coords_Y2.parquet", index=False)

    # ---- what demographic adjustment changes: the same ensemble on the demographics-blind composition profile
    pc = Profile().fit(y2)
    Zc = pc.transform(y2)
    ens_c = DETECTORS["ensemble"]().fit(Zc).score(Zc)
    fc = ens_c >= np.quantile(ens_c, 1 - ALERT)
    old = y2[AGE_SEX[5:8]].sum(1) + y2[AGE_SEX[13:16]].sum(1)        # share aged 65+
    young = y2[["as_F_15-24", "as_M_15-24"]].sum(1)
    comp = pd.DataFrame([{"group": g, "practices": int(m.sum()), "share_65plus": old[m].mean(),
                          "share_15_24": young[m].mean(), "median_list_size": y2.list_size[m].median()}
                         for g, m in [("Flagged only without adjustment", fc & ~fl), ("Flagged both ways", fc & fl),
                                      ("Flagged only after adjustment", fl & ~fc), ("All practices", np.ones(len(y2), bool))]])
    comp.to_csv(T / "adjustment_comparison.csv", index=False)
    meta["spearman_adjusted_vs_composition"] = float(spearmanr(ens, ens_c)[0])
    pd.DataFrame({"practice_code": y2.practice_code.values, "ensemble_composition": ens_c}).to_parquet(
        T / "scores_composition_Y2.parquet", index=False)
    print(comp.round(3).to_string())

    change_detection(y1, y2, meta)

    joblib.dump({"profile": prof, "models": {k: models[k] for k in ["robust_z", "pca_residual", "mcd", "iforest", "lof"]},
                 "ensemble": models["ensemble"]}, MOD / "detectors_Y2.joblib", compress=3)
    (T / "meta.json").write_text(json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    main()

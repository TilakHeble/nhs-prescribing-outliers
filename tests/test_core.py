from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from prescribing_outliers import detect as D
from prescribing_outliers.build import measures
from prescribing_outliers.download import MEASURES, build_query
from prescribing_outliers.experiments import inject

ROOT = Path(__file__).resolve().parents[1]


def toy_practices(n=300, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.dirichlet(np.ones(len(D.PROFILE_COLS)) * 2)
    rows = []
    for i in range(n):
        tot = rng.integers(20_000, 200_000)
        p = rng.dirichlet(base * 400)
        rows.append(rng.multinomial(tot, p))
    df = pd.DataFrame(rows, columns=D.PROFILE_COLS)
    shares = rng.dirichlet(np.ones(16) * 5, n)
    for j, c in enumerate(D.AGE_SEX):
        df[c] = shares[:, j]
    df["list_size"] = df[D.PROFILE_COLS].sum(1) / 20
    return df


def test_query_builder_handles_both_schemas():
    new = build_query("202608", {"chem": "bnf_chemical_substance_code", "pres": "bnf_presentation_code"})
    old = build_query("202409", {"chem": "bnf_chemical_substance", "pres": "bnf_code"})
    assert "bnf_presentation_code LIKE '0501080W0%'" in new and "bnf_code LIKE '0501080W0%'" in old
    assert "{pres}" not in new and "{pres}" not in old
    assert "SAFE_CAST(items AS FLOAT64)" in new and new.endswith("GROUP BY practice_code")


def test_clr_is_centred_and_scale_free():
    x = np.array([[10, 20, 70], [1, 2, 7]])
    c = D.clr(x * 100, pseudo=0)
    assert np.allclose(c.sum(1), 0)
    assert np.allclose(D.clr(x, pseudo=0)[0], D.clr(x * 1000, pseudo=0)[0])


def test_measures_ratio_and_per_patient():
    df = pd.DataFrame({"list_size": [2000.0], "items_total": [1.0], "cost_total": [1.0]})
    for name, (num, den, val, _) in MEASURES.items():
        df[f"mn_{name}"] = 10.0
        if den:
            df[f"md_{name}"] = 40.0
    m = measures(df)
    assert m.loc[0, "trimethoprim_vs_nitro"] == pytest.approx(0.25)
    assert m.loc[0, "strong_opioids"] == pytest.approx(5.0)          # 10 items per 2,000 patients = 5 per 1,000


def test_adjusted_profile_removes_volume_and_is_frozen():
    df = toy_practices()
    ap = D.AdjustedProfile().fit(df)
    Z = ap.transform(df)
    assert Z.shape == (len(df), len(D.ADJ_COLS)) and np.isfinite(Z).all()
    doubled = df.copy()
    doubled[D.PROFILE_COLS] = df[D.PROFILE_COLS] * 2                 # same mix, twice the items
    Z2 = ap.transform(doubled)
    diff = np.abs(Z2[:, :-1] - Z[:, :-1])
    assert np.median(diff) < 0.05 and diff.max() < 1.0               # the mix barely moves (only via shrinkage of tiny sections)
    assert (Z2[:, -1] > Z[:, -1]).all()                              # the volume feature goes up


def test_change_profile_is_zero_for_unchanged_mix():
    df = toy_practices()
    cp = D.ChangeProfile().fit(df, df)
    C = cp.transform(df, df)
    assert np.allclose(C, 0, atol=1e-9)


@pytest.mark.parametrize("kind", ["spike_3x", "spike_2x", "new_area", "substitution", "diffuse_1.5x"])
def test_injection_changes_counts(kind):
    df = toy_practices(50)
    share_med = np.median(df[D.PROFILE_COLS].values / df[D.PROFILE_COLS].values.sum(1, keepdims=True), 0)
    r = df[D.PROFILE_COLS].values[0]
    out = inject(r, kind, np.random.default_rng(1), share_med)
    assert out.shape == r.shape and (out >= 0).all() and not np.array_equal(out, r)


def test_change_detection_catches_a_big_spike():
    df = toy_practices(400)
    rng = np.random.default_rng(3)
    after = df.copy()
    after[D.PROFILE_COLS] = np.vstack([rng.multinomial(int(r.sum()), r / r.sum()) for r in df[D.PROFILE_COLS].values])
    cp = D.ChangeProfile().fit(df, after)
    C = cp.transform(df, after)
    m = D.DETECTORS["max_z"]().fit(C)
    thr = np.quantile(m.score(C), 0.99)
    spiked = after.iloc[:20].copy()
    col = D.PROFILE_COLS[np.argmax(df[D.PROFILE_COLS].mean().values[:-1])]
    spiked[col] = spiked[col] * 3
    assert (m.score(cp.transform(df.iloc[:20], spiked)) > thr).mean() >= 0.9


@pytest.mark.parametrize("name", ["robust_z", "max_z", "pca_residual", "mcd", "iforest", "lof", "knn", "ocsvm", "ensemble"])
def test_detectors_rank_an_obvious_outlier_high(name):
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(500, 30))
    out = np.full((1, 30), 6.0)
    m = D.DETECTORS[name]().fit(Z)
    assert (m.score(out)[0] > m.score(Z)).mean() > 0.99


@pytest.mark.skipif(not (ROOT / "outputs/tables/scores_Y2.parquet").exists(), reason="run experiments first")
def test_saved_outputs_are_consistent():
    s = pd.read_parquet(ROOT / "outputs/tables/scores_Y2.parquet")
    assert s.practice_code.is_unique and s.flagged.mean() == pytest.approx(0.01, abs=0.002)
    c = pd.read_parquet(ROOT / "outputs/tables/change_scores.parquet")
    assert c.flagged.mean() == pytest.approx(0.01, abs=0.002)

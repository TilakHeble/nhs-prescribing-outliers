"""Prescribing profiles and a family of anomaly detectors with a common interface.

Every detector is fitted on a reference set of practices and returns an anomaly score for any set of practices
(higher = more unusual), so the same fitted model can score next year's practices or synthetic test cases.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import MinCovDet
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.neural_network import MLPRegressor
from sklearn.svm import OneClassSVM

from prescribing_outliers.build import ITEM_COLS

PROFILE_COLS = ITEM_COLS + ["i_other"]


def clr(counts: np.ndarray, pseudo: float = 0.5) -> np.ndarray:
    """Centred log-ratio transform of item counts (Aitchison, 1986). A practice's prescribing is a composition:
    a share of items in each BNF section. Shares live on a simplex (they sum to one), so ordinary distances and
    correlations between them are distorted. CLR maps them to unconstrained space. Zeros are replaced by a
    pseudocount of half an item."""
    x = np.log(np.asarray(counts, dtype=float) + pseudo)
    return x - x.mean(axis=1, keepdims=True)


class Profile:
    """CLR of section items, then robust standardisation (median / MAD of the reference practices)."""

    def fit(self, df):
        X = clr(df[PROFILE_COLS].values)
        self.med = np.median(X, 0)
        self.mad = 1.4826 * np.median(np.abs(X - self.med), 0)
        self.mad[self.mad < 1e-6] = 1e-6
        return self

    def transform(self, df):
        return (clr(df[PROFILE_COLS].values) - self.med) / self.mad

    def fit_transform(self, df):
        return self.fit(df).transform(df)


AGE_SEX = [f"as_{s}_{a}" for s in "FM" for a in
           ["00-04", "05-14", "15-24", "25-44", "45-64", "65-74", "75-84", "85+"]]


class AdjustedProfile:
    """Prescribing adjusted for each practice's age-sex mix (indirect standardisation by regression).

    For every BNF section a Poisson regression of items per registered patient on the 16 age-sex band shares
    (weighted by list size) gives the items a practice *would* prescribe with the national pattern for its
    population. The profile is then:
    * for each section, log((observed + a) / (expected + a)) with expected rescaled to the practice's own total,
      so the profile describes *what* is prescribed with demographics and overall volume removed. The constant
      a = 5 items shrinks small sections towards "as expected", the same idea as a funnel plot: 3 items where 1
      was expected is weak evidence, 300 where 100 were expected is strong;
    * one volume feature: log(total observed / total expected items), i.e. how much is prescribed overall.
    Each feature is robustly standardised (median / MAD) over the reference practices."""

    def fit(self, df):
        from sklearn.linear_model import PoissonRegressor
        X = df[AGE_SEX].values
        n = df.list_size.values
        self.models = []
        for c in PROFILE_COLS:
            m = PoissonRegressor(alpha=1e-4, max_iter=1000).fit(X, df[c].values / n, sample_weight=n)
            self.models.append(m)
        F = self._raw(df)
        self.med = np.median(F, 0)
        self.mad = 1.4826 * np.median(np.abs(F - self.med), 0)
        self.mad[self.mad < 1e-6] = 1e-6
        return self

    def expected(self, df):
        X, n = df[AGE_SEX].values, df.list_size.values
        return np.column_stack([m.predict(X) * n for m in self.models])

    shrink = 5.0

    def _raw(self, df):
        O, E = df[PROFILE_COLS].values.astype(float), self.expected(df)
        vol = np.log(O.sum(1) / E.sum(1))
        E = E * np.exp(vol)[:, None]                      # same total as observed
        L = np.log((O + self.shrink) / (E + self.shrink))
        return np.column_stack([L, vol])

    def transform(self, df):
        return (self._raw(df) - self.med) / self.mad

    def fit_transform(self, df):
        return self.fit(df).transform(df)


ADJ_COLS = PROFILE_COLS + ["volume"]


class ChangeProfile:
    """Year-on-year change in each practice's own prescribing mix, scaled by how noisy that change is.

    For section j, the change in log share between years, divided by its Poisson standard error:
        z_j = [log((O2_j + a) / T2) - log((O1_j + a) / T1)] / sqrt(1/(O1_j + a) + 1/(O2_j + a))
    so a section with 3 items cannot produce a large z by chance, while 300 -> 600 does. Each z is then divided by
    its robust spread across all practices (about 1.8: real practices vary more than Poisson noise, i.e.
    over-dispersion) and centred on the national median change (which removes England-wide trends such as a new
    drug being adopted everywhere). A practice is compared with itself, so stable differences in its population
    (students, care homes) cancel out."""
    a = 2.0

    def _raw(self, A, B):
        O1, O2 = A[PROFILE_COLS].values.astype(float), B[PROFILE_COLS].values.astype(float)
        l1 = np.log((O1 + self.a) / O1.sum(1, keepdims=True))
        l2 = np.log((O2 + self.a) / O2.sum(1, keepdims=True))
        return (l2 - l1) / np.sqrt(1 / (O1 + self.a) + 1 / (O2 + self.a))

    def fit(self, A, B):
        C = self._raw(A, B)
        self.med = np.median(C, 0)
        self.sd = 1.4826 * np.median(np.abs(C - self.med), 0)
        self.sd[self.sd < 1e-6] = 1e-6
        return self

    def transform(self, A, B):
        return (self._raw(A, B) - self.med) / self.sd


# ----------------------------------------------------------------------------- detectors
class RobustZ:
    """Baseline: root-mean-square of robust z-scores across sections (each clipped at 10)."""
    name = "Robust z-scores"

    def fit(self, Z):
        return self

    def score(self, Z):
        return np.sqrt(np.mean(np.clip(Z, -10, 10) ** 2, axis=1))


class MaxZ:
    """Largest absolute robust z-score in any single section: built for *sparse* anomalies (one area of
    prescribing far out of line), which averaging scores dilute."""
    name = "Max robust z (single section)"

    def fit(self, Z):
        return self

    def score(self, Z):
        return np.abs(np.clip(Z, -15, 15)).max(1)


class PCAResidual:
    """Squared reconstruction error after projecting on the leading principal components (the SPE / Q statistic
    used in industrial process monitoring). Captures practices that break the usual co-prescribing pattern."""
    name = "PCA reconstruction error"

    def __init__(self, var=0.8):
        self.var = var

    def fit(self, Z):
        Zc = np.clip(Z, -10, 10)
        self.pca = PCA(self.var, svd_solver="full", random_state=0).fit(Zc)
        return self

    def score(self, Z):
        Zc = np.clip(Z, -10, 10)
        R = Zc - self.pca.inverse_transform(self.pca.transform(Zc))
        return (R ** 2).sum(1)

    def residuals(self, Z):
        Zc = np.clip(Z, -10, 10)
        return Zc - self.pca.inverse_transform(self.pca.transform(Zc))


class RobustMahalanobis:
    """Mahalanobis distance with a Minimum Covariance Determinant estimate (Rousseeuw, 1984) on the leading 20
    principal components: the covariance is estimated from the most central 75% of practices, so outliers cannot
    mask themselves by inflating it."""
    name = "Robust Mahalanobis (MCD)"

    def __init__(self, k=20):
        self.k = k

    def fit(self, Z):
        Zc = np.clip(Z, -10, 10)
        self.pca = PCA(self.k, random_state=0).fit(Zc)
        self.mcd = MinCovDet(support_fraction=0.75, random_state=0).fit(self.pca.transform(Zc))
        return self

    def score(self, Z):
        return self.mcd.mahalanobis(self.pca.transform(np.clip(Z, -10, 10)))


class IForest:
    """Isolation forest (Liu, Ting and Zhou, 2008): outliers are separated from the rest by fewer random splits."""
    name = "Isolation forest"

    def fit(self, Z):
        self.m = IsolationForest(n_estimators=500, max_samples=512, random_state=0, n_jobs=-1).fit(np.clip(Z, -10, 10))
        return self

    def score(self, Z):
        return -self.m.score_samples(np.clip(Z, -10, 10))


class LOF:
    """Local outlier factor (Breunig et al., 2000): density relative to the practice's 35 nearest neighbours, so a
    practice can be unusual *for its kind* even if its kind is unusual."""
    name = "Local outlier factor"

    def fit(self, Z):
        self.pca = PCA(30, random_state=0).fit(np.clip(Z, -10, 10))
        self.m = LocalOutlierFactor(n_neighbors=35, novelty=True).fit(self.pca.transform(np.clip(Z, -10, 10)))
        return self

    def score(self, Z):
        return -self.m.score_samples(self.pca.transform(np.clip(Z, -10, 10)))


class KNNDistance:
    """Mean distance to the 10 nearest reference practices: the simplest distance-based detector."""
    name = "k-NN distance"

    def fit(self, Z):
        self.pca = PCA(30, random_state=0).fit(np.clip(Z, -10, 10))
        self.ref = self.pca.transform(np.clip(Z, -10, 10))
        self.nn = NearestNeighbors(n_neighbors=11).fit(self.ref)
        return self

    def score(self, Z):
        P = self.pca.transform(np.clip(Z, -10, 10))
        d, _ = self.nn.kneighbors(P)
        # when scoring the reference set itself, the first neighbour is the point: drop the zero distance
        d = np.where(d[:, :1] < 1e-9, d[:, 1:], d[:, :-1])
        return d.mean(1)


class OCSVM:
    """One-class SVM with an RBF kernel (Schölkopf et al., 2001), on 30 principal components; nu = 0.02."""
    name = "One-class SVM"

    def fit(self, Z):
        self.pca = PCA(30, random_state=0).fit(np.clip(Z, -10, 10))
        P = self.pca.transform(np.clip(Z, -10, 10))
        self.s = P.std(0)
        self.m = OneClassSVM(nu=0.02, gamma="scale").fit(P / self.s)
        return self

    def score(self, Z):
        return -self.m.score_samples(self.pca.transform(np.clip(Z, -10, 10)) / self.s)


class Autoencoder:
    """A small dense autoencoder (93 -> 48 -> 12 -> 48 -> 93, tanh), trained to reconstruct each practice's profile;
    the anomaly score is the reconstruction error. A non-linear cousin of PCA reconstruction error."""
    name = "Autoencoder"

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, Z):
        Zc = np.clip(Z, -6, 6) / 3
        self.m = MLPRegressor(hidden_layer_sizes=(48, 12, 48), activation="tanh", alpha=1e-3, learning_rate_init=1e-3,
                              max_iter=400, early_stopping=True, n_iter_no_change=15, random_state=self.seed).fit(Zc, Zc)
        return self

    def score(self, Z):
        Zc = np.clip(Z, -6, 6) / 3
        return ((Zc - self.m.predict(Zc)) ** 2).sum(1)


DETECTORS = {"robust_z": RobustZ, "max_z": MaxZ, "pca_residual": PCAResidual, "mcd": RobustMahalanobis, "iforest": IForest,
             "lof": LOF, "knn": KNNDistance, "ocsvm": OCSVM, "autoencoder": Autoencoder}


def rank_pct(s):
    return pd.Series(s).rank(pct=True).values


class Ensemble:
    """Average percentile rank of the robust z, PCA-residual, MCD, isolation-forest and LOF scores (fitted on the
    reference practices). Rank averaging puts detectors with very different score scales on one footing."""
    name = "Ensemble (mean rank)"
    members = ["robust_z", "pca_residual", "mcd", "iforest", "lof"]

    def fit(self, Z):
        self.d = {k: DETECTORS[k]().fit(Z) for k in self.members}
        self.ref = {k: np.sort(m.score(Z)) for k, m in self.d.items()}
        return self

    def score(self, Z):
        # percentile of each new score within the reference distribution of that detector
        return np.mean([np.searchsorted(self.ref[k], m.score(Z)) / len(self.ref[k]) for k, m in self.d.items()], axis=0)


DETECTORS["ensemble"] = Ensemble


class ChangeEnsemble(Ensemble):
    """For year-on-year change: mean percentile of the single-section maximum and the PCA residual, the two
    detectors that recover injected changes best."""
    name = "Change ensemble (max z + PCA residual)"
    members = ["max_z", "pca_residual"]


DETECTORS["change_ensemble"] = ChangeEnsemble

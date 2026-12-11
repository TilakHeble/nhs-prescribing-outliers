"""Static figures for the README and documents (outputs/figures)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T, FIG = ROOT / "outputs/tables", ROOT / "outputs/figures"
FIG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"figure.dpi": 130, "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlelocation": "left",
                     "legend.frameon": False})
KIND_LABEL = {"spike_3x": "One section x3", "spike_2x": "One section x2", "new_area": "New area of prescribing",
              "substitution": "Half of one section\nswitched to another", "diffuse_1.5x": "Five sections x1.5"}
meta = json.loads((T / "meta.json").read_text())


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def synthetic():
    cs = pd.read_csv(T / "synthetic_results.csv")
    ch = pd.read_csv(T / "synthetic_results_change.csv")
    kinds = list(KIND_LABEL)
    best_cs = cs.groupby("anomaly").recall_at_1pct.max().reindex(kinds)
    ens_cs = cs[cs.detector == "ensemble"].set_index("anomaly").recall_at_1pct.reindex(kinds)
    ens_ch = ch[ch.detector == "change_ensemble"].set_index("anomaly").recall_at_1pct.reindex(kinds)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    y = np.arange(len(kinds))[::-1]
    for v, c, lab, off in [(ens_cs, GREY, "Compared with other practices (ensemble)", 0.18),
                           (best_cs, BLUE, "Compared with other practices (best single detector)", 0),
                           (ens_ch, ORANGE, "Compared with its own previous year (change ensemble)", -0.18)]:
        ax.scatter(v.values * 100, y + off, s=60, c=c, edgecolor="white", linewidth=1.2, label=lab, zorder=3)
    for yi, v in zip(y, ens_ch.values):
        ax.text(v * 100 + 2, yi - 0.18, f"{v:.0%}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y); ax.set_yticklabels([KIND_LABEL[k] for k in kinds])
    ax.set_xlim(0, 105); ax.set_xlabel("% of injected anomalies caught when 1% of practices are flagged")
    ax.set_title("Synthetic anomalies: a practice is easier to judge against itself than against others")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), fontsize=8, ncol=1)
    save(fig, "synthetic_recall.png")


def persistence():
    p = pd.read_csv(T / "persistence.csv").sort_values("top1pct_flagged_again")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(p))
    ax.barh(y, p.top1pct_flagged_again * 100, color=BLUE, height=0.6)
    for yi, v in zip(y, p.top1pct_flagged_again):
        ax.text(v * 100 + 1, yi, f"{v:.0%}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(p.name)
    ax.set_xlim(0, 105); ax.set_xlabel("% of practices in the top 1% in 2024-25 that are in the top 1% again in 2025-26")
    ax.set_title("Cross-sectional outliers are the same practices year after year")
    save(fig, "persistence.png")


def types_map():
    s = pd.read_parquet(T / "scores_Y2.parquet").merge(pd.read_parquet(T / "pca_coords_Y2.parquet"), on="practice_code")
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.scatter(s.pc1, s.pc2, s=6, c="#d6d4cd", label="All practices", zorder=1)
    cols = [BLUE, ORANGE, AQUA, "#e87ba4", "#6250d6"]
    types = pd.read_csv(T / "anomaly_types.csv")
    for t, row in types.iterrows():
        g = s[s.anomaly_type == row.type]
        lab = " + ".join(x.split(" (")[0].strip() for x in row.highest.split(";")[:2])
        ax.scatter(g.pc1, g.pc2, s=22, c=cols[t % len(cols)], edgecolor="white", linewidth=0.8,
                   label=f"Type {t + 1} ({len(g)}): high {lab}", zorder=2)
    for _, r in s.nlargest(8, "ensemble").iterrows():
        ax.annotate(r.practice_name.title()[:28], (r.pc1, r.pc2), xytext=(4, 3), textcoords="offset points",
                    fontsize=7.5, color=MUTED)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.set_title("Most unusual 3% of practices, 2025-26 (demographically adjusted prescribing, PCA)")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
    save(fig, "anomaly_types_map.png")


def measure_lift():
    a = pd.read_csv(T / "measure_lift_flagged.csv").set_index("measure")
    b = pd.read_csv(T / "change_measure_lift.csv").set_index("measure")
    m = a.index.intersection(b.index)
    d = pd.DataFrame({"desc": a.loc[m, "description"], "cross": a.loc[m, "lift"], "change": b.loc[m, "lift"]})
    d = d.sort_values("change")
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(d))
    ax.scatter(d.cross, y + 0.15, s=45, c=BLUE, label="Flagged as different from other practices", zorder=3)
    ax.scatter(d.change, y - 0.15, s=45, c=ORANGE, label="Flagged as changed from its previous year", zorder=3)
    ax.axvline(1, color=MUTED, lw=1)
    ax.set_yticks(y); ax.set_yticklabels([x[:60] for x in d.desc], fontsize=8)
    ax.set_xlabel("Lift: how much more often flagged practices are extreme on the measure (1 = no difference)")
    ax.set_title("Quality measures the detectors never saw")
    ax.legend(loc="lower right", fontsize=8)
    save(fig, "measure_lift.png")


if __name__ == "__main__":
    synthetic(); persistence(); types_map(); measure_lift()

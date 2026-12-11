"""NHS prescribing outliers dashboard.

Reads precomputed tables in outputs/tables (no model training at runtime).
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "outputs/tables"
NAMES = pd.read_csv(ROOT / "data/reference/bnf_sections.csv", dtype=str).set_index("code").name.to_dict()
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#8a8984"

st.set_page_config(page_title="NHS prescribing outliers", page_icon="💊", layout="wide")


def sec(c):
    return "Overall prescribing volume" if c == "volume" else NAMES.get(c.replace("i_", ""), c)


@st.cache_data
def load():
    s = pd.read_parquet(T / "scores_Y2.parquet")
    c = pd.read_parquet(T / "change_scores.parquet")
    z = pd.read_parquet(T / "section_z_Y2.parquet")
    cz = pd.read_parquet(T / "change_z.parquet")
    it = pd.read_parquet(T / "section_items_y1_y2.parquet")
    return s, c, z, cz, it


s, c, z, cz, items = load()
meta = json.loads((T / "meta.json").read_text())

st.title("Which GP practices prescribe unusually, and which have changed?")
st.caption("Anomaly detection on every prescription from about 6,000 English GP practices, September 2024 to August 2026 "
           "(NHSBSA English Prescribing Dataset), adjusted for each practice's registered population "
           "(NHS England, Patients Registered at a GP Practice). Open Government Licence v3.0.")

tabs = st.tabs(["Overview", "Changed from last year", "Different from others", "Practice explorer", "How well does it work?"])

# ----------------------------------------------------------------------------- overview
with tabs[0]:
    ch = pd.read_csv(T / "synthetic_results_change.csv")
    cs = pd.read_csv(T / "synthetic_results.csv")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("GP practices", f"{meta['practices_Y2']:,}")
    c2.metric("Flagged each way (top 1%)", f"{int(s.flagged.sum())}")
    rec_change = ch[(ch.detector == "change_ensemble") & (ch.anomaly == "spike_3x")].recall_at_1pct.iloc[0]
    rec_cross = cs[cs.anomaly == "spike_3x"].recall_at_1pct.max()
    c3.metric("Injected x3 spikes caught, vs own last year", f"{rec_change:.0%}")
    c4.metric("Same spikes caught, vs other practices", f"{rec_cross:.0%}", "best single detector", delta_color="off")
    st.markdown(
        "**Two questions, two answers.**\n\n"
        "* **Different from other practices:** the detectors find *special populations*: student health services, "
        "care-home practices, homeless and special-allocation services. They are flagged year after year and are "
        "clinically explicable. Useful context, but a medicines team already knows them.\n"
        "* **Changed from its own previous year:** comparing each practice with itself removes stable differences. "
        "Injected anomalies of realistic size are caught 74-93% of the time at a 1% alert rate, against 2-21% "
        "cross-sectionally. The practices it flags are about **4 times** as likely to have had the biggest moves in "
        "gabapentinoid, strong-opioid and hypnotic prescribing, measures the detector never saw.")
    kinds = ["spike_3x", "spike_2x", "new_area", "substitution", "diffuse_1.5x"]
    lab = {"spike_3x": "One section x3", "spike_2x": "One section x2", "new_area": "New area", "substitution": "Substitution",
           "diffuse_1.5x": "Five sections x1.5"}
    d = pd.DataFrame({"anomaly": [lab[k] for k in kinds] * 2,
                      "recall": list(cs.groupby("anomaly").recall_at_1pct.max().reindex(kinds)) +
                      list(ch[ch.detector == "change_ensemble"].set_index("anomaly").recall_at_1pct.reindex(kinds)),
                      "compared with": ["other practices (best detector)"] * 5 + ["its own previous year"] * 5})
    fig = px.bar(d, x="anomaly", y="recall", color="compared with", barmode="group",
                 color_discrete_map={"other practices (best detector)": BLUE, "its own previous year": ORANGE},
                 title="Synthetic anomalies caught when 1% of practices are flagged", height=380)
    fig.update_layout(yaxis_tickformat=".0%", xaxis_title=None, yaxis_title=None, legend_title=None)
    st.plotly_chart(fig, width="stretch")

# ----------------------------------------------------------------------------- change
with tabs[1]:
    t = pd.read_csv(T / "top_changers.csv")
    st.subheader("Biggest changes in prescribing mix, 2024-25 to 2025-26")
    st.caption("Each section's change in share of items, scaled by its Poisson noise and by how much practices normally "
               "move. 'Possible restructure' marks practices whose total items changed by more than 30% "
               "(likely a merger or split). A change is a reason for a conversation, not evidence of a problem.")
    hide = st.checkbox("Hide possible mergers/splits", value=True)
    icbs = ["All ICBs"] + sorted(t.icb_name.dropna().unique())
    icb = st.selectbox("ICB", icbs, key="icb_c")
    v = t[~t.possible_restructure] if hide else t
    if icb != "All ICBs":
        v = v[v.icb_name == icb]
    st.dataframe(v[["rank", "practice_name", "icb_name", "list_size", "driver_1", "driver_2", "driver_3", "cost_of_increases"]]
                 .head(60).rename(columns={"cost_of_increases": "£ of large increases"})
                 .style.format({"list_size": "{:,.0f}", "£ of large increases": "£{:,.0f}"}),
                 hide_index=True, width="stretch", height=560)

# ----------------------------------------------------------------------------- different
with tabs[2]:
    a = pd.read_csv(T / "top_anomalies.csv")
    st.subheader("Most unusual prescribing profiles, 2025-26 (adjusted for age and sex)")
    st.caption("Ensemble of five detectors. Most of the top of this list are special populations, which is expected "
               "and is why the change view is the better alert list.")
    st.dataframe(a[["rank", "practice_name", "icb_name", "list_size", "driver_1", "driver_2", "driver_3"]].head(60)
                 .style.format({"list_size": "{:,.0f}"}), hide_index=True, width="stretch", height=480)
    st.write("**Recurring kinds of unusual** (clusters of the 3% most unusual practices)")
    st.dataframe(pd.read_csv(T / "anomaly_types.csv"), hide_index=True, width="stretch")

# ----------------------------------------------------------------------------- explorer
with tabs[3]:
    opts = s.sort_values("practice_name")
    label = (opts.practice_name.str.title() + " (" + opts.practice_code + ")").tolist()
    pick = st.selectbox("Practice", label, index=0)
    code = pick.split("(")[-1].rstrip(")")
    row = s[s.practice_code == code].iloc[0]
    crow = c[c.practice_code == code]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Registered patients", f"{row.list_size:,.0f}")
    k2.metric("Items, 2025-26", f"{row.items_total:,.0f}")
    k3.metric("How unusual vs others (percentile)", f"{row.ensemble_pct:.0%}")
    if len(crow):
        k4.metric("How much it changed (percentile)", f"{(c.change_ensemble < crow.change_ensemble.iloc[0]).mean():.0%}")
    left, right = st.columns(2)
    zr = z[z.practice_code == code].drop(columns="practice_code").iloc[0]
    top = zr.reindex(zr.abs().sort_values(ascending=False).index).head(12)
    fig = go.Figure(go.Bar(x=top.values, y=[sec(i) for i in top.index], orientation="h",
                           marker_color=[ORANGE if v > 0 else BLUE for v in top.values]))
    fig.update_layout(title="Versus other practices (robust z, age-sex adjusted)", height=420,
                      yaxis=dict(autorange="reversed"), margin=dict(l=0, r=0, t=40, b=0))
    left.plotly_chart(fig, width="stretch")
    if len(crow):
        cr = cz[cz.practice_code == code].drop(columns="practice_code").iloc[0]
        topc = cr.reindex(cr.abs().sort_values(ascending=False).index).head(12)
        ir = items[items.practice_code == code].iloc[0]
        txt = [f"{ir[f'{i}_y1']:,.0f} → {ir[f'{i}_y2']:,.0f} items" for i in topc.index]
        fig = go.Figure(go.Bar(x=topc.values, y=[sec(i) for i in topc.index], orientation="h", text=txt,
                               marker_color=[ORANGE if v > 0 else BLUE for v in topc.values]))
        fig.update_layout(title="Versus its own previous year (change z)", height=420,
                          yaxis=dict(autorange="reversed"), margin=dict(l=0, r=0, t=40, b=0))
        right.plotly_chart(fig, width="stretch")
    st.caption("Orange = more than expected, blue = less. z-scores are in units of typical between-practice "
               "(left) or year-on-year (right) variation.")

# ----------------------------------------------------------------------------- evaluation
with tabs[4]:
    st.write("**Persistence of cross-sectional flags (top 1% in 2024-25 flagged again in 2025-26)**")
    st.dataframe(pd.read_csv(T / "persistence.csv"), hide_index=True, width="stretch")
    st.write("**Quality measures the detectors never saw:** how much more often flagged practices are extreme")
    m1 = pd.read_csv(T / "measure_lift_flagged.csv")[["description", "lift"]].rename(columns={"lift": "different-from-others lift"})
    m2 = pd.read_csv(T / "change_measure_lift.csv")[["description", "lift"]].rename(columns={"lift": "changed lift"})
    st.dataframe(m1.merge(m2, on="description").sort_values("changed lift", ascending=False)
                 .style.format({"different-from-others lift": "{:.1f}", "changed lift": "{:.1f}"}),
                 hide_index=True, width="stretch")
    st.write("**Synthetic anomalies, all detectors (recall at a 1% alert rate)**")
    cc = st.radio("Framing", ["Changed from own previous year", "Different from other practices"], horizontal=True)
    f = T / ("synthetic_results_change.csv" if cc.startswith("Changed") else "synthetic_results.csv")
    st.dataframe(pd.read_csv(f).pivot_table(index="name", columns="anomaly", values="recall_at_1pct")
                 .style.format("{:.0%}"), width="stretch")

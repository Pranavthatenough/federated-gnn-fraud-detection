"""Benchmarks: the committed sweep, explorable by study and metric."""

import plotly.graph_objects as go
import streamlit as st

from app import ui

t = ui.tokens()
bench = ui.load_benchmarks()

st.title("Benchmarks")

if bench is None:
    ui.lede("No benchmark results yet. Run `python experiments/run_sweep.py` to create them, "
            "then reload this page.")
    st.stop()

n_runs = bench.groupby(["experiment", "setting", "seed"]).ngroups
n_seeds = bench.seed.nunique()
ui.lede(
    f"{n_runs} training runs from <code>experiments/run_sweep.py</code>, each repeated with "
    f"{n_seeds} random seeds. Bars show the mean and the whisker shows the spread across "
    "seeds. Every score is for catching illicit transactions in future time steps."
)

STUDIES = {
    "models": "Model architectures",
    "attacks": "Malicious banks",
    "mismatch": "Mismatched banks",
    "privacy": "Privacy cost",
}
METRICS = {"pr_auc": "PR-AUC", "f1": "F1", "roc_auc": "ROC-AUC"}

c1, c2 = st.columns([2.2, 1])
study = c1.segmented_control("Study", list(STUDIES), format_func=STUDIES.get,
                             default="attacks", required=True)
metric = c2.segmented_control("Score", list(METRICS), format_func=METRICS.get,
                              default="pr_auc" if study != "attacks" else "roc_auc",
                              required=True, key=f"metric-{study}")
label = METRICS[metric]


def summary(exp):
    rows = bench[bench.experiment == exp]
    return (rows.groupby(["setting", "training"], sort=False)
            .agg(mean=(metric, "mean"), std=(metric, "std"), epsilon=("epsilon", "first"))
            .reset_index())


def bars(fig, x, s, name, color, hover):
    fig.add_trace(go.Bar(
        x=x, y=s["mean"], name=name, marker_color=color, marker_cornerradius=4,
        error_y=dict(type="data", array=s["std"], color=t["muted"], thickness=1.2, width=5),
        customdata=s["std"],
        hovertemplate=f"{hover}<br>{label} %{{y:.3f}} ± %{{customdata:.3f}}<extra></extra>",
    ))


fig = go.Figure()
table = None

if study == "models":
    s = summary("architectures")
    names = {"mlp": "MLP (no graph)", "gcn": "GCN", "sage": "GraphSAGE", "gat": "GAT"}
    for i, training in enumerate(["centralized", "federated"]):
        part = s[s.training == training]
        bars(fig, [names[x] for x in part.setting], part, training.capitalize(),
             t["series"][i], f"%{{x}}, {training}")
    fig.update_layout(barmode="group")
    piv = s.pivot(index="setting", columns="training", values="mean").reindex(list(names))
    best = piv.centralized.idxmax()
    reading = (f"Every graph model beats the MLP, which only sees each transaction's own "
               f"features. {names[best]} scores highest, and its federated version lands "
               f"within {abs(piv.loc[best, 'centralized'] - piv.loc[best, 'federated']):.3f} "
               f"of the centralized one.")
    table = s.assign(setting=s.setting.map(names))

elif study == "attacks":
    s = summary("robustness")
    s[["attack", "aggregator"]] = s.setting.str.split(" \\| ", expand=True)
    attacks = {"none": "No attack", "sign_flip": "Reversed update", "gaussian": "Random noise",
               "label_flip": "Flipped labels"}
    aggs = {"fedavg": "Average", "median": "Median", "trimmed_mean": "Trimmed mean"}
    for i, (agg, name) in enumerate(aggs.items()):
        part = s[s.aggregator == agg]
        bars(fig, [attacks[a] for a in part.attack], part, name, t["series"][i],
             f"%{{x}}, {name.lower()}")
    if metric == "roc_auc":
        ui.reference_line(fig, 0.5, "Random guessing")
    fig.update_layout(barmode="group")
    worst = s[s.aggregator == "fedavg"].nsmallest(1, "mean").iloc[0]
    trimmed = s[(s.aggregator == "trimmed_mean") & (s.attack == worst.attack)].iloc[0]
    reading = (f"One malicious bank out of four is enough to break plain averaging: under "
               f"{attacks[worst.attack].lower()} its {label} falls to {worst['mean']:.3f}. "
               f"Trimmed mean throws out the most extreme update for each weight and keeps "
               f"{trimmed['mean']:.3f}.")
    table = s.assign(attack=s.attack.map(attacks), aggregator=s.aggregator.map(aggs))[
        ["attack", "aggregator", "mean", "std"]]

elif study == "mismatch":
    s = summary("federation")
    bars(fig, s.setting.str.replace("mu=", "μ = "), s, label, t["series"][0], "%{x}")
    fig.update_layout(showlegend=False)
    iid, worst = s.iloc[0], s.iloc[1]
    best = s.iloc[2:].nlargest(1, "mean").iloc[0]
    reading = (f"When banks see very different shares of fraud, plain averaging drops from "
               f"{iid['mean']:.3f} to {worst['mean']:.3f} and varies a lot between seeds. "
               f"FedProx keeps each bank close to the shared model and recovers "
               f"{best['mean']:.3f}.")
    table = s[["setting", "mean", "std"]]

else:
    s = summary("privacy")
    dp = s[s.epsilon.notna()].sort_values("epsilon")
    no_dp = s[s.epsilon.isna()].iloc[0]
    fig.add_trace(go.Scatter(
        x=dp.epsilon, y=dp["mean"], mode="lines+markers", name="With privacy noise",
        line=dict(color=t["series"][0], width=2), marker=dict(size=9),
        error_y=dict(type="data", array=dp["std"], color=t["muted"], thickness=1.2, width=5),
        text=dp.setting.str.replace("z=", "noise "),
        hovertemplate="%{text}<br>ε = %{x:,.1f}<br>" + label + " %{y:.3f}<extra></extra>",
    ))
    fig.add_hline(y=no_dp["mean"], line=dict(color=t["series"][1], width=2, dash="dash"),
                  annotation_text="no privacy noise", annotation_position="top left",
                  annotation_font=dict(color=t["ink"], size=12))
    fig.add_vrect(x0=dp.epsilon.min() * 0.7, x1=10, fillcolor=t["band"], line_width=0,
                  layer="below", annotation_text="meaningful privacy (ε ≤ 10)",
                  annotation_position="bottom left", annotation_font=dict(color=t["muted"], size=11))
    fig.update_xaxes(type="log", title_text="Bank-level ε (log scale, smaller is safer)")
    fig.update_layout(showlegend=False)
    strong = dp.iloc[0]
    reading = (f"With only four banks, hiding any one bank takes noise as large as the signal "
               f"itself. At ε = {strong.epsilon:.1f} the {label} is {strong['mean']:.3f}, "
               f"against {no_dp['mean']:.3f} without noise. The model keeps its accuracy only "
               f"when ε is in the thousands, which protects almost nothing.")
    table = s[["setting", "epsilon", "mean", "std"]]

ui.style(fig, height=430)
fig.update_yaxes(title_text=f"Test {label}", rangemode="tozero")
if study != "privacy":
    fig.update_xaxes(showgrid=False)
ui.show(fig, key=f"bench-{study}-{metric}")
st.markdown(f'<div class="verdict">{reading}</div>', unsafe_allow_html=True)

if st.toggle("Show the numbers", key=f"table-{study}"):
    st.dataframe(
        table.rename(columns={"mean": f"{label} (mean)", "std": "std across seeds"}).round(3),
        hide_index=True, use_container_width=True,
    )

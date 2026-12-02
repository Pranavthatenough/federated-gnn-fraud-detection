"""Overview: a real fraud ring split across banks, headline findings, the dataset."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from app import ui

t = ui.tokens()
data, data_dir, key = ui.dataset()
cfg = ui.base_config(data_dir)

st.title("Catching fraud rings no single bank can see")
ui.lede(
    "Four banks train one fraud detector together. Each keeps its transactions private and "
    "shares only model weights. The chart below is a real ring from the data: its payments "
    "fall into more than one bank's records, so no bank holds the whole picture on its own."
)

# ---------------------------------------------------------------------------
# Hero: the fraud ring on a timeline, shaded by which bank recorded each step
# ---------------------------------------------------------------------------

ring = ui.find_fraud_ring(data, key)

if ring is None:
    st.info("No cross-bank fraud ring was found in this dataset. Try a larger synthetic network "
            "in the sidebar.")
else:
    by_id = {n["id"]: n for n in ring["nodes"]}
    lo, hi = ring["steps"]
    x_range = (lo - 0.7, hi + 0.7)

    fig = go.Figure()
    for i, w in enumerate(ring["windows"]):
        if w["end"] < x_range[0] or w["start"] > x_range[1]:
            continue
        x0, x1 = max(w["start"] - 0.5, x_range[0]), min(w["end"] + 0.5, x_range[1])
        shade = t["band"] if w["kind"] == "bank" and i % 2 == 0 else (
            t["future"] if w["kind"] != "bank" else "rgba(0,0,0,0)")
        fig.add_vrect(x0=x0, x1=x1, fillcolor=shade, line_width=0, layer="below")
        fig.add_annotation(x=(x0 + x1) / 2, y=1.0, yref="paper", yanchor="bottom",
                           text=f"<b>{w['name']}</b>", showarrow=False,
                           font=dict(size=13, color=t["ink"]))
        if w["start"] - 0.5 > x_range[0]:
            fig.add_vline(x=w["start"] - 0.5, line=dict(color=t["rule"], width=1.5, dash="dot"))

    # Payments: those crossing from one bank's records into another's are drawn heavier
    plain_x, plain_y, cross_x, cross_y = [], [], [], []
    for a, b in ring["edges"]:
        na, nb = by_id[a], by_id[b]
        xs, ys = (plain_x, plain_y) if na["window"] == nb["window"] else (cross_x, cross_y)
        xs += [na["x"], nb["x"], None]
        ys += [na["y"], nb["y"], None]
    fig.add_trace(go.Scatter(x=plain_x, y=plain_y, mode="lines", hoverinfo="skip",
                             line=dict(color=t["edge"], width=1.2), showlegend=False))
    fig.add_trace(go.Scatter(x=cross_x, y=cross_y, mode="lines", hoverinfo="skip",
                             name="Payment crossing banks",
                             line=dict(color=t["ink"], width=2.4)))

    styles = {
        "illicit": dict(color=t["illicit"], symbol="diamond", size=15, name="Illicit"),
        "licit": dict(color=t["licit"], symbol="circle", size=11, name="Licit"),
        "unlabelled": dict(color=t["unlabelled"], symbol="circle", size=9, name="Unlabelled"),
    }
    for label, s in styles.items():
        nodes = [n for n in ring["nodes"] if n["label"] == label]
        if not nodes:
            continue
        fig.add_trace(go.Scatter(
            x=[n["x"] for n in nodes], y=[n["y"] for n in nodes], mode="markers", name=s["name"],
            marker=dict(color=s["color"], symbol=s["symbol"], size=s["size"],
                        line=dict(color=t["paper"], width=2)),
            customdata=[[n["id"], n["step"], n["window"]] for n in nodes],
            hovertemplate=(f"<b>Transaction %{{customdata[0]}}</b><br>{label.capitalize()}"
                           "<br>Time step %{customdata[1]}<br>Recorded by %{customdata[2]}"
                           "<extra></extra>"),
        ))

    ui.style(fig, height=470)
    fig.update_layout(margin=dict(t=64, l=16, r=16, b=80), legend=dict(y=-0.1, yanchor="top"))
    fig.update_xaxes(range=x_range, dtick=1, tickprefix="Step ", showgrid=False)
    fig.update_yaxes(visible=False)
    ui.show(fig, key="ring")

    banks = ring["banks"]
    bank_text = " and ".join(banks) if len(banks) <= 2 else ", ".join(banks[:-1]) + f" and {banks[-1]}"
    ui.note(
        f"{ring['n_illicit']} illicit transactions across time steps {lo}–{hi}, recorded by "
        f"{bank_text}. Heavy lines are payments that cross from one bank's records into "
        "another's. A graph model learns from these connections, and federated training lets "
        "the banks learn from them together without pooling their data."
    )

# ---------------------------------------------------------------------------
# Headline findings, computed from the committed benchmark
# ---------------------------------------------------------------------------

bench = ui.load_benchmarks()
if bench is not None:
    st.subheader("What the benchmarks found")

    def mean(exp, setting, training, metric):
        rows = bench[(bench.experiment == exp) & (bench.setting == setting)
                     & (bench.training == training)]
        return rows[metric].mean()

    mlp = mean("architectures", "mlp", "centralized", "pr_auc")
    gat = mean("architectures", "gat", "centralized", "pr_auc")
    gat_fed = mean("architectures", "gat", "federated", "pr_auc")
    attacked = mean("robustness", "gaussian | fedavg", "federated", "roc_auc")
    defended = mean("robustness", "gaussian | trimmed_mean", "federated", "roc_auc")
    priv = bench[(bench.experiment == "privacy") & (bench.epsilon.notna())]
    strong = priv.loc[priv.epsilon.idxmin()]
    strong_pr = priv[priv.setting == strong.setting].pr_auc.mean()
    no_dp = mean("privacy", "no DP", "federated", "pr_auc")

    findings = [
        (f"+{(gat / mlp - 1) * 100:.0f}%", False,
         f"Reading the payment graph lifts PR-AUC from {mlp:.2f} (features only) to "
         f"{gat:.2f} with a graph attention network."),
        (f"{gat_fed:.2f} vs {gat:.2f}", False,
         "Federated training nearly matches pooling all the data, and no bank shares a "
         "transaction."),
        (f"{attacked:.2f} ROC-AUC", True,
         f"One bank sending noise drags plain averaging to random guessing. Trimmed-mean "
         f"aggregation holds at {defended:.2f}."),
        (f"ε = {strong.epsilon:.0f}", True,
         f"Strong privacy with only four banks wipes out the signal: PR-AUC falls from "
         f"{no_dp:.2f} to {strong_pr:.2f}."),
    ]
    cols = st.columns(4, gap="medium")
    for col, (num, bad, text) in zip(cols, findings):
        col.markdown(
            f'<div class="finding"><div class="num{" bad" if bad else ""}">{num}</div>'
            f"<p>{text}</p></div>",
            unsafe_allow_html=True,
        )
    st.space("small")
    st.page_link("views/benchmarks.py", label="Explore all 81 benchmark runs",
                 icon=":material/leaderboard:")

# ---------------------------------------------------------------------------
# The dataset over time
# ---------------------------------------------------------------------------

st.subheader("The data, step by step")
steps = data.time_step.numpy()
labels = data.y.numpy()
all_steps = np.arange(steps.min(), steps.max() + 1)
illicit_per_step = [int(((steps == s) & (labels == 1)).sum()) for s in all_steps]
licit_per_step = [int(((steps == s) & (labels == 0)).sum()) for s in all_steps]

fig = go.Figure()
for w in ui.bank_windows(cfg, data):
    shade = t["future"] if w["kind"] != "bank" else (
        t["band"] if ui.BANK_NAMES.index(w["name"]) % 2 == 0 else "rgba(0,0,0,0)")
    fig.add_vrect(x0=w["start"] - 0.5, x1=w["end"] + 0.5, fillcolor=shade, line_width=0,
                  layer="below")
    fig.add_annotation(x=(w["start"] + w["end"]) / 2, y=1.0, yref="paper", yanchor="bottom",
                       text=w["name"].replace(" (future)", ""), showarrow=False,
                       font=dict(size=12, color=t["muted"]))
fig.add_trace(go.Bar(
    x=all_steps, y=illicit_per_step, name="Illicit", marker_color=t["illicit"],
    marker_cornerradius=3,
    customdata=np.stack([licit_per_step], axis=-1),
    hovertemplate="Time step %{x}<br>%{y} illicit<br>%{customdata[0]} licit<extra></extra>",
))
ui.style(fig, height=260, legend=False)
fig.update_layout(margin=dict(t=30, l=64, b=52), bargap=0.25)
fig.update_xaxes(title_text="Time step", dtick=5, showgrid=False)
fig.update_yaxes(title_text="Illicit transactions")
ui.show(fig, key="timeline")
ui.note(
    f"Each bank holds the labels for its own stretch of history. Models are tuned on steps "
    f"{cfg.data.train_time_steps + 1}–{cfg.data.train_time_steps + cfg.data.val_time_steps} "
    f"and scored on step {cfg.data.train_time_steps + cfg.data.val_time_steps + 1} onward: "
    "transactions from a future none of the banks trained on."
)

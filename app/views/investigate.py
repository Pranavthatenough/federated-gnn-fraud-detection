"""Investigate: pick a suspicious transaction and see why the model flagged it."""

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from torch_geometric.utils import k_hop_subgraph

from app import ui
from src.explainability import explain_node, top_features

t = ui.tokens()
data, data_dir, key = ui.dataset()

st.title("Investigate a flag")

run = ui.current_run()
if run is None:
    ui.lede(
        "Train a model first, then come back to see which future transactions it flags and "
        "which connections pushed it to each decision. You can set one up on the Train page, "
        "or start a quick one here."
    )
    if st.button("Train a quick model", type="primary", icon=":material/play_arrow:"):
        cfg = ui.base_config(data_dir)
        cfg.model.architecture = "gat"
        cfg.train.federated_rounds = 10
        bar = st.progress(0.0, text="Training a federated GAT across 4 banks")
        ui.train(cfg, "federated", data, progress_callback=lambda s, i, n, m: bar.progress(
            i / n, text=f"Federated round {i} of {n}"))
        st.rerun()
    st.page_link("views/train.py", label="Configure a model on the Train page",
                 icon=":material/model_training:")
    st.stop()

if run["arch"] == "mlp":
    ui.lede("The MLP baseline ignores the payment graph, so there are no connections to explain. "
            "Train a graph model (GAT, GraphSAGE or GCN) to use this page.")
    st.page_link("views/train.py", label="Go to the Train page", icon=":material/model_training:")
    st.stop()

model, cfg = run["model"], run["cfg"]
probs = run["probs"][run["model_name"]]
threshold = run["results"][run["model_name"]]["threshold"]
y = data.y.numpy()
steps = data.time_step.numpy()
test_idx = np.where(data.test_mask.numpy())[0]

flagged = test_idx[probs[test_idx] >= threshold]
caught = int((y[flagged] == 1).sum())
ui.lede(
    f"The {run['model_name']} model flags <strong>{len(flagged)}</strong> of "
    f"{len(test_idx):,} future transactions at its threshold of {threshold:.2f}. "
    f"{caught} of those flags are real fraud. Click any point to open its case."
)

# ---------------------------------------------------------------------------
# Suspicion map: every test transaction, by time and predicted risk
# ---------------------------------------------------------------------------

rng = np.random.default_rng(0)
jitter = rng.uniform(-0.32, 0.32, size=len(test_idx))
fig = go.Figure()
for label, color, symbol, size in [("licit", t["licit"], "circle", 7),
                                   ("illicit", t["illicit"], "diamond", 10)]:
    sel = y[test_idx] == (1 if label == "illicit" else 0)
    ids = test_idx[sel]
    fig.add_trace(go.Scatter(
        x=steps[ids] + jitter[sel], y=probs[ids], mode="markers", name=label.capitalize(),
        marker=dict(color=color, symbol=symbol, size=size, opacity=0.85,
                    line=dict(color=t["paper"], width=1)),
        customdata=ids,
        hovertemplate=(f"<b>Transaction %{{customdata}}</b><br>Actually {label}"
                       "<br>Risk %{y:.2f}<extra></extra>"),
    ))
ui.reference_line(fig, threshold, f"Flag threshold ({threshold:.2f})", emphasis=True)
ui.style(fig, height=340)
fig.update_xaxes(title_text="Time step", dtick=1, showgrid=False)
top = float(max(probs[test_idx].max(), threshold))
fig.update_yaxes(title_text="Predicted risk of fraud", range=[-0.02 * top, min(1.04, top * 1.15)])
event = ui.show(fig, key="suspicion", on_select="rerun", selection_mode="points")



def pick_if_changed(source: str, value) -> None:
    """Open a case only when this control's selection actually changed, so a
    stale selection in one control never overrides a fresh pick in the other."""
    if value is not None and st.session_state.get(f"_last_{source}") != value:
        st.session_state["case"] = value
    st.session_state[f"_last_{source}"] = value


try:
    points = event["selection"]["points"]
except (TypeError, KeyError):
    points = []
plot_pick = int(points[0]["customdata"]) if points and "customdata" in points[0] else None

# ---------------------------------------------------------------------------
# Queue and case file
# ---------------------------------------------------------------------------

queue_ids = test_idx[np.argsort(-probs[test_idx])][:20]
if st.session_state.get("case") not in set(test_idx.tolist()):
    st.session_state["case"] = int(queue_ids[0])

left, right = st.columns([1, 1.9], gap="large")

with left:
    st.markdown("#### Highest risk")
    queue = pd.DataFrame({
        "Transaction": queue_ids,
        "Risk": probs[queue_ids],
        "Actually": [ui.label_name(y[i]) for i in queue_ids],
    })
    pick = st.dataframe(
        queue, hide_index=True, use_container_width=True, height=560,
        on_select="rerun", selection_mode="single-row", key="queue",
        column_config={
            "Risk": st.column_config.ProgressColumn("Risk", min_value=0.0, max_value=1.0,
                                                    format="%.2f"),
        },
    )
    rows = pick.selection.rows if pick else []
    pick_if_changed("row", int(queue_ids[rows[0]]) if rows else None)
    pick_if_changed("plot", plot_pick)


def explanation_for(node: int):
    cache = run["explanations"]
    if node not in cache:
        with st.spinner("Asking GNNExplainer which connections mattered"):
            cache[node] = explain_node(model, data, node, cfg)
    return cache[node]


def explanation_graph(explanation, node: int, top_k: int = 15) -> go.Figure:
    subset, sub_edges, mapping, edge_sel = k_hop_subgraph(
        node, num_hops=2, edge_index=data.edge_index, relabel_nodes=True)
    importance = explanation.edge_mask[edge_sel].detach().numpy()
    strongest = {}
    for (a, b), w in zip(sub_edges.t().tolist(), importance):
        pair = (min(a, b), max(a, b))
        if a != b:
            strongest[pair] = max(strongest.get(pair, 0.0), float(w))
    kept = sorted(strongest.items(), key=lambda kv: -kv[1])[:top_k]
    target = int(mapping[0])

    G = nx.Graph()
    G.add_node(target)
    G.add_weighted_edges_from((a, b, w) for (a, b), w in kept)
    pos = nx.spring_layout(G, seed=3, weight="weight", k=0.8)
    top_w = max([w for _, w in kept] + [1e-9])

    fig = go.Figure()
    for (a, b), w in kept:
        fig.add_trace(go.Scatter(
            x=[pos[a][0], pos[b][0]], y=[pos[a][1], pos[b][1]], mode="lines",
            line=dict(color=t["ink"], width=0.8 + 6.5 * w / top_w),
            opacity=0.25 + 0.6 * w / top_w, hoverinfo="skip", showlegend=False,
        ))
    nodes = list(G.nodes)
    global_ids = [int(subset[n]) for n in nodes]
    for label, color, symbol, size in [("illicit", t["illicit"], "diamond", 18),
                                       ("licit", t["licit"], "circle", 15),
                                       ("unlabelled", t["unlabelled"], "circle", 13)]:
        sel = [i for i, g in enumerate(global_ids) if ui.label_name(y[g]) == label and nodes[i] != target]
        if not sel:
            continue
        fig.add_trace(go.Scatter(
            x=[pos[nodes[i]][0] for i in sel], y=[pos[nodes[i]][1] for i in sel],
            mode="markers", name=f"{label.capitalize()} counterparty",
            marker=dict(color=color, symbol=symbol, size=size, line=dict(color=t["paper"], width=2)),
            customdata=[[global_ids[i], probs[global_ids[i]]] for i in sel],
            hovertemplate=(f"<b>Transaction %{{customdata[0]}}</b><br>{label.capitalize()}"
                           "<br>Model risk %{customdata[1]:.2f}<extra></extra>"),
        ))
    fig.add_trace(go.Scatter(
        x=[pos[target][0]], y=[pos[target][1]], mode="markers+text", name="This transaction",
        marker=dict(color=t["paper"], size=30, line=dict(color=t["illicit"], width=4),
                    symbol="circle"),
        text=[f"<br>{node}"], textposition="bottom center", textfont=dict(color=t["ink"], size=12),
        hovertemplate=f"<b>Transaction {node}</b><br>Under investigation<extra></extra>",
    ))
    ui.style(fig, height=420)
    fig.update_layout(margin=dict(l=8, r=8, b=8))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    return fig


with right:
    node = st.session_state["case"]
    p, truth = float(probs[node]), ui.label_name(y[node])
    is_flagged = p >= threshold
    if is_flagged and truth == "illicit":
        outcome = "a correct catch."
    elif is_flagged:
        outcome = "a false alarm."
    elif truth == "illicit":
        outcome = "a miss: it scored below the threshold."
    elif truth == "licit":
        outcome = "correctly left alone."
    else:
        outcome = "unconfirmed: nobody has labelled it."

    st.markdown(f"#### Transaction {node}")
    st.markdown(
        f'<div class="verdict{" flagged" if is_flagged else ""}">'
        f'<strong>{"Flagged" if is_flagged else "Not flagged"}</strong> with a risk of '
        f'<strong>{p:.2f}</strong> at time step {int(steps[node])}. It is actually '
        f'{truth}, so this is {outcome}</div>',
        unsafe_allow_html=True,
    )

    explanation = explanation_for(node)
    ui.show(explanation_graph(explanation, node), key=f"explain-{node}")
    ui.note("Thicker lines are the payments GNNExplainer found the model relied on most. "
            "Counterparties are coloured by what is known about them.")

    feats = top_features(explanation, node, k=8)
    feat_df = pd.DataFrame(feats, columns=["feature", "importance"])
    feat_df["feature"] = "Feature " + (feat_df.feature + 1).astype(str)
    lo, hi = feat_df.importance.min(), feat_df.importance.max()
    pad = max((hi - lo) * 0.25, hi * 0.01)
    ffig = go.Figure(go.Scatter(
        x=feat_df.importance, y=feat_df.feature, mode="markers",
        marker=dict(color=t["series"][0], size=12, line=dict(color=t["paper"], width=2)),
        hovertemplate="%{y}<br>Importance %{x:.3f}<extra></extra>",
    ))
    ui.style(ffig, height=300, legend=False)
    ffig.update_layout(margin=dict(l=104))
    ffig.update_yaxes(autorange="reversed", tickfont=dict(color=t["ink"]))
    ffig.update_xaxes(title_text="Importance to this decision", range=[lo - pad, hi + pad])
    st.markdown("#### Which of its own features mattered")
    ui.show(ffig, key=f"features-{node}")
    if hi > 0 and (hi - lo) / hi < 0.1:
        ui.note("These scores sit within a few percent of each other, so no single feature drove "
                "this decision. The payment links above carry more of the explanation.")

"""Train a model: configure banks, attackers and privacy, then train with live curves."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve

from app import ui
from src.aggregation import AGGREGATORS

t = ui.tokens()
data, data_dir, key = ui.dataset()

ARCH_LABELS = {"gat": "GAT", "sage": "GraphSAGE", "gcn": "GCN", "mlp": "MLP (no graph)"}
AGG_LABELS = {"fedavg": "Average", "median": "Median", "trimmed_mean": "Trimmed mean"}
ATTACK_LABELS = {"sign_flip": "Reverse its update", "gaussian": "Send random noise",
                 "label_flip": "Train on flipped labels"}

st.title("Train a model")
ui.lede(
    "Set up the consortium, decide whether anyone is cheating, and train. The roster on the "
    "right updates as you change the settings, so you can see who holds which labels before "
    "a single weight moves."
)

settings, board = st.columns([1, 1.7], gap="large")

with settings:
    st.markdown("#### Model")
    arch = st.segmented_control("Architecture", list(ARCH_LABELS), format_func=ARCH_LABELS.get,
                                default="gat", required=True)
    mode = st.radio("Compare against", ["both", "federated"], horizontal=True,
                    format_func={"both": "Centralized baseline too", "federated": "Federated only"}.get)

    st.markdown("#### Banks")
    num_banks = st.slider("Number of banks", 2, 8, 4)
    rounds = st.slider("Training rounds", 3, 30, 12)
    non_iid = st.toggle("Mismatched banks", help="Banks get very different shares of fraud "
                        "(a Dirichlet split) instead of a stretch of history each.")
    fedprox = st.select_slider("FedProx strength", options=[0.0, 0.01, 0.1, 1.0], value=0.0,
                               help="Pulls each bank's update back toward the shared model, "
                                    "which helps when banks are mismatched.")

    st.markdown("#### Threats")
    malicious = st.slider("Malicious banks", 0, num_banks - 1, 0)
    attack = st.selectbox("What a malicious bank does", list(ATTACK_LABELS),
                          format_func=ATTACK_LABELS.get, disabled=malicious == 0)
    aggregator = st.segmented_control("How the server combines updates", list(AGGREGATORS),
                                      format_func=AGG_LABELS.get, default="fedavg", required=True)

    st.markdown("#### Privacy")
    dp = st.toggle("Add differential-privacy noise")
    noise = st.select_slider("Noise level", options=[0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 1.0],
                             value=0.01, disabled=not dp)

cfg = ui.base_config(data_dir)
cfg.model.architecture = arch
cfg.data.num_clients = num_banks
cfg.data.non_iid = non_iid
cfg.train.federated_rounds = rounds
cfg.train.centralized_epochs = 60
cfg.federation.aggregator = aggregator
cfg.federation.fedprox_mu = fedprox
cfg.attack.num_malicious = malicious
cfg.attack.attack_type = attack
cfg.privacy.enable_dp = dp
cfg.privacy.dp_noise_multiplier = noise

if aggregator == "trimmed_mean" and int(cfg.federation.trim_ratio * num_banks) == 0:
    cfg.federation.trim_ratio = 1 / num_banks  # trim at least one bank from each end


def roster_chart(roster: pd.DataFrame) -> go.Figure:
    names = [f"{b}  (malicious)" if m else b for b, m in zip(roster.bank, roster.malicious)]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=names, x=roster.licit, name="Licit labels", orientation="h",
                         marker_color=t["licit"], marker_cornerradius=3,
                         hovertemplate="%{y}<br>%{x} licit labels<extra></extra>"))
    fig.add_trace(go.Bar(y=names, x=roster.illicit, name="Illicit labels", orientation="h",
                         marker_color=t["illicit"], marker_cornerradius=3,
                         hovertemplate="%{y}<br>%{x} illicit labels<extra></extra>"))
    ui.style(fig, height=70 + 42 * len(roster))
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.1, margin=dict(l=150))
    fig.update_yaxes(autorange="reversed", showgrid=False,
                     tickfont=dict(color=t["ink"], size=13))
    fig.update_xaxes(title_text="Labelled training transactions")
    return fig


def live_chart(history, x_title):
    fig = go.Figure(go.Scatter(
        x=list(range(1, len(history) + 1)), y=history,
        mode="lines+markers" if len(history) <= 30 else "lines",
        line=dict(color=t["series"][0], width=2), marker=dict(size=7),
        hovertemplate=f"{x_title} %{{x}}<br>PR-AUC %{{y:.3f}}<extra></extra>",
    ))
    ui.style(fig, height=230, legend=False)
    fig.update_xaxes(title_text=x_title)
    fig.update_yaxes(title_text="Validation PR-AUC", range=[0, max(0.6, max(history) + 0.05)])
    return fig


def results_block(run):
    results = run["results"]
    fed = results.get("federated")
    cen = results.get("centralized")
    main = fed or cen

    cols = st.columns(4)
    cols[0].metric("Federated PR-AUC" if fed else "PR-AUC", f"{main['pr_auc']:.3f}",
                   delta=f"{main['pr_auc'] - cen['pr_auc']:+.3f} vs centralized" if fed and cen else None)
    cols[1].metric("F1", f"{main['f1']:.3f}")
    cols[2].metric("ROC-AUC", f"{main['roc_auc']:.3f}")
    if run.get("privacy"):
        cols[3].metric("Bank-level ε", ui.fmt_eps(run["privacy"]["epsilon"]),
                       help="Smaller is safer. Under 10 is commonly treated as meaningful.")
    elif cen and fed:
        cols[3].metric("Centralized PR-AUC", f"{cen['pr_auc']:.3f}")

    # Plain-language reading of the operating point
    probs = run["probs"][run["model_name"]]
    mask = data.test_mask.numpy()
    y = data.y.numpy()[mask]
    flagged = probs[mask] >= main["threshold"]
    caught, total = int((flagged & (y == 1)).sum()), int((y == 1).sum())
    false_alarms = int((flagged & (y == 0)).sum())
    st.markdown(
        f'<div class="verdict">At its tuned threshold of <strong>{main["threshold"]:.2f}</strong>, '
        f'the {run["model_name"]} model catches <strong>{caught} of {total}</strong> illicit '
        f'test transactions and raises <strong>{false_alarms}</strong> false alarms among '
        f'{int((y == 0).sum()):,} licit ones.</div>',
        unsafe_allow_html=True,
    )

    # Precision-recall curves with the chosen operating points
    fig = go.Figure()
    for i, name in enumerate(["centralized", "federated"]):
        if name not in run["probs"]:
            continue
        p, r, _ = precision_recall_curve(y, run["probs"][name][mask])
        m = results[name]
        color = t["series"][i]
        fig.add_trace(go.Scatter(x=r, y=p, mode="lines", name=name.capitalize(),
                                 line=dict(color=color, width=2),
                                 hovertemplate="Recall %{x:.2f}<br>Precision %{y:.2f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[m["recall"]], y=[m["precision"]], mode="markers",
                                 showlegend=False, marker=dict(color=color, size=11,
                                 line=dict(color=t["paper"], width=2)),
                                 hovertemplate=f"{name.capitalize()} operating point<br>"
                                               "Recall %{x:.2f}<br>Precision %{y:.2f}<extra></extra>"))
    base_rate = float((y == 1).mean())
    ui.reference_line(fig, base_rate, "Random guessing")
    ui.style(fig, height=330)
    fig.update_xaxes(title_text="Recall (share of fraud caught)", range=[0, 1.02])
    fig.update_yaxes(title_text="Precision (share of flags that are fraud)", range=[0, 1.02])
    ui.show(fig, key="pr_curve")

    if run.get("client_sizes"):
        st.caption("Training labels per bank: "
                   + ", ".join(f"{ui.BANK_NAMES[i]} {n}" for i, n in enumerate(run["client_sizes"])))
    st.page_link("views/investigate.py", label="See why this model flags transactions",
                 icon=":material/policy:")


with board:
    st.markdown("#### Who holds which labels")
    ui.show(roster_chart(ui.bank_roster(cfg, data)), key="roster")
    if malicious:
        ui.note(f"{malicious} of {num_banks} banks will {ATTACK_LABELS[attack].lower()} every "
                f"round. The server combines updates with: {AGG_LABELS[aggregator].lower()}.")

    go_train = st.button("Train", type="primary", icon=":material/play_arrow:",
                         use_container_width=True)

    if go_train:
        progress = st.progress(0.0, text="Starting")
        live = st.columns(2) if mode == "both" else [st.container()]
        slots = {"centralized": live[0].empty(), "federated": live[-1].empty()}
        curves = {"centralized": [], "federated": []}
        titles = {"centralized": "Centralized epoch", "federated": "Federated round"}
        stages = ["centralized", "federated"] if mode == "both" else ["federated"]

        def on_progress(stage, step, total, metrics):
            curves[stage].append(metrics["pr_auc"])
            done = stages.index(stage) + step / total
            progress.progress(done / len(stages), text=f"{titles[stage]} {step} of {total}")
            slots[stage].plotly_chart(live_chart(curves[stage], titles[stage]), theme=None,
                                      key=f"live-{stage}-{step}",
                                      config={"displayModeBar": False})

        try:
            ui.train(cfg, mode, data, progress_callback=on_progress)
        except ValueError as err:
            progress.empty()
            st.error(f"Training stopped: {err}")
            st.stop()
        progress.empty()

    run = ui.current_run()
    if run:
        st.markdown("#### Results on future transactions")
        if not go_train:
            st.caption(f"Last run: {ARCH_LABELS[run['arch']]}, "
                       f"{run['cfg'].data.num_clients} banks, "
                       f"{run['cfg'].train.federated_rounds} rounds.")
        results_block(run)
    elif not go_train:
        ui.note("A run with the default settings takes about a minute on a laptop CPU.")

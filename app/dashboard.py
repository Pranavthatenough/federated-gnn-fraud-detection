"""
dashboard.py
Interactive Streamlit dashboard for the Federated Graph Fraud Detection project.

    streamlit run app/dashboard.py

Tabs:
  1. Benchmark results  - the committed sweep results (results/)
  2. Run an experiment  - configure and train live, with a training curve
  3. Explain a flag     - pick a flagged transaction and see why, via GNNExplainer
  4. Privacy calculator - how noise, rounds and banks translate into epsilon
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.accountant import compute_epsilon  # noqa: E402
from src.aggregation import AGGREGATORS  # noqa: E402
from src.attacks import ATTACKS  # noqa: E402
from src.config import get_config  # noqa: E402
from src.data_loader import build_graph  # noqa: E402
from src.explainability import draw_explanation, explain_node, top_features  # noqa: E402
from src.generate_sample_data import generate  # noqa: E402
from src.model import ARCHITECTURES  # noqa: E402
from src.pipeline import run_experiment  # noqa: E402

RESULTS_DIR = os.path.join(ROOT, "results")
DEMO_DATA_DIR = os.path.join(ROOT, "data", "dashboard")

st.set_page_config(page_title="Federated GNN Fraud Detection", page_icon="🔍", layout="wide")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _has_elliptic_csvs(path: str) -> bool:
    names = ("elliptic_txs_features.csv", "elliptic_txs_classes.csv", "elliptic_txs_edgelist.csv")
    return all(os.path.exists(os.path.join(path, n)) for n in names)


@st.cache_resource(show_spinner="Building transaction graph...")
def load_graph(data_dir: str, num_nodes: int, synthetic: bool):
    if synthetic:
        generate(data_dir=data_dir, num_nodes=num_nodes, seed=42, verbose=False)
    cfg = get_config(data_dir=data_dir, output_dir=os.path.join(ROOT, "outputs"))
    return build_graph(cfg)


def sidebar_data():
    st.sidebar.header("Dataset")
    real_dir = os.path.join(ROOT, "data")
    options = ["Synthetic (generated)"]
    if _has_elliptic_csvs(real_dir):
        options.insert(0, "Elliptic CSVs in data/")
    source = st.sidebar.radio("Source", options)

    if source.startswith("Synthetic"):
        num_nodes = st.sidebar.select_slider(
            "Transactions", options=[3000, 6000, 12000, 20000], value=6000
        )
        data = load_graph(DEMO_DATA_DIR, num_nodes, synthetic=True)
        data_dir = DEMO_DATA_DIR
    else:
        data = load_graph(real_dir, 0, synthetic=False)
        data_dir = real_dir

    known = data.known_mask
    st.sidebar.caption(
        f"{data.num_nodes:,} transactions · {data.edge_index.shape[1] // 2:,} edges · "
        f"{int((data.y == 1).sum()):,} illicit / {int(known.sum()):,} labelled"
    )
    return data, data_dir


# ---------------------------------------------------------------------------
# Tab 1: committed benchmark results
# ---------------------------------------------------------------------------

def tab_results():
    csv_path = os.path.join(RESULTS_DIR, "sweep_results.csv")
    if not os.path.exists(csv_path):
        st.info("No sweep results yet. Run `python experiments/run_sweep.py` to generate them.")
        return

    df = pd.read_csv(csv_path)
    st.markdown(
        f"Mean over **{df['seed'].nunique()} seeds** from `experiments/run_sweep.py`. "
        "All metrics are for the illicit class on future (held-out) time steps."
    )

    titles = {
        "architectures": "Model architectures",
        "federation": "Federation with heterogeneous banks",
        "robustness": "Robustness to one malicious bank",
        "privacy": "Privacy vs utility",
    }
    images = {
        "architectures": "architectures.png",
        "robustness": "robustness.png",
        "privacy": "privacy_tradeoff.png",
    }

    for exp, title in titles.items():
        sub = df[df["experiment"] == exp]
        if sub.empty:
            continue
        st.subheader(title)
        agg = (
            sub.groupby(["setting", "training"], sort=False)
            .agg(pr_auc=("pr_auc", "mean"), pr_auc_std=("pr_auc", "std"),
                 f1=("f1", "mean"), roc_auc=("roc_auc", "mean"),
                 epsilon=("epsilon", "first"))
            .reset_index()
        )
        if exp != "privacy":
            agg = agg.drop(columns="epsilon")
        cols = st.columns([3, 2]) if exp in images else [st.container()]
        with cols[0]:
            if exp in images and os.path.exists(os.path.join(RESULTS_DIR, images[exp])):
                st.image(os.path.join(RESULTS_DIR, images[exp]))
            else:
                st.dataframe(agg, hide_index=True, use_container_width=True)
        if len(cols) > 1:
            with cols[1]:
                st.dataframe(agg.round(3), hide_index=True, use_container_width=True)


# ---------------------------------------------------------------------------
# Tab 2: run an experiment live
# ---------------------------------------------------------------------------

def experiment_form():
    with st.form("experiment"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Model**")
            arch = st.selectbox("Architecture", ARCHITECTURES, index=0)
            mode = st.selectbox("Training", ["both", "federated", "centralized"])
            cent_epochs = st.slider("Centralized epochs", 10, 200, 60, step=10)
        with c2:
            st.markdown("**Federation**")
            num_clients = st.slider("Banks", 2, 10, 4)
            rounds = st.slider("Rounds", 2, 40, 15)
            non_iid = st.checkbox("Non-IID banks (class-skewed)")
            aggregator = st.selectbox("Aggregator", AGGREGATORS)
            fedprox_mu = st.select_slider("FedProx μ", options=[0.0, 0.001, 0.01, 0.1, 1.0])
        with c3:
            st.markdown("**Threats & privacy**")
            num_malicious = st.slider("Malicious banks", 0, 3, 0)
            attack = st.selectbox("Attack", ATTACKS, index=1)
            enable_dp = st.checkbox("Differential privacy")
            noise = st.select_slider(
                "Noise multiplier", options=[0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0],
                value=0.01,
            )
        submitted = st.form_submit_button("Train", type="primary", use_container_width=True)

    return submitted, dict(
        arch=arch, mode=mode, cent_epochs=cent_epochs, num_clients=num_clients,
        rounds=rounds, non_iid=non_iid, aggregator=aggregator, fedprox_mu=fedprox_mu,
        num_malicious=min(num_malicious, num_clients - 1), attack=attack,
        enable_dp=enable_dp, noise=noise,
    )


def tab_run(data, data_dir):
    submitted, p = experiment_form()
    if not submitted:
        if "run" in st.session_state:
            show_run_results(st.session_state["run"])
        return

    cfg = get_config(data_dir=data_dir, output_dir=os.path.join(ROOT, "outputs"))
    cfg.model.architecture = p["arch"]
    cfg.train.centralized_epochs = p["cent_epochs"]
    cfg.train.federated_rounds = p["rounds"]
    cfg.data.num_clients = p["num_clients"]
    cfg.data.non_iid = p["non_iid"]
    cfg.federation.aggregator = p["aggregator"]
    cfg.federation.fedprox_mu = p["fedprox_mu"]
    cfg.attack.num_malicious = p["num_malicious"]
    cfg.attack.attack_type = p["attack"]
    cfg.privacy.enable_dp = p["enable_dp"]
    cfg.privacy.dp_noise_multiplier = p["noise"]

    progress = st.progress(0.0, text="Starting...")
    chart = st.empty()
    curves = {"centralized": [], "federated": []}

    def on_progress(stage, step, total, metrics):
        curves[stage].append(metrics["pr_auc"])
        progress.progress(step / total, text=f"{stage.capitalize()}: {step}/{total}")
        frame = pd.DataFrame({k: pd.Series(v) for k, v in curves.items() if v})
        chart.line_chart(frame, x_label="epoch / round", y_label="validation PR-AUC")

    try:
        out = run_experiment(cfg, mode=p["mode"], data=data, explain=False,
                             progress_callback=on_progress)
    except ValueError as err:
        progress.empty()
        st.error(str(err))
        return
    progress.empty()

    st.session_state["run"] = {
        "results": out["results"], "privacy": out.get("privacy"),
        "client_sizes": out.get("client_sizes"), "curves": curves,
    }
    st.session_state["model"] = out["models"].get("federated", out["models"].get("centralized"))
    st.session_state["model_arch"] = p["arch"]
    st.session_state["model_cfg"] = cfg
    show_run_results(st.session_state["run"], show_curve=False)


def show_run_results(run, show_curve=True):
    if show_curve:
        frame = pd.DataFrame({k: pd.Series(v) for k, v in run["curves"].items() if v})
        st.line_chart(frame, x_label="epoch / round", y_label="validation PR-AUC")

    cols = st.columns(len(run["results"]) + (1 if run.get("privacy") else 0))
    for col, (name, m) in zip(cols, run["results"].items()):
        with col:
            st.markdown(f"**{name.capitalize()} (test)**")
            st.metric("PR-AUC", f"{m['pr_auc']:.3f}")
            st.metric("F1", f"{m['f1']:.3f}", help=f"threshold tuned on validation: {m['threshold']:.2f}")
            st.caption(f"precision {m['precision']:.3f} · recall {m['recall']:.3f} · "
                       f"ROC-AUC {m['roc_auc']:.3f}")
    if run.get("privacy"):
        with cols[-1]:
            st.markdown("**Privacy**")
            eps = run["privacy"]["epsilon"]
            st.metric("Bank-level ε", "n/a" if eps is None else f"{eps:,.2f}",
                      help=f"δ = {run['privacy']['delta']:g}")
    if run.get("client_sizes"):
        st.caption("Training labels per bank: " + ", ".join(map(str, run["client_sizes"])))
    st.success("Model ready: open the **Explain a flag** tab to see why it flags transactions.")


# ---------------------------------------------------------------------------
# Tab 3: explain a flagged transaction
# ---------------------------------------------------------------------------

def tab_explain(data):
    model = st.session_state.get("model")
    if model is None:
        st.info("Train a model in the **Run an experiment** tab first.")
        return
    if st.session_state.get("model_arch") == "mlp":
        st.warning("The MLP baseline ignores the graph, so there's no subgraph to explain. "
                   "Train a GNN (sage, gcn or gat) instead.")
        return

    cfg = st.session_state["model_cfg"]
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(data.x, data.edge_index))

    test_idx = torch.where(data.test_mask)[0]
    order = test_idx[probs[test_idx].argsort(descending=True)][:25]
    table = pd.DataFrame({
        "transaction": order.tolist(),
        "illicit probability": probs[order].numpy().round(3),
        "true label": ["illicit" if data.y[i] == 1 else "licit" for i in order],
    })

    left, right = st.columns([2, 3])
    with left:
        st.markdown("**Most suspicious test transactions**")
        st.dataframe(table, hide_index=True, use_container_width=True, height=420)
        node = st.selectbox("Transaction to explain", table["transaction"])
        go = st.button("Explain", type="primary")
    with right:
        if go:
            with st.spinner("Running GNNExplainer..."):
                explanation = explain_node(model, data, int(node), cfg)
                fig = draw_explanation(explanation, data, int(node))
            st.pyplot(fig)
            plt.close(fig)
            feats = pd.DataFrame(top_features(explanation, int(node)),
                                 columns=["feature", "importance"])
            feats["feature"] = "feat_" + (feats["feature"] + 1).astype(str)
            st.markdown("**Most influential input features**")
            st.bar_chart(feats, x="feature", y="importance", horizontal=True)


# ---------------------------------------------------------------------------
# Tab 4: privacy calculator
# ---------------------------------------------------------------------------

def tab_privacy():
    st.markdown(
        "Bank-level ε for clipped, noised FedAvg (Rényi DP accountant). Lower ε means a stronger "
        "guarantee; ε ≤ 10 is commonly treated as meaningful. Notice how many banks you need "
        "before strong privacy stops destroying the signal."
    )
    c1, c2, c3, c4 = st.columns(4)
    noise = c1.number_input("Noise multiplier", 0.001, 10.0, 0.25, step=0.05, format="%.3f")
    rounds = c2.number_input("Rounds", 1, 1000, 15)
    banks = c3.number_input("Banks (equal size)", 2, 100_000, 4)
    delta = c4.select_slider("δ", options=[1e-3, 1e-4, 1e-5, 1e-6, 1e-7], value=1e-5)

    eps = compute_epsilon(noise, int(rounds), [1] * int(banks), delta)
    noise_on_mean = noise  # std added to the averaged update, relative to the clip norm
    st.metric("Bank-level ε", f"{eps:,.2f}")
    st.caption(
        f"Noise std on the averaged update = {noise_on_mean:g} × clip norm, while each bank "
        f"moves the average by at most {1 / int(banks):.4f} × clip norm. Strong privacy needs "
        "the noise to drown out one bank, and only many banks keep it from drowning out all of them."
    )

    bank_counts = [4, 10, 100, 1000, 10000]
    rows = [{"banks": b, "noise for ε≈8": _noise_for_epsilon(8.0, int(rounds), b, delta)}
            for b in bank_counts]
    st.markdown("**Noise needed for ε ≈ 8, by number of banks**")
    st.dataframe(pd.DataFrame(rows), hide_index=True)


def _noise_for_epsilon(target: float, rounds: int, banks: int, delta: float) -> float:
    lo, hi = 1e-6, 100.0
    for _ in range(60):  # bisection: epsilon decreases monotonically in noise
        mid = (lo + hi) / 2
        if compute_epsilon(mid, rounds, [1] * banks, delta) > target:
            lo = mid
        else:
            hi = mid
    return round(hi, 5)


# ---------------------------------------------------------------------------

def main():
    st.title("Federated Graph Learning for Cross-Bank Fraud Detection")
    st.caption("Banks jointly train a GNN fraud detector by sharing model weights, never raw "
               "transactions. Explore the results, train your own models and inspect their decisions.")

    data, data_dir = sidebar_data()
    t1, t2, t3, t4 = st.tabs(
        ["Benchmark results", "Run an experiment", "Explain a flag", "Privacy calculator"]
    )
    with t1:
        tab_results()
    with t2:
        tab_run(data, data_dir)
    with t3:
        tab_explain(data)
    with t4:
        tab_privacy()


main()

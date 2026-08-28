# Federated Graph Learning for Cross-Bank Fraud Detection

Privacy-preserving fraud detection on Bitcoin transaction networks using
Federated Learning + Graph Neural Networks, with explainable predictions via
GNNExplainer.

## Problem Statement

Financial institutions each hold transaction data that, combined, could
reveal fraud rings spanning multiple banks. Legally and competitively, they
cannot pool raw transaction data. This project simulates several banks
collaboratively training a shared Graph Neural Network fraud detector —
sharing only model weights, never raw data — using **Federated Averaging
(FedAvg)**, and provides **GNNExplainer**-based explanations for every
flagged transaction, since regulators require auditability for automated
fraud decisions.

## Dataset

Uses the [Elliptic Bitcoin Transaction dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)
format: transactions as graph nodes (166 anonymized features each), payment
flows as edges, and labels of licit / illicit / unknown, spread across 49
time steps.

A synthetic generator (`src/generate_sample_data.py`) reproduces this exact
file format and structure so the pipeline runs end-to-end without a Kaggle
download. Drop the real CSVs into `data/` at any time — no other code
changes needed.

## Architecture

```
                     ┌─────────────────────────┐
                     │      Global Model        │
                     │   (GCN / GraphSAGE)       │
                     └───────────┬───────────────┘
                                 │  (1) broadcast weights
           ┌─────────────────────┼─────────────────────┐
           ▼                     ▼                      ▼
   ┌───────────────┐    ┌───────────────┐      ┌───────────────┐
   │  Client 0      │    │  Client 1      │      │  Client N      │
   │ (Bank data,     │    │ (Bank data,     │      │ (Bank data,     │
   │  time slice)     │    │  time slice)     │      │  time slice)     │
   │ Local training   │    │ Local training   │    │ Local training   │
   └───────┬────────┘    └───────┬────────┘      └───────┬────────┘
           │  (2) send updated weights back                │
           └─────────────────────┼─────────────────────────┘
                                 ▼
                     ┌─────────────────────────┐
                     │   FedAvg Aggregation      │
                     │ (+ optional DP clip/noise)│
                     └─────────────────────────┘
                                 │
                     Repeat for N communication rounds
                                 ▼
                     Final Global Model → Test Evaluation
                                 ▼
                     GNNExplainer → explain flagged transactions
```

## Project Structure

```
federated_graph_fraud_detection/
├── data/                          # Elliptic CSVs (real or synthetic)
├── outputs/                        # Generated figures & metrics
│   ├── explanation_tx_*.png
│   ├── training_curves.png
│   ├── metrics_comparison.json
│   └── results_table.md
├── notebooks/
│   └── exploration.ipynb
├── tests/
│   ├── test_data_loader.py
│   └── test_federated_trainer.py
├── src/
│   ├── config.py                   # All hyperparameters & paths
│   ├── utils.py                     # Seeding, logging, device helpers
│   ├── data_loader.py               # Graph construction & client partitioning
│   ├── model.py                     # GCN & GraphSAGE architectures
│   ├── centralized_trainer.py       # Baseline training
│   ├── federated_trainer.py         # FederatedClient/Server, manual FedAvg
│   ├── privacy.py                   # Optional DP clipping + noise
│   ├── explainability.py            # GNNExplainer + NetworkX visualization
│   ├── metrics.py                   # Precision/Recall/F1/ROC-AUC
│   └── generate_sample_data.py      # Synthetic Elliptic-format generator
├── main.py                          # CLI entry point
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt

# Generate synthetic data (skip this if you have the real Elliptic CSVs in data/)
python -m src.generate_sample_data --data-dir data --num-nodes 6000
```

## Usage

```bash
# Full pipeline: centralized baseline + federated + explainability
python main.py --mode both

# Federated only, 6 simulated banks, class-skewed non-IID split
python main.py --mode federated --num-clients 6 --non-iid

# With differential privacy (clipping + Gaussian noise on aggregated updates)
python main.py --mode both --enable-dp --dp-noise-multiplier 0.3

# Switch architecture, rounds, epochs
python main.py --mode both --architecture gcn --num-rounds 20 --centralized-epochs 150
```

All flags are defined in `main.py::parse_args()`; defaults live in
`src/config.py` and can be edited directly for persistent changes.

## Results

*(Fill in after running `python main.py --mode both` — auto-generated at
`outputs/results_table.md` and `outputs/metrics_comparison.json`)*

| Setting | Precision | Recall | F1 | Accuracy | ROC-AUC |
|---|---|---|---|---|---|
| Centralized | — | — | — | — | — |
| Federated | — | — | — | — | — |

Expect federated F1 to be somewhat lower than centralized — this is the
expected, well-documented privacy/utility tradeoff of FedAvg on non-IID
data, not a bug.

## Explainability Example

Each run explains the top-`N` highest-confidence illicit predictions on the
test set (`--explain-samples`, default 3) and saves a subgraph visualization
per node to `outputs/explanation_tx_<node_id>.png`. Red = the flagged
transaction, edge thickness = GNNExplainer importance, node color =
neighbor class (light red = illicit, light green = licit, grey = unknown).

## Limitations

- **Simulated federation**: clients are data partitions in one process, not
  separate machines communicating over a real network.
- **DP is illustrative, not certified**: `privacy.py` implements clip +
  Gaussian noise on aggregated updates but does not track a formal
  (ε, δ) privacy budget via a moments accountant.
- **Non-IID effects**: class-skewed client splits (`--non-iid`) are
  supported and typically reduce federated performance further — a known,
  realistic FL challenge.
- **Static dataset**: no live/streaming transaction ingestion.

## Future Work

- Formal DP accounting (e.g., Opacus integration) for a certified privacy
  budget.
- Real multi-process/multi-machine federation (e.g., via Flower).
- Secure aggregation protocols (e.g., secure multiparty computation) so
  even the server never sees individual client updates in the clear.
- Membership inference attack simulation to empirically test the privacy
  guarantees rather than just asserting them.
- Extend to heterogeneous graphs (multiple node/edge types) for richer
  real-world transaction networks.

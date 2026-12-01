# Federated Graph Learning for Cross-Bank Fraud Detection

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)
![PyG](https://img.shields.io/badge/PyTorch%20Geometric-2.4%2B-3C2179)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)

Several simulated banks jointly train one **Graph Neural Network** to detect illicit Bitcoin transactions, **sharing only model weights and never raw data**, using a hand-written implementation of **Federated Averaging (FedAvg)**. Optional differential-privacy noise protects the shared updates, and **GNNExplainer** produces a visual explanation for every flagged transaction.

---

## Why this project

Fraud rings rarely stay inside one bank. Money moves through accounts at many institutions, so each bank only sees a fragment of the pattern. Pooling all transaction data would reveal far more, but privacy law and competition make that impossible.

This project shows a way around that:

| Challenge | How this project addresses it |
|---|---|
| Banks can't share raw transactions | **Federated learning**: each client trains locally, the server only averages weights |
| Fraud is relational (who pays whom) | **Graph Neural Networks** (GraphSAGE / GCN) learn from the transaction graph, not just individual rows |
| Shared weights can still leak information | Optional **differential privacy**: update clipping plus Gaussian noise |
| Regulators require auditable decisions | **GNNExplainer** highlights which neighbouring transactions drove each prediction |
| Illicit transactions are rare | **Class-weighted loss** and metrics reported for the illicit class, not just accuracy |

---

## Highlights

- **FedAvg written from scratch**: no Flower or other FL framework, so every step (broadcast, local training, weighted averaging) is visible in [`src/federated_trainer.py`](src/federated_trainer.py).
- **Two GNN architectures**: GraphSAGE (default) and GCN behind one interface, switchable with a flag.
- **Two federation scenarios**:
  - *Time-based split* (default): each bank sees a different historical window of transactions.
  - *Non-IID split* (`--non-iid`): a Dirichlet-skewed class split where some banks see far more fraud than others, a well-known stress test for federated learning.
- **Centralized baseline**: the same model trained with all data visible, so you can measure what federation costs.
- **Leak-free temporal evaluation**: train, validation and test sets are separated by time step, so the model is always tested on transactions from the future.
- **Explainability**: 2-hop subgraph plots with edge thickness set by GNNExplainer importance.
- **Runs without downloads**: a synthetic generator reproduces the Elliptic file format, and the real dataset drops in with no code changes.
- **Unit tests** for graph construction, mask integrity, client partitioning and FedAvg arithmetic.

---

## How it works

```mermaid
flowchart TD
    D[(Elliptic transaction graph)] --> P[Partition training labels<br/>across N simulated banks]
    P --> S

    subgraph Round["Repeated for each communication round"]
        S[Server: global GNN] -- "1. broadcast weights" --> C1[Bank 1<br/>local training]
        S -- "1. broadcast weights" --> C2[Bank 2<br/>local training]
        S -- "1. broadcast weights" --> CN[Bank N<br/>local training]
        C1 -- "2. send weights only" --> A[FedAvg<br/>weighted by local data size]
        C2 -- "2. send weights only" --> A
        CN -- "2. send weights only" --> A
        A -- "optional: clip + Gaussian noise" --> S
    end

    S --> E[Evaluate on future time steps]
    E --> X[GNNExplainer on top flagged transactions]
```

**Each round:**

1. The server sends the current global model to every bank.
2. Each bank trains for a few epochs using **only its own labelled transactions** (weighted binary cross-entropy to handle class imbalance).
3. Banks return their updated weights. The server never receives features or labels.
4. The server averages the weights, weighting each bank by how many training examples it has.
5. If DP is enabled, each bank's update is clipped to a maximum L2 norm and Gaussian noise is added to the averaged update.

After the last round, the global model is evaluated on held-out future time steps and GNNExplainer explains its most confident fraud predictions.

---

## Dataset

The project uses the format of the [**Elliptic Bitcoin Transaction dataset**](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set), the standard public benchmark for graph-based financial fraud detection:

- **Nodes**: about 203k Bitcoin transactions, each with 165 anonymised features (plus an ID and a time step).
- **Edges**: about 234k payment flows between transactions.
- **Labels**: illicit, licit or unknown. Only around 2% of transactions are labelled illicit, and most are unlabelled.
- **Time**: 49 time steps, about two weeks apart.

Unknown-label nodes stay in the graph, so their structure still informs message passing, but they're excluded from the loss and metrics.

**Temporal split** (configurable in `src/config.py`):

| Split | Time steps |
|---|---|
| Train | 1 – 34 |
| Validation | 35 – 39 |
| Test | 40 – 49 |

### Using synthetic data (no download)

`src/generate_sample_data.py` writes three CSVs in exactly the Elliptic format, so the whole pipeline runs end to end in minutes:

```bash
python -m src.generate_sample_data --data-dir data --num-nodes 6000
```

### Using the real dataset

Download the dataset from Kaggle and place these files in `data/`:

```
data/elliptic_txs_features.csv
data/elliptic_txs_classes.csv
data/elliptic_txs_edgelist.csv
```

No code changes are needed.

---

## Getting started

### 1. Install

```bash
git clone https://github.com/Pranavthatenough/federated-gnn-fraud-detection.git
cd federated-gnn-fraud-detection

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

> **Note:** If `torch-geometric` fails to install, follow the [official PyG installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html) for your PyTorch and CUDA version.

### 2. Get data

Generate synthetic data (above) or copy the real Elliptic CSVs into `data/`.

### 3. Run

```bash
# Full pipeline: centralized baseline + federated training + explanations
python main.py --mode both
```

### More examples

```bash
# 6 banks with a class-skewed (non-IID) split
python main.py --mode federated --num-clients 6 --non-iid

# Add differential privacy to the shared updates
python main.py --mode both --enable-dp --dp-noise-multiplier 0.3

# GCN instead of GraphSAGE, with more rounds and epochs
python main.py --mode both --architecture gcn --num-rounds 20 --centralized-epochs 150

# Use a GPU
python main.py --mode both --device cuda
```

### Command-line options

| Flag | Default | Description |
|---|---|---|
| `--mode` | `both` | `centralized`, `federated` or `both` |
| `--architecture` | `sage` | `sage` (GraphSAGE) or `gcn` |
| `--num-clients` | `4` | Number of simulated banks |
| `--num-rounds` | `15` | Federated communication rounds |
| `--centralized-epochs` | `100` | Epochs for the centralized baseline |
| `--non-iid` | off | Dirichlet class-skewed split instead of time-based |
| `--enable-dp` | off | Clip client updates and add Gaussian noise |
| `--dp-noise-multiplier` | `0.3` | Noise scale relative to the clipping norm |
| `--explain-samples` | `3` | Number of flagged transactions to explain (`0` to skip) |
| `--device` | `cpu` | `cpu` or `cuda` |
| `--seed` | `42` | Random seed for reproducibility |

Other hyperparameters (hidden size, layers, dropout, learning rate, local epochs per round, class weight, DP clip norm, Dirichlet alpha) live in [`src/config.py`](src/config.py).

---

## Outputs

Every run writes to `outputs/`:

| File | Contents |
|---|---|
| `results_table.md` | Test metrics for centralized vs federated, as a markdown table |
| `metrics_comparison.json` | Full metrics, run configuration and the IDs of explained transactions |
| `training_curves.png` | Validation F1 per epoch (centralized) and per round (federated) |
| `explanation_tx_<id>.png` | GNNExplainer subgraph for each explained transaction |

---

## Results

Metrics are reported for the **illicit class**, because on data that is about 98% licit, a model that never flags fraud would still score 98% accuracy.

<!-- Replace with your numbers from outputs/results_table.md, and say whether you used real or synthetic data -->

| Setting | Precision | Recall | F1 | Accuracy | ROC-AUC |
|---|---|---|---|---|---|
| Centralized | — | — | — | — | — |
| Federated | — | — | — | — | — |
| Federated + non-IID | — | — | — | — | — |
| Federated + DP | — | — | — | — | — |

**What to expect:** federated F1 is usually somewhat below the centralized baseline, and the gap widens with a non-IID split or stronger DP noise. That gap is the price of keeping data private, and measuring it is one of the main goals of the project.

<!-- Add your training curves once generated:
![Training curves](outputs/training_curves.png)
-->

---

## Explainability

For each of the most confident illicit predictions, GNNExplainer learns which edges and features mattered most, and the project draws the transaction's 2-hop neighbourhood:

- **Red node**: the flagged transaction
- **Edge thickness**: GNNExplainer importance (thicker means more influential)
- **Neighbour colours**: light red = illicit, light green = licit, grey = unknown

This gives an analyst or regulator a concrete answer to "why was this flagged?", such as "it received funds from two known illicit transactions."

<!-- Add an example once generated:
![Example explanation](outputs/explanation_tx_XXXX.png)
-->

---

## Project structure

```
federated-gnn-fraud-detection/
├── main.py                       # CLI entry point: runs the full pipeline
├── requirements.txt
├── src/
│   ├── config.py                 # All hyperparameters and paths (dataclasses)
│   ├── data_loader.py            # CSV → PyG graph, temporal masks, client partitioning
│   ├── model.py                  # GraphSAGE and GCN with a shared interface
│   ├── centralized_trainer.py    # Baseline: all data visible
│   ├── federated_trainer.py      # FederatedClient, FederatedServer, FedAvg
│   ├── privacy.py                # Update clipping + Gaussian noise
│   ├── explainability.py         # GNNExplainer + NetworkX visualisation
│   ├── metrics.py                # Precision, recall, F1, accuracy, ROC-AUC
│   ├── generate_sample_data.py   # Synthetic Elliptic-format data
│   └── utils.py                  # Seeding, logging, device selection
├── tests/
│   ├── test_data_loader.py       # Graph shapes, disjoint masks, partition coverage
│   └── test_federated_trainer.py # FedAvg correctness, weighting, server setup
├── data/                         # CSVs go here (git-ignored)
└── outputs/                      # Generated results (git-ignored)
```

---

## Running the tests

```bash
pytest -v
```

The tests check that the graph is built with the right shapes, train/validation/test masks never overlap, client partitions cover the whole training set, the non-IID split runs, and FedAvg produces the correct (weighted) averages.

---

## Design decisions

- **Clients as masks over one graph.** Each bank is a boolean mask over the shared transaction graph rather than a separate subgraph. This keeps edges that cross bank boundaries available for message passing, while each client's loss still only uses its own labels.
- **Weighted FedAvg.** Banks with more training data have proportionally more influence on the global model, as in the original FedAvg paper.
- **Class-weighted loss.** Illicit examples are up-weighted (`pos_class_weight = 3.0`) so the model doesn't learn to always predict "licit".
- **Time-based evaluation.** Testing on later time steps mirrors real deployment, where a model trained on past fraud must catch future fraud.

---

## Limitations

Being upfront about what this is and isn't:

- **Simulated federation.** All clients run in one process on one machine. There is no real network communication.
- **Shared graph structure.** Clients hold separate *labels*, but every client can see the full graph's features and edges during message passing. In a real cross-bank deployment, each bank would only see its own part of the graph, which is a harder problem (federated subgraph learning).
- **Banks are simulated partitions.** The default split assigns time windows to banks, and the non-IID split assigns labelled examples randomly. Neither reflects how real institutions' customer bases differ.
- **DP is illustrative, not certified.** `privacy.py` clips and noises updates but does not track a formal (ε, δ) privacy budget.
- **Static dataset.** No streaming or real-time transaction ingestion.

---

## Future work

- Formal privacy accounting with [Opacus](https://opacus.ai/) to report a certified (ε, δ) budget
- True multi-process or multi-machine federation using [Flower](https://flower.ai/)
- Secure aggregation, so the server never sees an individual bank's update
- Federated subgraph learning, where each bank only holds its own portion of the graph
- Membership-inference attacks to test the privacy protections empirically
- Heterogeneous graphs with multiple node and edge types (accounts, wallets, merchants)

---

## References

- McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data* (FedAvg), AISTATS 2017
- Weber et al., *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics* (Elliptic dataset), KDD Workshop 2019
- Hamilton et al., *Inductive Representation Learning on Large Graphs* (GraphSAGE), NeurIPS 2017
- Kipf & Welling, *Semi-Supervised Classification with Graph Convolutional Networks* (GCN), ICLR 2017
- Ying et al., *GNNExplainer: Generating Explanations for Graph Neural Networks*, NeurIPS 2019
- Abadi et al., *Deep Learning with Differential Privacy*, CCS 2016

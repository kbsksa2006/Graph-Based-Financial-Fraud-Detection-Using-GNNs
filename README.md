# Graph-Based Financial Fraud Detection Using GNNs

Detect illicit Bitcoin transactions on the **Elliptic Bitcoin Transaction Dataset** by modelling the payment network as a graph and comparing classical ML baselines with Graph Neural Networks.

> Designed as a portfolio / research project relevant to digital-payments companies (e.g. PayPal-style fraud systems).

---

## Why this project?

Traditional fraud models treat each transaction independently. Real money-laundering patterns appear as **suspicious subgraphs**. Graph Neural Networks (GNNs) can learn those relational patterns directly from the transaction network.

This repository implements a full pipeline:

| Component | Description |
|-----------|-------------|
| **Graph construction** | Transactions → nodes, Bitcoin flows → directed edges |
| **Baselines** | XGBoost & Random Forest on the 165 engineered features |
| **GNNs** | GCN and GraphSAGE (PyTorch Geometric) |
| **Explainability** | SHAP values for tree models |
| **Scoring service** | FastAPI endpoint that returns a fraud-risk score |
| **Dashboard** | Streamlit UI for metrics, live scoring & SHAP plots |
| **Persistence** | SQLite store for scored transactions |

---

## Dataset – Elliptic Bitcoin

| Property | Value |
|----------|-------|
| Nodes (transactions) | 203 769 |
| Edges (payment flows) | 234 355 |
| Node features | 165 (94 local + 71 aggregated) |
| Time steps | 49 |
| Illicit (class 1) | ~4 545 (≈ 2 %) |
| Licit (class 2) | ~42 019 |
| Unknown | ~157 205 |

**Source:** [Kaggle – Elliptic Data Set](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)  
Also available via `torch_geometric.datasets.EllipticBitcoinDataset`.

---

## Project structure

```
fraud-gnn-elliptic/
├── configs/config.yaml
├── data/
│   ├── raw/                 # place CSV files here
│   └── processed/
├── models_saved/            # trained model artefacts
├── results/                 # metrics, SHAP plots, SQLite DB
├── scripts/
│   ├── download_data.py
│   └── run_all.py
├── src/
│   ├── data/                # loaders & temporal splits
│   ├── models/              # XGBoost, RF, GCN, GraphSAGE
│   ├── training/            # training entry-points
│   ├── evaluation/          # PR-AUC, Precision, Recall, F1
│   ├── explainability/      # SHAP
│   ├── api/                 # FastAPI risk-scoring service
│   └── dashboard/           # Streamlit dashboard
├── requirements.txt
└── README.md
```

---

## Quick start

### 1. Clone & install

```bash
git clone <your-repo-url>
cd fraud-gnn-elliptic
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> **Note:** Install the correct PyTorch + PyG wheels for your CUDA / CPU platform  
> (see https://pytorch.org and https://pytorch-geometric.readthedocs.io).

### 2. Download the dataset

```bash
python scripts/download_data.py
```

If the automatic download fails, manually download the three CSVs from Kaggle and put them in `data/raw/`:

- `elliptic_txs_features.csv`
- `elliptic_txs_classes.csv`
- `elliptic_txs_edgelist.csv`

### 3. Train everything

```bash
# One-command pipeline
python scripts/run_all.py

# Or step-by-step
python -m src.training.train_traditional
python -m src.training.train_gnn --epochs 100
```

### 4. Start the risk-scoring API

```bash
uvicorn src.api.main:app --reload --port 8000
```

Example request:

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{"features": [0.1, -0.2, ...], "transaction_id": "tx_123"}'
```

Interactive docs: http://localhost:8000/docs

### 5. Launch the dashboard

```bash
streamlit run src/dashboard/app.py
```

---

## Evaluation metrics

Because the illicit class is rare (~2 %), we emphasise **precision-recall** metrics:

| Metric | Why it matters |
|--------|----------------|
| **PR-AUC** | Area under the Precision-Recall curve (primary ranking metric) |
| **Precision** | Of the transactions we flag, how many are truly illicit? |
| **Recall** | Of all illicit transactions, how many do we catch? |
| **F1** | Harmonic mean of Precision & Recall |
| **ROC-AUC** | Reported for completeness |

A temporal train/val/test split (by time-step quantiles) is used by default to avoid leakage.

---

## Model comparison (illustrative)

Typical results after training (exact numbers depend on split & hyper-parameters):

| Model | PR-AUC | Precision | Recall | F1 |
|-------|--------|-----------|--------|----|
| XGBoost | ~0.75–0.82 | high | medium | ~0.75–0.82 |
| Random Forest | ~0.70–0.80 | high | medium | ~0.75–0.80 |
| GraphSAGE | ~0.55–0.70 | medium | medium | ~0.55–0.70 |
| GCN | ~0.40–0.60 | lower | higher | ~0.40–0.55 |

> Tree models often dominate when the 165 engineered features already contain strong neighbourhood aggregates. GNNs become more valuable when only raw local features are available or when inductive generalisation to new nodes is required.

---

## Explainability (SHAP)

```python
from src.explainability.shap_explain import run_shap_pipeline
run_shap_pipeline()
```

A beeswarm summary plot is written to `results/shap_summary_xgboost.png`.

---

## Tech stack

- **Python 3.9+**
- **PyTorch** + **PyTorch Geometric** (GCN, GraphSAGE)
- **XGBoost**, **scikit-learn** (Random Forest)
- **NetworkX** (optional graph utilities)
- **SHAP** (model explanations)
- **FastAPI** + **Uvicorn** (scoring API)
- **Streamlit** (dashboard)
- **SQLAlchemy** + **SQLite** (risk-score store)
- **pandas**, **numpy**, **matplotlib**

---

## Extending the project

- Add **GAT** or temporal models (EvolveGCN, TGN)
- Use **GNNExplainer** / **PGExplainer** for graph-level explanations
- Replace SQLite with PostgreSQL for production scoring
- Add a simple React front-end that calls the FastAPI endpoints
- Experiment with **local-only features** vs full 165-dimensional feature set to study when GNNs add value

---

## Citation

If you use the Elliptic dataset, please cite:

```
@inproceedings{weber2019anti,
  title={Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics},
  author={Weber, Mark and Domeniconi, Giacomo and Chen, Jie and Weidele, Daniel Karl I and Bellei, Claudio and Robinson, Tom and Leiserson, Charles E},
  booktitle={KDD Workshop on Anomaly Detection in Finance},
  year={2019}
}
```

---

## License

MIT

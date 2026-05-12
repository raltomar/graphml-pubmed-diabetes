# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

This is a Graph Machine Learning study project. It contains Jupyter notebooks demonstrating graph construction, topology-based feature engineering, and link prediction on real-world citation networks, alongside reference PDFs and datasets.

## Running Notebooks

Open and run notebooks in Jupyter:
```bash
jupyter notebook GraphML_sources/
```

Or in JupyterLab:
```bash
jupyter lab GraphML_sources/
```

Notebooks are self-contained and intended to be run top-to-bottom in cell order. There is no build, lint, or test pipeline.

## Key Dependencies

- `networkx` — graph construction and topology metrics
- `pandas`, `numpy` — data manipulation
- `scikit-learn` — ML models (LogisticRegression, RandomForestClassifier, DecisionTreeClassifier, PCA)
- `matplotlib`, `seaborn` — visualization

## Notebooks

- **`Topology_Based_Link_Prediction.ipynb`** — builds proximity graphs from random 2D points using an epsilon cutoff, then computes topology features: common neighbors, Jaccard similarity, Adamic-Adar index.
- **`Example_CORA_data_set.ipynb`** — full link prediction pipeline on the CORA citation network (2708 papers, 5429 links fetched live from GitHub). Extracts Jaccard and Adamic-Adar features, reduces them to PC1 via PCA, generates balanced negative samples, trains Logistic Regression + Random Forest, then stacks their predicted probabilities as inputs to a Decision Tree ensemble.
- **`GNN_Introduction.ipynb`** — introduction to Graph Neural Networks.

## Architecture: Link Prediction Pipeline

The `Example_CORA_data_set.ipynb` follows this pattern, which is the core reusable design:

1. **Graph construction** — build a `nx.DiGraph` from the training split only; remove isolated nodes.
2. **Feature extraction** — compute Jaccard (manual, using predecessor+successor union) and Adamic-Adar (via `nx.adamic_adar_index` on an undirected copy) for each edge pair.
3. **PCA** — fit PCA on training features; use `pca.transform()` (never `fit_transform()`) for test/negative samples to avoid data leakage.
4. **Negative sampling** — randomly sample non-existent node pairs not in `original_links` (both train and test splits); match count to positive samples.
5. **Stacking ensemble** — train LR and RF on `pc1`; feed their `predict_proba` outputs as features to a Decision Tree meta-model.

The `calculate_features()` helper function in `Example_CORA_data_set.ipynb` encapsulates steps 2–3 and should be reused when adding new datasets.

## Datasets

- **CORA** — fetched live from `https://github.com/cbrown-clu/class_data` in the notebook; no local copy.
- **PubMed Diabetes** — stored locally at `GraphML_sources/pubmed-diabetes/data/`. 19717 papers, 3 classes, 44338 citation links, 500-word TF-IDF features.

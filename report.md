# Graph Machine Learning on the PubMed Diabetes Dataset

**Course Assignment Report**  
Raphael Altomar

---

## 1. Dataset

The **PubMed Diabetes** dataset (Linqs collection) is a citation network of scientific papers from the PubMed database related to diabetes research. Each paper is represented as a node with a 500-dimensional TF-IDF word-frequency feature vector derived from its abstract.

The original dataset contains three classes: *Diabetes Mellitus Experimental*, *Type 1*, and *Type 2*. The Experimental class (4,103 papers) was excluded from this analysis because it represents artificially induced animal-model studies that are trivially separable from clinical papers by vocabulary alone (words like *rat*, *streptozotocin*, *inject*). Retaining it would have made the classification task unrealistically easy and less clinically meaningful.

| Property | Value |
|---|---|
| Nodes (papers) | 15,614 |
| Class balance | Type 1: 7,875 · Type 2: 7,739 |
| Edges (citations) | 33,730 directed |
| Node features | 500 TF-IDF word weights |
| Graph type | Directed, sparse (mean degree ≈ 3.7) |

All edges were split 70/30 into training and test sets. The training edges were used to construct graph `G`, from which all topology features were derived. No test-edge information was used during feature computation.

---

## 2. Task 1 — Node-Level Prediction: Diabetes Type Classification

### Problem

Predict whether a paper is about **Type 1** (autoimmune, insulin-dependent) or **Type 2** (insulin-resistant) diabetes.

### Approach

Four progressively richer models were trained to isolate the contribution of graph structure:

1. **Baseline RF** — 500 TF-IDF features only, no graph.
2. **Graph-Enhanced RF** — TF-IDF + 6 topology features (degree, in-degree, out-degree, PageRank, clustering coefficient, k-core number).
3. **GraphAgg RF** — TF-IDF + 6 topology + 500-dimensional **neighbourhood-aggregated TF-IDF** (the mean TF-IDF vector of each paper's cited and citing neighbours). This is a non-parametric version of the aggregation step in a Graph Convolutional Network: it captures the topical community a paper is embedded in rather than just its own words.
4. **HistGBM GraphAgg** — same GraphAgg feature matrix (1,006 features) fed to a Histogram Gradient Boosting Classifier (300 iterations). HistGBM builds decision trees on binned feature histograms and natively handles the wide scale differences between TF-IDF weights (0–1) and degree-based features (0–107) without normalisation.

All RF models used 200 trees. The node split was stratified 70/30 (8,906 train / 3,818 test).

### Results

| Model | Accuracy | Macro F1 | AUC-ROC |
|---|---|---|---|
| RF Baseline (TF-IDF only) | 0.9157 | 0.9156 | 0.9749 |
| RF Graph-Enhanced (+ 6 topology) | 0.9164 | 0.9164 | 0.9748 |
| RF GraphAgg (+ neighbour mean TF-IDF) | 0.9277 | 0.9277 | 0.9780 |
| **HistGBM GraphAgg** | **0.9492** | **0.9492** | **0.9858** |

### Discussion

The baseline is already strong (91.6%) because Type 1 and Type 2 papers use distinct vocabulary (e.g. *autoimmune*, *insulin-dependent* vs *obesity*, *insulin-resistance*). Raw topology features (degree, PageRank) add only marginal improvement (+0.07%), as these are spread fairly uniformly across both classes in this network.

The neighbourhood aggregation step achieves the largest structural gain (+1.2% accuracy over baseline). By averaging the word distributions of a paper's neighbours, it captures the citation community the paper belongs to — a paper embedded in a cluster of Type 2 papers is more likely to be Type 2 itself, even if its own abstract is ambiguous. This demonstrates the core homophily advantage that makes GCNs powerful on citation networks.

Switching from Random Forest to HistGBM on the same GraphAgg features yields a further **+2.1% accuracy** and **+0.78% AUC** (0.9780 → 0.9858). The GraphAgg feature matrix spans three very different scales — sparse TF-IDF weights, dense neighbourhood-mean TF-IDF, and integer-valued topology metrics — and RF treats all features as equally scaled when choosing splits. HistGBM's histogram binning adapts per-feature, giving it a natural advantage on mixed-scale inputs without requiring explicit normalisation.

---

## 3. Task 2 — Link Prediction: Citation Edge Prediction

### Problem

Predict whether a directed citation edge exists between two papers.

### Approach

Two pipelines were implemented and compared:

**CORA-style baseline** (topology features only):
- Compute Jaccard similarity and Adamic-Adar index for each training edge pair
- Reduce to PC1 via PCA (fitted on training positives only)
- Generate balanced random negative samples (non-edges)
- Train Logistic Regression, Random Forest, and a stacked Decision Tree ensemble on PC1

**Enhanced model** (content + topology, 5 features):
- Compute 5 features per pair: Jaccard similarity, Adamic-Adar index, common neighbours count, **TF-IDF cosine similarity**, and **preferential attachment** (degree product)
- Cosine similarity is computed efficiently using pre-normalised TF-IDF vectors and vectorised dot products
- Train a 300-tree Random Forest directly on all 5 features (no PCA)

**Extended model** (content + topology + label signal, 7 features):
- Adds three features to the 5-feature set: **`same_label`** (1 if both papers belong to the same diabetes class), **`src_degree`**, and **`tgt_degree`** (individual degrees of the citing and cited node, rather than only their product)
- Trains both a 300-tree RF and a **HistGradientBoostingClassifier** (300 iterations) on the 7-feature matrix

### Results

| Model | Accuracy | Macro F1 | AUC-ROC |
|---|---|---|---|
| LR (PC1 only) | 0.6121 | 0.5445 | 0.6123 |
| RF (PC1 only) | 0.6116 | 0.5437 | 0.6111 |
| Stacked DT (PC1 only) | 0.6115 | 0.5435 | 0.6111 |
| RF Enhanced (5 features) | 0.7578 | 0.7560 | 0.8130 |
| RF Extended (7 features) | 0.8815 | 0.8815 | 0.9501 |
| **HistGBM Extended (7 features)** | **0.9027** | **0.9027** | **0.9640** |

### Discussion

The CORA-style pipeline performs poorly on this dataset (AUC ≈ 0.61, recall for actual links only 23%). The root cause is graph sparsity: with a mean degree of 3.7, approximately 77.5% of all positive training pairs have zero common neighbours, making Jaccard and Adamic-Adar exactly 0 for most samples. PC1 collapses to a near-constant value, providing almost no discriminative signal.

Adding TF-IDF cosine similarity resolves this. Papers that cite each other tend to share vocabulary regardless of whether they have common neighbours, so cosine similarity is informative across the full sparsity range. The 5-feature RF improves AUC from 0.61 to **0.81** and link recall from 23% to **67%**.

The extended 7-feature set produces the most substantial leap. **`same_label`** is the strongest new predictor: clinical papers about the same diabetes type share citation communities, and the model can exploit this even when topological overlap is zero. Splitting preferential attachment into **`src_degree`** and **`tgt_degree`** lets the model learn the asymmetry of citation graphs — high in-degree nodes are popular targets (many citing papers) while high out-degree nodes are prolific citers — which the symmetric product obscures.

HistGBM on the 7-feature matrix achieves the best overall result (AUC **0.964**, accuracy **90.3%**). The scale differences between features (degree values 0–107 vs. cosine similarity 0–1) disadvantage tree-based splits in RF; HistGBM's per-feature histogram binning removes this sensitivity without requiring normalisation.

---

## 4. Limitations and Future Work

- **Node classification:** the GraphAgg step aggregates one hop with equal weights. A trained **GCN or GraphSAGE** (e.g. via PyTorch Geometric) with learnable aggregation weights and multi-hop propagation would likely push accuracy above the current 94.9% ceiling. Extending the neighbourhood aggregation to two hops is a lighter-weight intermediate step.
- **Link prediction:** `same_label` is a strong feature here because node labels were available at training time. In a fully inductive setting where labels are unknown, this feature would need to be replaced by an embedding-derived class probability (e.g. from the node classifier). Node2Vec or GNN-based link predictors that learn joint structural and content embeddings would address both label dependency and the current one-hop topology limitation.
- **Stacking:** the Decision Tree meta-learner in the CORA-style baseline trains on the same validation fold used to generate base-learner predictions; proper out-of-fold cross-validation would give unbiased stacking estimates.
- **Negative sampling:** uniform random non-edges are easy negatives. Hard negatives — topically similar papers (high cosine similarity, same label) that do not cite each other — would produce a more challenging and realistic evaluation of the link prediction models.

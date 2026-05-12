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

Three progressively richer models were trained to isolate the contribution of graph structure:

1. **Baseline RF** — 500 TF-IDF features only, no graph.
2. **Graph-Enhanced RF** — TF-IDF + 6 topology features (degree, in-degree, out-degree, PageRank, clustering coefficient, k-core number).
3. **GraphAgg RF** — TF-IDF + 6 topology + 500-dimensional **neighbourhood-aggregated TF-IDF** (the mean TF-IDF vector of each paper's cited and citing neighbours). This is a non-parametric version of the aggregation step in a Graph Convolutional Network: it captures the topical community a paper is embedded in rather than just its own words.

All models used a Random Forest with 200 trees. The node split was stratified 70/30 (8,906 train / 3,818 test).

### Results

| Model | Accuracy | Macro F1 | AUC-ROC |
|---|---|---|---|
| RF Baseline (TF-IDF only) | 0.9157 | 0.9156 | 0.9749 |
| RF Graph-Enhanced (+ 6 topology) | 0.9164 | 0.9164 | 0.9748 |
| **RF GraphAgg (+ neighbour mean TF-IDF)** | **0.9277** | **0.9277** | **0.9780** |

### Discussion

The baseline is already strong (91.6%) because Type 1 and Type 2 papers use distinct vocabulary (e.g. *autoimmune*, *insulin-dependent* vs *obesity*, *insulin-resistance*). Raw topology features (degree, PageRank) add only marginal improvement (+0.07%), as these are spread fairly uniformly across both classes in this network.

The neighbourhood aggregation model achieves the largest gain (+1.2% accuracy, +0.3% AUC). By averaging the word distributions of a paper's neighbours, it captures the citation community the paper belongs to — a paper embedded in a cluster of Type 2 papers is more likely to be Type 2 itself, even if its own abstract is ambiguous. This demonstrates the core homophily advantage that makes GCNs powerful on citation networks.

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

**Enhanced model** (content + topology features):
- Compute 5 features per pair: Jaccard similarity, Adamic-Adar index, common neighbours count, **TF-IDF cosine similarity**, and **preferential attachment** (degree product)
- Cosine similarity is computed efficiently using pre-normalised TF-IDF vectors and vectorised dot products
- Train a 300-tree Random Forest directly on all 5 features (no PCA)

### Results

| Model | Accuracy | Macro F1 | AUC-ROC |
|---|---|---|---|
| LR (PC1 only) | 0.6121 | 0.5445 | 0.6123 |
| RF (PC1 only) | 0.6116 | 0.5437 | 0.6111 |
| Stacked DT (PC1 only) | 0.6115 | 0.5435 | 0.6111 |
| **RF Enhanced (5 features)** | **0.7578** | **0.7560** | **0.8130** |

### Discussion

The CORA-style pipeline performs poorly on this dataset (AUC ≈ 0.61, recall for actual links only 23%). The root cause is graph sparsity: with a mean degree of 3.7, approximately 75% of all pairs — both positive and negative — have zero common neighbours, making Jaccard and Adamic-Adar exactly 0 for most samples. PC1 collapses to a near-constant value, providing almost no discriminative signal.

Adding TF-IDF cosine similarity resolves this. Papers that cite each other tend to share vocabulary regardless of whether they have common neighbours, so cosine similarity is informative across the full sparsity range. The enhanced RF improves AUC from 0.61 to **0.81** and link recall from 23% to **67%**. Feature importance analysis confirms that cosine similarity is the dominant predictor, followed by preferential attachment.

---

## 4. Limitations and Future Work

- **Node classification:** the GraphAgg step aggregates one hop with equal weights. A trained **GCN or GraphSAGE** (e.g. via PyTorch Geometric) with learnable aggregation weights and multi-hop propagation would likely push accuracy beyond 94%.
- **Link prediction:** cosine similarity captures topical similarity but not citation direction or temporal structure. Node2Vec or GNN-based link predictors that learn structural embeddings would improve further.
- **Stacking:** the Decision Tree meta-learner trains on the same validation fold used for base-learner evaluation; proper out-of-fold cross-validation would give unbiased estimates.
- **Negative sampling:** uniform random non-edges are easy negatives. Hard negatives — topically similar papers that do not cite each other — would produce a more challenging and realistic evaluation.

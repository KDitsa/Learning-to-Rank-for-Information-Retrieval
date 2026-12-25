# Learning to Rank for Information Retrieval using the Cranfield Dataset

A learning-to-rank (LTR) information retrieval project using the
Cranfield collection. The system combines traditional lexical retrieval,
dense semantic retrieval, and machine-learning-based reranking.

## 1. Overview

This project explores three ranking models:

-   **Pairwise Linear SVM**
-   **XGBoost Rank Pairwise**
-   **LightGBM LambdaMART**

It also evaluates three candidate-retrieval strategies:

-   **BM25** : lexical retrieval based on term matching.
-   **Dense retrieval** : semantic retrieval using
    sentence-transformer embeddings and FAISS.
-   **Hybrid retrieval** : combines BM25 and dense rankings using
    Reciprocal Rank Fusion (RRF).

The final search pipeline retrieves an initial candidate set with hybrid
retrieval and reranks those candidates with a trained LambdaMART model.

---

## 2. System architecture

![System Architecture](./images/architecture.png)


The final `main.py` pipeline uses hybrid retrieval to obtain candidates,
then applies LambdaMART to reorder them. The dense component uses
`sentence-transformers/all-MiniLM-L6-v2`; FAISS is used as the vector
index.

---

## 3. Dataset

This project uses the **Cranfield Information Retrieval Test Collection**, a benchmark dataset commonly used for evaluating information retrieval systems.

| Dataset Component | Count |
|---|---:|
| Documents | 1,400 |
| Queries | 225 |
| Relevance judgments | As provided in the qrels file |

The collection contains:

- A document collection containing the text to be retrieved.
- A query collection containing information needs expressed as queries.
- Relevance judgments (qrels) describing the relevance of documents to queries.


### Relevance-label mapping

The project maps the original Cranfield relevance labels using:

| Original code | Meaning | Label used |
|---:|---|---:|
| 1 | Complete answer | 4 |
| 2 | High degree of relevance | 3 |
| 3 | Useful background | 2 |
| 4 | Minimum interest | 1 |
| -1 / unjudged | Not relevant | 0 |

**Unjudged documents:** query-document pairs without a judgment are assigned label `0`. This is an experimental assumption that treats unjudged documents as non-relevant, and it may affect both training and evaluation.

---

## 4. Installation and Setup

### 4.1 Clone the Repository

```bash
git clone <repository-url>
cd <repository-directory>
```

### 4.2 Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows**

```bash
venv\Scripts\activate
```

**Linux/macOS**

```bash
source venv/bin/activate
```

### 4.3 Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 5. Data preparation

### 5.1 Create the unprocessed CSV files

Run:

``` bash
python retrieval/create_unprocessed_csv.py
```

This creates:

``` text
data/unprocessed/documents.csv
data/unprocessed/queries.csv
data/unprocessed/qrels.txt
```

These files are used by the retrieval evaluation code and by the final
search pipeline. The qrels written by this script are already mapped; do
not apply the relevance mapping to them a second time.

### 5.2 Preprocess the documents and queries

Run:

``` bash
python preprocessing.py
```

The preprocessing pipeline includes:

-   Unicode NFKC normalization
-   Tokenization
-   Stopword removal
-   Porter stemming

It creates:

``` text
data/preprocessed/documents_processed.csv
data/preprocessed/queries_processed.csv
```

### 5.3 Build the feature dataset

The system extracts **110 numerical features** for each query-document pair.

Features are calculated across five document representations:

1. Body
2. Author
3. Title
4. Bibliography
5. Whole document

Each representation contributes 22 features. The extracted features describe the relationship between a query and a document. They include:

- Term frequency statistics.
- Logarithmic term frequency.
- Inverse document frequency (IDF).
- TF-IDF-related statistics.
- Query-term occurrence and coverage statistics.
- Query-document cosine similarity.
- BM25-style relevance scores.
- Boolean OR and AND matching features.
- Document and query statistics.

Run:

``` bash
python build_dataset.py
```

This stage:

1. Loads the preprocessed documents and queries.
2. Generates feature vectors for every query-document pair.
3. Reads the Cranfield relevance judgments.
4. Assigns relevance labels to judged pairs.
5. Assigns relevance `0` to unjudged pairs, according to the project's assumption.
6. Combines the features and relevance labels into a training dataset.

The generated dataset is saved to:

``` text
data/features/dataset.csv
```

The same feature-extraction approach is used when ranking retrieved
candidates in the final hybrid pipeline.

---

## 6. Learning-to-Rank Models

Three algorithms are implemented to investigate different approaches to learning document relevance and ranking.

### 6.1 Pairwise Linear SVM

The Linear SVM model uses a pairwise ranking approach.

Rather than independently predicting the relevance of each document, it learns to distinguish between pairs of documents with different relevance labels.

For a pair in which document A is more relevant than document B, the model learns from the difference between their feature vectors.

**Implementation details:**

- Pairwise training examples.
- Feature standardization using `StandardScaler`.
- `LinearSVC` with squared hinge loss.
- Query-level train/test split.
- `GroupKFold` cross-validation.
- Hyperparameter tuning using the regularization parameter `C`.

At inference time, the model uses its decision function to generate document ranking scores.

### 6.2 XGBoost Rank:Pairwise

XGBoost is implemented using its built-in pairwise ranking objective:

```python
objective="rank:pairwise"
```

Unlike the Linear SVM implementation, XGBoost learns pairwise ranking relationships internally.

**Implementation details:**

- `XGBRanker`.
- Pairwise ranking objective.
- Query-grouped training data.
- `GroupKFold` cross-validation.
- Optuna-based hyperparameter optimization.
- GPU acceleration where supported.

The model learns non-linear relationships between query-document features.

### 6.3 LightGBM LambdaMART

LightGBM is implemented using the LambdaMART ranking objective:

```python
objective="lambdarank"
```

LambdaMART is a gradient-boosted decision-tree ranking algorithm that uses LambdaRank-style gradients to optimize ranking quality.

**Implementation details:**

- `LGBMRanker`.
- LambdaMART objective.
- Query-grouped training data.
- `GroupKFold` cross-validation.
- Optuna-based hyperparameter optimization.
- NDCG@10 as the hyperparameter optimization objective.

The trained LambdaMART model is used by the final search application.

---

## 7. Model Training and Hyperparameter Optimization

Each Learning-to-Rank model is implemented in a separate Python script. Models can be trained independently, allowing their training processes, hyperparameter optimization, and results to be generated separately.

### 7.1 Train/Test Split

All three models use the same query-level train/test splitting strategy:

| Split | Proportion |
|---|---:|
| Training queries | 80% |
| Testing queries | 20% |

The split uses:

```python
random_state=42
```

Splitting is performed by query ID rather than by individual query-document rows. This prevents documents associated with the same query from appearing in both the training and testing sets.

### 7.2 Cross-Validation

The training set uses five-fold GroupKFold cross-validation:

```python
GroupKFold(n_splits=5)
```

Grouping by query ID ensures that all document pairs belonging to a query remain within the same fold.

### 7.3 Hyperparameter Optimization

Optuna is used to optimize the XGBoost and LightGBM models.

The optimization process uses:

- TPE (Tree-structured Parzen Estimator) sampling.
- Five-fold GroupKFold cross-validation.
- Mean validation NDCG@10 as the optimization objective.

The best hyperparameters are selected based on validation performance.

### 7.4 Training and Comparing the Models

Run each model independently:

**Train Pairwise Linear SVM:**

```bash
python experiments/Pairwise_Linear_Ranking_SVM.py
```

**Train XGBoost Rank:Pairwise:**

```bash
python experiments/Pairwise_XGBoost_Rank.py
```

**Train LightGBM LambdaMART:**

```bash
python experiments/lambdamart.py
```

Each script performs the corresponding model training and saves the trained model and relevant training results.

Then proceed to model evaluation and comparison using `compare_models.py`.

```bash
python compare_models.py
```

The script:

1. Loads the three trained models.
2. Rebuilds the same held-out test queries (query-level 80/20 split, `random_state=42`).
3. Scores the test documents with each model **and with a BM25 baseline**.
4. Computes the ranking metrics for every ranker.
5. Runs paired Wilcoxon signed-rank tests on per-query results.

---

## 8. Retrieval Methods and Candidate Generation

After training and comparing the three learning-to-rank models, a retrieval stage was introduced to make the system more practical and efficient. A learning-to-rank model requires query-document feature vectors to score and rank documents. However, extracting features and ranking every document in the collection for each query can be computationally expensive.

To address this, the project adopts a **two-stage retrieval and ranking architecture**. First, a retrieval method identifies a smaller set of potentially relevant documents for a given query. These candidate documents are then passed to the trained LambdaMART model, which uses the extracted features to produce the final ranking.

Three retrieval approaches were implemented:

- **BM25 Retrieval:** A traditional lexical retrieval method that ranks documents based on query-term matching, term frequency, inverse document frequency, and document length. It provides keyword-based document retrieval.

- **Dense Retrieval:** Uses the `all-MiniLM-L6-v2` sentence-transformer model to convert queries and documents into dense vector embeddings. FAISS enables efficient similarity search, helping retrieve semantically related documents even when they do not contain the exact query terms.

- **Hybrid Retrieval:** Combines BM25's keyword-based matching with dense retrieval's semantic similarity. Reciprocal Rank Fusion (RRF) merges the rankings produced by both methods into a unified candidate list.

### 8.1 Running Retrieval Tests

Run the retrieval tests from the project root directory:

``` bash
python -m pytest retrieval/tests/ -v
```

This runs the retrieval test suite and displays the result of each test, helping verify that the retrieval components work as expected.

### 8.2 Running Retrieval Evaluation
After preparing the unprocessed and preprocessed CSV files, run:

``` bash
python -m retrieval.evaluation
```

This evaluates BM25, Dense, and Hybrid retrieval over the Cranfield queries. The retrieval evaluation results are saved in the retrieval results directory.

### 8.3 Running Hybrid Retrieval + LambdaMART Evaluation
After training the LambdaMART model and preparing the required data files, run:

```bash
python -m experiments.hybrid_retrieval_lambdamart_tuned
```

This evaluates the hybrid retrieval and LambdaMART reranking pipeline against the standalone LambdaMART approach.

The final pipeline uses **Hybrid Retrieval followed by LambdaMART reranking**. This combines the strengths of lexical and semantic search while allowing the learning-to-rank model to refine the order of the retrieved candidates using its 110 extracted features.

This two-stage design separates **candidate generation** from **final ranking**, avoiding the need to process the entire document collection with the learning-to-rank model for every query.

---

## 9. Evaluation

### 9.1 Evaluation Metrics

| Metric | Description |
|---|---|
| MAP | Mean Average Precision |
| MRR | Mean Reciprocal Rank |
| P@5, P@10 | Precision at 5 and 10 |
| Recall@5, Recall@10 | Recall at 5 and 10 |
| nDCG@5, nDCG@10 | Normalized Discounted Cumulative Gain |
| Pairwise Accuracy | Proportion of document pairs with different labels that are ordered correctly |

For MAP, MRR, Precision and Recall, relevance is binary (`relevance > 0`). For nDCG, the graded labels (0 to 4) are used.

**Tie-breaking:** when documents receive equal scores, the less relevant document is ranked first (pessimistic tie-breaking). This matters on Cranfield, where many documents share no terms with a query and score identically (about 36% of test rows have a BM25 score of 0). Ties therefore never inflate the results.

### 9.2 Learning-to-Rank Model Comparison

The following table presents the performance of the three trained learning-to-rank models and the BM25 baseline on 45 held-out test queries, containing 63,000 query-document pairs.

| Rank | Ranker | MAP | MRR | P@5 | P@10 | Recall@5 | Recall@10 | nDCG@5 | nDCG@10 | Pairwise Acc. |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | LightGBM LambdaMART | 0.3784 | 0.6568 | **0.4222** | **0.2911** | 0.3693 | **0.4952** | 0.4396 | **0.4695** | 0.9146 |
| 2 | XGBoost Rank:Pairwise | **0.3821** | **0.6849** | **0.4222** | 0.2756 | **0.3934** | 0.4734 | **0.4551** | 0.4628 | **0.9227** |
| 3 | BM25 (Baseline) | 0.3776 | 0.6297 | 0.3778 | 0.2756 | 0.3792 | 0.4669 | 0.4262 | 0.4560 | 0.9161 |
| 4 | Linear SVM | 0.3772 | 0.6712 | 0.3822 | 0.2733 | 0.3544 | 0.4707 | 0.4129 | 0.4479 | 0.9197 |

**Discussion:**

- XGBoost achieves the highest MAP, MRR, Recall@5, nDCG@5, and pairwise accuracy.
- LambdaMART achieves the highest P@10, Recall@10, and nDCG@10, making it a practical choice for the final ranking stage.
- Linear SVM provides a pairwise learning-to-rank baseline.
- BM25 serves as the traditional retrieval baseline for comparison.

Although the models perform differently across evaluation metrics, the differences are relatively small. LambdaMART was selected for the final pipeline based on its performance across the top-10 ranking metrics.

### 9.3 Retrieval-Only Comparison

This experiment evaluates three candidate retrieval approaches: BM25, Dense Retrieval, and Hybrid Retrieval. All methods are evaluated over 225 queries at a retrieval cutoff of 100 documents.

| Method | Precision@100 | Recall@100 | Hit Rate@100 | MRR@100 | MAP@100 | nDCG@100 | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 0.050400 | 0.750372 | 0.973333 | 0.543018 | 0.312509 | 0.472666 | **2.843917** |
| Dense | 0.052800 | 0.783544 | **0.982222** | 0.539887 | 0.322170 | 0.477979 | 8.493536 |
| Hybrid | **0.053689** | **0.791144** | 0.968889 | **0.582280** | **0.352677** | **0.509004** | 13.739648 |

**Discussion:**

- BM25 provides fast lexical retrieval based on query-term matching.
- Dense retrieval uses semantic similarity to identify documents that may be relevant even when they do not share the exact query terms.
- Hybrid retrieval combines both approaches using Reciprocal Rank Fusion (RRF).
- The retrieval methods provide different trade-offs between lexical matching, semantic similarity, and computational cost.

Hybrid retrieval is used in the final pipeline to combine keyword-based and semantic candidate generation before applying LambdaMART reranking.

### 9.4 Hybrid Retrieval + LambdaMART Comparison

The final experiment compares the standalone LambdaMART ranking approach with the proposed Hybrid Retrieval + LambdaMART pipeline. Both approaches are evaluated at a cutoff of 30 over 45 held-out queries.

| Metric | LambdaMART | Hybrid + LambdaMART |
|---|---:|---:|
| Precision@30 | 0.140000 | **0.142222** |
| Recall@30 | 0.646591 | **0.651338** |
| F1@30 | 0.214233 | **0.217247** |
| Hit Rate@30 | **1.000000** | **1.000000** |
| MRR@30 | 0.656813 | **0.656861** |
| MAP@30 | 0.361413 | **0.362498** |
| nDCG@30 | 0.513946 | **0.516111** |
| Candidate Recall@100 | N/A | **0.782451** |
| Documents ranked | 1400 | 100 |
| Latency (ms) | **12.924507** | 25.844636 |

**Discussion:**

- Hybrid Retrieval + LambdaMART achieves slightly higher values across the reported ranking metrics.
- Both approaches achieve the same Hit Rate@30.
- Candidate Recall@100 of 0.782451 indicates that the retrieval stage finds approximately 78.25% of the judged relevant documents on average, according to the experiment's calculation.
- The hybrid pipeline processes a smaller candidate set of 100 documents rather than ranking all 1,400 documents.
- The additional retrieval stage increases measured latency because it combines lexical retrieval, dense retrieval, and LambdaMART reranking.

Overall, the final system demonstrates how combining hybrid candidate retrieval with learning-to-rank reranking can improve the ranking pipeline. However, the improvements are modest and should not be interpreted as statistically significant without a dedicated significance test for this specific comparison.

**Note:** The three experiments use different evaluation cutoffs and test settings. Their metrics should therefore be interpreted within their respective experiments rather than compared directly across tables.

---

## 10. Run the final search system

The final `main.py` runs hybrid retrieval followed by LambdaMART
reranking. It requires the relevant prepared document files and trained
LambdaMART model artifacts to exist.

Example:

``` bash
python main.py --query "information retrieval using relevance feedback"
```

Other supported arguments:

``` bash
python main.py --query "your search query" --top-k 10
python main.py --query-file path/to/queries.txt --top-k 10
python main.py --query "your search query" --top-k 20 --output results.txt
```

The default output contains the original query, processed query,
document IDs, and ranking scores. LambdaMART scores may be negative;
they are ranking scores and should not be interpreted as probabilities.

The final pipeline uses a candidate pool of 100, Reciprocal Rank Fusion
with `k=60`, and the MiniLM model
`sentence-transformers/all-MiniLM-L6-v2`.

---

## 11. Limitations and Future Work

Although the proposed system demonstrates the benefits of combining lexical retrieval, semantic retrieval, and learning-to-rank, some limitations remain:

- The improvements achieved by Hybrid Retrieval + LambdaMART over standalone LambdaMART are modest.
- The final reranking pipeline has higher measured latency because it combines BM25 retrieval, dense retrieval, and LambdaMART reranking.
- Candidate Recall@100 indicates that the retrieval stage does not identify every judged relevant document, which limits the documents available to the reranking model.
- The system depends on the quality of the sentence-transformer embeddings and the selected candidate-pool size.
- Future work could explore stronger embedding models, improved query representations, larger candidate pools, additional ranking features, and further hyperparameter optimization.
- Further experiments could investigate ways to improve semantic retrieval while reducing retrieval and reranking latency.

---

## 12. Conclusion

This project implements a learning-to-rank information retrieval system using the Cranfield collection. It explores pairwise and listwise ranking approaches, compares traditional lexical retrieval with dense semantic retrieval, and combines them through a hybrid retrieval strategy.

An important outcome of this work is the ability to retrieve documents based not only on exact keyword matches but also on **semantic similarity**. Dense retrieval using the Sentence-Transformer model helps identify potentially relevant documents even when they use different words or expressions to describe concepts related to the query. By combining dense retrieval with BM25 through Reciprocal Rank Fusion (RRF), the hybrid approach captures both keyword-based and semantic relevance.

The experimental results show that hybrid retrieval achieves the strongest overall performance across several retrieval metrics. The final Hybrid Retrieval + LambdaMART pipeline also achieves small improvements over standalone LambdaMART across the reported ranking metrics, although these improvements have not been established as statistically significant.

Overall, the project demonstrates how combining **lexical matching, semantic understanding, and machine-learned ranking** can create a more flexible information retrieval system. It provides a foundation for further improvements in semantic search quality, ranking effectiveness, and computational efficiency.


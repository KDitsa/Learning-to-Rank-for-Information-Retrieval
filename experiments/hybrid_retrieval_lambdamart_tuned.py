from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from retrieval.bm25_retriever import BM25Retriever
from retrieval.dense_retriever import DenseRetriever
from retrieval.hybrid_retriever import HybridRetriever

from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = ROOT / "data" / "features" / "dataset.csv"

QUERY_PATH = ROOT / "data" / "unprocessed" / "queries.csv"
QRELS_PATH = ROOT / "data" / "unprocessed" / "qrels.txt"

ORIGINAL_CSV = ROOT / "data" / "unprocessed" / "documents.csv"
PROCESSED_CSV = ROOT / "data" / "preprocessed" / "documents_processed.csv"

MODEL_DIR = ROOT / "model" / "lambdamart"

MODEL_PATH = MODEL_DIR / "lambdamart_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

TEST_METRICS_PATH = MODEL_DIR / "per_query_test_metrics.csv"

OUTPUT_DIR = ROOT / "model" / "hybrid_retrieval_lambdamart_tuned"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TOP_K = 30
CANDIDATE_K = 100
RRF_K = 60

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 32

EXPECTED_FEATURES = 110


def normalize_id(value):

    if pd.isna(value):
        raise ValueError("Missing query/document ID.")

    if isinstance(value, (float, np.floating)) and value.is_integer():
        return str(int(value))

    return str(value).strip()


def load_feature_table(path):

    if not path.exists():
        raise FileNotFoundError(f"Feature file not found: {path}")

    df = pd.read_csv(path)

    rename_map = {}

    if "qid" not in df.columns and "query_id" in df.columns:
        rename_map["query_id"] = "qid"

    if "docid" not in df.columns and "doc_id" in df.columns:
        rename_map["doc_id"] = "docid"

    df = df.rename(columns=rename_map)

    missing = {"qid", "docid"} - set(df.columns)

    if missing:
        raise ValueError(
            f"{path.name} is missing columns: {missing}"
        )

    df["qid"] = df["qid"].apply(normalize_id)
    df["docid"] = df["docid"].apply(normalize_id)

    if df.duplicated(["qid", "docid"]).any():
        raise ValueError(
            f"Duplicate query-document pairs in {path.name}."
        )

    print(
        f"\nFeature dataset loaded: {df.shape}"
    )

    print(
        "Number of queries:",
        df["qid"].nunique()
    )

    return df


def check_features(df, feature_columns):

    missing = set(feature_columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing model features: {missing}"
        )


def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    if not METADATA_PATH.exists():
        raise FileNotFoundError(METADATA_PATH)

    model = joblib.load(MODEL_PATH)

    with METADATA_PATH.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    feature_columns = metadata.get("feature_columns")

    if not feature_columns:
        raise ValueError(
            "Feature columns not found in model_metadata.json."
        )

    if len(feature_columns) != EXPECTED_FEATURES:
        raise ValueError(
            f"Expected {EXPECTED_FEATURES} features, "
            f"found {len(feature_columns)}."
        )

    expected = getattr(model, "n_features_in_", None)

    if expected is not None and expected != len(feature_columns):
        raise ValueError(
            "Model feature count does not match metadata."
        )

    print("\nLambdaMART model loaded successfully.")
    print("Number of model features:", len(feature_columns))

    return model, feature_columns


def load_queries():

    if not QUERY_PATH.exists():
        raise FileNotFoundError(QUERY_PATH)

    df = pd.read_csv(QUERY_PATH)

    if not {"qid", "query"}.issubset(df.columns):
        raise ValueError(
            "queries.csv must contain qid and query columns."
        )

    df = df[["qid", "query"]].copy()

    df["qid"] = df["qid"].apply(normalize_id)
    df["query"] = df["query"].astype(str).str.strip()

    if df["qid"].duplicated().any():
        raise ValueError("Duplicate query IDs found.")

    if (df["query"] == "").any():
        raise ValueError("Empty queries found.")

    return df


def load_qrels():

    if not QRELS_PATH.exists():
        raise FileNotFoundError(QRELS_PATH)

    df = pd.read_csv(
        QRELS_PATH,
        sep=r"\s+",
        header=None,
        comment="#"
    )

    if df.shape[1] == 3:

        df.columns = ["qid", "docid", "relevance"]

    elif df.shape[1] == 4:

        df.columns = [
            "qid",
            "iteration",
            "docid",
            "relevance"
        ]

        df = df[["qid", "docid", "relevance"]].copy()

    else:

        raise ValueError(
            "Qrels must contain three or four columns."
        )

    df["qid"] = df["qid"].apply(normalize_id)
    df["docid"] = df["docid"].apply(normalize_id)

    df["relevance"] = pd.to_numeric(
        df["relevance"],
        errors="raise"
    )

    if not df["relevance"].isin([0, 1, 2, 3, 4]).all():
        raise ValueError(
            "Expected relevance labels from 0 to 4."
        )

    if df.duplicated(["qid", "docid"]).any():
        raise ValueError("Duplicate qrels pairs found.")

    return df


def load_test_qids():

    if not TEST_METRICS_PATH.exists():

        raise FileNotFoundError(
            f"{TEST_METRICS_PATH} not found. "
            "Run the LambdaMART training script first."
        )

    test_df = pd.read_csv(TEST_METRICS_PATH)

    if "qid" not in test_df.columns:
        raise ValueError(
            "per_query_test_metrics.csv must contain qid."
        )

    test_qids = set(
        test_df["qid"].apply(normalize_id)
    )

    if not test_qids:
        raise ValueError("No test query IDs found.")

    return test_qids


def initialize_hybrid():

    print("\nInitialising BM25 retriever...")

    bm25 = BM25Retriever.from_csv(PROCESSED_CSV)

    print("\nInitialising dense retriever...")

    dense = DenseRetriever.from_csv(
        csv_path=ORIGINAL_CSV,
        model_name=MODEL_NAME,
        batch_size=BATCH_SIZE
    )

    print("\nInitialising hybrid retriever...")

    hybrid = HybridRetriever(
        bm25_retriever=bm25,
        dense_retriever=dense,
        rrf_k=RRF_K
    )

    return hybrid


def rank_documents(query_dataset, model, feature_columns):

    """
    Rank existing query-document feature rows using
    the trained LambdaMART model.
    """

    if query_dataset.empty:

        return pd.DataFrame(
            columns=["document_id", "score"]
        )

    X = query_dataset[feature_columns].apply(
        pd.to_numeric,
        errors="coerce"
    )

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    scores = np.asarray(
        model.predict(X)
    ).reshape(-1)

    if not np.isfinite(scores).all():

        raise ValueError(
            "LambdaMART produced invalid scores."
        )

    results = pd.DataFrame({

        "document_id": query_dataset["docid"].to_numpy(),

        "score": scores

    })

    return results.sort_values(

        by=["score", "document_id"],

        ascending=[False, True],

        kind="stable"

    ).reset_index(drop=True)


def calculate_dcg(relevances, k=TOP_K):

    relevances = np.asarray(
        relevances,
        dtype=float
    )[:k]

    if len(relevances) == 0:
        return 0.0

    gains = (2 ** relevances) - 1

    discounts = np.log2(
        np.arange(2, len(relevances) + 2)
    )

    return float(
        np.sum(gains / discounts)
    )


def calculate_metrics(ranked_results, qrels_group):

    relevance_by_doc = dict(
        zip(
            qrels_group["docid"],
            qrels_group["relevance"]
        )
    )

    relevant_ids = {
        doc_id
        for doc_id, relevance in relevance_by_doc.items()
        if relevance > 0
    }

    ranked_ids = (
        ranked_results
        .head(TOP_K)["document_id"]
        .tolist()
    )

    binary = [
        int(doc_id in relevant_ids)
        for doc_id in ranked_ids
    ]

    found = sum(binary)

    precision = found / TOP_K

    recall = (
        found / len(relevant_ids)
        if relevant_ids else 0.0
    )

    f1 = (

        2 * precision * recall / (precision + recall)

        if precision + recall > 0

        else 0.0
    )

    # MRR and AP

    reciprocal_rank = 0.0

    precision_sum = 0.0

    seen = 0

    for rank, is_relevant in enumerate(binary, start=1):

        if is_relevant:

            seen += 1

            precision_sum += seen / rank

            if seen == 1:

                reciprocal_rank = 1.0 / rank

    average_precision = (

        precision_sum / min(len(relevant_ids), TOP_K)

        if relevant_ids else 0.0
    )

    # Graded nDCG

    actual = [
        relevance_by_doc.get(doc_id, 0)
        for doc_id in ranked_ids
    ]

    ideal = sorted(
        qrels_group["relevance"].tolist(),
        reverse=True
    )[:TOP_K]

    ideal_dcg = calculate_dcg(ideal, TOP_K)

    ndcg = (

        calculate_dcg(actual, TOP_K) / ideal_dcg

        if ideal_dcg > 0

        else 0.0
    )

    return {

        "precision@30": precision,

        "recall@30": recall,

        "f1@30": f1,

        "hit_rate@30": float(found > 0),

        "mrr@30": reciprocal_rank,

        "map@30": average_precision,

        "ndcg@30": ndcg

    }


def evaluate(
    queries_df,
    qrels_df,
    dataset,
    model,
    feature_columns,
    hybrid
):

    qrels_grouped = dict(
        tuple(qrels_df.groupby("qid"))
    )

    dataset_grouped = dict(
        tuple(dataset.groupby("qid"))
    )

    all_results = []

    identical_top30_count = 0

    evaluated_queries = 0

    for _, row in queries_df.iterrows():

        qid = row["qid"]

        query = row["query"]

        if qid not in qrels_grouped or qid not in dataset_grouped:

            print(
                f"Skipping query {qid}: "
                "missing qrels or feature rows."
            )

            continue

        qrels_group = qrels_grouped[qid]

        relevant_ids = set(

            qrels_group.loc[
                qrels_group["relevance"] > 0,
                "docid"
            ]

        )

        if not relevant_ids:
            continue

        print(f"\n{'-' * 60}")

        print(f"Evaluating query {qid}: {query}")

        # NORMAL LAMBDAMART

        query_dataset = dataset_grouped[qid]

        baseline_start = time.perf_counter()

        baseline_results = rank_documents(
            query_dataset,
            model,
            feature_columns
        )

        baseline_latency = (
            time.perf_counter() - baseline_start
        ) * 1000

        baseline_metrics = calculate_metrics(
            baseline_results,
            qrels_group
        )

        all_results.append({

            "qid": qid,

            "method": "LambdaMART",

            **baseline_metrics,

            "candidate_recall@100": np.nan,

            "features_found": len(query_dataset),

            "latency_ms": baseline_latency

        })

        # HYBRID RETRIEVAL + LAMBDAMART

        hybrid_start = time.perf_counter()

        # Step 1: Retrieve candidate documents

        hybrid_candidates = hybrid.retrieve(

            query,

            top_k=CANDIDATE_K,

            candidate_k=CANDIDATE_K

        )

        candidate_ids = {

            normalize_id(result["document_id"])

            for result in hybrid_candidates

        }

        # Step 2: Select existing precomputed features from the SAME dataset used by normal LambdaMART.

        candidate_rows = query_dataset[

            query_dataset["docid"].isin(candidate_ids)

        ].copy()

        # Step 3: Rerank candidates using LambdaMART.

        reranked_results = rank_documents(

            candidate_rows,

            model,

            feature_columns

        )

        hybrid_latency = (
            time.perf_counter() - hybrid_start
        ) * 1000

        # DIAGNOSTICS

        baseline_top30 = (
            baseline_results
            .head(TOP_K)["document_id"]
            .tolist()

        )

        hybrid_top30 = (
            reranked_results
            .head(TOP_K)["document_id"]
            .tolist()

        )

        same_top30 = (
            baseline_top30 == hybrid_top30
        )

        if same_top30:
            identical_top30_count += 1

        evaluated_queries += 1

        baseline_top30_set = set(baseline_top30)

        candidate_top30_count = len(baseline_top30_set & set(candidate_ids))

        candidate_recall = (

            len(candidate_ids & relevant_ids)
            / len(relevant_ids)

            if relevant_ids else 0.0

        )

        print("\nDiagnostics:")

        print(
            "Original documents:",
            len(query_dataset)
        )

        print(
            "Hybrid candidates returned:",
            len(candidate_ids)
        )

        print(
            "Candidate rows matched:",
            len(candidate_rows)
        )

        print(
            "Baseline top 30 found in candidates:",
            f"{candidate_top30_count}/30"
        )

        print(
            "Identical top-30 order:",
            same_top30
        )

        if not same_top30:

            print(
                "Baseline top 30:",
                baseline_top30
            )

            print(
                "Hybrid top 30:",
                hybrid_top30
            )

        print(
            f"Candidate recall@100: {candidate_recall:.4f}"
        )


        hybrid_metrics = calculate_metrics(
            reranked_results,
            qrels_group
        )

        all_results.append({

            "qid": qid,

            "method": "Hybrid + LambdaMART",

            **hybrid_metrics,

            "candidate_recall@100": candidate_recall,

            "features_found": len(candidate_rows),

            "latency_ms": hybrid_latency

        })

    print("\n" + "=" * 60)

    print("TOP-30 COMPARISON DIAGNOSTICS")

    print("=" * 60)

    print(
        "Queries evaluated:",
        evaluated_queries
    )

    print(
        "Queries with identical top 30:",
        identical_top30_count
    )

    if evaluated_queries:

        print(
            "Percentage with identical top 30:",
            f"{identical_top30_count / evaluated_queries * 100:.2f}%"
        )

    return pd.DataFrame(all_results)


def paired_wilcoxon_test(per_query_df):
    """
    Compares standalone LambdaMART against Hybrid + LambdaMART
    using paired per-query Wilcoxon signed-rank tests.
    """

    metrics = [
        "ndcg@30",
        "map@30",
        "mrr@30",
        "precision@30",
        "recall@30"
    ]

    model_a = "Hybrid + LambdaMART"
    model_b = "LambdaMART"

    rows = []

    for metric in metrics:

        table = per_query_df.pivot(
            index="qid",
            columns="method",
            values=metric
        )

        # Use only queries evaluated by both systems.
        table = table.dropna(
            subset=[model_a, model_b]
        )

        x = table[model_a].to_numpy(dtype=float)
        y = table[model_b].to_numpy(dtype=float)

        diff = x - y

        if len(diff) == 0 or np.allclose(diff, 0):

            statistic = np.nan
            p_value = np.nan

        else:

            statistic, p_value = wilcoxon(
                x,
                y,
                alternative="two-sided"
            )

        rows.append({

            "metric": metric,

            "model_A": model_a,

            "model_B": model_b,

            "n_queries": len(diff),

            "mean_A": x.mean() if len(x) else np.nan,

            "mean_B": y.mean() if len(y) else np.nan,

            "mean_diff (A-B)": (
                diff.mean() if len(diff) else np.nan
            ),

            "queries_A_better": int((diff > 0).sum()),

            "queries_B_better": int((diff < 0).sum()),

            "queries_tied": int(np.isclose(diff, 0).sum()),

            "statistic": statistic,

            "p_value": p_value,

            "significant@0.05": (
                bool(p_value < 0.05)
                if not np.isnan(p_value)
                else False
            )

        })

    return pd.DataFrame(rows)


def main():

    print("=" * 65)
    print("LAMBDAMART VS HYBRID + LAMBDAMART")
    print("=" * 65)

    # Load model and feature order.

    model, feature_columns = load_model()

    # Load ONE feature dataset for both methods.

    dataset = load_feature_table(DATASET_PATH)

    check_features(dataset, feature_columns)

    # Load queries and relevance judgments.

    queries = load_queries()

    qrels = load_qrels()

    # Select the original held-out test queries.

    test_qids = load_test_qids()

    test_qids = test_qids & set(qrels["qid"])

    queries = queries[
        queries["qid"].isin(test_qids)
    ].reset_index(drop=True)

    dataset = dataset[
        dataset["qid"].isin(test_qids)
    ].copy()

    qrels = qrels[
        qrels["qid"].isin(test_qids)
    ].copy()

    if queries.empty:

        raise ValueError(
            "No matching held-out test queries found."
        )

    print("\nTest queries used:", len(queries))

    print(
        "Feature rows used:",
        len(dataset)
    )

    # Initialise retrieval systems.

    hybrid = initialize_hybrid()

    # Run evaluation.

    results = evaluate(
        queries_df=queries,
        qrels_df=qrels,
        dataset=dataset,
        model=model,
        feature_columns=feature_columns,
        hybrid=hybrid
    )

    if results.empty:

        raise ValueError(
            "No evaluation results generated."
        )


    summary = (
        results
        .drop(columns="qid")
        .groupby("method")
        .mean(numeric_only=True)
        .reset_index()
    )

    print("\n" + "=" * 65)
    print("COMPARISON SUMMARY")
    print("=" * 65)
    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    per_query_path = (
        OUTPUT_DIR / "lambdamart_hybrid_per_query.csv"
    )

    summary_path = (
        OUTPUT_DIR / "lambdamart_hybrid_summary.csv"
    )

    results.to_csv(
        per_query_path,
        index=False
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    # Perform paired Wilcoxon significance tests.

    significance_results = paired_wilcoxon_test(results)

    significance_path = (
        OUTPUT_DIR / "significance_tests.csv"
    )

    significance_results.to_csv(
        significance_path,
        index=False
    )

    print("\n" + "=" * 65)
    print("STATISTICAL SIGNIFICANCE TEST RESULTS")
    print("=" * 65)

    print(
        significance_results.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print(
        "\nSignificance results saved:",
        significance_path
    )

    print("\nResults saved successfully.")

    print("Per-query results:", per_query_path)

    print("Summary results:", summary_path)


if __name__ == "__main__":

    main()

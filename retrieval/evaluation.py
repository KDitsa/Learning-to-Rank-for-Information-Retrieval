import time
from pathlib import Path

import numpy as np
import pandas as pd

from retrieval.bm25_retriever import BM25Retriever
from retrieval.dense_retriever import DenseRetriever
from retrieval.hybrid_retriever import HybridRetriever

BASE_DIR = Path(__file__).resolve().parents[1]

QUERY_PATH = BASE_DIR / "data" / "unprocessed" / "queries.csv"
QRELS_PATH = BASE_DIR / "data" / "unprocessed" / "qrels.txt"

PROCESSED_CSV = (
    BASE_DIR
    / "data"
    / "preprocessed"
    / "documents_processed.csv"
)

ORIGINAL_CSV = (
    BASE_DIR
    / "data"
    / "unprocessed"
    / "documents.csv"
)

OUTPUT_DIR = BASE_DIR / "retrieval" / "results"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TOP_K = 100
CANDIDATE_K = 100

RRF_K = 60

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

BATCH_SIZE = 32

RELEVANCE_MAPPING = {
    -1: 0,
    1: 4,
    2: 3,
    3: 2,
    4: 1,
}


def normalize_id(value):
    """
    Normalizes query and document IDs to strings.
    """

    if pd.isna(value):
        raise ValueError("ID contains a missing value.")

    if isinstance(value, (float, np.floating)):
        if value.is_integer():
            return str(int(value))

    return str(value).strip()


def load_queries():

    if not QUERY_PATH.exists():
        raise FileNotFoundError(
            f"Query file not found: {QUERY_PATH}"
        )

    df = pd.read_csv(QUERY_PATH)

    rename_map = {}

    if "qid" not in df.columns and "query_id" in df.columns:
        rename_map["query_id"] = "qid"

    if "query" not in df.columns and "text" in df.columns:
        rename_map["text"] = "query"

    df = df.rename(columns=rename_map)

    required = {"qid", "query"}

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing query columns: {missing}"
        )

    df = df[["qid", "query"]].copy()

    if df.isna().any().any():
        raise ValueError(
            "Query file contains missing values."
        )

    df["qid"] = df["qid"].apply(normalize_id)
    df["query"] = df["query"].astype(str).str.strip()

    if (df["query"] == "").any():
        raise ValueError("Query file contains empty queries.")

    if df["qid"].duplicated().any():
        raise ValueError("Duplicate query IDs found.")

    print(f"Loaded queries: {len(df)}")

    return df


def load_qrels():

    if not QRELS_PATH.exists():
        raise FileNotFoundError(
            f"Qrels file not found: {QRELS_PATH}"
        )

    # Support both CSV and whitespace-separated qrels.
    if QRELS_PATH.suffix.lower() == ".csv":

        df = pd.read_csv(QRELS_PATH)

        rename_map = {}

        if "qid" not in df.columns and "query_id" in df.columns:
            rename_map["query_id"] = "qid"

        if "docid" not in df.columns and "doc_id" in df.columns:
            rename_map["doc_id"] = "docid"

        df = df.rename(columns=rename_map)

        required = {"qid", "docid", "relevance"}

        missing = required - set(df.columns)

        if missing:
            raise ValueError(
                f"Missing qrels columns: {missing}"
            )

        df = df[["qid", "docid", "relevance"]].copy()

    else:

        df = pd.read_csv(
            QRELS_PATH,
            sep=r"\s+",
            header=None,
            comment="#"
        )

        if df.shape[1] == 3:

            df.columns = [
                "qid",
                "docid",
                "relevance"
            ]

        elif df.shape[1] == 4:

            df.columns = [
                "qid",
                "iteration",
                "docid",
                "relevance"
            ]

            df = df[
                ["qid", "docid", "relevance"]
            ]

        else:

            raise ValueError(
                "Qrels must contain either 3 or 4 columns."
            )

    if df.isna().any().any():
        raise ValueError(
            "Qrels contain missing values."
        )

    df["qid"] = df["qid"].apply(normalize_id)
    df["docid"] = df["docid"].apply(normalize_id)

    df["relevance"] = pd.to_numeric(
        df["relevance"],
        errors="raise"
    )

    if not df["relevance"].isin([0, 1, 2, 3, 4]).all():
        raise ValueError(
            "Qrels must contain mapped relevance labels from 0 to 4."
        )

    if df.duplicated(["qid", "docid"]).any():
        raise ValueError(
            "Duplicate query-document pairs found in qrels."
        )

    print(f"Loaded relevance judgments: {len(df)}")
    print(f"Queries in qrels: {df['qid'].nunique()}")

    return df


def initialize_retrievers():

    print("\nInitializing BM25 retriever...")

    bm25_retriever = BM25Retriever.from_csv(
        PROCESSED_CSV
    )

    print("\nInitializing dense retriever...")

    dense_retriever = DenseRetriever.from_csv(
        csv_path=ORIGINAL_CSV,
        model_name=MODEL_NAME,
        batch_size=BATCH_SIZE
    )

    print("\nInitializing hybrid retriever...")

    hybrid_retriever = HybridRetriever(
        bm25_retriever=bm25_retriever,
        dense_retriever=dense_retriever,
        rrf_k=RRF_K
    )

    return (
        bm25_retriever,
        dense_retriever,
        hybrid_retriever
    )


def calculate_precision(retrieved_ids, relevant_ids):

    if not retrieved_ids:
        return 0.0

    relevant_retrieved = sum(
        doc_id in relevant_ids
        for doc_id in retrieved_ids
    )

    return relevant_retrieved / TOP_K


def calculate_recall(retrieved_ids, relevant_ids):

    if not relevant_ids:
        return np.nan

    relevant_retrieved = sum(
        doc_id in relevant_ids
        for doc_id in retrieved_ids
    )

    return relevant_retrieved / len(relevant_ids)


def calculate_hit_rate(retrieved_ids, relevant_ids):

    return float(
        any(
            doc_id in relevant_ids
            for doc_id in retrieved_ids
        )
    )


def calculate_mrr(retrieved_ids, relevant_ids):

    for rank, doc_id in enumerate(
        retrieved_ids,
        start=1
    ):

        if doc_id in relevant_ids:
            return 1.0 / rank

    return 0.0


def calculate_average_precision(
    retrieved_ids,
    relevant_ids
):

    if not relevant_ids:
        return np.nan

    relevant_count = 0
    precision_sum = 0.0

    for rank, doc_id in enumerate(
        retrieved_ids,
        start=1
    ):

        if doc_id in relevant_ids:

            relevant_count += 1

            precision_at_rank = (
                relevant_count / rank
            )

            precision_sum += precision_at_rank

    denominator = min(
        len(relevant_ids),
        TOP_K
    )

    return precision_sum / denominator


def calculate_metrics(
    retrieved_ids,
    relevant_ids
):

    return {
        "precision@100": calculate_precision(
            retrieved_ids,
            relevant_ids
        ),

        "recall@100": calculate_recall(
            retrieved_ids,
            relevant_ids
        ),

        "hit_rate@100": calculate_hit_rate(
            retrieved_ids,
            relevant_ids
        ),

        "mrr@100": calculate_mrr(
            retrieved_ids,
            relevant_ids
        ),

        "map@100": calculate_average_precision(
            retrieved_ids,
            relevant_ids
        ),

        "relevant_retrieved": sum(
            doc_id in relevant_ids
            for doc_id in retrieved_ids
        ),

        "total_relevant": len(relevant_ids)
    }


def calculate_dcg(relevance_scores):

    relevance_scores = np.asarray(
        relevance_scores,
        dtype=float
    )

    if len(relevance_scores) == 0:
        return 0.0

    ranks = np.arange(1, len(relevance_scores) + 1)

    gains = (2 ** relevance_scores) - 1

    discounts = np.log2(ranks + 1)

    return np.sum(gains / discounts)


def calculate_ndcg(retrieved_ids, qrels_group):

    relevance_by_doc = dict(
        zip(
            qrels_group["docid"],
            qrels_group["relevance"]
        )
    )

    retrieved_relevance = [
        relevance_by_doc.get(doc_id, 0)
        for doc_id in retrieved_ids[:TOP_K]
    ]

    ideal_relevance = sorted(
        qrels_group["relevance"].tolist(),
        reverse=True
    )[:TOP_K]

    dcg = calculate_dcg(retrieved_relevance)

    ideal_dcg = calculate_dcg(ideal_relevance)

    if ideal_dcg == 0:
        return np.nan

    return dcg / ideal_dcg


def evaluate_retriever(
    retriever,
    queries_df,
    qrels_df,
    method_name
):

    print(f"\nEvaluating {method_name}...")

    per_query_results = []

    qrels_grouped = {
        qid: set(
            group.loc[
                group["relevance"] > 0,
                "docid"
            ]
        )
        for qid, group in qrels_df.groupby("qid")
    }

    qrels_details = {
        qid: group
        for qid, group in qrels_df.groupby("qid")
    }

    for _, query_row in queries_df.iterrows():

        qid = query_row["qid"]
        query = query_row["query"]

        relevant_ids = qrels_grouped.get(
            qid,
            set()
        )

        if not relevant_ids:
            continue

        start_time = time.perf_counter()

        if method_name == "Hybrid":

            results = retriever.retrieve(
                query,
                top_k=TOP_K,
                candidate_k=CANDIDATE_K
            )

        else:

            results = retriever.retrieve(
                query,
                top_k=TOP_K
            )

        latency = (
            time.perf_counter() - start_time
        ) * 1000

        retrieved_ids = [
            normalize_id(result["document_id"])
            for result in results
        ]

        metrics = calculate_metrics(
            retrieved_ids,
            relevant_ids
        )

        metrics["ndcg@100"] = calculate_ndcg(
            retrieved_ids,
            qrels_details[qid]
        )

        per_query_results.append({

            "qid": qid,

            "method": method_name,

            **metrics,

            "latency_ms": latency,

            "retrieved_count": len(retrieved_ids)

        })

    results_df = pd.DataFrame(
        per_query_results
    )

    print(
        f"Evaluated queries: {len(results_df)}"
    )

    return results_df


def summarize_results(results_df):

    metric_columns = [

        "precision@100",
        "recall@100",
        "hit_rate@100",
        "mrr@100",
        "map@100",
        "ndcg@100",
        "latency_ms"

    ]

    summary = (
        results_df
        .groupby("method")[metric_columns]
        .mean()
        .reset_index()
    )

    summary = summary.rename(
        columns={
            "latency_ms": "average_latency_ms"
        }
    )

    return summary


def save_results(
    all_results,
    summary
):

    per_query_path = (
        OUTPUT_DIR / "retrieval_per_query_results.csv"
    )

    summary_path = (
        OUTPUT_DIR / "retrieval_summary.csv"
    )

    all_results.to_csv(
        per_query_path,
        index=False
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    print("\nSaved evaluation results:")

    print(per_query_path)
    print(summary_path)


def main():

    print("=" * 60)
    print("CRANFIELD RETRIEVAL EVALUATION")
    print("=" * 60)

    print(f"Top K: {TOP_K}")
    print(f"Candidate K: {CANDIDATE_K}")
    print(f"RRF K: {RRF_K}")

    # Load evaluation data.

    queries_df = load_queries()

    qrels_df = load_qrels()

    # Evaluate only queries that have relevance judgments.

    judged_queries = set(qrels_df["qid"])

    queries_df = queries_df[
        queries_df["qid"].isin(judged_queries)
    ].reset_index(drop=True)

    if queries_df.empty:
        raise ValueError(
            "No queries match the query IDs in qrels."
        )

    print(
        f"\nQueries used for evaluation: {len(queries_df)}"
    )

    # Initialize all retrievers.

    (
        bm25_retriever,
        dense_retriever,
        hybrid_retriever
    ) = initialize_retrievers()

    # Evaluate BM25.

    bm25_results = evaluate_retriever(
        bm25_retriever,
        queries_df,
        qrels_df,
        "BM25"
    )

    # Evaluate dense retrieval.

    dense_results = evaluate_retriever(
        dense_retriever,
        queries_df,
        qrels_df,
        "Dense"
    )

    # Evaluate hybrid retrieval.

    hybrid_results = evaluate_retriever(
        hybrid_retriever,
        queries_df,
        qrels_df,
        "Hybrid"
    )

    # Combine all per-query results.

    all_results = pd.concat(
        [
            bm25_results,
            dense_results,
            hybrid_results
        ],
        ignore_index=True
    )

    # Calculate aggregate metrics.

    summary = summarize_results(
        all_results
    )

    # Display results.

    print("\n" + "=" * 60)
    print("RETRIEVAL EVALUATION SUMMARY")
    print("=" * 60)

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # Save results.

    save_results(
        all_results,
        summary
    )

    print("\nRetrieval evaluation completed successfully.")


if __name__ == "__main__":

    main()

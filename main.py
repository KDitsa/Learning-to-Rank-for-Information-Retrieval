
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from preprocessing import preprocess_text
from feature_extraction import FeatureExtractor

from retrieval.bm25_retriever import BM25Retriever
from retrieval.dense_retriever import DenseRetriever
from retrieval.hybrid_retriever import HybridRetriever


ROOT = Path(__file__).resolve().parent

PROCESSED_DIR = ROOT / "data" / "preprocessed"
PROCESSED_CSV = PROCESSED_DIR / "documents_processed.csv"
ORIGINAL_CSV = ROOT / "data" / "unprocessed" / "documents.csv"

MODEL_DIR = ROOT / "model" / "lambdamart"
MODEL_PATH = MODEL_DIR / "lambdamart_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

OUTPUT_PATH = ROOT / "hybrid_lambdamart_query_results.txt"

DEFAULT_TOP_K = 10
CANDIDATE_K = 100
RRF_K = 60

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 32


def normalize_id(value):
    if pd.isna(value):
        raise ValueError("Missing document ID.")

    if isinstance(value, (float, np.floating)) and value.is_integer():
        return str(int(value))

    return str(value).strip()


def load_model():
    print("Loading trained LambdaMART model...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Model metadata not found: {METADATA_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    with METADATA_PATH.open("r", encoding="utf-8") as source:
        metadata = json.load(source)

    feature_columns = metadata.get("feature_columns")

    if not feature_columns:
        raise ValueError(
            "Feature columns not found in model metadata."
        )

    expected_features = getattr(model, "n_features_in_", None)

    if (
        expected_features is not None
        and expected_features != len(feature_columns)
    ):
        raise ValueError(
            f"Model expects {expected_features} features, "
            f"but metadata contains {len(feature_columns)}."
        )

    print("LambdaMART model loaded successfully.")
    print("Number of features:", len(feature_columns))

    return model, feature_columns


def load_documents():
    print("\nLoading document collection...")

    if not PROCESSED_CSV.exists():
        raise FileNotFoundError(
            f"Processed documents not found: {PROCESSED_CSV}"
        )

    extractor = FeatureExtractor.from_processed(PROCESSED_DIR)

    print("Documents loaded:", extractor.num_documents)

    return extractor


def initialize_hybrid():
    print("\nInitialising BM25 retriever...")

    if not PROCESSED_CSV.exists():
        raise FileNotFoundError(PROCESSED_CSV)

    bm25 = BM25Retriever.from_csv(PROCESSED_CSV)

    print("\nInitialising dense retriever...")

    if not ORIGINAL_CSV.exists():
        raise FileNotFoundError(ORIGINAL_CSV)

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

    print("\nHybrid retriever initialised successfully.")

    return hybrid


def process_query(query):
    if not query or not query.strip():
        return []

    return preprocess_text(query)


def rank_documents(
    query,
    query_tokens,
    model,
    extractor,
    feature_columns,
    hybrid
):
    if not query_tokens:
        return pd.DataFrame(
            columns=["rank", "document_id", "score"]
        )

    # Step 1: Retrieve candidate documents using hybrid retrieval.

    print("\nRetrieving hybrid candidates...")

    candidates = hybrid.retrieve(
        query,
        top_k=CANDIDATE_K,
        candidate_k=CANDIDATE_K
    )

    if not candidates:
        print("No candidates retrieved.")

        return pd.DataFrame(
            columns=["rank", "document_id", "score"]
        )

    # Map normalised document IDs to the original IDs used by the feature extractor.

    document_id_map = {
        normalize_id(doc_id): doc_id
        for doc_id in extractor.document_ids
    }

    # Step 2: Extract LambdaMART features for candidates only.

    feature_rows = []
    document_ids = []

    for candidate in candidates:

        candidate_id = normalize_id(
            candidate["document_id"]
        )

        if candidate_id not in document_id_map:
            continue

        doc_id = document_id_map[candidate_id]

        features = extractor.extract(
            query_tokens,
            doc_id
        )

        feature_rows.append([
            features[name]
            for name in feature_columns
        ])

        document_ids.append(doc_id)

    if not feature_rows:
        print("No matching documents found in feature extractor.")

        return pd.DataFrame(
            columns=["rank", "document_id", "score"]
        )

    # Step 3: Build feature matrix in training feature order.

    X = pd.DataFrame(
        feature_rows,
        columns=feature_columns,
        dtype=np.float64
    )

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError(
            "Feature matrix contains NaN or infinite values."
        )

    # Step 4: Rerank candidates using LambdaMART.

    print(
        f"Reranking {len(document_ids)} candidate documents "
        "using LambdaMART..."
    )

    scores = np.asarray(
        model.predict(X)
    ).reshape(-1)

    if len(scores) != len(document_ids):
        raise ValueError(
            "Prediction count does not match document count."
        )

    if not np.isfinite(scores).all():
        raise ValueError(
            "LambdaMART produced non-finite scores."
        )

    results = pd.DataFrame({
        "document_id": document_ids,
        "score": scores
    })

    results = results.sort_values(
        by=["score", "document_id"],
        ascending=[False, True],
        kind="stable"
    ).reset_index(drop=True)

    results.insert(
        0,
        "rank",
        np.arange(1, len(results) + 1)
    )

    return results


def save_results(results, output_path):
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open("w", encoding="utf-8") as output:
        for doc_id in results["document_id"]:
            output.write(f"{int(doc_id)}\n")

    print("\nResults saved to:", output_path)


def display_results(results, query, query_tokens):
    print("\n" + "=" * 75)
    print("HYBRID RETRIEVAL + LAMBDAMART SEARCH RESULTS")
    print("=" * 75)

    print("\nOriginal query:", query)
    print("Processed query:", ", ".join(query_tokens))

    if results.empty:
        print("\nNo results found.")
        return

    print("\nRanked documents:\n")

    print(
        results.to_string(index=False)
    )


def search_single_query(
    query,
    model,
    extractor,
    feature_columns,
    hybrid,
    top_k,
    output_path
):
    query_tokens = process_query(query)

    if not query_tokens:
        print(
            "\nNo searchable terms remain after preprocessing."
        )
        return

    results = rank_documents(
        query,
        query_tokens,
        model,
        extractor,
        feature_columns,
        hybrid
    )

    results = results.head(top_k)

    display_results(
        results,
        query,
        query_tokens
    )

    save_results(
        results,
        output_path
    )


def search_query_file(
    query_file,
    model,
    extractor,
    feature_columns,
    hybrid,
    top_k,
    output_path
):
    query_file = Path(query_file)

    if not query_file.exists():
        raise FileNotFoundError(
            f"Query file not found: {query_file}"
        )

    with query_file.open("r", encoding="utf-8") as source:
        queries = [
            line.strip()
            for line in source
            if line.strip()
        ]

    if not queries:
        raise ValueError(
            "Query file contains no queries."
        )

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as output:

        for query_number, query in enumerate(
            queries,
            start=1
        ):
            print(
                f"\nProcessing query "
                f"{query_number}/{len(queries)}"
            )

            query_tokens = process_query(query)

            output.write(
                f"Query {query_number}: {query}\n"
            )

            if not query_tokens:
                print("Skipping: no searchable terms.")

                output.write(
                    "No searchable terms.\n\n"
                )

                continue

            results = rank_documents(
                query,
                query_tokens,
                model,
                extractor,
                feature_columns,
                hybrid
            )

            results = results.head(top_k)

            for doc_id in results["document_id"]:
                output.write(f"{int(doc_id)}\n")

            output.write("\n")

            print(
                f"Completed query {query_number}."
            )

    print("\nBatch results saved to:", output_path)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Cranfield Information Retrieval using "
            "Hybrid Retrieval and LambdaMART"
        )
    )

    group = parser.add_mutually_exclusive_group()

    group.add_argument(
        "--query",
        type=str,
        help="Free-text search query"
    )

    group.add_argument(
        "--query-file",
        type=Path,
        help="File containing one query per line"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Number of final documents to retrieve"
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_PATH,
        help="Output file for ranked document IDs"
    )

    args = parser.parse_args()

    if args.top_k <= 0:
        parser.error("--top-k must be positive.")

    # Load trained LambdaMART model.

    model, feature_columns = load_model()

    # Load documents and feature extractor.

    extractor = load_documents()

    # Initialise BM25, Dense and Hybrid retrieval.

    hybrid = initialize_hybrid()

    print("\nSearch system initialized successfully.")

    if args.query_file is None:

        query = args.query

        if query is None:

            print("\nEnter a free-text query.")
            print("Type 'exit' or 'quit' to close.")

            while True:
                try:
                    query = input("\nQuery> ").strip()

                except (EOFError, KeyboardInterrupt):
                    print("\nExiting search system.")
                    break

                if query.lower() in {"exit", "quit", "q"}:
                    print("\nExiting search system.")
                    break

                if not query:
                    continue

                try:
                    search_single_query(
                        query,
                        model,
                        extractor,
                        feature_columns,
                        hybrid,
                        args.top_k,
                        args.output
                    )

                except Exception as error:
                    print(f"\nSearch error: {error}")

        else:

            if not query.strip():
                parser.error("Query cannot be empty.")

            search_single_query(
                query,
                model,
                extractor,
                feature_columns,
                hybrid,
                args.top_k,
                args.output
            )

    else:

        try:
            search_query_file(
                args.query_file,
                model,
                extractor,
                feature_columns,
                hybrid,
                args.top_k,
                args.output
            )

        except (ValueError, FileNotFoundError) as error:
            parser.error(str(error))


if __name__ == "__main__":
    main()
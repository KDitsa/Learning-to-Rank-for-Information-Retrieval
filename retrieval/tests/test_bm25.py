from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest

from retrieval.bm25_retriever import BM25Retriever


ROOT = Path(__file__).resolve().parents[2]

DOCUMENTS_PATH = (
    ROOT
    / "data"
    / "preprocessed"
    / "documents_processed.csv"
)


@pytest.fixture
def sample_documents():
    """
    Small sample collection for testing BM25 independently
    of the full Cranfield dataset.
    """

    return pd.DataFrame({
        "doc_id": [1, 2, 3],

        "title_stemmed_tokens": [
            json.dumps(["inform", "retriev"]),
            json.dumps(["machin", "learn"]),
            json.dumps(["inform", "search"]),
        ],

        "author_stemmed_tokens": [
            json.dumps(["author1"]),
            json.dumps(["author2"]),
            json.dumps(["author3"]),
        ],

        "bibliography_stemmed_tokens": [
            json.dumps(["research"]),
            json.dumps(["model"]),
            json.dumps(["document"]),
        ],

        "body_stemmed_tokens": [
            json.dumps(["retriev", "document", "search"]),
            json.dumps(["learn", "algorithm", "model"]),
            json.dumps(["inform", "document", "retriev"]),
        ],
    })


def test_bm25_index_creation(sample_documents):

    retriever = BM25Retriever(sample_documents)

    assert len(retriever.document_ids) == 3
    assert len(retriever.tokenized_corpus) == 3
    assert retriever.bm25 is not None


def test_bm25_retrieves_documents(sample_documents):

    retriever = BM25Retriever(sample_documents)

    results = retriever.retrieve(
        query="information retrieval",
        top_k=2,
    )

    assert len(results) == 2

    assert all(
        "document_id" in result
        for result in results
    )

    assert all(
        "score" in result
        for result in results
    )


def test_bm25_returns_ranked_results(sample_documents):

    retriever = BM25Retriever(sample_documents)

    results = retriever.retrieve(
        query="information retrieval",
        top_k=3,
    )

    assert [result["rank"] for result in results] == [1, 2, 3]

    scores = [result["score"] for result in results]

    assert all(np.isfinite(score) for score in scores)

    assert scores == sorted(scores, reverse=True)


def test_bm25_handles_empty_query(sample_documents):

    retriever = BM25Retriever(sample_documents)

    results = retriever.retrieve(
        query="",
        top_k=10,
    )

    assert results == []


def test_bm25_rejects_invalid_top_k(sample_documents):

    retriever = BM25Retriever(sample_documents)

    with pytest.raises(ValueError):
        retriever.retrieve(
            query="information retrieval",
            top_k=0,
        )


def test_bm25_with_full_cranfield_dataset():

    if not DOCUMENTS_PATH.exists():
        pytest.skip("Processed Cranfield documents not found.")

    retriever = BM25Retriever.from_csv(DOCUMENTS_PATH)

    results = retriever.retrieve(
        query="information retrieval models",
        top_k=10,
    )

    assert len(retriever.document_ids) == 1400
    assert len(results) == 10

    assert all(
        result["document_id"] in retriever.document_ids
        for result in results
    )

    print("\nFull Cranfield BM25 results:")

    for result in results:
        print(
            f"Rank: {result['rank']} | "
            f"Document: {result['document_id']} | "
            f"Score: {result['score']:.4f}"
        )

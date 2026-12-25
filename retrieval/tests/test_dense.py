from pathlib import Path

import pytest

from retrieval.dense_retriever import DenseRetriever


# Path to the complete Cranfield document collection.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DOCUMENTS_CSV = PROJECT_ROOT / "data" / "unprocessed" / "documents.csv"


@pytest.fixture(scope="module")
def dense_retriever():

    if not DOCUMENTS_CSV.exists():
        pytest.fail(
            f"Cranfield documents CSV not found: {DOCUMENTS_CSV}"
        )

    return DenseRetriever.from_csv(
        csv_path=DOCUMENTS_CSV,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        batch_size=32,
    )

def test_empty_text_documents_are_skipped(tmp_path):

    import pandas as pd

    csv_path = tmp_path / "documents.csv"

    dataframe = pd.DataFrame([
        {
            "doc_id": 1,
            "title": "Aerodynamic study",
            "author": "",
            "bibliography": "",
            "body": "Study of wings",
        },
        {
            "doc_id": 2,
            "title": "",
            "author": "",
            "bibliography": "",
            "body": "",
        },
        {
            "doc_id": 3,
            "title": "Aircraft design",
            "author": "",
            "bibliography": "",
            "body": "Aircraft performance",
        },
    ])

    dataframe.to_csv(csv_path, index=False)

    retriever = DenseRetriever.from_csv(csv_path)

    assert retriever.index.ntotal == 2

    assert set(retriever.document_ids) == {1, 3}


def test_dense_index_creation(dense_retriever):

    assert dense_retriever.index.ntotal == len(
        dense_retriever.document_ids
    )

    assert dense_retriever.index.ntotal > 0

    assert len(set(map(str, dense_retriever.document_ids))) == (
        len(dense_retriever.document_ids)
    )


def test_dense_embedding_dimension(dense_retriever):

    # all-MiniLM-L6-v2 produces 384-dimensional embeddings.
    assert dense_retriever.embedding_dimension == 384


def test_dense_retrieves_documents(dense_retriever):

    results = dense_retriever.retrieve(
        "How can aerodynamic characteristics of aircraft wings be studied?",
        top_k=10,
    )

    assert len(results) == 10

    assert all("document_id" in result for result in results)

    assert all("score" in result for result in results)

    assert all("rank" in result for result in results)


def test_dense_results_are_ranked(dense_retriever):

    results = dense_retriever.retrieve(
        "information retrieval and search techniques",
        top_k=10,
    )

    scores = [result["score"] for result in results]

    assert len(results) == 10

    assert scores == sorted(scores, reverse=True)


def test_dense_empty_query(dense_retriever):

    assert dense_retriever.retrieve("", top_k=10) == []


def test_dense_whitespace_query(dense_retriever):

    assert dense_retriever.retrieve("   ", top_k=10) == []


def test_dense_invalid_top_k(dense_retriever):

    with pytest.raises(ValueError):
        dense_retriever.retrieve(
            "aerodynamic characteristics",
            top_k=0,
        )


def test_dense_top_k_larger_than_collection(dense_retriever):

    results = dense_retriever.retrieve(
        "document retrieval",
        top_k=2000,
    )

    assert len(results) == dense_retriever.index.ntotal


def test_dense_invalid_query_type(dense_retriever):

    with pytest.raises(TypeError):
        dense_retriever.retrieve(
            ["aerodynamic characteristics"],
            top_k=10,
        )


def test_dense_scores_are_valid(dense_retriever):

    results = dense_retriever.retrieve(
        "aerodynamic characteristics",
        top_k=10,
    )

    for result in results:

        assert isinstance(result["score"], float)

        assert -1.0 <= result["score"] <= 1.0


def test_dense_document_ids_are_valid(dense_retriever):

    results = dense_retriever.retrieve(
        "aircraft wing design",
        top_k=10,
    )

    known_ids = set(map(str, dense_retriever.document_ids))

    for result in results:
        assert str(result["document_id"]) in known_ids

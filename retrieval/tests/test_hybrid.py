
from pathlib import Path

import pytest

from retrieval.hybrid_retriever import HybridRetriever
from retrieval.bm25_retriever import BM25Retriever
from retrieval.dense_retriever import DenseRetriever

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_CSV = (
    PROJECT_ROOT
    / "data"
    / "preprocessed"
    / "documents_processed.csv"
)

ORIGINAL_CSV = (
    PROJECT_ROOT
    / "data"
    / "unprocessed"
    / "documents.csv"
)


class FakeBM25Retriever:

    def retrieve(self, query, top_k=100):

        results = [
            {"rank": 1, "document_id": 1, "score": 8.5},
            {"rank": 2, "document_id": 2, "score": 7.2},
            {"rank": 3, "document_id": 3, "score": 6.1},
        ]

        return results[:top_k]


class FakeDenseRetriever:

    def retrieve(self, query, top_k=100):

        results = [
            {"rank": 1, "document_id": 2, "score": 0.91},
            {"rank": 2, "document_id": 4, "score": 0.85},
            {"rank": 3, "document_id": 1, "score": 0.80},
        ]

        return results[:top_k]


@pytest.fixture
def hybrid_retriever():

    return HybridRetriever(
        bm25_retriever=FakeBM25Retriever(),
        dense_retriever=FakeDenseRetriever(),
    )


@pytest.fixture(scope="module")
def real_hybrid_retriever():

    if not PROCESSED_CSV.exists():
        pytest.fail(
            f"Processed documents CSV not found: {PROCESSED_CSV}"
        )

    if not ORIGINAL_CSV.exists():
        pytest.fail(
            f"Original documents CSV not found: {ORIGINAL_CSV}"
        )

    bm25_retriever = BM25Retriever.from_csv(
        PROCESSED_CSV
    )

    dense_retriever = DenseRetriever.from_csv(
        csv_path=ORIGINAL_CSV,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        batch_size=32,
    )

    return HybridRetriever(
        bm25_retriever=bm25_retriever,
        dense_retriever=dense_retriever,
        rrf_k=60,
    )


def test_hybrid_retrieval_returns_results(hybrid_retriever):

    results = hybrid_retriever.retrieve(
        "information retrieval",
        top_k=3,
    )

    assert len(results) == 3


def test_hybrid_result_structure(hybrid_retriever):

    results = hybrid_retriever.retrieve(
        "information retrieval",
        top_k=3,
    )

    expected_keys = {
        "rank",
        "document_id",
        "score",
        "bm25_rank",
        "dense_rank",
        "bm25_score",
        "dense_score",
    }

    assert set(results[0].keys()) == expected_keys


def test_rrf_combines_both_rankings(hybrid_retriever):

    results = hybrid_retriever.retrieve(
        "information retrieval",
        top_k=4,
    )

    # Document 2 ranks first in dense and second in BM25.
    assert results[0]["document_id"] == 2

    assert results[0]["bm25_rank"] == 2
    assert results[0]["dense_rank"] == 1


def test_rrf_score_calculation(hybrid_retriever):

    results = hybrid_retriever.retrieve(
        "information retrieval",
        top_k=4,
    )

    document_2 = next(
        result for result in results
        if result["document_id"] == 2
    )

    expected_score = (
        1 / (60 + 2)
        + 1 / (60 + 1)
    )

    assert document_2["score"] == pytest.approx(
        expected_score
    )


def test_hybrid_results_are_ranked(hybrid_retriever):

    results = hybrid_retriever.retrieve(
        "information retrieval",
        top_k=4,
    )

    scores = [
        result["score"]
        for result in results
    ]

    assert scores == sorted(scores, reverse=True)


def test_hybrid_empty_query(hybrid_retriever):

    results = hybrid_retriever.retrieve(
        "",
        top_k=10,
    )

    assert results == []


def test_hybrid_invalid_top_k(hybrid_retriever):

    with pytest.raises(ValueError):

        hybrid_retriever.retrieve(
            "information retrieval",
            top_k=0,
        )


def test_hybrid_invalid_candidate_k(hybrid_retriever):

    with pytest.raises(ValueError):

        hybrid_retriever.retrieve(
            "information retrieval",
            candidate_k=0,
        )


def test_hybrid_invalid_query_type(hybrid_retriever):

    with pytest.raises(TypeError):

        hybrid_retriever.retrieve(
            ["information retrieval"],
            top_k=10,
        )


def test_hybrid_document_union(hybrid_retriever):

    results = hybrid_retriever.retrieve(
        "information retrieval",
        top_k=10,
    )

    document_ids = {
        result["document_id"]
        for result in results
    }

    # BM25: 1, 2, 3
    # Dense: 2, 4, 1
    # Combined unique documents: 1, 2, 3, 4

    assert document_ids == {1, 2, 3, 4}


def test_hybrid_single_retriever_contribution(hybrid_retriever):

    results = hybrid_retriever.retrieve(
        "information retrieval",
        top_k=10,
    )

    document_3 = next(
        result for result in results
        if result["document_id"] == 3
    )

    assert document_3["bm25_rank"] == 3
    assert document_3["dense_rank"] is None
    assert document_3["dense_score"] is None


# INTEGRATION TESTS: REAL CRANFIELD DATASET

def test_real_hybrid_index_creation(real_hybrid_retriever):

    # Check that both retrievers have loaded their indexes.

    assert real_hybrid_retriever.bm25_retriever.bm25 is not None

    assert (
        real_hybrid_retriever.dense_retriever.index.ntotal > 0
    )


def test_real_hybrid_retrieval(real_hybrid_retriever):

    results = real_hybrid_retriever.retrieve(
        "What methods are used to study aerodynamic characteristics?",
        top_k=10,
        candidate_k=100,
    )

    assert len(results) == 10

    assert all(
        "document_id" in result
        for result in results
    )

    assert all(
        "score" in result
        for result in results
    )


def test_real_hybrid_results_are_ranked(real_hybrid_retriever):

    results = real_hybrid_retriever.retrieve(
        "aircraft wing aerodynamic performance",
        top_k=10,
        candidate_k=100,
    )

    scores = [
        result["score"]
        for result in results
    ]

    assert scores == sorted(scores, reverse=True)


def test_real_hybrid_document_ids_are_valid(real_hybrid_retriever):

    results = real_hybrid_retriever.retrieve(
        "aerodynamic characteristics of wings",
        top_k=10,
        candidate_k=100,
    )

    bm25_ids = {
        str(doc_id)
        for doc_id in real_hybrid_retriever.bm25_retriever.document_ids
    }

    dense_ids = {
        str(doc_id)
        for doc_id in real_hybrid_retriever.dense_retriever.document_ids
    }

    # Hybrid retrieval can return documents from either retriever.
    # Therefore, use the union rather than the intersection.

    valid_ids = bm25_ids.union(dense_ids)

    for result in results:

        assert str(result["document_id"]) in valid_ids


def test_real_hybrid_candidate_limit(real_hybrid_retriever):

    results = real_hybrid_retriever.retrieve(
        "aircraft aerodynamic design",
        top_k=5,
        candidate_k=100,
    )

    assert len(results) <= 5

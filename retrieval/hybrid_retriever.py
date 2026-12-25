from __future__ import annotations

from typing import Any


class HybridRetriever:
    """
    Hybrid retrieval combining BM25 and MiniLM dense retrieval
    using Reciprocal Rank Fusion (RRF).
    """

    def __init__(
        self,
        bm25_retriever: Any,
        dense_retriever: Any,
        rrf_k: int = 60,
    ):

        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive.")

        self.bm25_retriever = bm25_retriever
        self.dense_retriever = dense_retriever
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        top_k: int = 100,
        candidate_k: int = 100,
    ) -> list[dict[str, Any]]:
        """
        Retrieve candidates from BM25 and dense retrieval, then combine their rankings using RRF.

        top_k: Number of final hybrid results.
        candidate_k: Number of results requested from each retriever.
        """

        if not isinstance(query, str):
            raise TypeError("Query must be a string.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if candidate_k <= 0:
            raise ValueError("candidate_k must be positive.")

        query = query.strip()

        if not query:
            return []

        # Retrieve candidates independently.
        bm25_results = self.bm25_retriever.retrieve(
            query,
            top_k=candidate_k,
        )

        dense_results = self.dense_retriever.retrieve(
            query,
            top_k=candidate_k,
        )

        # Store combined information for each document.
        fused_results = {}

        # Process BM25 rankings.
        for rank, result in enumerate(bm25_results, start=1):

            doc_id = result["document_id"]
            key = str(doc_id)

            if key not in fused_results:
                fused_results[key] = {
                    "document_id": doc_id,
                    "rrf_score": 0.0,
                    "bm25_rank": None,
                    "dense_rank": None,
                    "bm25_score": None,
                    "dense_score": None,
                }

            fused_results[key]["bm25_rank"] = rank
            fused_results[key]["bm25_score"] = result.get("score")

            fused_results[key]["rrf_score"] += (
                1.0 / (self.rrf_k + rank)
            )

        # Process dense retrieval rankings.
        for rank, result in enumerate(dense_results, start=1):

            doc_id = result["document_id"]
            key = str(doc_id)

            if key not in fused_results:
                fused_results[key] = {
                    "document_id": doc_id,
                    "rrf_score": 0.0,
                    "bm25_rank": None,
                    "dense_rank": None,
                    "bm25_score": None,
                    "dense_score": None,
                }

            fused_results[key]["dense_rank"] = rank
            fused_results[key]["dense_score"] = result.get("score")

            fused_results[key]["rrf_score"] += (
                1.0 / (self.rrf_k + rank)
            )

        # Sort by descending RRF score.
        sorted_results = sorted(
            fused_results.values(),
            key=lambda result: (
                -result["rrf_score"],
                str(result["document_id"]),
            ),
        )

        # Return the requested number of final results.
        final_results = []

        for rank, result in enumerate(
            sorted_results[:top_k],
            start=1,
        ):

            final_results.append({
                "rank": rank,
                "document_id": result["document_id"],
                "score": result["rrf_score"],
                "bm25_rank": result["bm25_rank"],
                "dense_rank": result["dense_rank"],
                "bm25_score": result["bm25_score"],
                "dense_score": result["dense_score"],
            })

        return final_results

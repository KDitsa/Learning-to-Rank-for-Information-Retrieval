from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from rank_bm25 import BM25Okapi

from preprocessing import preprocess_text


class BM25Retriever:
    """
    BM25 keyword retrieval for the Cranfield collection.
    Combines title, author, bibliography and body into one document representation.
    """

    def __init__(
        self,
        documents: pd.DataFrame,
    ):
        required_columns = [
            "doc_id",
            "title_stemmed_tokens",
            "author_stemmed_tokens",
            "bibliography_stemmed_tokens",
            "body_stemmed_tokens",
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in documents.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing document columns: {missing_columns}"
            )

        self.documents = documents[required_columns].copy()

        self.documents = self.documents.dropna(
            subset=required_columns
        )

        if self.documents["doc_id"].duplicated().any():
            raise ValueError("Document IDs must be unique.")

        self.document_ids = self.documents["doc_id"].tolist()

        # Combine the preprocessed fields for each document.
        self.tokenized_corpus = []

        token_columns = [
            "title_stemmed_tokens",
            "author_stemmed_tokens",
            "bibliography_stemmed_tokens",
            "body_stemmed_tokens",
        ]

        for _, row in self.documents.iterrows():

            document_tokens = []

            for column in token_columns:
                field_tokens = json.loads(row[column])

                if not isinstance(field_tokens, list):
                    raise ValueError(
                        f"Invalid token data in column: {column}"
                    )

                document_tokens.extend(
                    str(token) for token in field_tokens
                )

            self.tokenized_corpus.append(document_tokens)

        if not self.tokenized_corpus:
            raise ValueError("No documents available for indexing.")

        # Build BM25 index.
        self.bm25 = BM25Okapi(self.tokenized_corpus)

        print(
            f"BM25 index created successfully: "
            f"{len(self.document_ids)} documents."
        )

    @classmethod
    def from_csv(
        cls,
        csv_path: str | Path,
    ) -> BM25Retriever:

        csv_path = Path(csv_path)

        if not csv_path.exists():
            raise FileNotFoundError(
                f"Processed documents not found: {csv_path}"
            )

        documents = pd.read_csv(csv_path)

        return cls(documents)

    def retrieve(
        self,
        query: str | list[str],
        top_k: int = 100,
    ) -> list[dict[str, Any]]:
        """
        Retrieve the top-K documents using BM25.

        Args:
            query: Raw query string or preprocessed token list.
            top_k: Maximum number of documents to retrieve.

        Returns:
            Ranked document IDs and BM25 scores.
        """

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        # Reuse existing query preprocessing.
        if isinstance(query, str):
            query_tokens = preprocess_text(query)
        else:
            # Assume supplied tokens are already preprocessed.
            query_tokens = [
                str(token)
                for token in query
                if str(token).strip()
            ]

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: (
                -float(scores[index]),
                str(self.document_ids[index]),
            ),
        )

        results = []

        for rank, index in enumerate(
            ranked_indices[:top_k],
            start=1,
        ):
            results.append({
                "rank": rank,
                "document_id": self.document_ids[index],
                "score": float(scores[index]),
            })

        return results

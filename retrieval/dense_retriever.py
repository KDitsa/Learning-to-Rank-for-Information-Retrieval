from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import faiss
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer


DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class DenseRetriever:
    """
    Semantic document retrieval using Sentence Transformers and FAISS.

    Uses all-MiniLM-L6-v2 to generate dense document and query embeddings.
    Embeddings are normalized, so FAISS inner-product search is equivalent to cosine similarity.
    """

    def __init__(
        self,
        documents: Iterable[dict[str, Any]],
        model_name: str = DEFAULT_MODEL,
        batch_size: int = 32,
    ):

        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        self.model_name = model_name
        self.batch_size = batch_size

        self.documents = list(documents)

        if not self.documents:
            raise ValueError("No documents supplied.")

        self.document_ids = []
        self.document_texts = []

        for document in self.documents:

            if "doc_id" not in document:
                raise ValueError(
                    "Every document must have a doc_id."
                )

            if "text" not in document:
                raise ValueError(
                    "Every document must have text."
                )

            doc_id = document["doc_id"]

            if pd.isna(doc_id):
                raise ValueError(
                    "Document ID cannot be missing."
                )

            text = str(document["text"]).strip()

            if not text:
                raise ValueError(
                    f"Document {doc_id} has empty text."
                )

            self.document_ids.append(doc_id)
            self.document_texts.append(text)

        if len(set(map(str, self.document_ids))) != len(
            self.document_ids
        ):
            raise ValueError(
                "Document IDs must be unique."
            )

        # Load the selected embedding model.
        print(f"Loading embedding model: {model_name}")

        self.model = SentenceTransformer(model_name)

        # Generate document embeddings in batches.
        print("Encoding documents...")

        embeddings = self.model.encode(
            self.document_texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        if embeddings.ndim != 2:
            raise ValueError(
                "Invalid document embedding dimensions."
            )

        if embeddings.shape[0] != len(self.document_ids):
            raise ValueError(
                "Number of embeddings does not match "
                "number of documents."
            )

        if not np.isfinite(embeddings).all():
            raise ValueError(
                "Document embeddings contain invalid values."
            )

        self.embedding_dimension = embeddings.shape[1]

        # Build FAISS index for exact cosine-similarity search.
        self.index = faiss.IndexFlatIP(
            self.embedding_dimension
        )

        self.index.add(embeddings)

        print(
            f"Dense index created successfully: "
            f"{self.index.ntotal} documents."
        )

    @classmethod
    def from_csv(
        cls,
        csv_path: str | Path,
        id_column: str = "doc_id",
        text_columns: list[str] | None = None,
        model_name: str = DEFAULT_MODEL,
        batch_size: int = 32,
    ) -> "DenseRetriever":

        """
        Load original, unprocessed document text from CSV.

        Expected Cranfield columns:
        doc_id, title, author, bibliography, body
        """

        csv_path = Path(csv_path)

        if not csv_path.exists():
            raise FileNotFoundError(
                f"Document CSV not found: {csv_path}"
            )

        dataframe = pd.read_csv(csv_path)

        if dataframe.empty:
            raise ValueError(
                "Document CSV is empty."
            )

        if id_column not in dataframe.columns:
            raise ValueError(
                f"ID column '{id_column}' not found. "
                f"Available columns: {list(dataframe.columns)}"
            )

        if dataframe[id_column].isna().any():
            raise ValueError(
                "Document IDs cannot be missing."
            )

        if text_columns is None:
            text_columns = [
                "title",
                "author",
                "bibliography",
                "body",
            ]

        if not text_columns:
            raise ValueError(
                "At least one text column is required."
            )

        missing_columns = [
            column
            for column in text_columns
            if column not in dataframe.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing document text columns: {missing_columns}"
            )

        documents = []
        skipped_documents = 0

        for _, row in dataframe.iterrows():

            parts = []

            for column in text_columns:

                value = row[column]

                if pd.notna(value):

                    value = str(value).strip()

                    if value:
                        parts.append(value)

            document_text = " ".join(parts).strip()

            # Skip documents with no text in any field.
            if not document_text:
                skipped_documents += 1
                continue

            documents.append({
                "doc_id": row[id_column],
                "text": document_text,
            })

        if not documents:
            raise ValueError(
                "No documents with valid text found in the CSV."
            )

        print(f"Total documents in CSV: {len(dataframe)}")
        print(f"Documents skipped (empty text): {skipped_documents}")
        print(f"Documents retained: {len(documents)}")

        return cls(
            documents=documents,
            model_name=model_name,
            batch_size=batch_size,
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 100,
    ) -> list[dict[str, Any]]:

        """
        Retrieve top-k documents for a natural-language query.
        """

        if not isinstance(query, str):
            raise TypeError(
                "Query must be a string."
            )

        if top_k <= 0:
            raise ValueError(
                "top_k must be positive."
            )

        query = query.strip()

        if not query:
            return []

        # Generate query embedding using the same model.
        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32,
        )

        if (
            query_embedding.ndim != 2
            or query_embedding.shape[1] != self.embedding_dimension
            or not np.isfinite(query_embedding).all()
        ):
            raise ValueError(
                "Invalid query embedding."
            )

        number_to_retrieve = min(
            top_k,
            len(self.document_ids),
        )

        scores, indices = self.index.search(
            query_embedding,
            number_to_retrieve,
        )

        results = []

        for rank, (score, index) in enumerate(
            zip(scores[0], indices[0]),
            start=1,
        ):

            if index < 0:
                continue

            results.append({
                "rank": rank,
                "document_id": self.document_ids[int(index)],
                "score": float(score),
            })

        return results

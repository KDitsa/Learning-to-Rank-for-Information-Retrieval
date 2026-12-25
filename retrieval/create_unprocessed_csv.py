from pathlib import Path
import argparse
import csv
import re

TAG_TO_FIELD = {
    ".T": "title",
    ".A": "author",
    ".B": "bibliography",
    ".W": "body",
}

CSV_COLUMNS = [
    "doc_id",
    "title",
    "author",
    "bibliography",
    "body",
]

RELEVANCE_MAPPING = {
    -1: 0,
    1: 4,
    2: 3,
    3: 2,
    4: 1,
}


def clean_text(text: str) -> str:
    """Collapse whitespace while preserving original text."""

    return re.sub(r"\s+", " ", text).strip()


def normalize_id(value: str) -> str:
    """Remove leading zeros from numeric IDs."""

    value = value.strip()

    if value.isdigit():
        return str(int(value))

    return value


def parse_cranfield_file(
    file_path: str | Path
) -> list[dict]:

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Cranfield collection not found: {file_path}"
        )

    documents = []
    current_document = None
    current_field = None

    def save_current_document():

        if current_document is not None:

            for field in CSV_COLUMNS[1:]:

                current_document[field] = clean_text(
                    current_document[field]
                )

            documents.append(current_document.copy())

    with file_path.open(
        "r",
        encoding="utf-8",
        errors="replace",
    ) as file:

        for raw_line in file:

            line = raw_line.strip()

            if not line:
                continue

            # New document marker, e.g. .I 712
            if line.startswith(".I"):

                save_current_document()

                parts = line.split(maxsplit=1)

                if len(parts) != 2:
                    raise ValueError(
                        f"Invalid document ID marker: {line}"
                    )

                doc_id = normalize_id(parts[1])

                current_document = {
                    "doc_id": doc_id,
                    "title": "",
                    "author": "",
                    "bibliography": "",
                    "body": "",
                }

                current_field = None
                continue

            if current_document is None:
                continue

            # Recognize document field markers.
            if line in TAG_TO_FIELD:

                current_field = TAG_TO_FIELD[line]
                continue

            # Ignore other Cranfield tags, e.g. .X.
            if re.fullmatch(r"\.[A-Z]", line):

                current_field = None
                continue

            # Append multiline content.
            if current_field is not None:

                if current_document[current_field]:
                    current_document[current_field] += " "

                current_document[current_field] += line

    # Save the final document.
    save_current_document()

    if not documents:
        raise ValueError(
            "No documents were parsed. Check the input file format."
        )

    document_ids = [
        document["doc_id"]
        for document in documents
    ]

    if len(document_ids) != len(set(document_ids)):
        raise ValueError("Duplicate document IDs found.")

    return documents


def write_documents_csv(
    documents: list[dict],
    output_path: str | Path,
) -> None:

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=CSV_COLUMNS,
        )

        writer.writeheader()
        writer.writerows(documents)

    print("\nDocuments CSV created:")
    print(f"Path: {output_path}")
    print(f"Documents: {len(documents)}")


def parse_cranfield_queries(
    file_path: str | Path
) -> list[dict]:

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Cranfield query file not found: {file_path}"
        )

    queries = []

    current_qid = None
    current_field = None
    current_query = []

    def save_current_query():

        if current_qid is None:
            return

        if current_field != "query":
            return

        query_text = clean_text(
            " ".join(current_query)
        )

        if not query_text:
            raise ValueError(
                f"Query {current_qid} has empty text."
            )

        queries.append({
            "qid": current_qid,
            "query": query_text,
        })

    with file_path.open(
        "r",
        encoding="utf-8",
        errors="replace",
    ) as file:

        for raw_line in file:

            line = raw_line.strip()

            if not line:
                continue

            # Query ID marker, e.g. .I 001
            if line.startswith(".I"):

                save_current_query()

                parts = line.split(maxsplit=1)

                if len(parts) != 2:
                    raise ValueError(
                        f"Invalid query ID marker: {line}"
                    )

                current_qid = str(len(queries) + 1)

                current_field = None
                current_query = []

                continue

            if current_qid is None:
                continue

            # .W identifies the query text.
            if line == ".W":

                current_field = "query"
                continue

            # Ignore other Cranfield markers.
            if re.fullmatch(r"\.[A-Z]", line):

                current_field = None
                continue

            # Collect multiline query text.
            if current_field == "query":

                current_query.append(line)

    # Save the final query.
    save_current_query()

    if not queries:
        raise ValueError(
            "No queries were parsed. Check the cran.qry format."
        )

    query_ids = [
        query["qid"]
        for query in queries
    ]

    if len(query_ids) != len(set(query_ids)):
        raise ValueError("Duplicate query IDs found.")

    return queries


def write_queries_csv(
    queries: list[dict],
    output_path: str | Path,
) -> None:

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=["qid", "query"],
        )

        writer.writeheader()
        writer.writerows(queries)

    print("\nQueries CSV created:")
    print(f"Path: {output_path}")
    print(f"Queries: {len(queries)}")


def parse_cranfield_qrels(
    file_path: str | Path
) -> list[dict]:

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Cranfield qrels file not found: {file_path}"
        )

    qrels = []

    with file_path.open(
        "r",
        encoding="utf-8",
        errors="replace",
    ) as file:

        for line_number, raw_line in enumerate(
            file,
            start=1
        ):

            line = raw_line.strip()

            if not line:
                continue

            # Support whitespace-separated Cranfield qrels.
            parts = line.split()

            if len(parts) != 3:
                raise ValueError(
                    f"Invalid qrels line {line_number}: {line}"
                )

            qid, docid, relevance = parts

            qid = normalize_id(qid)
            docid = normalize_id(docid)

            original_relevance = int(relevance)

            if original_relevance not in RELEVANCE_MAPPING:
                raise ValueError(
                    f"Unexpected relevance value: {original_relevance}"
                )

            relevance = RELEVANCE_MAPPING[original_relevance]

            qrels.append({
                "qid": qid,
                "docid": docid,
                "relevance": relevance,
            })

    if not qrels:
        raise ValueError(
            "No relevance judgments were parsed."
        )

    pairs = [
        (row["qid"], row["docid"])
        for row in qrels
    ]

    if len(pairs) != len(set(pairs)):
        raise ValueError(
            "Duplicate query-document pairs found in qrels."
        )

    return qrels


def write_qrels_file(
    qrels: list[dict],
    output_path: str | Path,
) -> None:

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Write three whitespace-separated columns without a header.
    # This matches the evaluation script's qrels loader.

    with output_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        for row in qrels:

            file.write(
                f"{row['qid']} "
                f"{row['docid']} "
                f"{row['relevance']}\n"
            )

    print("\nQrels file created:")
    print(f"Path: {output_path}")
    print(f"Judgments: {len(qrels)}")


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Convert Cranfield documents, queries "
            "and relevance judgments into evaluation files."
        )
    )

    parser.add_argument(
        "--documents",
        default="data/raw/cran.all.1400",
        help="Original Cranfield document collection.",
    )

    parser.add_argument(
        "--queries",
        default="data/raw/cran.qry",
        help="Original Cranfield query file.",
    )

    parser.add_argument(
        "--qrels",
        default="data/raw/cranqrel",
        help="Original Cranfield relevance judgment file.",
    )

    parser.add_argument(
        "--document-output",
        default="data/unprocessed/documents.csv",
        help="Output path for documents CSV.",
    )

    parser.add_argument(
        "--query-output",
        default="data/unprocessed/queries.csv",
        help="Output path for queries CSV.",
    )

    parser.add_argument(
        "--qrels-output",
        default="data/unprocessed/qrels.txt",
        help="Output path for qrels.",
    )

    args = parser.parse_args()

    # Parse documents.
    documents = parse_cranfield_file(
        args.documents
    )

    # Parse queries.
    queries = parse_cranfield_queries(
        args.queries
    )

    # Parse relevance judgments.
    qrels = parse_cranfield_qrels(
        args.qrels
    )

    # Write all three outputs.
    write_documents_csv(
        documents,
        args.document_output
    )

    write_queries_csv(
        queries,
        args.query_output
    )

    write_qrels_file(
        qrels,
        args.qrels_output
    )

    print("\n" + "=" * 50)
    print("CRANFIELD DATA CONVERSION COMPLETED")
    print("=" * 50)

    print(f"Documents: {len(documents)}")
    print(f"Queries: {len(queries)}")
    print(f"Relevance judgments: {len(qrels)}")


if __name__ == "__main__":
    main()

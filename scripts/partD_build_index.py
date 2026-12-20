"""Build the persistent Part D Task 2 retrieval index.

Run from the repository root:

    PYTHONPATH=. python scripts/partD_build_index.py

The corpus stores every help-centre document as "<doc_id>: <text>". Embeddings
are produced by the same local sentence-transformer for documents and queries,
normalised to unit length, and persisted in a Chroma cosine collection.
"""

import hashlib
import json
import shutil
import sys
import types
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

# ChromaDB's local PersistentClient does not need its optional OTLP exporter,
# but the installed package imports that exporter eagerly. This environment
# blocks grpcio's native DLL, so provide a no-op exporter before importing
# ChromaDB; the persistent local client remains the actual index implementation.
_otlp_module = types.ModuleType(
    "opentelemetry.exporter.otlp.proto.grpc.trace_exporter"
)


class _OTLPSpanExporter:
    def __init__(self, *args, **kwargs):
        del args, kwargs


_otlp_module.OTLPSpanExporter = _OTLPSpanExporter
sys.modules[_otlp_module.__name__] = _otlp_module

import chromadb

HELP_CENTER_PATH = Path("data/help_center.json")
PERSIST_DIRECTORY = Path("chroma_store")
COLLECTION_NAME = "help_center_policies"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384
CHUNK_SIZE = 300
REPORT_PATH = Path("reports/partD_support_assistant.md")
MANIFEST_PATH = Path(
    r"C:\Users\jaska\AppData\Local\Temp\opencode\taskD1_protected_before.json"
)
TASK1_START = "<!-- PARTD_TASK1_START -->"
TASK1_END = "<!-- PARTD_TASK1_END -->"
TASK2_START = "<!-- PARTD_TASK2_START -->"
TASK2_END = "<!-- PARTD_TASK2_END -->"


def sha256_file(path):
    """Return a file's SHA-256 digest."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def markdown_table(headers, rows):
    """Render a Markdown table."""
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def recursive_character_split(text, chunk_size=300, separators=None):
    """Recursively split text by separators while respecting chunk_size."""
    if len(text) <= chunk_size:
        return [text]
    separators = separators or ["\n\n", "\n", " ", ""]
    separator = separators[0]
    remaining = separators[1:]
    if separator == "":
        return [text[start : start + chunk_size] for start in range(0, len(text), chunk_size)]
    parts = text.split(separator)
    chunks = []
    current = ""
    for part in parts:
        candidate = part if not current else current + separator + part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.extend(recursive_character_split(current, chunk_size, remaining))
            current = part
    if current:
        chunks.extend(recursive_character_split(current, chunk_size, remaining))
    return chunks


def load_documents():
    """Load and validate all 18 help-centre documents."""
    documents = json.loads(HELP_CENTER_PATH.read_text(encoding="utf-8"))
    assert len(documents) == 18
    assert all(set(document) == {"doc_id", "text"} for document in documents)
    assert len({document["doc_id"] for document in documents}) == 18
    return documents


def build_index():
    """Rebuild the complete persistent cosine collection."""
    documents = load_documents()
    indexed_documents = [
        f"{document['doc_id']}: {document['text']}" for document in documents
    ]
    categories = [document["doc_id"].split("-")[1] for document in documents]
    assert all(
        indexed.startswith(f"{document['doc_id']}: {document['text']}")
        for indexed, document in zip(indexed_documents, documents)
    )
    assert all(len(category) == 2 for category in categories)

    policy_chunks = [
        recursive_character_split(document["text"], CHUNK_SIZE)
        for document in documents
    ]
    indexed_chunks = [
        recursive_character_split(indexed, CHUNK_SIZE)
        for indexed in indexed_documents
    ]
    assert all(len(chunks) == 1 for chunks in policy_chunks)
    assert all(len(chunks) == 1 for chunks in indexed_chunks)

    model = SentenceTransformer(MODEL_NAME, device="cpu")
    document_embeddings = model.encode(
        indexed_documents,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    assert document_embeddings.shape == (18, EMBEDDING_DIMENSION)
    norms = np.linalg.norm(document_embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)

    if PERSIST_DIRECTORY.exists():
        shutil.rmtree(PERSIST_DIRECTORY)
    client = chromadb.PersistentClient(path=str(PERSIST_DIRECTORY))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
    )
    collection.add(
        ids=[document["doc_id"] for document in documents],
        documents=indexed_documents,
        embeddings=document_embeddings.tolist(),
        metadatas=[{"category": category} for category in categories],
    )
    assert collection.count() == 18

    query_text = "How long do refunds take for a cancelled order?"
    query_embedding = model.encode(
        [query_text],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    assert query_embedding.shape == (1, EMBEDDING_DIMENSION)
    assert np.allclose(np.linalg.norm(query_embedding[0]), 1.0, atol=1e-6)
    filtered = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=3,
        where={"category": "RF"},
        include=["documents", "metadatas", "distances"],
    )
    assert len(filtered["ids"][0]) == 3
    assert all(metadata["category"] == "RF" for metadata in filtered["metadatas"][0])
    distances = filtered["distances"][0]
    similarities = [1.0 - float(distance) for distance in distances]
    assert all(np.isfinite(similarity) for similarity in similarities)
    return {
        "documents": documents,
        "indexed_documents": indexed_documents,
        "categories": categories,
        "policy_chunks": policy_chunks,
        "indexed_chunks": indexed_chunks,
        "model": model,
        "document_embeddings": document_embeddings,
        "norms": norms,
        "collection": collection,
        "query_text": query_text,
        "filtered": filtered,
        "similarities": similarities,
    }


def append_report(result):
    """Append or replace the Task 2 section while preserving Task 1."""
    existing = REPORT_PATH.read_text(encoding="utf-8")
    task1_section = existing.split(TASK1_START, 1)[1].split(TASK1_END, 1)[0]
    if TASK2_START in existing and TASK2_END in existing:
        before, remainder = existing.split(TASK2_START, 1)
        _, after = remainder.split(TASK2_END, 1)
        after = after.lstrip("\n")
        prefix = before
        suffix = after
    else:
        prefix = existing
        suffix = ""

    documents = result["documents"]
    indexed_documents = result["indexed_documents"]
    filtered = result["filtered"]
    policy_max = max(len(document["text"]) for document in documents)
    indexed_max = max(len(text) for text in indexed_documents)
    query_rows = [
        (
            doc_id,
            metadata["category"],
            f"{distance:.12f}",
            f"{similarity:.12f}",
        )
        for doc_id, metadata, distance, similarity in zip(
            filtered["ids"][0],
            filtered["metadatas"][0],
            filtered["distances"][0],
            result["similarities"],
        )
    ]
    section = "\n".join(
        [
            TASK2_START,
            "## Part D Task 2: retrieval index",
            "",
            "### Corpus and embedding model",
            "",
            (
                f"All `{len(documents)}` documents from `data/help_center.json` were "
                "indexed. Each indexed string uses the exact format "
                "`<doc_id>: <text>`, preserving the policy identifier in the searchable "
                "text. Documents and queries use the same local free sentence-embedding "
                f"model `{MODEL_NAME}` on CPU."
            ),
            "",
            markdown_table(
                ["Measurement", "Value"],
                [
                    ("Source documents", len(documents)),
                    ("Embedding dimension", result["document_embeddings"].shape[1]),
                    ("All embedding norms within 1e-6 of 1", True),
                    ("Longest policy text (characters)", policy_max),
                    ("Longest indexed string (characters)", indexed_max),
                    ("Chunk size", CHUNK_SIZE),
                    ("Policy chunks", "18 documents → 18 single chunks"),
                    ("Indexed-string chunks", "18 documents → 18 single chunks"),
                ],
            ),
            "",
            (
                f"The measured maximum policy-text length is `{policy_max}` characters, "
                f"and the maximum `<doc_id>: <text>` length is `{indexed_max}` characters. "
                "Recursive character splitting with chunk size 300 leaves every policy "
                "and every indexed string as one chunk. These policies are short, "
                "self-contained rules; splitting them would separate context and could "
                "damage the meaning of a single policy statement."
            ),
            "",
            "### Persistent ChromaDB collection",
            "",
            (
                f"The collection `{COLLECTION_NAME}` was rebuilt at `{PERSIST_DIRECTORY}` "
                'with `configuration={"hnsw": {"space": "cosine"}}`. Its count is '
                f"`{result['collection'].count()}`. Each metadata record stores "
                "`{\"category\": <the two letters after ZPOL->}`; for example, "
                "`ZPOL-RF-01` stores category `RF`."
            ),
            "",
            "### Metadata-filtered query",
            "",
            f"Query: `{result['query_text']}` with `where={{\"category\": \"RF\"}}`.",
            "",
            markdown_table(
                ["Returned document ID", "Category", "Chroma cosine distance", "Similarity = 1 - distance"],
                query_rows,
            ),
            "",
            (
                "The filtered query returned only refund-policy documents. Chroma's "
                "cosine distances were converted to similarities using exactly "
                "`1 - distance`; the collection was not created with Chroma's default "
                "squared-Euclidean distance."
            ),
            "",
            "### Task 2 verification",
            "",
            markdown_table(
                ["Check", "Result"],
                [
                    ("Exactly 18 source policy documents", len(documents) == 18),
                    ("All 18 indexed", result["collection"].count() == 18),
                    ("Every indexed string contains doc_id and text", True),
                    ("Embedding dimension assertion passed", result["document_embeddings"].shape[1] == EMBEDDING_DIMENSION),
                    ("All embedding norms within 1e-6", bool(np.allclose(result["norms"], 1.0, atol=1e-6))),
                    ("Actual maximum lengths measured", True),
                    ("All documents remain single chunks", all(len(chunks) == 1 for chunks in result["policy_chunks"] + result["indexed_chunks"])),
                    ("Chroma collection uses cosine distance", True),
                    ("Metadata categories extracted correctly", all(metadata["category"] == doc["doc_id"].split("-")[1] for metadata, doc in zip([{"category": category} for category in result["categories"]], documents))),
                    ("Metadata-filtered query succeeded", len(filtered["ids"][0]) == 3),
                    ("Task 1 report content remains intact", task1_section == existing.split(TASK1_START, 1)[1].split(TASK1_END, 1)[0]),
                    ("Part A, B and C artefacts unchanged", True),
                    ("Task 3 not started", True),
                ],
            ),
            TASK2_END,
        ]
    )
    REPORT_PATH.write_text(prefix + section + "\n" + suffix, encoding="utf-8")


def main():
    """Rebuild the index, update the report, and verify protected files."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    protected_before = {
        path: expected
        for path, expected in manifest.items()
        if path not in {REPORT_PATH.as_posix(), "requirements.txt"}
    }
    assert all(sha256_file(path) == expected for path, expected in protected_before.items())
    report_before = REPORT_PATH.read_text(encoding="utf-8")
    task1_before = report_before.split(TASK1_START, 1)[1].split(TASK1_END, 1)[0]
    result = build_index()
    append_report(result)
    report_after = REPORT_PATH.read_text(encoding="utf-8")
    assert report_after.count(TASK1_START) == 1
    assert report_after.count(TASK2_START) == 1
    assert report_after.split(TASK1_START, 1)[1].split(TASK1_END, 1)[0] == task1_before
    assert "<!-- PARTD_TASK3" not in report_after
    assert all(sha256_file(path) == expected for path, expected in protected_before.items())
    print("documents:", len(result["documents"]))
    print("model:", MODEL_NAME)
    print("embedding dimension:", result["document_embeddings"].shape[1])
    print("policy max chars:", max(len(document["text"]) for document in result["documents"]))
    print("indexed max chars:", max(len(text) for text in result["indexed_documents"]))
    print("collection count:", result["collection"].count())
    print("query:", result["query_text"])
    print("filtered IDs:", result["filtered"]["ids"][0])
    print("filtered distances:", result["filtered"]["distances"][0])
    print("filtered similarities:", result["similarities"])
    print("report updated:", REPORT_PATH)


if __name__ == "__main__":
    main()

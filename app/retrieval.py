"""Part D Task 3 retrieval implementations."""

import re
import sys
import types
from pathlib import Path

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

_otlp_module = types.ModuleType(
    "opentelemetry.exporter.otlp.proto.grpc.trace_exporter"
)


class _OTLPSpanExporter:
    def __init__(self, *args, **kwargs):
        del args, kwargs


_otlp_module.OTLPSpanExporter = _OTLPSpanExporter
sys.modules[_otlp_module.__name__] = _otlp_module

import chromadb

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
COLLECTION_NAME = "help_center_policies"
PERSIST_DIRECTORY = Path("chroma_store")
EMBEDDING_DIMENSION = 384
TOP_K = 10
RRF_K = 60
TOKEN_PATTERN = r"[a-z0-9]+"


def tokenize(text):
    """Tokenize policy and query text using the mandated regular expression."""
    return re.findall(TOKEN_PATTERN, text.lower())


class RetrievalCorpus:
    """Load the unchanged Task 2 corpus and persistent Chroma embeddings."""

    def __init__(self):
        self.client = chromadb.PersistentClient(path=str(PERSIST_DIRECTORY))
        self.collection = self.client.get_collection(COLLECTION_NAME)
        stored = self.collection.get(
            include=["documents", "metadatas", "embeddings"]
        )
        by_id = {
            doc_id: (document, metadata, embedding)
            for doc_id, document, metadata, embedding in zip(
                stored["ids"],
                stored["documents"],
                stored["metadatas"],
                stored["embeddings"],
            )
        }
        self.doc_ids = sorted(by_id)
        self.documents = [by_id[doc_id][0] for doc_id in self.doc_ids]
        self.metadatas = [by_id[doc_id][1] for doc_id in self.doc_ids]
        self.embeddings = np.asarray(
            [by_id[doc_id][2] for doc_id in self.doc_ids], dtype=float
        )
        assert len(self.doc_ids) == 18
        assert self.embeddings.shape == (18, EMBEDDING_DIMENSION)
        assert np.allclose(
            np.linalg.norm(self.embeddings, axis=1), 1.0, atol=1e-6
        )
        assert self.collection.configuration["hnsw"]["space"] == "cosine"
        self.model = SentenceTransformer(MODEL_NAME, device="cpu")


def dense_retrieve(corpus, question):
    """Return the top ten documents ranked by normalized cosine similarity."""
    query_embedding = corpus.model.encode(
        [question],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )[0]
    assert query_embedding.shape == (EMBEDDING_DIMENSION,)
    assert np.isclose(np.linalg.norm(query_embedding), 1.0, atol=1e-6)
    scores = corpus.embeddings @ query_embedding
    ranked = sorted(
        zip(corpus.doc_ids, scores.tolist()),
        key=lambda row: (-float(row[1]), row[0]),
    )
    return ranked[:TOP_K]


class BM25Retriever:
    """Transparent BM25 implementation with term frequency and length norm."""

    def __init__(self, corpus, k1=1.5, b=0.75):
        self.corpus = corpus
        self.k1 = k1
        self.b = b
        self.tokenized_documents = [
            tokenize(document) for document in corpus.documents
        ]
        self.document_lengths = np.asarray(
            [len(tokens) for tokens in self.tokenized_documents], dtype=float
        )
        self.average_document_length = float(self.document_lengths.mean())
        self.document_frequency = {}
        for tokens in self.tokenized_documents:
            for token in set(tokens):
                self.document_frequency[token] = (
                    self.document_frequency.get(token, 0) + 1
                )
        self.idf = {
            token: np.log(
                1
                + (len(self.tokenized_documents) - frequency + 0.5)
                / (frequency + 0.5)
            )
            for token, frequency in self.document_frequency.items()
        }

    def retrieve(self, question):
        """Return at most ten documents with strictly positive BM25 scores."""
        query_tokens = tokenize(question)
        scored = []
        for index, tokens in enumerate(self.tokenized_documents):
            term_frequency = {}
            for token in tokens:
                term_frequency[token] = term_frequency.get(token, 0) + 1
            score = 0.0
            for token in query_tokens:
                if token not in self.idf:
                    continue
                tf = term_frequency.get(token, 0)
                if tf == 0:
                    continue
                length_norm = 1 - self.b + self.b * (
                    self.document_lengths[index] / self.average_document_length
                )
                score += self.idf[token] * (
                    (tf * (self.k1 + 1))
                    / (tf + self.k1 * length_norm)
                )
            if score > 0:
                scored.append((self.corpus.doc_ids[index], float(score)))
        scored.sort(key=lambda row: (-row[1], row[0]))
        return scored[:TOP_K]


def hybrid_retrieve(dense_results, bm25_results):
    """Fuse two one-based top-ten rankings with reciprocal rank fusion."""
    scores = {}
    for rank, (doc_id, _) in enumerate(dense_results, start=1):
        scores[doc_id] = scores.get(doc_id, 0.0) + 1 / (RRF_K + rank)
    for rank, (doc_id, _) in enumerate(bm25_results, start=1):
        scores[doc_id] = scores.get(doc_id, 0.0) + 1 / (RRF_K + rank)
    ranked = sorted(scores.items(), key=lambda row: (-row[1], row[0]))
    return ranked[:TOP_K]


def cross_encoder_rerank(corpus, question, hybrid_results, model=None):
    """Rerank exactly the hybrid top ten, or return the documented fallback."""
    model = model or CrossEncoder(CROSS_ENCODER_MODEL, device="cpu")
    pairs = [
        (question, corpus.documents[corpus.doc_ids.index(doc_id)])
        for doc_id, _ in hybrid_results
    ]
    scores = np.asarray(model.predict(pairs), dtype=float).reshape(-1)
    ranked = sorted(
        zip([doc_id for doc_id, _ in hybrid_results], scores.tolist()),
        key=lambda row: (-float(row[1]), row[0]),
    )
    return ranked[:TOP_K], CROSS_ENCODER_MODEL


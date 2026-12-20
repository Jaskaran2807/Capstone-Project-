"""Part D Task 4 grounded policy assistant and similarity guardrail."""

import json
from pathlib import Path

from sentence_transformers import CrossEncoder

from app.retrieval import (
    CROSS_ENCODER_MODEL,
    BM25Retriever,
    RetrievalCorpus,
    cross_encoder_rerank,
    dense_retrieve,
    hybrid_retrieve,
)

RAG_PROMPT_PATH = Path("prompts/rag_answer.txt")
REFUSAL = "I don't have information about that. Please contact support."
DEFAULT_THRESHOLD = 0.30


class GroundedAssistant:
    """Use the Task 3 best retriever with a dense cosine guardrail."""

    def __init__(self):
        self.corpus = RetrievalCorpus()
        self.bm25 = BM25Retriever(self.corpus)
        self.cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL, device="cpu")
        self.prompt_template = RAG_PROMPT_PATH.read_text(encoding="utf-8")

    def retrieve(self, question):
        """Return dense score and the cross-encoder-reranked best candidates."""
        dense = dense_retrieve(self.corpus, question)
        keyword = self.bm25.retrieve(question)
        hybrid = hybrid_retrieve(dense, keyword)
        reranked, _ = cross_encoder_rerank(
            self.corpus,
            question,
            hybrid,
            self.cross_encoder,
        )
        return dense, reranked

    def build_prompt(self, question, reranked):
        """Build the required augmented prompt from retrieved context."""
        context = "\n".join(
            self.corpus.documents[self.corpus.doc_ids.index(doc_id)]
            for doc_id, _ in reranked[:3]
        )
        return self.prompt_template.format(context=context, question=question)

    def answer(self, question, threshold=DEFAULT_THRESHOLD):
        """Return a guarded grounded answer using the deterministic stub."""
        dense, reranked = self.retrieve(question)
        top_similarity = float(dense[0][1]) if dense else 0.0
        if top_similarity < threshold:
            return REFUSAL
        prompt = self.build_prompt(question, reranked)
        del prompt
        if not reranked:
            return "I do not know based on the available policy context."
        doc_id, _ = reranked[0]
        document = self.corpus.documents[self.corpus.doc_ids.index(doc_id)]
        return f"According to {document}"


def answer(question, threshold=DEFAULT_THRESHOLD):
    """Importable Task 4 answer function."""
    return GroundedAssistant().answer(question, threshold)

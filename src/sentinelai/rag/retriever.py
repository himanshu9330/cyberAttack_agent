"""Hybrid RAG retriever bridging the full KB index (BM25 + FAISS + CrossEncoder) and agents."""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from sentinelai.rag.ingest_kb import (
    DEFAULT_HF_CACHE_DIR,
    DEFAULT_KB_DIR,
    DEFAULT_MIN_EVIDENCE_SCORE,
    KnowledgeBaseIndex,
)
from sentinelai.rag.kb import DEFAULT_SOC_KB, KnowledgeDoc

logger = logging.getLogger(__name__)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


@dataclass(frozen=True)
class RetrievedChunk:
    """Single retrieved and re-ranked KB document with transparent stage scores."""

    doc: KnowledgeDoc
    bm25_score: float
    vector_score: float
    rerank_score: float
    sources: tuple[str, ...] = ()


class BM25Index:
    """Okapi BM25 lexical retriever over fallback KnowledgeDoc corpora."""

    def __init__(self, docs: Sequence[KnowledgeDoc], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = list(docs)
        self.k1 = k1
        self.b = b
        self._doc_tokens: list[list[str]] = [
            _tokenize(f"{d.title} {d.technique_id or ''} {d.content} {' '.join(d.indicators)}")
            for d in self.docs
        ]
        self._doc_tf: list[Counter[str]] = [Counter(toks) for toks in self._doc_tokens]
        self._doc_len: list[int] = [len(toks) for toks in self._doc_tokens]
        self._avg_len = sum(self._doc_len) / max(1, len(self._doc_len))

        df: Counter[str] = Counter()
        for tf in self._doc_tf:
            for term in tf:
                df[term] += 1
        n_docs = len(self.docs)
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_all(self, query: str) -> np.ndarray:
        q_tokens = _tokenize(query)
        scores = np.zeros(len(self.docs), dtype=np.float64)
        if not q_tokens or not self.docs:
            return scores
        for i, tf in enumerate(self._doc_tf):
            dl = self._doc_len[i]
            denom_norm = self.k1 * (1.0 - self.b + self.b * (dl / max(1e-9, self._avg_len)))
            s = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                s += idf * (freq * (self.k1 + 1.0)) / (freq + denom_norm)
            scores[i] = s
        return scores


class DenseVectorIndex:
    """L2-normalized TF-IDF vector cosine retriever fallback."""

    def __init__(self, docs: Sequence[KnowledgeDoc]) -> None:
        self.docs = list(docs)
        corpus = [
            f"{d.title}\n{d.technique_id or ''}\n{d.content}\n{' '.join(d.indicators)}"
            for d in self.docs
        ]
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self._matrix = self._vectorizer.fit_transform(corpus) if corpus else None

    def score_all(self, query: str) -> np.ndarray:
        if self._matrix is None or not query.strip():
            return np.zeros(len(self.docs), dtype=np.float64)
        q_vec = self._vectorizer.transform([query])
        sims = (self._matrix @ q_vec.T).toarray().ravel()
        return sims.astype(np.float64)


class PairwiseCrossEncoderReranker:
    """Lightweight pairwise cross-encoder fallback when HF models are not cached."""

    @staticmethod
    def score(query: str, doc: KnowledgeDoc, bm25_norm: float, vec_score: float) -> float:
        q_toks = set(_tokenize(query))
        if not q_toks:
            return 0.0
        title_toks = set(_tokenize(f"{doc.title} {doc.technique_id or ''}"))
        body_toks = set(_tokenize(f"{doc.content} {' '.join(doc.indicators)}"))

        title_overlap = len(q_toks & title_toks) / max(1, len(q_toks))
        body_overlap = len(q_toks & body_toks) / max(1, len(q_toks))
        tech_boost = (
            0.35 if doc.technique_id and doc.technique_id.lower() in query.lower() else 0.0
        )
        raw_score = (
            0.35 * vec_score
            + 0.25 * bm25_norm
            + 0.25 * body_overlap
            + 0.15 * title_overlap
            + tech_boost
        )
        return float(min(1.0, max(0.0, raw_score)))


class HybridRetriever:
    """Two-stage hybrid retriever backed by `KnowledgeBaseIndex` when available."""

    def __init__(
        self,
        docs: Sequence[KnowledgeDoc] = DEFAULT_SOC_KB,
        *,
        kb_dir: Path | None = DEFAULT_KB_DIR,
        hf_cache_dir: Path = DEFAULT_HF_CACHE_DIR,
        min_rerank_score: float = DEFAULT_MIN_EVIDENCE_SCORE,
    ) -> None:
        self.docs = list(docs)
        self.min_rerank_score = min_rerank_score
        self._kb_index: KnowledgeBaseIndex | None = None

        # Prefer the full Markdown + FAISS + CrossEncoder KB when both KB and cached HF models exist.
        if (
            kb_dir is not None
            and kb_dir.is_dir()
            and hf_cache_dir.is_dir()
            and any(hf_cache_dir.iterdir())
        ):
            try:
                self._kb_index = KnowledgeBaseIndex.from_directory(
                    kb_dir, hf_cache_dir=hf_cache_dir
                )
            except Exception as exc:
                logger.warning("Falling back to in-memory KB retriever: %s", exc)

        self._bm25 = BM25Index(self.docs)
        self._vector = DenseVectorIndex(self.docs)
        self._reranker = PairwiseCrossEncoderReranker()

    def retrieve(
        self,
        query: str,
        *,
        class_name: str | None = None,
        top_k: int = 3,
    ) -> list[RetrievedChunk]:
        """Return up to `top_k` relevant chunks exceeding `min_rerank_score`."""
        if not query.strip() or top_k < 1:
            return []

        if self._kb_index is not None:
            hits = self._kb_index.retrieve(query, class_name=class_name, k=top_k)
            adapted: list[RetrievedChunk] = []
            for hit in hits:
                if hit.score < self.min_rerank_score:
                    continue
                doc = KnowledgeDoc(
                    doc_id=hit.chunk.file,
                    title=hit.chunk.heading,
                    technique_id=hit.chunk.mitre_ids[0] if hit.chunk.mitre_ids else None,
                    content=hit.chunk.text,
                    indicators=(),
                    mitigations=(),
                )
                adapted.append(
                    RetrievedChunk(
                        doc=doc,
                        bm25_score=hit.bm25_score,
                        vector_score=hit.vector_score,
                        rerank_score=hit.score,
                        sources=hit.sources,
                    )
                )
            return adapted

        if not self.docs:
            return []

        bm25_scores = self._bm25.score_all(query)
        vec_scores = self._vector.score_all(query)

        bm25_ranks = np.argsort(-bm25_scores)
        vec_ranks = np.argsort(-vec_scores)
        rrf = np.zeros(len(self.docs), dtype=np.float64)
        for rank, idx in enumerate(bm25_ranks):
            if bm25_scores[idx] > 0:
                rrf[idx] += 1.0 / (60.0 + rank + 1.0)
        for rank, idx in enumerate(vec_ranks):
            if vec_scores[idx] > 0:
                rrf[idx] += 1.0 / (60.0 + rank + 1.0)

        candidate_limit = min(len(self.docs), max(top_k * 3, 6))
        candidate_indices = [int(i) for i in np.argsort(-rrf)[:candidate_limit] if rrf[i] > 0]
        if not candidate_indices:
            return []

        max_bm25 = max(float(bm25_scores.max()), 1e-9)
        reranked: list[RetrievedChunk] = []
        for idx in candidate_indices:
            bm25_norm = float(bm25_scores[idx] / max_bm25)
            vec_val = float(vec_scores[idx])
            rerank_val = self._reranker.score(query, self.docs[idx], bm25_norm, vec_val)
            if rerank_val >= self.min_rerank_score:
                reranked.append(
                    RetrievedChunk(
                        doc=self.docs[idx],
                        bm25_score=float(bm25_scores[idx]),
                        vector_score=vec_val,
                        rerank_score=rerank_val,
                    )
                )

        reranked.sort(key=lambda c: c.rerank_score, reverse=True)
        return reranked[:top_k]

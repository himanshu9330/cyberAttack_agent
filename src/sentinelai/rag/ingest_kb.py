"""KB ingestion, heading chunking, BM25 + FAISS vector indexing, and CrossEncoder re-ranking."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from rank_bm25 import BM25Okapi

DEFAULT_KB_DIR = Path("data/kb")
DEFAULT_HF_CACHE_DIR = Path("data/cache/hf_models")
DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Cross-encoder sigmoid threshold below which a result is treated as "no evidence" by agents.
DEFAULT_MIN_EVIDENCE_SCORE = 0.25


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@dataclass(frozen=True)
class KBChunk:
    """Single heading-scoped chunk extracted from a KB markdown file."""

    chunk_id: str
    file: str
    heading: str
    text: str
    token_count: int
    class_name: str | None
    mitre_ids: tuple[str, ...]
    sources: tuple[str, ...]
    reviewed: bool


@dataclass(frozen=True)
class KBSearchResult:
    """Ranked KB retrieval hit with per-stage and fused/reranked scores."""

    chunk: KBChunk
    bm25_score: float
    vector_score: float
    rerank_logit: float
    score: float
    sources: tuple[str, ...]


def parse_markdown_with_frontmatter(path: Path) -> tuple[dict[str, Any], str]:
    """Parse optional YAML front matter (`--- ... ---`) and return `(metadata, body)`."""
    raw = path.read_text(encoding="utf-8")
    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) == 3:
            meta = yaml.safe_load(parts[1]) or {}
            if not isinstance(meta, dict):
                meta = {}
            return meta, parts[2].strip()
    return {}, raw.strip()


def chunk_markdown_by_heading(
    *,
    file_path: Path,
    kb_root: Path,
    meta: dict[str, Any],
    body: str,
    target_tokens: int = 380,
    max_tokens: int = 500,
    overlap_tokens: int = 40,
) -> list[KBChunk]:
    """Split markdown into heading-aware chunks (~300-500 tokens, small overlap)."""
    rel_file = file_path.relative_to(kb_root).as_posix()
    class_name = str(meta["class"]) if meta.get("class") else None
    raw_mitre = meta.get("mitre_ids") or ([] if not meta.get("technique_id") else [meta["technique_id"]])
    mitre_ids = tuple(str(m) for m in raw_mitre)
    sources = tuple(str(s) for s in (meta.get("sources") or []))
    reviewed = bool(meta.get("reviewed", False))

    # Split body into (heading, section_text) blocks on Markdown headings.
    sections: list[tuple[str, str]] = []
    cur_heading = meta.get("title") or class_name or file_path.stem
    cur_lines: list[str] = []
    for line in body.splitlines():
        if re.match(r"^#{1,3}\s+", line):
            content = "\n".join(cur_lines).strip()
            if content:
                sections.append((str(cur_heading), content))
            cur_heading = re.sub(r"^#{1,3}\s+", "", line).strip()
            cur_lines = []
        else:
            cur_lines.append(line)
    tail = "\n".join(cur_lines).strip()
    if tail:
        sections.append((str(cur_heading), tail))

    # Group short consecutive sections up to target_tokens; split overly long sections with overlap.
    grouped_blocks: list[tuple[str, str]] = []
    buf_headings: list[str] = []
    buf_texts: list[str] = []
    buf_tokens = 0

    for heading, sec_text in sections:
        words = sec_text.split()
        if len(words) > max_tokens:
            if buf_texts:
                grouped_blocks.append((" / ".join(buf_headings), "\n\n".join(buf_texts)))
                buf_headings, buf_texts, buf_tokens = [], [], 0
            step = max(1, max_tokens - overlap_tokens)
            for start in range(0, len(words), step):
                sub = " ".join(words[start : start + max_tokens])
                grouped_blocks.append((heading, sub))
                if start + max_tokens >= len(words):
                    break
            continue

        if buf_tokens + len(words) > target_tokens and buf_texts:
            grouped_blocks.append((" / ".join(buf_headings), "\n\n".join(buf_texts)))
            # Keep trailing overlap words from previous block for continuity.
            prev_words = " ".join(buf_texts).split()
            overlap_prefix = " ".join(prev_words[-overlap_tokens:]) if overlap_tokens > 0 else ""
            buf_headings = [heading]
            buf_texts = [f"{overlap_prefix}\n\n{heading}\n{sec_text}".strip()]
            buf_tokens = len(buf_texts[0].split())
        else:
            buf_headings.append(heading)
            buf_texts.append(f"## {heading}\n{sec_text}")
            buf_tokens += len(words) + len(heading.split())

    if buf_texts:
        grouped_blocks.append((" / ".join(buf_headings), "\n\n".join(buf_texts)))

    chunks: list[KBChunk] = []
    for idx, (heading, text) in enumerate(grouped_blocks):
        tok_count = len(text.split())
        chunks.append(
            KBChunk(
                chunk_id=f"{rel_file}#chunk-{idx}",
                file=rel_file,
                heading=heading,
                text=text,
                token_count=tok_count,
                class_name=class_name,
                mitre_ids=mitre_ids,
                sources=sources,
                reviewed=reviewed,
            )
        )
    return chunks


def _resolve_model_source(model_name: str, cache_dir: Path) -> tuple[str, bool]:
    """Use workspace-cached model path when present so tests run cleanly offline."""
    slug = model_name.replace("/", "__")
    local_dir = cache_dir / slug
    if local_dir.is_dir() and any(local_dir.iterdir()):
        return str(local_dir), True
    return model_name, False


def ensure_hf_models_cached(
    cache_dir: Path = DEFAULT_HF_CACHE_DIR,
    embed_model: str = DEFAULT_EMBED_MODEL,
    rerank_model: str = DEFAULT_RERANK_MODEL,
) -> tuple[Path, Path]:
    """Download and save SentenceTransformer + CrossEncoder models into `cache_dir`."""
    from sentence_transformers import CrossEncoder, SentenceTransformer

    cache_dir.mkdir(parents=True, exist_ok=True)
    embed_dir = cache_dir / embed_model.replace("/", "__")
    rerank_dir = cache_dir / rerank_model.replace("/", "__")

    if not embed_dir.is_dir() or not any(embed_dir.iterdir()):
        st = SentenceTransformer(embed_model)
        st.save(str(embed_dir))

    if not rerank_dir.is_dir() or not any(rerank_dir.iterdir()):
        ce = CrossEncoder(rerank_model)
        ce.save(str(rerank_dir))

    return embed_dir, rerank_dir


class KnowledgeBaseIndex:
    """Hybrid BM25 + FAISS SentenceTransformer index with CrossEncoder re-ranking."""

    def __init__(
        self,
        chunks: Sequence[KBChunk],
        *,
        embed_model_name: str = DEFAULT_EMBED_MODEL,
        rerank_model_name: str = DEFAULT_RERANK_MODEL,
        hf_cache_dir: Path = DEFAULT_HF_CACHE_DIR,
    ) -> None:
        self.chunks = list(chunks)
        if not self.chunks:
            raise ValueError("Cannot build KnowledgeBaseIndex with zero chunks")

        embed_src, embed_local = _resolve_model_source(embed_model_name, hf_cache_dir)
        rerank_src, rerank_local = _resolve_model_source(rerank_model_name, hf_cache_dir)

        # Load PyTorch/SentenceTransformer before FAISS to avoid Windows OpenMP handle clashes.
        from sentence_transformers import CrossEncoder, SentenceTransformer
        import faiss

        self._embedder = SentenceTransformer(embed_src, local_files_only=embed_local)
        self._reranker = CrossEncoder(rerank_src, local_files_only=rerank_local)

        # Build BM25 lexical index including class & MITRE metadata tokens.
        corpus_docs = [
            f"{c.class_name or ''} {' '.join(c.mitre_ids)} {c.heading}\n{c.text}"
            for c in self.chunks
        ]
        self._bm25 = BM25Okapi([_tokenize(doc) for doc in corpus_docs])

        # Build L2-normalized dense vector index with FAISS IndexFlatIP (cosine similarity).
        embeddings = self._embedder.encode(
            corpus_docs,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)
        self._faiss_index = faiss.IndexFlatIP(embeddings.shape[1])
        self._faiss_index.add(embeddings)

    @classmethod
    def from_directory(
        cls,
        kb_dir: Path = DEFAULT_KB_DIR,
        *,
        hf_cache_dir: Path = DEFAULT_HF_CACHE_DIR,
    ) -> KnowledgeBaseIndex:
        """Ingest all markdown files under `kb_dir` and build the hybrid index."""
        if not kb_dir.is_dir():
            raise FileNotFoundError(f"KB directory not found: {kb_dir}")

        all_chunks: list[KBChunk] = []
        for md_path in sorted(kb_dir.rglob("*.md")):
            meta, body = parse_markdown_with_frontmatter(md_path)
            all_chunks.extend(
                chunk_markdown_by_heading(file_path=md_path, kb_root=kb_dir, meta=meta, body=body)
            )
        return cls(all_chunks, hf_cache_dir=hf_cache_dir)

    def retrieve(
        self,
        query: str,
        *,
        class_name: str | None = None,
        k: int = 5,
    ) -> list[KBSearchResult]:
        """Retrieve top-`k` chunks via BM25 + FAISS RRF, re-ranked by CrossEncoder."""
        if not query.strip() or k < 1:
            return []

        if class_name:
            allowed_indices = [
                i
                for i, c in enumerate(self.chunks)
                if c.class_name and c.class_name.lower() == class_name.strip().lower()
            ]
        else:
            allowed_indices = list(range(len(self.chunks)))

        if not allowed_indices:
            return []

        # Stage 1A: BM25 scores
        bm25_scores = np.asarray(self._bm25.get_scores(_tokenize(query)), dtype=np.float64)

        # Stage 1B: FAISS cosine similarity
        q_emb = self._embedder.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)
        sims, idxs = self._faiss_index.search(q_emb, len(self.chunks))
        vec_scores = np.zeros(len(self.chunks), dtype=np.float64)
        for idx, sim in zip(idxs[0], sims[0], strict=True):
            if idx >= 0:
                vec_scores[int(idx)] = float(sim)

        # Reciprocal Rank Fusion restricted to allowed_indices
        bm25_order = sorted(allowed_indices, key=lambda i: bm25_scores[i], reverse=True)
        vec_order = sorted(allowed_indices, key=lambda i: vec_scores[i], reverse=True)
        rrf: dict[int, float] = {i: 0.0 for i in allowed_indices}
        for rank, idx in enumerate(bm25_order):
            rrf[idx] += 1.0 / (60.0 + rank + 1.0)
        for rank, idx in enumerate(vec_order):
            rrf[idx] += 1.0 / (60.0 + rank + 1.0)

        pool_size = min(len(allowed_indices), max(k * 4, 12))
        candidate_indices = sorted(allowed_indices, key=lambda i: rrf[i], reverse=True)[:pool_size]

        # Stage 2: CrossEncoder joint re-ranking
        pairs = [
            (
                query,
                f"{self.chunks[i].class_name or ''} {self.chunks[i].heading}\n{self.chunks[i].text}",
            )
            for i in candidate_indices
        ]
        logits = np.asarray(self._reranker.predict(pairs, show_progress_bar=False), dtype=np.float64).ravel()

        results: list[KBSearchResult] = []
        for idx, logit in zip(candidate_indices, logits, strict=True):
            chunk = self.chunks[idx]
            results.append(
                KBSearchResult(
                    chunk=chunk,
                    bm25_score=float(bm25_scores[idx]),
                    vector_score=float(vec_scores[idx]),
                    rerank_logit=float(logit),
                    score=_sigmoid(float(logit)),
                    sources=chunk.sources,
                )
            )

        results.sort(key=lambda r: r.rerank_logit, reverse=True)
        return results[:k]


def retrieve(
    query: str,
    *,
    class_name: str | None = None,
    k: int = 5,
    kb_dir: Path = DEFAULT_KB_DIR,
    hf_cache_dir: Path = DEFAULT_HF_CACHE_DIR,
) -> list[KBSearchResult]:
    """Convenience one-shot retrieval over `kb_dir` (for scripts and tests)."""
    index = KnowledgeBaseIndex.from_directory(kb_dir, hf_cache_dir=hf_cache_dir)
    return index.retrieve(query, class_name=class_name, k=k)

from __future__ import annotations

import re
from typing import Any, Optional

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from app.core.thresholds import thresholds
from app.services.retrieval.models import ModelRegistry

_WORD_RE = re.compile(r"[a-zA-Z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


class HybridRetriever:
    """Hybrid FAISS + BM25 retriever with RRF fusion and CrossEncoder reranking."""

    def __init__(self, registry: ModelRegistry) -> None:
        self.registry = registry

    def search_chunks(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Search a list of chunk dicts and return top_k reranked evidence items."""
        if not chunks or not query.strip():
            return []

        k_final = top_k or thresholds.retrieval.top_k_rerank
        if len(chunks) <= k_final:
            q_set = set(_tokenize(query))
            results: list[dict[str, Any]] = []
            for ch in chunks:
                item = dict(ch)
                d_set = set(_tokenize(ch["text"]))
                overlap = (len(q_set & d_set) / len(q_set)) if q_set else 0.0
                item["retrieval_score"] = round(max(0.25, overlap), 4)
                results.append(item)
            results.sort(key=lambda x: x["retrieval_score"], reverse=True)
            return results

        texts = [c["text"] for c in chunks]

        # 1. BM25 retrieval
        tokenized_corpus = [_tokenize(t) for t in texts]
        bm25_scores = np.zeros(len(chunks), dtype="float32")
        if any(tokenized_corpus):
            bm25 = BM25Okapi(tokenized_corpus)
            bm25_scores = np.asarray(bm25.get_scores(_tokenize(query)), dtype="float32")

        bm25_ranked = np.argsort(-bm25_scores)[: thresholds.retrieval.top_k_bm25]

        # 2. Dense FAISS retrieval (when embedding model is loaded)
        dense_ranked: list[int] = []
        dense_scores = np.zeros(len(chunks), dtype="float32")
        doc_embs = self.registry.encode(texts)
        q_emb = self.registry.encode([query]) if doc_embs is not None else None
        if doc_embs is not None and q_emb is not None:
            dim = doc_embs.shape[1]
            index = faiss.IndexFlatIP(dim)
            index.add(doc_embs)
            k_dense = min(thresholds.retrieval.top_k_dense, len(chunks))
            scores, indices = index.search(q_emb, k_dense)
            for sc, idx in zip(scores[0], indices[0]):
                if idx >= 0:
                    dense_ranked.append(int(idx))
                    dense_scores[int(idx)] = float(sc)

        # 3. Reciprocal Rank Fusion (RRF)
        rrf_k = thresholds.retrieval.rrf_k
        rrf_scores: dict[int, float] = {}
        for rank, idx in enumerate(bm25_ranked, start=1):
            if bm25_scores[idx] > 0 or not dense_ranked:
                rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (rrf_k + rank)
        for rank, idx in enumerate(dense_ranked, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

        if not rrf_scores:
            candidate_indices = list(range(min(len(chunks), k_final)))
        else:
            candidate_indices = [
                idx for idx, _ in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
            ][: max(k_final * 3, 6)]

        # 4. CrossEncoder reranking (or RRF fallback if reranker not loaded)
        candidates = [chunks[i] for i in candidate_indices]
        rerank_scores: Optional[list[float]] = None
        if self.registry.reranker is not None and candidates:
            pairs = [(query, c["text"]) for c in candidates]
            raw_scores = self.registry.reranker.predict(pairs, show_progress_bar=False)
            # Sigmoid normalize logits to [0, 1] for interpretable retrieval quality
            rerank_scores = [float(1.0 / (1.0 + np.exp(-float(s)))) for s in raw_scores]

        results: list[dict[str, Any]] = []
        for pos, (orig_idx, chunk) in enumerate(zip(candidate_indices, candidates)):
            item = dict(chunk)
            if rerank_scores is not None:
                item["retrieval_score"] = round(rerank_scores[pos], 4)
            else:
                # Normalize BM25/RRF proxy to (0, 1], with lexical overlap fallback for 1-doc corpora
                bm25_val = float(bm25_scores[orig_idx])
                if bm25_val > 0:
                    item["retrieval_score"] = round(min(1.0, bm25_val / (bm25_val + 2.0)), 4)
                else:
                    q_set = set(_tokenize(query))
                    d_set = set(_tokenize(chunk["text"]))
                    overlap = (len(q_set & d_set) / len(q_set)) if q_set else 0.0
                    item["retrieval_score"] = round(max(0.05, overlap), 4)
            results.append(item)

        results.sort(key=lambda x: x["retrieval_score"], reverse=True)
        return results[:k_final]

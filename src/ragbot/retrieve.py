"""Retrieval pipeline.

question
  -> query expansion (original + N LLM rewrites)
  -> per query: dense top-C  and  BM25 top-C
  -> Reciprocal Rank Fusion across every ranked list
  -> optional rerank (LLM judge or cross-encoder)
  -> Maximal Marginal Relevance to drop near-duplicate chunks
  -> top-k chunks with scores and the reasons they were picked
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import numpy as np

from .config import Settings
from .index import HybridIndex
from .ingest import Chunk
from .llm import ChatModel


@dataclass
class Hit:
    chunk: Chunk
    score: float
    dense: float = 0.0
    pos: int = -1  # row in the index
    sources: list[str] = field(default_factory=list)  # which ranked lists found it


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """RRF (Cormack et al., 2009): score(d) = sum over lists of 1 / (k + rank(d)).

    Rank-based, so it fuses BM25 and cosine scores without having to calibrate
    two scales that are not comparable.
    """
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            fused[doc] = fused.get(doc, 0.0) + 1.0 / (k + rank)
    return fused


def mmr(query_vec: np.ndarray, doc_vecs: np.ndarray, relevance: np.ndarray, k: int, lam: float) -> list[int]:
    """Maximal Marginal Relevance (Carbonell & Goldstein, 1998).

    Greedily picks the doc maximising  lam * relevance - (1 - lam) * max_sim_to_already_picked.
    `relevance` is the fused score rescaled to [0, 1]; returns positions into doc_vecs.
    """
    n = len(doc_vecs)
    if n == 0:
        return []
    sim = doc_vecs @ doc_vecs.T
    chosen: list[int] = []
    remaining = list(range(n))
    while remaining and len(chosen) < k:
        if chosen:
            redundancy = sim[np.ix_(remaining, chosen)].max(axis=1)
        else:
            redundancy = np.zeros(len(remaining))
        scores = lam * relevance[remaining] - (1 - lam) * redundancy
        best = remaining[int(np.argmax(scores))]
        chosen.append(best)
        remaining.remove(best)
    return chosen


_REWRITE_PROMPT = (
    "Rewrite the user's question into {n} different search queries that would find the answer "
    "in a document collection. Use synonyms and expand abbreviations. Return a JSON list of strings only."
)


def expand_query(question: str, llm: ChatModel | None, n: int) -> list[str]:
    if n <= 0 or llm is None:
        return [question]
    try:
        raw = llm.chat(_REWRITE_PROMPT.format(n=n), question, temperature=0.3, max_tokens=200).text
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        rewrites = [q for q in json.loads(match.group(0)) if isinstance(q, str)] if match else []
    except Exception:
        rewrites = []
    seen, out = set(), []
    for q in [question, *rewrites[:n]]:
        if q.strip().lower() not in seen:
            seen.add(q.strip().lower())
            out.append(q.strip())
    return out


_RERANK_PROMPT = (
    "Score how well each passage answers the question, 0 (irrelevant) to 10 (directly answers). "
    'Return JSON only: {"scores": [int, ...]} in passage order.'
)


def llm_rerank(question: str, hits: list[Hit], llm: ChatModel) -> list[Hit]:
    body = "\n\n".join(f"[{i}] {h.chunk.text[:700]}" for i, h in enumerate(hits))
    try:
        raw = llm.chat(_RERANK_PROMPT, f"Question: {question}\n\nPassages:\n{body}", max_tokens=200).text
        scores = json.loads(re.search(r"\{.*\}", raw, re.DOTALL).group(0))["scores"]
        if len(scores) != len(hits):
            return hits
    except Exception:
        return hits  # rerank is an optimisation: never fail the request because of it
    for h, s in zip(hits, scores):
        h.score = float(s) + h.score  # LLM score dominates; fused score breaks ties
    return sorted(hits, key=lambda h: -h.score)


_CROSS_ENCODERS: dict[str, object] = {}


def cross_encoder_rerank(question: str, hits: list[Hit], model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> list[Hit]:
    if model_name not in _CROSS_ENCODERS:
        from sentence_transformers import CrossEncoder

        _CROSS_ENCODERS[model_name] = CrossEncoder(model_name)
    model = _CROSS_ENCODERS[model_name]
    scores = model.predict([(question, h.chunk.text) for h in hits])
    for h, s in zip(hits, scores):
        h.score = float(s)
    return sorted(hits, key=lambda h: -h.score)


class Retriever:
    def __init__(self, index: HybridIndex, settings: Settings, llm: ChatModel | None = None):
        self.index, self.s, self.llm = index, settings, llm

    def search(self, question: str) -> list[Hit]:
        s = self.s
        queries = expand_query(question, self.llm, s.multi_query)
        qvecs = self.index.embedder.embed(queries)

        rankings: list[list[int]] = []
        labels: dict[int, set[str]] = {}
        best_dense: dict[int, float] = {}
        for q, qv in zip(queries, qvecs):
            dense = self.index.dense_search(qv, s.candidates)
            sparse = self.index.keyword_search(q, s.candidates)
            rankings += [[i for i, _ in dense], [i for i, _ in sparse]]
            for i, sc in dense:
                labels.setdefault(i, set()).add("dense")
                best_dense[i] = max(best_dense.get(i, -1.0), sc)
            for i, _ in sparse:
                labels.setdefault(i, set()).add("bm25")

        fused = reciprocal_rank_fusion(rankings, s.rrf_k)
        if not fused:
            return []
        ranked = sorted(fused, key=lambda i: -fused[i])[: s.candidates]
        hits = [Hit(self.index.chunks[i], fused[i], best_dense.get(i, 0.0), i, sorted(labels.get(i, ()))) for i in ranked]

        if s.reranker == "llm" and self.llm is not None:
            hits = llm_rerank(question, hits, self.llm)
        elif s.reranker == "cross-encoder":
            hits = cross_encoder_rerank(question, hits)

        # MMR over the reranked candidates to remove overlapping windows / duplicates.
        vecs = self.index.vectors[[h.pos for h in hits]]
        rel = np.array([h.score for h in hits], dtype=np.float32)
        rel = (rel - rel.min()) / (rel.max() - rel.min()) if rel.max() > rel.min() else np.ones_like(rel)
        order = mmr(qvecs[0], vecs, rel, s.top_k, s.mmr_lambda)
        return [hits[i] for i in order]

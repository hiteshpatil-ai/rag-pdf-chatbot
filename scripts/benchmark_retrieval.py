"""Compare retrieval strategies on your own labelled questions.

Input CSV columns:  question, pdf, page
`page` may list several acceptable pages separated by "|" (e.g. "51|52") for
answers that span a page break.
Reports Recall@k and MRR for: dense only, BM25 only, hybrid (RRF), hybrid + MMR.
No LLM calls; only embeddings, so a run costs fractions of a cent.

    python scripts/benchmark_retrieval.py data/retrieval_eval.csv --k 4
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace

from ragbot.config import get_settings
from ragbot.embeddings import get_embedder
from ragbot.index import HybridIndex
from ragbot.retrieve import Retriever, reciprocal_rank_fusion


def score(ranked_pages: list[tuple[str, int]], gold: set[tuple[str, int]], k: int) -> tuple[float, float]:
    hit = 1.0 if any(p in gold for p in ranked_pages[:k]) else 0.0
    rr = next((1.0 / r for r, p in enumerate(ranked_pages, 1) if p in gold), 0.0)
    return hit, rr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--k", type=int, default=4)
    args = ap.parse_args()

    s = replace(get_settings(), multi_query=0, reranker="none", top_k=args.k)
    idx = HybridIndex.load(s.index_dir, get_embedder(s))
    if not idx.chunks:
        raise SystemExit("Index is empty: run `ragbot ingest data/pdfs` first.")
    with open(args.csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    def page_of(i: int) -> tuple[str, int]:
        return idx.chunks[i].pdf, idx.chunks[i].page

    totals = {name: [0.0, 0.0] for name in ("dense", "bm25", "hybrid_rrf", "hybrid_rrf_mmr")}
    for r in rows:
        gold = {(r["pdf"], int(pg)) for pg in str(r["page"]).split("|")}
        qv = idx.embedder.embed([r["question"]])[0]
        dense = [i for i, _ in idx.dense_search(qv, s.candidates)]
        bm25 = [i for i, _ in idx.keyword_search(r["question"], s.candidates)]
        fused = reciprocal_rank_fusion([dense, bm25], s.rrf_k)
        hybrid = sorted(fused, key=lambda i: -fused[i])
        mmr_hits = [(h.chunk.pdf, h.chunk.page) for h in Retriever(idx, s).search(r["question"])]
        for name, ranked in (
            ("dense", [page_of(i) for i in dense]),
            ("bm25", [page_of(i) for i in bm25]),
            ("hybrid_rrf", [page_of(i) for i in hybrid]),
            ("hybrid_rrf_mmr", mmr_hits),
        ):
            hit, rr = score(ranked, gold, args.k)
            totals[name][0] += hit
            totals[name][1] += rr

    n = len(rows)
    missing = sorted({r["pdf"] for r in rows} - set(idx.manifest))
    if missing:
        print(f"warning: not in the index (every question about them will miss): {missing}\n")
    print(f"{n} questions, k={args.k}, embedder={idx.embedder.name}\n")
    print(f"{'strategy':<16}{'Recall@k':>10}{'MRR':>8}")
    for name, (hits, rr) in totals.items():
        print(f"{name:<16}{hits / n:>10.2%}{rr / n:>8.3f}")


if __name__ == "__main__":
    main()

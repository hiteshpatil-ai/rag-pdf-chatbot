"""One object that wires settings, index, retriever and generator together."""

from __future__ import annotations

import time
from pathlib import Path

from .answer import Answer, generate
from .config import Settings, get_settings
from .embeddings import Embedder, get_embedder
from .index import HybridIndex
from .llm import ChatModel, get_chat_model
from .retrieve import Retriever
from .tracing import trace


class RAGPipeline:
    def __init__(self, settings: Settings | None = None, *, llm: ChatModel | None = None, embedder: Embedder | None = None):
        self.s = settings or get_settings()
        self.embedder = embedder or get_embedder(self.s)
        self.llm = llm or get_chat_model(self.s)
        self.index = HybridIndex.load(self.s.index_dir, self.embedder)
        self.retriever = Retriever(self.index, self.s, self.llm)

    def ingest(self, folder: Path, on_file=None) -> dict[str, str]:
        report = self.index.ingest_dir(
            folder, self.s.chunk_lines, self.s.chunk_overlap, save_to=self.s.index_dir, on_file=on_file
        )
        self.index.save(self.s.index_dir)
        return report

    def ask(self, question: str) -> Answer:
        t0 = time.perf_counter()
        with trace("rag.ask", input=question) as span:
            hits = self.retriever.search(question)
            ans = generate(question, hits, self.llm, min_dense=self.s.min_score)
            ans.usage["total_ms"] = round((time.perf_counter() - t0) * 1000)
            ans.usage["retrieved"] = [
                {"citation": h.chunk.citation, "score": round(h.score, 4), "dense": round(h.dense, 4), "via": h.sources}
                for h in hits
            ]
            span.update(output=ans.render(), metadata={"grounded": ans.grounded, "abstained": ans.abstained})
        return ans

"""Hybrid index: a dense vector matrix plus a BM25 keyword index over the same chunks.

Persisted as three files so a rebuild only re-embeds PDFs whose bytes changed:
    chunks.jsonl   one chunk per line
    vectors.npy    float32 matrix, row i <-> chunk i
    manifest.json  {pdf_name: sha256}, embedder name
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .embeddings import Embedder
from .ingest import Chunk, chunk_pages, file_hash, read_pdf

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
    ]
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class HybridIndex:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self.vectors = np.zeros((0, 0), dtype=np.float32)
        self.manifest: dict[str, str] = {}
        self._bm25: BM25Okapi | None = None

    # ---------- build ----------
    def add_chunks(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        vecs = self.embedder.embed([c.text for c in chunks])
        self.vectors = vecs if self.vectors.size == 0 else np.vstack([self.vectors, vecs])
        self.chunks.extend(chunks)
        self._bm25 = None

    def remove_pdf(self, pdf: str) -> None:
        keep = [i for i, c in enumerate(self.chunks) if c.pdf != pdf]
        self.chunks = [self.chunks[i] for i in keep]
        self.vectors = self.vectors[keep] if keep else np.zeros((0, 0), dtype=np.float32)
        self.manifest.pop(pdf, None)
        self._bm25 = None

    def ingest_dir(
        self, folder: Path, chunk_lines: int = 10, overlap: int = 2, save_to: Path | None = None, on_file=None
    ) -> dict[str, str]:
        """Index every PDF in `folder`. Returns {pdf: 'added'|'updated'|'unchanged'|'removed'}.

        With `save_to`, the index is saved after each PDF, so an interrupted run
        (rate limit, network drop, Ctrl-C) resumes where it stopped.
        """
        report: dict[str, str] = {}
        present = {p.name: p for p in sorted(folder.glob("*.pdf"))}
        for gone in set(self.manifest) - set(present):
            self.remove_pdf(gone)
            report[gone] = "removed"
        for name, path in present.items():
            digest = file_hash(path)
            if self.manifest.get(name) == digest:
                report[name] = "unchanged"
                continue
            status = "updated" if name in self.manifest else "added"
            chunks = chunk_pages(name, read_pdf(path), chunk_lines, overlap)
            if on_file:
                on_file(name, len(chunks))
            self.remove_pdf(name)
            self.add_chunks(chunks)
            self.manifest[name] = digest
            report[name] = status
            if save_to is not None:
                self.save(save_to)
        return report

    # ---------- search ----------
    @property
    def bm25(self) -> BM25Okapi:
        if self._bm25 is None:
            corpus = [tokenize(c.text) or ["_"] for c in self.chunks]
            self._bm25 = BM25Okapi(corpus)
        return self._bm25

    def dense_search(self, query_vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        if not self.chunks:
            return []
        scores = self.vectors @ query_vec
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top]

    def keyword_search(self, query: str, k: int) -> list[tuple[int, float]]:
        terms = tokenize(query)
        if not self.chunks or not terms:
            return []
        scores = self.bm25.get_scores(terms)
        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

    # ---------- persistence ----------
    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "chunks.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(c.to_dict(), ensure_ascii=False) + "\n" for c in self.chunks)
        np.save(folder / "vectors.npy", self.vectors)
        (folder / "manifest.json").write_text(json.dumps({"embedder": self.embedder.name, "files": self.manifest}, indent=2))

    @classmethod
    def load(cls, folder: Path, embedder: Embedder) -> HybridIndex:
        idx = cls(embedder)
        if not (folder / "manifest.json").exists():
            return idx
        meta = json.loads((folder / "manifest.json").read_text())
        if meta.get("embedder") != embedder.name:
            # Vectors from a different model are not comparable; start fresh.
            return idx
        with open(folder / "chunks.jsonl", encoding="utf-8") as f:
            idx.chunks = [Chunk(**json.loads(line)) for line in f if line.strip()]
        idx.vectors = np.load(folder / "vectors.npy")
        idx.manifest = meta.get("files", {})
        return idx

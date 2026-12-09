"""Runtime configuration, read once from environment variables (or a .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional dependency
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


def _env(name: str, default: str) -> str:
    return os.getenv(name, default).strip()


@dataclass(frozen=True)
class Settings:
    # LLM: openai | anthropic | gemini | fake
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "openai"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", ""))
    # Embeddings: openai | gemini | local | hash
    embed_provider: str = field(default_factory=lambda: _env("EMBED_PROVIDER", "openai"))
    embed_model: str = field(default_factory=lambda: _env("EMBED_MODEL", ""))

    index_dir: Path = field(default_factory=lambda: Path(_env("INDEX_DIR", "index")))

    # Chunking
    chunk_lines: int = field(default_factory=lambda: int(_env("CHUNK_LINES", "10")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "2")))

    # Retrieval
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "6")))
    candidates: int = field(default_factory=lambda: int(_env("CANDIDATES", "20")))
    rrf_k: int = field(default_factory=lambda: int(_env("RRF_K", "60")))
    mmr_lambda: float = field(default_factory=lambda: float(_env("MMR_LAMBDA", "0.7")))
    multi_query: int = field(default_factory=lambda: int(_env("MULTI_QUERY", "2")))
    reranker: str = field(default_factory=lambda: _env("RERANKER", "none"))  # none | llm | cross-encoder
    min_score: float = field(default_factory=lambda: float(_env("MIN_DENSE_SCORE", "0.2")))


DEFAULT_LLM_MODELS = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-haiku-4-5",
    "gemini": "gemini-3.5-flash-lite",
    "fake": "fake",
}

DEFAULT_EMBED_MODELS = {
    "openai": "text-embedding-3-small",
    "gemini": "gemini-embedding-001",
    "local": "sentence-transformers/all-MiniLM-L6-v2",
    "hash": "hash-512",
}


def get_settings() -> Settings:
    return Settings()

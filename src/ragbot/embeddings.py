"""Embedding back-ends. All return L2-normalised float32 matrices, so a dot product is cosine similarity."""

from __future__ import annotations

import hashlib
import os
import re
import sys
import time
from collections import deque
from typing import Protocol

import numpy as np

from .config import DEFAULT_EMBED_MODELS, Settings


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _normalise(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


class OpenAIEmbedder:
    def __init__(self, model: str, batch: int = 128):
        from openai import OpenAI

        self.client, self.name, self.batch = OpenAI(), model, batch

    def embed(self, texts):
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch):
            r = self.client.embeddings.create(model=self.name, input=texts[i : i + self.batch])
            out.extend(d.embedding for d in r.data)
        return _normalise(np.array(out))


class RateLimiter:
    """Sliding-window limiter: at most `limit` units in any `window` seconds."""

    def __init__(self, limit: int, window: float = 60.0, clock=time.monotonic, sleep=time.sleep):
        self.limit, self.window, self.clock, self.sleep = limit, window, clock, sleep
        self.events: deque[tuple[float, int]] = deque()

    def acquire(self, units: int) -> float:
        """Block until `units` fit in the window; returns seconds waited."""
        units = min(units, self.limit)
        waited = 0.0
        while True:
            now = self.clock()
            while self.events and now - self.events[0][0] >= self.window:
                self.events.popleft()
            used = sum(n for _, n in self.events)
            if used + units <= self.limit:
                self.events.append((now, units))
                return waited
            pause = self.window - (now - self.events[0][0]) + 0.05
            self.sleep(pause)
            waited += pause


_RETRY_IN = re.compile(r"retry in ([0-9.]+)s", re.I)


def _retry_after(exc: Exception) -> float | None:
    """Seconds to wait if `exc` is a rate-limit error, else None."""
    msg = str(exc)
    if "429" not in msg and "RESOURCE_EXHAUSTED" not in msg and "rate" not in msg.lower():
        return None
    m = _RETRY_IN.search(msg)
    return float(m.group(1)) + 1 if m else 30.0


class GeminiEmbedder:
    """Gemini embeddings with client-side rate limiting.

    The free tier counts every text in a batch as one request (100/min), so the
    limiter budgets texts, not HTTP calls. Set EMBED_RPM to your tier's limit.
    """

    def __init__(self, model: str, batch: int = 100, rpm: int | None = None, max_retries: int = 6):
        from google import genai

        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
        rpm = rpm or int(os.getenv("EMBED_RPM", "90"))
        self.name, self.batch, self.max_retries = model, min(batch, rpm), max_retries
        self.limiter = RateLimiter(rpm)

    def _call(self, chunk: list[str]):
        for attempt in range(self.max_retries + 1):
            try:
                return self.client.models.embed_content(model=self.name, contents=chunk)
            except Exception as exc:
                wait = _retry_after(exc)
                if wait is None or attempt == self.max_retries:
                    raise
                print(f"  rate limited by Gemini, waiting {wait:.0f}s…", file=sys.stderr)
                time.sleep(wait)

    def embed(self, texts):
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch):
            chunk = texts[i : i + self.batch]
            waited = self.limiter.acquire(len(chunk))
            if waited > 1 and len(texts) > self.batch:
                print(f"  embedded {i}/{len(texts)} chunks (pacing for the rate limit)", file=sys.stderr)
            r = self._call(chunk)
            out.extend(e.values for e in r.embeddings)
        return _normalise(np.array(out))


class LocalEmbedder:
    """sentence-transformers on CPU; no API key needed (pip install sentence-transformers)."""

    def __init__(self, model: str):
        from sentence_transformers import SentenceTransformer

        self.model, self.name = SentenceTransformer(model), model

    def embed(self, texts):
        return _normalise(self.model.encode(texts, batch_size=64, show_progress_bar=False))


_TOKEN = re.compile(r"[a-z0-9]+")


class HashEmbedder:
    """Feature-hashing bag of words + character trigrams. Offline, deterministic; used in tests and CI."""

    def __init__(self, dim: int = 512):
        self.dim, self.name = dim, f"hash-{dim}"

    def _features(self, text: str):
        words = _TOKEN.findall(text.lower())
        yield from words
        for w in words:
            padded = f"#{w}#"
            yield from (padded[i : i + 3] for i in range(len(padded) - 2))

    def embed(self, texts):
        m = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, t in enumerate(texts):
            for f in self._features(t):
                h = int.from_bytes(hashlib.md5(f.encode()).digest()[:4], "little")
                m[row, h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
        return _normalise(m)


def get_embedder(settings: Settings) -> Embedder:
    p = settings.embed_provider.lower()
    model = settings.embed_model or DEFAULT_EMBED_MODELS.get(p, "")
    if p == "openai":
        return OpenAIEmbedder(model)
    if p in ("gemini", "google"):
        return GeminiEmbedder(model)
    if p == "local":
        return LocalEmbedder(model)
    if p == "hash":
        return HashEmbedder()
    raise ValueError(f"Unknown EMBED_PROVIDER: {settings.embed_provider}")

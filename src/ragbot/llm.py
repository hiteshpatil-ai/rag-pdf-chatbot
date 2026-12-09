"""Provider-agnostic chat interface: OpenAI, Anthropic (Claude) and Google Gemini.

Every provider is wrapped behind one function signature so the rest of the code
never imports an SDK directly. Switching provider is one env var: LLM_PROVIDER.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from .config import DEFAULT_LLM_MODELS, Settings


@dataclass
class LLMResult:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    model: str = ""


class ChatModel(Protocol):
    name: str

    def chat(self, system: str, user: str, *, temperature: float = 0.0, max_tokens: int = 800) -> LLMResult: ...


def _with_retry(fn: Callable[[], LLMResult], attempts: int = 3) -> LLMResult:
    """Exponential back-off on transient errors (rate limits, 5xx)."""
    delay = 1.0
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:  # SDKs raise different types; retry on anything transient-looking
            msg = str(exc).lower()
            transient = any(s in msg for s in ("rate", "429", "timeout", "overloaded", "503", "502", "500"))
            if i == attempts - 1 or not transient:
                raise
            time.sleep(delay)
            delay *= 2
    raise RuntimeError("unreachable")


class OpenAIChat:
    def __init__(self, model: str):
        from openai import OpenAI

        self.client = OpenAI()
        self.name = model

    def chat(self, system, user, *, temperature=0.0, max_tokens=800):
        def call():
            t0 = time.perf_counter()
            r = self.client.chat.completions.create(
                model=self.name,
                temperature=temperature,
                max_tokens=max_tokens,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            )
            u = r.usage
            return LLMResult(
                r.choices[0].message.content or "",
                u.prompt_tokens if u else 0,
                u.completion_tokens if u else 0,
                (time.perf_counter() - t0) * 1000,
                self.name,
            )

        return _with_retry(call)


class AnthropicChat:
    def __init__(self, model: str):
        import anthropic

        self.client = anthropic.Anthropic()
        self.name = model

    def chat(self, system, user, *, temperature=0.0, max_tokens=800):
        def call():
            t0 = time.perf_counter()
            r = self.client.messages.create(
                model=self.name,
                system=system,
                temperature=temperature,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": user}],
            )
            text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
            return LLMResult(text, r.usage.input_tokens, r.usage.output_tokens, (time.perf_counter() - t0) * 1000, self.name)

        return _with_retry(call)


class GeminiChat:
    def __init__(self, model: str):
        from google import genai

        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
        self.name = model

    def chat(self, system, user, *, temperature=0.0, max_tokens=800):
        from google.genai import types

        def call():
            t0 = time.perf_counter()
            r = self.client.models.generate_content(
                model=self.name,
                contents=user,
                config=types.GenerateContentConfig(
                    system_instruction=system, temperature=temperature, max_output_tokens=max_tokens
                ),
            )
            um = r.usage_metadata
            return LLMResult(
                r.text or "",
                getattr(um, "prompt_token_count", 0) or 0,
                getattr(um, "candidates_token_count", 0) or 0,
                (time.perf_counter() - t0) * 1000,
                self.name,
            )

        return _with_retry(call)


class FakeChat:
    """Deterministic offline model for tests and CI. Answers with the first context block."""

    name = "fake"

    def __init__(self, scripted: Callable[[str, str], str] | None = None):
        self.scripted = scripted

    def chat(self, system, user, *, temperature=0.0, max_tokens=800):
        if self.scripted:
            return LLMResult(self.scripted(system, user), model="fake")
        return LLMResult("NOT_FOUND", model="fake")


def get_chat_model(settings: Settings) -> ChatModel:
    provider = settings.llm_provider.lower()
    model = settings.llm_model or DEFAULT_LLM_MODELS.get(provider, "")
    if provider == "openai":
        return OpenAIChat(model)
    if provider in ("anthropic", "claude"):
        return AnthropicChat(model)
    if provider in ("gemini", "google"):
        return GeminiChat(model)
    if provider == "fake":
        return FakeChat()
    raise ValueError(f"Unknown LLM_PROVIDER: {settings.llm_provider}")

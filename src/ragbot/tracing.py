"""Optional Langfuse tracing. If LANGFUSE_* keys are not set, tracing is a no-op."""

from __future__ import annotations

import os
from contextlib import contextmanager


class _NoopSpan:
    def update(self, **_):
        pass


@contextmanager
def trace(name: str, **kwargs):
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        yield _NoopSpan()
        return
    try:
        from langfuse import get_client

        client = get_client()
    except Exception:
        yield _NoopSpan()
        return
    with client.start_as_current_span(name=name, **kwargs) as span:
        yield span
    client.flush()

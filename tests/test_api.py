from fastapi.testclient import TestClient

from ragbot import api
from ragbot.llm import FakeChat
from ragbot.pipeline import RAGPipeline


def test_ask_endpoint(pdf_dir, settings, embedder, monkeypatch):
    p = RAGPipeline(
        settings, llm=FakeChat(lambda s, u: "A thread is the smallest unit of CPU scheduling [1]."), embedder=embedder
    )
    p.ingest(pdf_dir)
    monkeypatch.setattr(api, "pipeline", lambda: p)
    client = TestClient(api.app)

    assert client.get("/health").json()["chunks"] > 0
    r = client.post("/ask", json={"question": "What is a thread?"})
    assert r.status_code == 200
    body = r.json()
    assert body["sources"][0]["citation"].startswith("OS.pdf")
    assert body["usage"]["retrieved"]

    assert client.post("/ask", json={"question": ""}).status_code == 422

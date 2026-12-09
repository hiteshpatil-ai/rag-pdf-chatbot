import numpy as np

from ragbot.index import HybridIndex
from ragbot.llm import FakeChat
from ragbot.retrieve import Retriever, expand_query, mmr, reciprocal_rank_fusion


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]], k=60)
    assert max(fused, key=fused.get) == 1  # rank 1 and 2 beats rank 3 and 1
    assert fused[4] < fused[2]


def test_mmr_skips_near_duplicates():
    q = np.array([1.0, 0.0])
    docs = np.array([[1.0, 0.0], [0.999, 0.045], [0.6, 0.8]], dtype=np.float32)
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    rel = np.array([1.0, 0.99, 0.5])
    assert mmr(q, docs, rel, k=2, lam=0.3) == [0, 2]
    assert mmr(q, docs, rel, k=2, lam=1.0) == [0, 1]  # pure relevance keeps the duplicate


def test_expand_query_parses_and_dedupes():
    llm = FakeChat(lambda s, u: 'Sure: ["deadlock conditions", "Deadlock Conditions?", "what causes deadlock"]')
    out = expand_query("deadlock conditions", llm, n=3)
    assert out[0] == "deadlock conditions"
    assert len(out) == len({q.lower() for q in out})


def test_expand_query_survives_garbage():
    assert expand_query("q", FakeChat(lambda s, u: "no json here"), n=2) == ["q"]


def test_hybrid_search_finds_right_page(pdf_dir, settings, embedder):
    idx = HybridIndex(embedder)
    idx.ingest_dir(pdf_dir, settings.chunk_lines, settings.chunk_overlap)
    hits = Retriever(idx, settings).search("Banker's algorithm safe state")
    top = hits[0].chunk
    assert (top.pdf, top.page) == ("OS.pdf", 2)
    assert "bm25" in hits[0].sources


def test_incremental_ingest(pdf_dir, settings, embedder, tmp_path):
    idx = HybridIndex(embedder)
    assert set(idx.ingest_dir(pdf_dir).values()) == {"added"}
    idx.save(settings.index_dir)
    again = HybridIndex.load(settings.index_dir, embedder)
    assert set(again.ingest_dir(pdf_dir).values()) == {"unchanged"}
    (pdf_dir / "HR.pdf").unlink()
    report = again.ingest_dir(pdf_dir)
    assert report["HR.pdf"] == "removed"
    assert all(c.pdf == "OS.pdf" for c in again.chunks)
    assert len(again.chunks) == again.vectors.shape[0]


def test_rate_limiter_waits_for_window():
    from ragbot.embeddings import RateLimiter

    t = [0.0]
    slept = []

    def sleep(s):
        slept.append(s)
        t[0] += s

    lim = RateLimiter(100, window=60, clock=lambda: t[0], sleep=sleep)
    assert lim.acquire(90) == 0
    t[0] = 10.0
    waited = lim.acquire(20)  # 110 > 100: must wait until the first batch leaves the window
    assert 49 < waited < 51 and t[0] >= 60


def test_retry_after_parses_gemini_message():
    from ragbot.embeddings import _retry_after

    assert _retry_after(Exception("429 RESOURCE_EXHAUSTED ... Please retry in 32.46s.")) > 32
    assert _retry_after(Exception("400 bad request")) is None


def test_ingest_saves_after_each_pdf(pdf_dir, settings, embedder):
    saves = []
    idx = HybridIndex(embedder)
    idx.save = lambda folder: saves.append(len(idx.manifest))
    idx.ingest_dir(pdf_dir, save_to=settings.index_dir)
    assert saves == [1, 2]

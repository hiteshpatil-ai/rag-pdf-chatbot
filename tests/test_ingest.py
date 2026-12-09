import pytest

from ragbot.ingest import chunk_pages, clean_lines, window


def test_window_overlap_covers_every_line():
    lines = [f"l{i}" for i in range(10)]
    spans = [(s, e) for s, e, _ in window(lines, size=4, overlap=1)]
    assert spans == [(0, 4), (3, 7), (6, 10)]
    covered = {i for s, e in spans for i in range(s, e)}
    assert covered == set(range(10))


@pytest.mark.parametrize("size,overlap", [(0, 0), (3, 3), (3, -1)])
def test_window_rejects_bad_params(size, overlap):
    with pytest.raises(ValueError):
        list(window(["a"], size, overlap))


def test_hyphen_join_keeps_line_numbers():
    out = clean_lines("deter-\nministic result\nnext")
    assert out[0] == "deterministic result"
    assert len(out) == 3  # line count preserved so citations stay correct


def test_chunk_metadata_is_one_based():
    chunks = chunk_pages("x.pdf", ["a\nb\nc\nd", "e"], size=2, overlap=0)
    first = chunks[0]
    assert (first.pdf, first.page, first.line_start, first.line_end) == ("x.pdf", 1, 1, 2)
    assert chunks[-1].page == 2
    assert first.citation == "x.pdf · p.1 · line 1"
    assert len({c.id for c in chunks}) == len(chunks)

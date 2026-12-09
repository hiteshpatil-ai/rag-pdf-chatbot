"""PDF -> line-addressed chunks.

Every chunk keeps (pdf, page, line_start, line_end) so any answer can be traced
back to an exact place in the source. Chunks use a sliding window with overlap,
so a fact that straddles a boundary still lands whole in at least one chunk.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

_WS = re.compile(r"[ \t]+")


@dataclass(frozen=True)
class Chunk:
    id: str
    pdf: str
    page: int
    line_start: int
    line_end: int
    text: str

    @property
    def citation(self) -> str:
        return f"{self.pdf} · p.{self.page} · line {self.line_start}"

    def to_dict(self) -> dict:
        return asdict(self)


def clean_lines(raw: str) -> list[str]:
    """Normalise whitespace and re-join words hyphenated across a line break."""
    lines = [_WS.sub(" ", ln).strip() for ln in raw.splitlines()]
    out: list[str] = []
    for ln in lines:
        if out and out[-1].endswith("-") and ln and ln[0].islower():
            out[-1] = out[-1][:-1] + ln
            out.append("")  # keep the line count stable so line numbers stay true
        else:
            out.append(ln)
    return out


def window(lines: list[str], size: int, overlap: int) -> Iterator[tuple[int, int, str]]:
    """Yield (start_index, end_index_exclusive, text) windows, skipping empty ones."""
    if size <= 0:
        raise ValueError("size must be > 0")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be in [0, size)")
    step = size - overlap
    for start in range(0, max(len(lines), 1), step):
        end = min(start + size, len(lines))
        text = "\n".join(ln for ln in lines[start:end] if ln).strip()
        if text:
            yield start, end, text
        if end >= len(lines):
            break


def chunk_pages(pdf_name: str, pages: Iterable[str], size: int = 10, overlap: int = 2) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page_no, raw in enumerate(pages, start=1):
        lines = clean_lines(raw or "")
        for start, end, text in window(lines, size, overlap):
            cid = hashlib.sha1(f"{pdf_name}|{page_no}|{start}|{text}".encode()).hexdigest()[:16]
            chunks.append(Chunk(cid, pdf_name, page_no, start + 1, end, text))
    return chunks


def read_pdf(path: Path) -> list[str]:
    from pypdf import PdfReader

    return [(p.extract_text() or "") for p in PdfReader(str(path)).pages]


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()

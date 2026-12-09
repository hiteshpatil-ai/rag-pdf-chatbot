from pathlib import Path

import pytest
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from ragbot.config import Settings
from ragbot.embeddings import HashEmbedder

OS_PAGES = [
    [
        "Operating Systems - Unit 3",
        "A process is a program in execution.",
        "Each process has its own address space.",
        "A thread is the smallest unit of CPU scheduling.",
        "Threads of one process share memory and open files.",
    ],
    [
        "Deadlock",
        "A deadlock needs four conditions to hold at the same time:",
        "mutual exclusion, hold and wait, no preemption and circular wait.",
        "The Banker's algorithm avoids deadlock by checking for a safe state.",
        "Round robin scheduling gives each process a fixed time quantum.",
    ],
]

HR_PAGES = [
    [
        "Leave Policy 2026",
        "Employees get 24 days of paid annual leave per year.",
        "Sick leave requires a medical certificate after 3 consecutive days.",
        "Unused annual leave of up to 5 days can be carried over.",
    ]
]


def write_pdf(path: Path, pages: list[list[str]]) -> None:
    c = canvas.Canvas(str(path), pagesize=A4)
    for lines in pages:
        y = 800
        for ln in lines:
            c.drawString(50, y, ln)
            y -= 18
        c.showPage()
    c.save()


@pytest.fixture
def pdf_dir(tmp_path: Path) -> Path:
    d = tmp_path / "pdfs"
    d.mkdir()
    write_pdf(d / "OS.pdf", OS_PAGES)
    write_pdf(d / "HR.pdf", HR_PAGES)
    return d


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        llm_provider="fake",
        embed_provider="hash",
        index_dir=tmp_path / "index",
        chunk_lines=3,
        chunk_overlap=1,
        top_k=3,
        candidates=10,
        multi_query=0,
        reranker="none",
        min_score=0.05,
    )


@pytest.fixture
def embedder() -> HashEmbedder:
    return HashEmbedder()

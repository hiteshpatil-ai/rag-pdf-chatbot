import re

from ragbot.answer import NOT_FOUND, support_ratio
from ragbot.llm import FakeChat
from ragbot.pipeline import RAGPipeline


def _pipeline(settings, embedder, reply):
    return RAGPipeline(settings, llm=FakeChat(reply), embedder=embedder)


def echo_first_passage(system, user):
    """Pretend LLM: copies the first sentence of passage [1] and cites it."""
    body = user.split("[1]", 1)[1].split("\n", 1)[1]
    return body.split("\n")[0] + " [1]"


def test_answer_cites_pdf_page_line(pdf_dir, settings, embedder):
    p = _pipeline(settings, embedder, echo_first_passage)
    p.ingest(pdf_dir)
    a = p.ask("How many days of paid annual leave?")
    assert not a.abstained and a.grounded
    assert a.sources[0].pdf == "HR.pdf"
    assert re.search(r"HR\.pdf · p\.1 · line \d+", a.render())


def test_model_not_found_becomes_abstain(pdf_dir, settings, embedder):
    p = _pipeline(settings, embedder, lambda s, u: "NOT_FOUND")
    p.ingest(pdf_dir)
    a = p.ask("Who won the 2011 cricket world cup?")
    assert a.abstained and a.text == NOT_FOUND


def test_fake_citations_are_rejected(pdf_dir, settings, embedder):
    p = _pipeline(settings, embedder, lambda s, u: "Leave is 99 days [42].")
    p.ingest(pdf_dir)
    a = p.ask("annual leave days")
    assert a.abstained and not a.grounded


def test_unsupported_sentence_is_flagged(pdf_dir, settings, embedder):
    p = _pipeline(settings, embedder, lambda s, u: "Quantum entanglement powers the payroll system [1].")
    p.ingest(pdf_dir)
    a = p.ask("annual leave days")
    assert not a.grounded and a.unsupported_sentences


def test_empty_index_abstains_without_llm_call(settings, embedder):
    calls = []
    p = _pipeline(settings, embedder, lambda s, u: calls.append(1) or "x [1]")
    assert p.ask("anything").abstained
    assert calls == []


def test_support_ratio():
    assert support_ratio("Employees get 24 days [1].", "Employees get 24 days of paid leave") == 1.0
    assert support_ratio("Mars has two moons [1].", "Employees get 24 days") == 0.0


def test_normalise_citation_variants():
    from ragbot.answer import normalise_citations

    assert normalise_citations("a [1, 2]. b [3-4]. c [Passage 5]. d [^6]. e 【7】") == "a [1][2]. b [3][4]. c [5]. d [6]. e [7]"
    assert normalise_citations("x (Source 2) and [1 and 3]") == "x [2] and [1][3]"
    assert normalise_citations("Regulation (2024) and (see 12)") == "Regulation (2024) and (see 12)"


def test_variant_citations_are_accepted(pdf_dir, settings, embedder):
    p = _pipeline(settings, embedder, lambda s, u: "Employees get 24 days of paid annual leave per year [Passage 1, 2].")
    p.ingest(pdf_dir)
    a = p.ask("How many days of paid annual leave?")
    assert not a.abstained
    assert [s.n for s in a.sources] == [1, 2]


def test_abstain_reason_is_reported(pdf_dir, settings, embedder):
    p = _pipeline(settings, embedder, lambda s, u: "Leave is 24 days.")
    p.ingest(pdf_dir)
    a = p.ask("annual leave days")
    assert a.abstained and "citation" in a.usage["abstain_reason"]
    assert a.usage["raw_output"] == "Leave is 24 days."

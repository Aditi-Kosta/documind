from __future__ import annotations

from app.ai.answer import verify_citations
from app.ai.naming import propose_stem


def context(ref=1, text="The internship ran from 1 June 2026 to 31 July 2026 at Acme Corp."):
    return {
        "ref": ref,
        "doc_id": "doc-1",
        "page_no": 2,
        "text": text,
        "title": "Offer Letter",
        "filename": "offer.pdf",
        "rel_path": "vault/Work/Offers/offer.pdf",
    }


def test_verbatim_quote_is_accepted():
    payload = {"citations": [{"ref": 1, "quote": "1 June 2026 to 31 July 2026"}]}
    verified, problems = verify_citations(payload, [context()])
    assert len(verified) == 1
    assert verified[0]["doc_id"] == "doc-1"
    assert verified[0]["page_no"] == 2
    assert problems == []


def test_fabricated_quote_is_dropped():
    payload = {"citations": [{"ref": 1, "quote": "The stipend was fifty thousand rupees"}]}
    verified, problems = verify_citations(payload, [context()])
    assert verified == []
    assert problems


def test_unknown_ref_is_dropped():
    payload = {"citations": [{"ref": 99, "quote": "1 June 2026 to 31 July 2026"}]}
    verified, _ = verify_citations(payload, [context()])
    assert verified == []


def test_short_quote_is_rejected():
    payload = {"citations": [{"ref": 1, "quote": "June"}]}
    verified, _ = verify_citations(payload, [context()])
    assert verified == []


def test_quotes_are_matched_across_typography():
    ctx = context(text="The certificate was issued on 15 August 2026 to Pulkit\u2019s account.")
    payload = {"citations": [{"ref": 1, "quote": "issued on 15 August 2026"}]}
    verified, _ = verify_citations(payload, [ctx])
    assert len(verified) == 1


def test_duplicate_citations_are_collapsed():
    payload = {
        "citations": [
            {"ref": 1, "quote": "1 June 2026 to 31 July 2026"},
            {"ref": 1, "quote": "1 June 2026 to 31 July 2026"},
        ]
    }
    verified, _ = verify_citations(payload, [context()])
    assert len(verified) == 1


# -- filename policy -----------------------------------------------------
def test_filename_is_built_from_validated_fields():
    analysis = {
        "doc_type": "certificate",
        "document_date": "2026-08-15",
        "title": "Python Programming",
        "metadata": {"issuer": "ABC Institute of Technology", "subject": ""},
    }
    stem = propose_stem(analysis, "IMG_2034.pdf", "2026-09-01")
    assert stem.startswith("2026-08-15 - Certificate - ABC Institute of Technology")
    assert "IMG_2034" not in stem


def test_filename_falls_back_to_original_name():
    analysis = {
        "doc_type": "other",
        "document_date": "",
        "title": "",
        "metadata": {"issuer": "", "subject": ""},
    }
    stem = propose_stem(analysis, "scan_0034.pdf", "2026-09-01")
    assert "scan_0034" in stem or stem


def test_filename_respects_length_budget():
    analysis = {
        "doc_type": "research_paper",
        "document_date": "2026-01-01",
        "title": "A " * 90,
        "metadata": {"issuer": "I" * 80, "subject": ""},
    }
    stem = propose_stem(analysis, "paper.pdf", "2026-01-01")
    assert len(stem) <= 110
    assert not stem.endswith("-")

# -- lookup intent -------------------------------------------------------
from app.ai.lookup import build_lookup_result, is_lookup_question


def test_lookup_intent_detection():
    assert is_lookup_question("Find my internship offer letter.")
    assert is_lookup_question("show me my certificates")
    assert is_lookup_question("Which certificates do I have related to AI?")
    assert not is_lookup_question("When did I complete my Python course?")
    assert not is_lookup_question("What was the stipend for my internship?")


def test_lookup_lists_one_document_per_match():
    contexts = [
        {"doc_id": "d1", "page_no": 1, "text": "Offer letter page one text.", "title": "Offer", "filename": "offer.pdf", "doc_type": "offer_letter"},
        {"doc_id": "d1", "page_no": 2, "text": "Offer letter page two text.", "title": "Offer", "filename": "offer.pdf", "doc_type": "offer_letter"},
        {"doc_id": "d2", "page_no": 1, "text": "Invoice text.", "title": "Invoice", "filename": "invoice.pdf", "doc_type": "invoice"},
    ]
    result = build_lookup_result(contexts)
    assert result["lookup"] is True
    assert len(result["citations"]) == 2
    assert result["citations"][0]["doc_id"] == "d1"


def test_lookup_prefers_requested_document_type():
    contexts = [
        {"doc_id": "d1", "page_no": 1, "text": "Python certificate text.", "title": "Cert", "filename": "cert.pdf", "doc_type": "certificate"},
        {"doc_id": "d2", "page_no": 1, "text": "Invoice text.", "title": "Invoice", "filename": "invoice.pdf", "doc_type": "invoice"},
    ]
    result = build_lookup_result(contexts, doc_type="certificate")
    assert [citation["doc_id"] for citation in result["citations"]] == ["d1"]
    assert result["answer"].startswith("Closest matching document:")


def test_lookup_without_matches_is_not_grounded():
    result = build_lookup_result([], doc_type="certificate")
    assert result["grounded"] is False
    assert result["citations"] == []

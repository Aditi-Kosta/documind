from __future__ import annotations

import pytest

from app.ai.schemas import parse_date, validate_analysis


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("2026-08-15", "2026-08-15"),
        ("15 August 2026", "2026-08-15"),
        ("August 15, 2026", "2026-08-15"),
        ("15/08/2026", "2026-08-15"),
        ("August 2026", "2026-08-01"),
        ("not a date", ""),
        ("", ""),
    ],
)
def test_parse_date(raw, expected):
    assert parse_date(raw) == expected


def base_payload(**overrides):
    payload = {
        "doc_type": "certificate",
        "category": "Certificates",
        "subcategory": "Programming",
        "title": "Python Programming Certificate",
        "summary": "A certificate of completion for a Python course.",
        "document_date": "15 August 2026",
        "confidence": 0.9,
    }
    payload.update(overrides)
    return payload


def test_validate_analysis_normalises_values():
    result = validate_analysis(base_payload(), fallback_title="fallback")
    assert result["doc_type"] == "certificate"
    assert result["category"] == "Certificates"
    assert result["subcategory"] == "Programming"
    assert result["document_date"] == "2026-08-15"
    assert result["confidence"] == pytest.approx(0.9)


def test_unknown_enums_fall_back_instead_of_failing():
    result = validate_analysis(
        base_payload(doc_type="sticker", category="Nonsense", subcategory="Nonsense"),
        fallback_title="fallback",
    )
    assert result["doc_type"] == "other"
    assert result["category"] == "Other"
    assert result["subcategory"] == "Other"
    assert any("doc_type" in warning for warning in result["warnings"])


def test_missing_summary_is_rejected():
    payload = base_payload()
    payload.pop("summary")
    with pytest.raises(ValueError):
        validate_analysis(payload, fallback_title="fallback")


def test_confidence_is_clamped():
    result = validate_analysis(base_payload(confidence=42), fallback_title="fallback")
    assert result["confidence"] == 1.0

    result = validate_analysis(base_payload(confidence="nonsense"), fallback_title="fallback")
    assert result["confidence"] == 0.0


def test_swapped_dates_are_corrected():
    result = validate_analysis(
        base_payload(start_date="2026-07-31", end_date="2026-06-01"),
        fallback_title="fallback",
    )
    assert result["metadata"]["start_date"] == "2026-06-01"
    assert result["metadata"]["end_date"] == "2026-07-31"


def test_title_falls_back_when_empty():
    result = validate_analysis(base_payload(title=""), fallback_title="original-name")
    assert result["title"] == "original-name"


def test_key_facts_are_capped():
    result = validate_analysis(
        base_payload(key_facts=[f"fact {i}" for i in range(20)]),
        fallback_title="fallback",
    )
    assert len(result["metadata"]["key_facts"]) == 6

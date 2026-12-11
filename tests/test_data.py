import pytest

from parliament_topics.data import clean_html, document, to_pgvector, to_row, validate

RECORD = {
    "number": "26.3484",
    "title": "Verbot des Zwangsschwimmtests",
    "submission": {"date": "2026-03-20", "language": "fr"},
    "texts": {
        "submittedText": "<p>Der Bundesrat wird beauftragt,</p><p>Tests zu&nbsp;verbieten.</p>",
        "statementOfReasons": None,
    },
    "authors": {"assemblyMembers": [{"party": {"shortName": "GRÜNE"}}], "organ": []},
    # Some entries come without a topic.
    "indexing": {
        "topics": [
            {"topic": {"name": "Gesundheit"}},
            {"topic": None},
            {"topic": {"name": "Umwelt"}},
        ]
    },
}


def test_clean_html_keeps_paragraphs():
    assert clean_html("<p>a &amp; b</p><p>c</p>") == "a & b\n\nc"
    assert clean_html(None) == ""


def test_to_row():
    row = to_row(RECORD)
    assert row["id"] == "26.3484"
    assert row["party"] == "GRÜNE"
    assert row["policy_areas"] == ["Gesundheit", "Umwelt"]
    assert row["text"] == "Der Bundesrat wird beauftragt,\n\nTests zu verbieten."
    assert row["reason"] == ""


def test_to_row_committee_has_no_party():
    record = {**RECORD, "authors": {"assemblyMembers": [], "organ": [{"name": "WAK-N"}]}}
    assert to_row(record)["party"] is None


def test_validate_rejects_duplicates():
    row = to_row(RECORD)
    with pytest.raises(ValueError, match="duplicate"):
        validate([row, row])


def test_document_skips_empty_parts():
    assert document("Titel", "Text", "") == "Titel\n\nText"


def test_to_pgvector():
    assert to_pgvector([0.5, -1.0]) == "[0.5,-1.0]"

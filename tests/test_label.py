import pytest

from parliament_topics.label import parse, prompt


def test_prompt_lists_keywords_and_titles():
    text = prompt(["strom", "netz"], ["Solarpflicht", "Netzausbau"])
    assert "Stichwörter: strom, netz" in text
    assert "- Solarpflicht\n- Netzausbau" in text


def test_parse_ignores_text_around_the_json():
    reply = 'Sure: {"label": "Solar power", "description": "About solar."} Done.'
    assert parse(reply) == {"label": "Solar power", "description": "About solar."}


def test_parse_fails_without_json():
    with pytest.raises(ValueError):
        parse("no idea")

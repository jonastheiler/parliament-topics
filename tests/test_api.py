from fastapi.testclient import TestClient

from parliament_topics.api import app, url


def test_url_turns_the_number_into_the_sites_id():
    assert url("24.3206").endswith("AffairId=20243206")


def test_classify_rejects_short_text_before_touching_the_database():
    response = TestClient(app).post("/classify", json={"text": "zu kurz"})
    assert response.status_code == 422


def test_ui_is_served():
    response = TestClient(app).get("/")
    assert response.status_code == 200
    assert "<title>parliament-topics</title>" in response.text

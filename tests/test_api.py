import pytest
from fastapi.testclient import TestClient

from api import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_predict_spam(client):
    response = client.post(
        "/predict",
        json={"message": "URGENT! You won free cash. Claim now!"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["label"] == "spam"
    assert 0 <= body["spam_probability"] <= 1
    assert set(body) == {"label", "spam_probability"}


def test_predict_ham(client):
    response = client.post(
        "/predict",
        json={"message": "Can you send me the report before our meeting?"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["label"] == "ham"
    assert 0 <= body["spam_probability"] <= 1


def test_surrounding_whitespace_does_not_change_prediction(client):
    plain = client.post("/predict", json={"message": "Free prize claim now"})
    padded = client.post("/predict", json={"message": "  Free prize claim now\n"})

    assert padded.status_code == 200
    assert padded.json() == plain.json()


@pytest.mark.parametrize("payload", [{}, {"message": ""}, {"message": "   \n"}])
def test_missing_or_blank_message_returns_422(client, payload):
    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    assert "detail" in response.json()


@pytest.mark.parametrize("message", [123, None, ["spam"], "x" * 5001])
def test_invalid_message_type_or_length_returns_422(client, message):
    response = client.post("/predict", json={"message": message})

    assert response.status_code == 422


def test_predict_rejects_wrong_method(client):
    assert client.get("/predict").status_code == 405


def test_openapi_documents_prediction_endpoint(client):
    response = client.get("/openapi.json")

    assert response.status_code == 200
    predict = response.json()["paths"]["/predict"]["post"]
    assert predict["responses"]["200"]["content"]["application/json"]
    assert predict["responses"]["422"]


def test_chatbot_page_is_served(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "<title>SMS Guard — Spam Detection Chat</title>" in response.text
    assert 'id="chat-form"' in response.text
    assert 'id="document-input"' in response.text
    assert 'accept=".txt,.md,.csv,text/plain,text/markdown,text/csv"' in response.text
    assert 'aria-live="polite"' in response.text


@pytest.mark.parametrize(
    ("url", "content_type", "content"),
    [
        ("/static/styles.css", "text/css", ".chat-card"),
        ("/static/app.js", "javascript", 'fetch("/predict"'),
    ],
)
def test_chatbot_assets_are_served(client, url, content_type, content):
    response = client.get(url)

    assert response.status_code == 200
    assert content_type in response.headers["content-type"]
    assert content in response.text

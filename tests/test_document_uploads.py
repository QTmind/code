import pytest
from fastapi.testclient import TestClient

import api
from document_store import DocumentStore


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "document_store", DocumentStore(tmp_path / "documents"))
    with TestClient(api.app) as test_client:
        yield test_client


def test_upload_and_list_document(client, tmp_path):
    response = client.post(
        "/documents",
        files={"file":("notes.txt", "Meeting notes for tomorrow.".encode(), "text/plain")},
    )

    assert response.status_code == 201
    document = response.json()
    assert document["filename"] == "notes.txt"
    assert document["size"] == len(b"Meeting notes for tomorrow.")
    assert document["characters"] == len("Meeting notes for tomorrow.")
    assert document["id"]
    stored_file = tmp_path / "documents" / f"{document['id']}.txt"
    assert stored_file.read_text(encoding="utf-8") == "Meeting notes for tomorrow."

    listed = client.get("/documents")
    assert listed.status_code == 200
    assert listed.json() == [document]


@pytest.mark.parametrize("filename", ["notes.md", "data.csv"])
def test_supported_document_types(client, filename):
    response = client.post(
        "/documents",
        files={"file":(filename, b"title,value\nnotes,1\n", "text/plain")},
    )

    assert response.status_code == 201
    assert response.json()["filename"] == filename


def test_rejects_unsupported_extension(client):
    response = client.post(
        "/documents",
        files={"file":("malware.exe", b"contents", "application/octet-stream")},
    )

    assert response.status_code == 415
    assert "Unsupported document type" in response.json()["detail"]


def test_rejects_empty_document(client):
    response = client.post(
        "/documents",
        files={"file":("empty.txt", b" \n", "text/plain")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Document cannot be empty."


def test_rejects_non_utf8_document(client):
    response = client.post(
        "/documents",
        files={"file":("invalid.txt", b"\xff\xfe", "text/plain")},
    )

    assert response.status_code == 415
    assert "UTF-8" in response.json()["detail"]


def test_rejects_oversized_document(client):
    response = client.post(
        "/documents",
        files={"file":("large.txt", b"x" * (api.MAX_DOCUMENT_SIZE + 1), "text/plain")},
    )

    assert response.status_code == 413
    assert "5 MB" in response.json()["detail"]


def test_requires_a_file(client):
    assert client.post("/documents").status_code == 422


def test_openapi_documents_upload_and_list_routes(client):
    paths = client.get("/openapi.json").json()["paths"]

    assert "post" in paths["/documents"]
    assert "get" in paths["/documents"]

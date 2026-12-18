import json

import pytest

from document_store import DocumentStore


def test_saved_document_and_metadata_survive_reload(tmp_path):
    directory = tmp_path / "documents"
    store = DocumentStore(directory)

    saved = store.save("notes.md", "# Notes\nRemember the meeting.".encode())

    assert saved["filename"] == "notes.md"
    assert saved["characters"] == len("# Notes\nRemember the meeting.")
    assert (directory / f"{saved['id']}.md").read_bytes() == b"# Notes\nRemember the meeting."
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    assert metadata == [saved]
    assert DocumentStore(directory).list() == [saved]


def test_filename_is_sanitized_before_storage(tmp_path):
    store = DocumentStore(tmp_path / "documents")

    saved = store.save("..\\outside\\notes.txt", b"Safe contents")

    assert saved["filename"] == "notes.txt"
    assert not (tmp_path / "outside").exists()
    assert len(list((tmp_path / "documents").glob("*.txt"))) == 1


def test_documents_are_listed_newest_first(tmp_path):
    store = DocumentStore(tmp_path / "documents")
    first = store.save("first.txt", b"First")
    second = store.save("second.txt", b"Second")
    first["uploaded_at"] = "2000-01-01T00:00:00+00:00"
    second["uploaded_at"] = "2001-01-01T00:00:00+00:00"

    assert [item["filename"] for item in store.list()] == ["second.txt", "first.txt"]


@pytest.mark.parametrize(
    ("filename", "content", "error"),
    [
        ("", b"text", ValueError),
        ("empty.txt", b"  \n", ValueError),
        ("invalid.txt", b"\xff\xfe", UnicodeDecodeError),
    ],
)
def test_invalid_documents_are_not_saved(tmp_path, filename, content, error):
    store = DocumentStore(tmp_path / "documents")

    with pytest.raises(error):
        store.save(filename, content)

    assert store.list() == []

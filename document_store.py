import json
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from uuid import uuid4


class DocumentStore:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.metadata_path = self.directory / "metadata.json"
        self._lock = Lock()
        self._documents = self._load_metadata()

    def _load_metadata(self):
        if not self.metadata_path.exists():
            return []
        documents = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        if not isinstance(documents, list):
            raise ValueError("Document metadata must contain a list.")
        return documents

    def _save_metadata(self):
        temporary_path = self.metadata_path.with_suffix(".tmp")
        temporary_path.write_text(
            json.dumps(self._documents, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        temporary_path.replace(self.metadata_path)

    def save(self, filename, content):
        filename = filename.replace("\\", "/").split("/")[-1].strip()[:255]
        if not filename:
            raise ValueError("Document filename cannot be empty.")

        text = content.decode("utf-8-sig")
        if not text.strip():
            raise ValueError("Document cannot be empty.")

        document_id = uuid4().hex
        suffix = Path(filename).suffix.lower()
        stored_path = self.directory / f"{document_id}{suffix}"
        document = {
            "id": document_id,
            "filename": filename,
            "size": len(content),
            "characters": len(text),
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
        }

        with self._lock:
            stored_path.write_bytes(content)
            self._documents.append(document)
            try:
                self._save_metadata()
            except OSError:
                self._documents.pop()
                stored_path.unlink(missing_ok=True)
                raise

        return document

    def list(self):
        with self._lock:
            return sorted(
                (document.copy() for document in self._documents),
                key=lambda document: document["uploaded_at"],
                reverse=True,
            )

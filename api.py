import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from document_store import DocumentStore
from sms_spam_detector import build_detector


BASE_DIR = Path(__file__).resolve().parent
ALLOWED_DOCUMENT_EXTENSIONS = {".txt", ".md", ".csv"}
MAX_DOCUMENT_SIZE = 5 * 1024 * 1024

app = FastAPI(
    title="SMS Spam Detector API",
    description="Classify SMS messages as legitimate (ham) or spam.",
    version="1.1.0",
)
detector, _ = build_detector()
document_store = DocumentStore(
    os.environ.get("SMS_DOCUMENTS_DIR", BASE_DIR / "data" / "documents")
)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


@app.get("/", include_in_schema=False)
def chatbot():
    return FileResponse(BASE_DIR / "static" / "index.html")


class PredictionRequest(BaseModel):
    message: str = Field(
        min_length=1,
        max_length=5000,
        examples=["Congratulations! Claim your free prize now!"],
    )

    @field_validator("message")
    @classmethod
    def validate_message(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("Message cannot be blank.")
        return value


class PredictionResponse(BaseModel):
    label: Literal["ham", "spam"]
    spam_probability: float = Field(ge=0.0, le=1.0)


class DocumentResponse(BaseModel):
    id: str
    filename: str
    size: int
    characters: int
    uploaded_at: str


@app.post("/predict", response_model=PredictionResponse)
def predict_message(request: PredictionRequest):
    prediction = detector.predict(request.message)
    return PredictionResponse(
        label=prediction.label,
        spam_probability=prediction.spam_probability,
    )


@app.get("/documents", response_model=list[DocumentResponse])
def list_documents():
    return document_store.list()


@app.post(
    "/documents",
    response_model=DocumentResponse,
    status_code=201,
)
async def upload_document(file: UploadFile = File(...)):
    filename = file.filename or ""
    if Path(filename).suffix.lower() not in ALLOWED_DOCUMENT_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Unsupported document type. Upload a TXT, Markdown, or CSV file.",
        )

    content = await file.read(MAX_DOCUMENT_SIZE + 1)
    await file.close()
    if len(content) > MAX_DOCUMENT_SIZE:
        raise HTTPException(status_code=413, detail="Document exceeds the 5 MB limit.")

    try:
        return document_store.save(filename, content)
    except UnicodeDecodeError as error:
        raise HTTPException(
            status_code=415,
            detail="Document must use UTF-8 text encoding.",
        ) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

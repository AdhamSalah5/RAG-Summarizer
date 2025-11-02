# main.py
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import Optional
from io import BytesIO
import docx  # python-docx


# make sure summarizer.py is in the same folder
from Summarizer import summarize_auto

# Optional: allow browser calls during local dev
try:
    from fastapi.middleware.cors import CORSMiddleware
except ImportError:
    CORSMiddleware = None

app = FastAPI(title="MS1 Summarizer API", version="1.0.0")

if CORSMiddleware:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],   # tighten in prod
        allow_methods=["*"],
        allow_headers=["*"],
    )

# -------- Models --------
class SummarizeRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Plain text to summarize")


# -------- Utilities: file -> text --------
def _extract_text_from_pdf(pdf_bytes: bytes) -> str:
    try:
        from pypdf import PdfReader
    except Exception as e:
        raise HTTPException(status_code=500, detail="pypdf not installed. pip install pypdf") from e

    reader = PdfReader(BytesIO(pdf_bytes))
    texts = []
    for page in reader.pages:
        try:
            texts.append(page.extract_text() or "")
        except Exception:
            texts.append("")
    text = "\n\n".join(texts).replace("\r", "\n").strip()
    return text

def _extract_text_from_docx(docx_bytes: bytes) -> str:
    try:
        import docx
    except Exception as e:
        raise HTTPException(status_code=500, detail="python-docx not installed. pip install python-docx") from e

    document = docx.Document(BytesIO(docx_bytes))
    text = "\n".join(p.text for p in document.paragraphs).replace("\r", "\n").strip()
    return text

def _extract_text_from_txt(txt_bytes: bytes) -> str:
    return txt_bytes.decode("utf-8", errors="ignore").replace("\r", "\n").strip()


# -------- Endpoints --------
@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/summarize-text")
def summarize_text_endpoint(payload: SummarizeRequest):
    result = summarize_text_endpoint(payload.text)
    return JSONResponse(result)

@app.post("/summarize-file")
async def summarize_file_endpoint(file: UploadFile = File(...)):
    filename = file.filename or "upload"
    suffix = (filename.split(".")[-1] or "").lower()

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")

    if suffix in ("pdf",):
        text = _extract_text_from_pdf(data)
    elif suffix in ("docx",):
        text = _extract_text_from_docx(data)
    elif suffix in ("txt", "md"):
        text = _extract_text_from_txt(data)
    else:
        raise HTTPException(status_code=400, detail="Unsupported file type. Use .pdf, .docx, or .txt")

    if not text.strip():
        raise HTTPException(
            status_code=422,
            detail="No readable text was extracted. If this is a scanned PDF, use OCR first."
        )

    result = summarize_auto(text)
    return JSONResponse(result)

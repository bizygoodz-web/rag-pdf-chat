"""
RAG PDF Chat — FastAPI server
Endpoints:
  POST /ingest      — upload a PDF and build the index
  POST /query       — ask a question, get an answer with citations
  GET  /health      — liveness check
  GET  /sources     — list ingested documents
"""

import os
import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from rag_pipeline import RAGPipeline

app = FastAPI(
    title="RAG PDF Chat API",
    description="Upload PDFs, ask questions, get cited answers. "
                "Built by Tiru K — github.com/bizygoodz-web",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global pipeline instance ──────────────────────────────────────────────────
pipeline: RAGPipeline | None = None
ingested_files: list[str] = []
INDEX_DIR = "data/index"


# ── Request / Response models ─────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    top_k: int = 5

class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[dict]
    model: str
    latency_s: float
    input_tokens: int
    output_tokens: int

class IngestResponse(BaseModel):
    message: str
    pages: int
    chunks: int
    files: list[str]

class HealthResponse(BaseModel):
    status: str
    index_ready: bool
    ingested_files: list[str]


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
def health():
    return {
        "status": "ok",
        "index_ready": pipeline is not None and pipeline._ingested,
        "ingested_files": ingested_files,
    }


@app.get("/sources")
def list_sources():
    if not pipeline or not pipeline._ingested:
        return {"sources": []}
    chunks = pipeline.vector_store.chunks
    by_source: dict[str, set] = {}
    for c in chunks:
        by_source.setdefault(c["source"], set()).add(c["page"])
    return {
        "sources": [
            {"file": k, "pages": sorted(v)}
            for k, v in by_source.items()
        ]
    }


@app.post("/ingest", response_model=IngestResponse)
async def ingest(files: list[UploadFile] = File(...)):
    global pipeline, ingested_files

    tmp_paths = []
    file_names = []

    try:
        os.makedirs("data/uploads", exist_ok=True)
        for upload in files:
            if not upload.filename.endswith((".pdf", ".txt")):
                raise HTTPException(400, f"Unsupported file: {upload.filename}. Use PDF or TXT.")
            dest = f"data/uploads/{upload.filename}"
            with open(dest, "wb") as f:
                shutil.copyfileobj(upload.file, f)
            tmp_paths.append(dest)
            file_names.append(upload.filename)

        pipeline = RAGPipeline()
        stats = pipeline.ingest(*tmp_paths, index_dir=INDEX_DIR)
        ingested_files = file_names

        return {
            "message": f"Successfully ingested {len(files)} file(s)",
            "pages": stats["pages"],
            "chunks": stats["chunks"],
            "files": file_names,
        }

    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if not pipeline or not pipeline._ingested:
        raise HTTPException(400, "No documents ingested. POST to /ingest first.")
    if not req.question.strip():
        raise HTTPException(400, "Question cannot be empty.")

    pipeline.retriever.top_k = req.top_k

    try:
        result = pipeline.query(req.question)
        return result
    except Exception as e:
        raise HTTPException(500, str(e))


# ── Dev server entrypoint ─────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)

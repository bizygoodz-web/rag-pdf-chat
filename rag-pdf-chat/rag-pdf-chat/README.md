# 🔍 RAG PDF Chat

> Upload any PDF. Ask questions in plain English. Get precise, cited answers — zero hallucination.

**Built by [Tiru K](https://github.com/bizygoodz-web)** | AI Engineer & Prompt Engineer

[![CI](https://github.com/bizygoodz-web/rag-pdf-chat/actions/workflows/ci.yml/badge.svg)](https://github.com/bizygoodz-web/rag-pdf-chat/actions)
![Python](https://img.shields.io/badge/python-3.11+-3776AB?logo=python&logoColor=white)
![Claude](https://img.shields.io/badge/LLM-Claude%20Sonnet-orange)
![FAISS](https://img.shields.io/badge/vector--store-FAISS-blueviolet)

---

## Architecture

```
PDF / TXT
   │
   ▼
[DocumentLoader]  ──  PyMuPDF page extraction
   │
   ▼
[TextChunker]     ──  Sliding-window, 400 tokens, 80-token overlap
   │
   ▼
[VectorStore]     ──  sentence-transformers (MiniLM-L6) + FAISS IndexFlatIP
   │
   ▼
[Retriever]       ──  Top-K cosine similarity search
   │
   ▼
[Generator]       ──  Claude Sonnet — grounded answer + [n] citations
   │
   ▼
 Answer + sources
```

## Features

- **Cited answers** — every claim tagged `[1]`, `[2]` back to the exact page
- **Grounded only** — system-prompted to refuse if info not in docs
- **REST API** — FastAPI server with `/ingest`, `/query`, `/health` endpoints
- **Eval harness** — measures answer relevance, citation rate, latency, faithfulness
- **Persistent index** — save & reload FAISS index, no re-embedding needed
- **CI pipeline** — GitHub Actions runs unit tests on every push

## Quick Start

```bash
# 1. Clone & install
git clone https://github.com/bizygoodz-web/rag-pdf-chat
cd rag-pdf-chat
pip install -r requirements.txt

# 2. Set your API key
cp .env.example .env
# edit .env and add ANTHROPIC_API_KEY=sk-ant-...

# 3. Chat with a PDF
python example.py --pdf yourfile.pdf

# 4. Or run the API server
cd src && uvicorn api:app --reload
```

## API Usage

```bash
# Ingest a PDF
curl -X POST http://localhost:8000/ingest \
  -F "files=@report.pdf"

# Ask a question
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the key findings?", "top_k": 5}'
```

Response:
```json
{
  "answer": "The report identifies three key findings [1][2]...",
  "sources": [
    {"rank": 1, "source": "report.pdf", "page": 4, "score": 0.847},
    {"rank": 2, "source": "report.pdf", "page": 7, "score": 0.821}
  ],
  "latency_s": 1.43,
  "input_tokens": 1820,
  "output_tokens": 312
}
```

## Run Evals

```bash
python evals/eval_pipeline.py --pdf yourfile.pdf
```

Outputs a scored report across 5 questions measuring:
`answer relevance` · `citation rate` · `faithfulness` · `latency` · `chunk relevance`

## Run Tests

```bash
pytest tests/ -v
```

## Project Structure

```
rag-pdf-chat/
├── src/
│   ├── rag_pipeline.py    # Core: Loader → Chunker → VectorStore → Retriever → Generator
│   └── api.py             # FastAPI REST server
├── evals/
│   └── eval_pipeline.py   # Evaluation harness (RAGAS-style metrics)
├── tests/
│   └── test_pipeline.py   # Unit tests (pytest)
├── example.py             # CLI quick-start
├── requirements.txt
└── .github/workflows/ci.yml
```

## Tech Stack

| Layer | Library |
|-------|---------|
| LLM | Anthropic Claude Sonnet |
| Embeddings | sentence-transformers (MiniLM-L6-v2) |
| Vector Store | FAISS (IndexFlatIP, cosine similarity) |
| PDF Parsing | PyMuPDF |
| API | FastAPI + Uvicorn |
| Testing | pytest |
| CI | GitHub Actions |

---

*Part of my AI engineering portfolio. See also: [resume-ai](https://github.com/bizygoodz-web/resume-ai)*

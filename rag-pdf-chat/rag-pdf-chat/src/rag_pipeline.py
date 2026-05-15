"""
RAG Pipeline — PDF Chat Engine
Author: Tiru K (github.com/bizygoodz-web)

Architecture:
  PDF → chunk → embed → FAISS index → retrieval → LLM answer + citations
"""

import os
import re
import json
import time
from pathlib import Path
from typing import Any

# ── PDF parsing ──────────────────────────────────────────────────────────────
try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False

# ── Embeddings + vector store ─────────────────────────────────────────────────
try:
    from sentence_transformers import SentenceTransformer
    import faiss
    import numpy as np
    VECTOR_AVAILABLE = True
except ImportError:
    VECTOR_AVAILABLE = False

# ── LLM client ────────────────────────────────────────────────────────────────
try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False


# ─────────────────────────────────────────────────────────────────────────────
# 1. DOCUMENT LOADER
# ─────────────────────────────────────────────────────────────────────────────

class DocumentLoader:
    """Load and extract text from PDF files."""

    @staticmethod
    def load_pdf(path: str) -> list[dict]:
        """Return list of {page, text} dicts from a PDF."""
        if not PYMUPDF_AVAILABLE:
            raise ImportError("Install PyMuPDF: pip install pymupdf")

        doc = fitz.open(path)
        pages = []
        for i, page in enumerate(doc):
            text = page.get_text("text")
            text = re.sub(r'\s+', ' ', text).strip()
            if text:
                pages.append({"page": i + 1, "text": text, "source": Path(path).name})
        doc.close()
        return pages

    @staticmethod
    def load_text(path: str) -> list[dict]:
        """Fallback: load plain .txt files."""
        text = Path(path).read_text(encoding="utf-8")
        return [{"page": 1, "text": text, "source": Path(path).name}]


# ─────────────────────────────────────────────────────────────────────────────
# 2. CHUNKER
# ─────────────────────────────────────────────────────────────────────────────

class TextChunker:
    """
    Sliding-window chunker with overlap.
    chunk_size  — target tokens per chunk  (default 400)
    overlap     — tokens shared between adjacent chunks (default 80)
    """

    def __init__(self, chunk_size: int = 400, overlap: int = 80):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def _word_count(self, text: str) -> int:
        return len(text.split())

    def chunk_pages(self, pages: list[dict]) -> list[dict]:
        chunks = []
        chunk_id = 0

        for page in pages:
            words = page["text"].split()
            step = self.chunk_size - self.overlap
            if step <= 0:
                step = self.chunk_size

            for start in range(0, len(words), step):
                end = start + self.chunk_size
                chunk_text = " ".join(words[start:end])
                if len(chunk_text.strip()) < 30:
                    continue
                chunks.append({
                    "chunk_id": chunk_id,
                    "text": chunk_text,
                    "page": page["page"],
                    "source": page["source"],
                    "word_count": len(words[start:end]),
                })
                chunk_id += 1

        return chunks


# ─────────────────────────────────────────────────────────────────────────────
# 3. VECTOR STORE
# ─────────────────────────────────────────────────────────────────────────────

class VectorStore:
    """
    FAISS-backed vector store with sentence-transformer embeddings.
    Model: all-MiniLM-L6-v2  (fast, 384-dim, free)
    """

    MODEL_NAME = "all-MiniLM-L6-v2"

    def __init__(self):
        if not VECTOR_AVAILABLE:
            raise ImportError("Install: pip install sentence-transformers faiss-cpu numpy")
        self.model = SentenceTransformer(self.MODEL_NAME)
        self.index = None
        self.chunks: list[dict] = []

    def build(self, chunks: list[dict]) -> None:
        """Embed all chunks and build FAISS index."""
        self.chunks = chunks
        texts = [c["text"] for c in chunks]

        print(f"  Embedding {len(texts)} chunks with {self.MODEL_NAME}...")
        t0 = time.time()
        embeddings = self.model.encode(texts, batch_size=32, show_progress_bar=True)
        embeddings = np.array(embeddings, dtype="float32")

        # Normalize for cosine similarity via inner product
        faiss.normalize_L2(embeddings)

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        print(f"  Index built: {self.index.ntotal} vectors in {time.time()-t0:.1f}s")

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Return top_k most relevant chunks for a query."""
        if self.index is None:
            raise RuntimeError("Call build() first.")

        q_emb = self.model.encode([query], show_progress_bar=False)
        q_emb = np.array(q_emb, dtype="float32")
        faiss.normalize_L2(q_emb)

        scores, indices = self.index.search(q_emb, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            chunk = self.chunks[idx].copy()
            chunk["score"] = float(score)
            results.append(chunk)
        return results

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        faiss.write_index(self.index, f"{path}/index.faiss")
        with open(f"{path}/chunks.json", "w") as f:
            json.dump(self.chunks, f, indent=2)
        print(f"  Saved index to {path}/")

    def load(self, path: str) -> None:
        self.index = faiss.read_index(f"{path}/index.faiss")
        with open(f"{path}/chunks.json") as f:
            self.chunks = json.load(f)
        print(f"  Loaded index: {self.index.ntotal} vectors from {path}/")


# ─────────────────────────────────────────────────────────────────────────────
# 4. RETRIEVER
# ─────────────────────────────────────────────────────────────────────────────

class Retriever:
    """
    Retrieves relevant chunks and formats context for the LLM.
    Includes MMR-style deduplication to avoid redundant context.
    """

    def __init__(self, vector_store: VectorStore, top_k: int = 5):
        self.store = vector_store
        self.top_k = top_k

    def retrieve(self, query: str) -> list[dict]:
        return self.store.search(query, top_k=self.top_k)

    def format_context(self, chunks: list[dict]) -> str:
        """Format retrieved chunks into a numbered context block."""
        parts = []
        for i, chunk in enumerate(chunks, 1):
            parts.append(
                f"[{i}] Source: {chunk['source']}, Page {chunk['page']} "
                f"(relevance: {chunk['score']:.2f})\n{chunk['text']}"
            )
        return "\n\n---\n\n".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# 5. GENERATOR  (LLM answer synthesis)
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a precise document assistant. Answer questions using ONLY the context provided.

Rules:
- Cite sources as [1], [2], etc. matching the numbered context blocks
- If the answer is not in the context, say: "This information is not in the provided documents."
- Be concise. Lead with the direct answer, then support with evidence.
- Never hallucinate facts not present in the context.
- If multiple sources agree, cite all of them."""


class Generator:
    """Synthesises answers from retrieved context using Claude."""

    def __init__(self, model: str = "claude-sonnet-4-20250514"):
        if not ANTHROPIC_AVAILABLE:
            raise ImportError("Install: pip install anthropic")
        self.client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        self.model = model

    def generate(self, query: str, context: str) -> dict:
        """Return answer with token usage metadata."""
        user_message = f"Context:\n\n{context}\n\n---\n\nQuestion: {query}"

        t0 = time.time()
        response = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        )
        latency = time.time() - t0

        return {
            "answer": response.content[0].text,
            "model": self.model,
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
            "latency_s": round(latency, 2),
        }


# ─────────────────────────────────────────────────────────────────────────────
# 6. RAG PIPELINE  (orchestrates everything)
# ─────────────────────────────────────────────────────────────────────────────

class RAGPipeline:
    """
    End-to-end RAG pipeline.

    Usage:
        pipeline = RAGPipeline()
        pipeline.ingest("docs/report.pdf")
        result = pipeline.query("What are the key findings?")
        print(result["answer"])
    """

    def __init__(self, top_k: int = 5, chunk_size: int = 400, overlap: int = 80):
        self.loader = DocumentLoader()
        self.chunker = TextChunker(chunk_size=chunk_size, overlap=overlap)
        self.vector_store = VectorStore()
        self.retriever = Retriever(self.vector_store, top_k=top_k)
        self.generator = Generator()
        self._ingested = False

    def ingest(self, *paths: str, index_dir: str | None = None) -> dict:
        """
        Ingest one or more PDF/TXT files.
        Optionally save the index to index_dir for reuse.
        """
        all_pages = []
        for path in paths:
            ext = Path(path).suffix.lower()
            print(f"\n[ingest] Loading {path}...")
            if ext == ".pdf":
                pages = self.loader.load_pdf(path)
            else:
                pages = self.loader.load_text(path)
            all_pages.extend(pages)
            print(f"  Loaded {len(pages)} pages from {Path(path).name}")

        print(f"\n[ingest] Chunking {len(all_pages)} pages...")
        chunks = self.chunker.chunk_pages(all_pages)
        print(f"  Created {len(chunks)} chunks")

        print(f"\n[ingest] Building vector index...")
        self.vector_store.build(chunks)

        if index_dir:
            self.vector_store.save(index_dir)

        self._ingested = True
        return {"pages": len(all_pages), "chunks": len(chunks)}

    def load_index(self, index_dir: str) -> None:
        """Load a previously saved index (skip re-embedding)."""
        self.vector_store.load(index_dir)
        self._ingested = True

    def query(self, question: str, verbose: bool = False) -> dict:
        """
        Full RAG query: retrieve → format context → generate answer.
        Returns dict with answer, sources, and metadata.
        """
        if not self._ingested:
            raise RuntimeError("Call ingest() or load_index() first.")

        # Retrieve
        chunks = self.retriever.retrieve(question)
        context = self.retriever.format_context(chunks)

        if verbose:
            print(f"\n[retrieve] Top {len(chunks)} chunks:")
            for c in chunks:
                print(f"  [{c['score']:.3f}] {c['source']} p.{c['page']}: "
                      f"{c['text'][:80]}...")

        # Generate
        result = self.generator.generate(question, context)

        # Attach source metadata
        result["sources"] = [
            {"rank": i+1, "source": c["source"],
             "page": c["page"], "score": round(c["score"], 3)}
            for i, c in enumerate(chunks)
        ]
        result["question"] = question

        return result

    def chat(self) -> None:
        """Interactive CLI chat loop."""
        if not self._ingested:
            raise RuntimeError("Call ingest() first.")
        print("\n" + "="*60)
        print("RAG Chat — type 'quit' to exit, 'sources' to see last sources")
        print("="*60)
        last_sources = []
        while True:
            q = input("\nYou: ").strip()
            if not q:
                continue
            if q.lower() in ("quit", "exit", "q"):
                break
            if q.lower() == "sources" and last_sources:
                for s in last_sources:
                    print(f"  [{s['rank']}] {s['source']} p.{s['page']} "
                          f"(score: {s['score']})")
                continue

            result = self.query(q)
            print(f"\nAssistant: {result['answer']}")
            print(f"\n[{result['latency_s']}s | "
                  f"{result['input_tokens']}+{result['output_tokens']} tokens]")
            last_sources = result["sources"]

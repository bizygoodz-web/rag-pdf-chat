"""
Unit tests for RAG pipeline components.
Run: pytest tests/ -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pytest
from rag_pipeline import DocumentLoader, TextChunker


class TestTextChunker:

    def _make_pages(self, texts):
        return [{"page": i+1, "text": t, "source": "test.txt"}
                for i, t in enumerate(texts)]

    def test_basic_chunking(self):
        chunker = TextChunker(chunk_size=10, overlap=2)
        pages = self._make_pages(["word " * 30])
        chunks = chunker.chunk_pages(pages)
        assert len(chunks) > 1
        for c in chunks:
            assert "text" in c
            assert "chunk_id" in c

    def test_chunk_ids_sequential(self):
        chunker = TextChunker(chunk_size=20, overlap=5)
        pages = self._make_pages(["word " * 100])
        chunks = chunker.chunk_pages(pages)
        ids = [c["chunk_id"] for c in chunks]
        assert ids == list(range(len(ids)))

    def test_overlap_creates_more_chunks(self):
        text = "word " * 50
        no_ov = TextChunker(chunk_size=10, overlap=0)
        with_ov = TextChunker(chunk_size=10, overlap=5)
        pages = self._make_pages([text])
        assert len(with_ov.chunk_pages(pages)) >= len(no_ov.chunk_pages(pages))

    def test_short_text_single_chunk(self):
        chunker = TextChunker(chunk_size=400, overlap=80)
        pages = self._make_pages(["This document contains just enough words to pass the minimum character filter and form one single chunk."])
        assert len(chunker.chunk_pages(pages)) == 1

    def test_empty_pages_ignored(self):
        chunker = TextChunker(chunk_size=10, overlap=2)
        pages = self._make_pages(["", "   ", "real content here with enough words to chunk"])
        chunks = chunker.chunk_pages(pages)
        for c in chunks:
            assert len(c["text"].strip()) >= 30

    def test_source_preserved(self):
        chunker = TextChunker(chunk_size=10, overlap=0)
        pages = [{"page": 1, "text": "word " * 30, "source": "my_doc.pdf"}]
        for c in chunker.chunk_pages(pages):
            assert c["source"] == "my_doc.pdf"

    def test_word_count_field(self):
        chunker = TextChunker(chunk_size=10, overlap=0)
        pages = self._make_pages(["word " * 30])
        for c in chunker.chunk_pages(pages):
            assert c["word_count"] > 0

    def test_chunk_text_subset_of_original(self):
        chunker = TextChunker(chunk_size=20, overlap=5)
        full_text = "alpha beta gamma delta epsilon zeta eta theta iota kappa " * 5
        pages = [{"page": 1, "text": full_text, "source": "x.txt"}]
        original_words = set(full_text.split())
        for c in chunker.chunk_pages(pages):
            for word in c["text"].split():
                assert word in original_words


class TestDocumentLoader:

    def test_load_text_file(self, tmp_path):
        f = tmp_path / "doc.txt"
        f.write_text("Hello world. This is a test document.")
        pages = DocumentLoader.load_text(str(f))
        assert len(pages) == 1
        assert "Hello world" in pages[0]["text"]
        assert pages[0]["source"] == "doc.txt"

    def test_consistent_chunking(self):
        chunker = TextChunker(chunk_size=50, overlap=10)
        text = ("The quick brown fox jumps over the lazy dog. " * 20)
        pages = [{"page": 1, "text": text, "source": "test.pdf"}]
        a = chunker.chunk_pages(pages)
        b = chunker.chunk_pages(pages)
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert x["text"] == y["text"]

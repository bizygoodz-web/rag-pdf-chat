"""
Quick-start example — run this to test the full RAG pipeline end-to-end.

Usage:
    export ANTHROPIC_API_KEY=sk-ant-...
    python example.py --pdf path/to/your/document.pdf
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, "src")
from rag_pipeline import RAGPipeline


def main():
    parser = argparse.ArgumentParser(description="RAG PDF Chat — quick start")
    parser.add_argument("--pdf", required=True, help="PDF file to chat with")
    parser.add_argument("--question", "-q", default=None,
                        help="Single question (omit for interactive chat)")
    parser.add_argument("--top-k", type=int, default=5,
                        help="Number of chunks to retrieve per query")
    parser.add_argument("--save-index", default=None,
                        help="Directory to save the index for reuse")
    args = parser.parse_args()

    if not Path(args.pdf).exists():
        print(f"Error: file not found: {args.pdf}")
        sys.exit(1)

    pipeline = RAGPipeline(top_k=args.top_k)

    print(f"\nIngesting: {args.pdf}")
    stats = pipeline.ingest(args.pdf, index_dir=args.save_index)
    print(f"Ready: {stats['pages']} pages, {stats['chunks']} chunks\n")

    if args.question:
        result = pipeline.query(args.question, verbose=True)
        print(f"\nQuestion: {result['question']}")
        print(f"\nAnswer:\n{result['answer']}")
        print(f"\nSources used:")
        for s in result["sources"]:
            print(f"  [{s['rank']}] {s['source']} — page {s['page']} "
                  f"(relevance {s['score']})")
        print(f"\n[{result['latency_s']}s | "
              f"{result['input_tokens']}+{result['output_tokens']} tokens]")
    else:
        pipeline.chat()


if __name__ == "__main__":
    main()

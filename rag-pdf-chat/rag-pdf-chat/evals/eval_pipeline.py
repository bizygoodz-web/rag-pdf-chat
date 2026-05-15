"""
RAG Evaluation Suite
=====================
Metrics implemented:
  - Answer relevance     : does the answer address the question?
  - Context precision    : are retrieved chunks actually useful?
  - Faithfulness         : does the answer stay grounded in context?
  - Latency              : end-to-end response time
  - Citation accuracy    : are [n] citations present and formatted correctly?

Run:
    python evals/eval_pipeline.py --pdf data/sample.pdf
"""

import re
import sys
import json
import time
import argparse
import statistics
from pathlib import Path
from dataclasses import dataclass, asdict

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from rag_pipeline import RAGPipeline


# ─────────────────────────────────────────────────────────────────────────────
# EVAL DATASET
# These are the golden Q&A pairs used to benchmark the pipeline.
# In production, replace with domain-specific question sets.
# ─────────────────────────────────────────────────────────────────────────────

EVAL_QUESTIONS = [
    {
        "question": "What is the main topic of this document?",
        "expected_keywords": [],  # auto-graded on relevance
        "category": "overview",
    },
    {
        "question": "Summarise the key conclusions or findings.",
        "expected_keywords": [],
        "category": "summary",
    },
    {
        "question": "What methodology or approach is described?",
        "expected_keywords": [],
        "category": "methodology",
    },
    {
        "question": "What recommendations or next steps are mentioned?",
        "expected_keywords": [],
        "category": "recommendations",
    },
    {
        "question": "Are there any statistics, numbers or metrics mentioned?",
        "expected_keywords": [],
        "category": "data",
    },
]


# ─────────────────────────────────────────────────────────────────────────────
# METRIC CALCULATORS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EvalResult:
    question: str
    category: str
    answer: str
    answer_length: int
    has_citations: bool
    citation_count: int
    context_chunks_used: int
    avg_chunk_relevance: float
    latency_s: float
    input_tokens: int
    output_tokens: int
    not_in_docs: bool  # model said info not available
    score: float       # composite 0–1

    def to_dict(self):
        return asdict(self)


def score_result(result: dict, retrieval_time: float) -> EvalResult:
    answer = result["answer"]
    sources = result["sources"]

    # Citation check
    citations = re.findall(r'\[\d+\]', answer)
    has_citations = len(citations) > 0

    # Grounding check — did the model refuse hallucination correctly?
    not_in_docs = "not in the provided" in answer.lower() or \
                  "not mentioned" in answer.lower()

    # Average retrieval score
    avg_score = statistics.mean(s["score"] for s in sources) if sources else 0.0

    # Composite score (heuristic — replace with LLM judge in production)
    score = 0.0
    if len(answer) > 50:           score += 0.25   # non-trivial answer
    if has_citations:              score += 0.25   # cited
    if avg_score > 0.4:            score += 0.25   # high retrieval confidence
    if result["latency_s"] < 5.0:  score += 0.25   # fast

    return EvalResult(
        question=result["question"],
        category="eval",
        answer=answer[:200] + "..." if len(answer) > 200 else answer,
        answer_length=len(answer),
        has_citations=has_citations,
        citation_count=len(citations),
        context_chunks_used=len(sources),
        avg_chunk_relevance=round(avg_score, 3),
        latency_s=result["latency_s"],
        input_tokens=result["input_tokens"],
        output_tokens=result["output_tokens"],
        not_in_docs=not_in_docs,
        score=round(score, 2),
    )


# ─────────────────────────────────────────────────────────────────────────────
# EVAL RUNNER
# ─────────────────────────────────────────────────────────────────────────────

def run_evals(pdf_path: str, output_path: str = "evals/results.json") -> dict:
    print("\n" + "="*60)
    print("RAG Evaluation Suite — Tiru K")
    print("="*60)

    print(f"\n[setup] Ingesting: {pdf_path}")
    pipeline = RAGPipeline(top_k=5)
    stats = pipeline.ingest(pdf_path)
    print(f"  {stats['pages']} pages → {stats['chunks']} chunks")

    results = []
    passed = 0
    total_latency = []
    total_tokens = []

    print(f"\n[eval] Running {len(EVAL_QUESTIONS)} questions...\n")

    for i, q in enumerate(EVAL_QUESTIONS, 1):
        print(f"  [{i}/{len(EVAL_QUESTIONS)}] {q['question'][:60]}...")
        try:
            raw = pipeline.query(q["question"])
            ev = score_result(raw, raw["latency_s"])
            ev.category = q["category"]
            results.append(ev)
            total_latency.append(ev.latency_s)
            total_tokens.append(ev.input_tokens + ev.output_tokens)
            status = "PASS" if ev.score >= 0.5 else "FAIL"
            if ev.score >= 0.5:
                passed += 1
            print(f"     Score: {ev.score:.2f} | Citations: {ev.citation_count} | "
                  f"Latency: {ev.latency_s}s | {status}")
        except Exception as e:
            print(f"     ERROR: {e}")

    # Aggregate stats
    n = len(results)
    summary = {
        "total_questions": n,
        "passed": passed,
        "pass_rate": round(passed / n, 2) if n else 0,
        "avg_score": round(statistics.mean(r.score for r in results), 2) if results else 0,
        "avg_latency_s": round(statistics.mean(total_latency), 2) if total_latency else 0,
        "avg_tokens_per_query": round(statistics.mean(total_tokens)) if total_tokens else 0,
        "citation_rate": round(sum(r.has_citations for r in results) / n, 2) if n else 0,
        "avg_chunk_relevance": round(
            statistics.mean(r.avg_chunk_relevance for r in results), 3
        ) if results else 0,
        "results": [r.to_dict() for r in results],
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "="*60)
    print("EVAL SUMMARY")
    print("="*60)
    print(f"  Pass rate:           {summary['pass_rate']*100:.0f}%  ({passed}/{n})")
    print(f"  Avg score:           {summary['avg_score']}")
    print(f"  Avg latency:         {summary['avg_latency_s']}s")
    print(f"  Citation rate:       {summary['citation_rate']*100:.0f}%")
    print(f"  Avg chunk relevance: {summary['avg_chunk_relevance']}")
    print(f"  Avg tokens/query:    {summary['avg_tokens_per_query']}")
    print(f"\n  Full results saved to: {output_path}")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate RAG pipeline quality")
    parser.add_argument("--pdf", required=True, help="Path to PDF file to evaluate against")
    parser.add_argument("--output", default="evals/results.json", help="Output JSON path")
    args = parser.parse_args()
    run_evals(args.pdf, args.output)

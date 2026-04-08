#!/usr/bin/env python3
"""
Batch Evaluation Runner for NASA RAG Pipeline

Loads test_questions.json, runs each question through the full
retrieve → generate → evaluate pipeline, and produces a summary
report with per-question scores and aggregate statistics.

Usage:
    python batch_evaluator.py --openai-key sk-... --chroma-dir ./chroma_db_openai
    python batch_evaluator.py --openai-key sk-... --output results.json
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import rag_client
import llm_client
import ragas_evaluator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler("batch_evaluation.log"), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


def build_retrieve_fn(collection, n_results: int = 3):
    """Return a callable(query) → (contexts, metadatas) bound to a collection."""

    def _retrieve(query: str) -> Tuple[List[str], List[Dict]]:
        results = rag_client.retrieve_documents(collection, query, n_results=n_results)
        if results and results.get("documents") and results["documents"][0]:
            docs = results["documents"][0]
            metas = results["metadatas"][0] if results.get("metadatas") else [{}] * len(docs)
            # Filter out any empty strings
            filtered = [(d, m) for d, m in zip(docs, metas) if d and d.strip()]
            if filtered:
                return [d for d, m in filtered], [m for d, m in filtered]
        # Return a placeholder so evaluation doesn't crash
        return ["No relevant documents found."], [{}]

    return _retrieve


def build_generate_fn(openai_key: str, model: str = "gpt-3.5-turbo"):
    """Return a callable(query, context) → answer."""

    def _generate(query: str, context: str) -> str:
        return llm_client.generate_response(
            openai_key=openai_key,
            user_message=query,
            context=context,
            conversation_history=[],
            model=model,
        )

    return _generate


def print_report(results: Dict):
    """Pretty-print the evaluation report to stdout."""
    print("\n" + "=" * 70)
    print("  NASA RAG BATCH EVALUATION REPORT")
    print("=" * 70)

    # Per-question results
    for entry in results["per_question"]:
        print(f"\n--- [{entry['id']}] {entry['category'].upper()} ---")
        print(f"  Q: {entry['question']}")
        answer_preview = (entry.get("answer") or "")[:200]
        print(f"  A: {answer_preview}{'...' if len(entry.get('answer','')) > 200 else ''}")

        scores = entry.get("scores", {})
        if "error" in scores:
            print(f"  ⚠  Error: {scores['error']}")
        else:
            for metric, value in scores.items():
                if isinstance(value, (int, float)):
                    if value >= 0:
                        bar = "█" * int(value * 20) + "░" * (20 - int(value * 20))
                        label = "✅" if value >= 0.8 else ("⚠️" if value >= 0.6 else "❌")
                    else:
                        bar = "  [failed]"
                        label = "⚠️"
                    print(f"  {label} {metric:25s} {value:6.3f}  {bar}")

    # Aggregate
    print("\n" + "=" * 70)
    print("  AGGREGATE SCORES")
    print("=" * 70)
    agg = results.get("aggregate", {})
    if not agg:
        print("  No valid scores to aggregate.")
    else:
        print(f"  {'Metric':25s} {'Mean':>8s} {'Min':>8s} {'Max':>8s} {'Count':>6s}")
        print(f"  {'-'*25} {'-'*8} {'-'*8} {'-'*8} {'-'*6}")
        for metric, stats in agg.items():
            print(
                f"  {metric:25s} {stats['mean']:8.3f} {stats['min']:8.3f} "
                f"{stats['max']:8.3f} {stats['count']:6.0f}"
            )

    # Overall RAGAS-style harmonic mean of the two core metrics
    faith = agg.get("faithfulness", {}).get("mean")
    relev = agg.get("response_relevancy", {}).get("mean")
    if faith and relev and faith > 0 and relev > 0:
        harmonic = 2 / (1 / faith + 1 / relev)
        print(f"\n  Harmonic mean (faithfulness + relevancy): {harmonic:.3f}")
        if harmonic >= 0.9:
            print("  → Production-ready")
        elif harmonic >= 0.8:
            print("  → Good — minor improvements recommended")
        elif harmonic >= 0.7:
            print("  → Acceptable — needs improvement before production")
        else:
            print("  → Below threshold — significant issues to address")

    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Batch evaluate the NASA RAG pipeline")
    parser.add_argument("--openai-key", default=os.getenv("OPENAI_API_KEY"), help="OpenAI API key")
    parser.add_argument("--chroma-dir", default="./chroma_db_openai", help="ChromaDB directory")
    parser.add_argument("--collection", default="nasa_space_missions_text", help="Collection name")
    parser.add_argument("--test-file", default="test_questions.json", help="Path to test questions")
    parser.add_argument("--n-results", type=int, default=3, help="Docs to retrieve per query")
    parser.add_argument("--model", default="gpt-3.5-turbo", help="OpenAI model for generation")
    parser.add_argument("--output", default=None, help="Save results JSON to this path")

    args = parser.parse_args()

    if not args.openai_key:
        logger.error("No OpenAI key. Pass --openai-key or set OPENAI_API_KEY.")
        sys.exit(1)

    # ---- load test questions -------------------------------------------
    questions = ragas_evaluator.load_test_questions(args.test_file)
    if not questions:
        logger.error(f"No questions loaded from {args.test_file}")
        sys.exit(1)
    logger.info(f"Loaded {len(questions)} test questions from {args.test_file}")

    # ---- initialize RAG ------------------------------------------------
    logger.info(f"Connecting to ChromaDB at {args.chroma_dir} / {args.collection}")
    try:
        collection = rag_client.initialize_rag_system(args.chroma_dir, args.collection)
    except Exception as e:
        logger.error(f"Failed to connect to ChromaDB: {e}")
        sys.exit(1)

    # ---- build pipeline functions --------------------------------------
    retrieve_fn = build_retrieve_fn(collection, n_results=args.n_results)
    generate_fn = build_generate_fn(args.openai_key, model=args.model)

    # ---- run batch evaluation ------------------------------------------
    logger.info("Starting batch evaluation...")
    results = ragas_evaluator.evaluate_batch(
        questions=questions,
        retrieve_fn=retrieve_fn,
        generate_fn=generate_fn,
        openai_api_key=args.openai_key,
    )

    # ---- output --------------------------------------------------------
    print_report(results)

    if args.output:
        output_data = {
            "per_question": [
                {k: v for k, v in entry.items() if k != "contexts"}
                for entry in results["per_question"]
            ],
            "aggregate": results["aggregate"],
        }
        Path(args.output).write_text(json.dumps(output_data, indent=2))
        logger.info(f"Results saved to {args.output}")

    logger.info("Batch evaluation complete.")


if __name__ == "__main__":
    main()
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from typing import Dict, List, Optional, Any
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# RAGAS imports
try:
    from ragas import SingleTurnSample
    from ragas.metrics import (
        BleuScore,
        NonLLMContextPrecisionWithReference,
        ResponseRelevancy,
        Faithfulness,
        RougeScore,
    )
    from ragas import evaluate
    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False


async def _score_metric(metric, sample) -> float:
    """Helper to score a single metric and handle errors."""
    try:
        return await metric.single_turn_ascore(sample)
    except Exception as e:
        logger.warning(f"{metric.__class__.__name__} failed: {e}")
        return -1.0


def evaluate_response_quality(
    question: str,
    answer: str,
    contexts: List[str],
    openai_api_key: Optional[str] = None,
    ground_truth: Optional[str] = None,
) -> Dict[str, float]:
    """Evaluate response quality using RAGAS metrics.

    Args:
        question:       The user's original question.
        answer:         The RAG-generated answer.
        contexts:       The retrieved context chunks that were sent to the LLM.
        openai_api_key: Optional key; falls back to OPENAI_API_KEY env var.
        ground_truth:   Optional reference answer (enables precision metric).

    Returns:
        Dictionary mapping metric names to scores (0-1, or -1 on error).
    """
    if not RAGAS_AVAILABLE:
        return {"error": "RAGAS library is not installed"}

    # Input validation — return clear error instead of crashing
    if not question or not isinstance(question, str) or not question.strip():
        return {"error": "question must be a non-empty string"}
    if not answer or not isinstance(answer, str) or not answer.strip():
        return {"error": "answer must be a non-empty string"}
    if not contexts or not isinstance(contexts, list) or all(not c.strip() for c in contexts):
        return {"error": "contexts must be a non-empty list of strings"}

    import asyncio

    # 1. Create the evaluator LLM and embeddings
    evaluator_llm = LangchainLLMWrapper(
        ChatOpenAI(model="gpt-3.5-turbo", api_key=openai_api_key)
    )
    evaluator_embeddings = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(model="text-embedding-3-small", api_key=openai_api_key)
    )

    # 2. Instantiate each metric
    faithfulness = Faithfulness(llm=evaluator_llm)
    response_relevancy = ResponseRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings)
    bleu = BleuScore()
    rouge = RougeScore()

    # 3. Build a SingleTurnSample
    sample_kwargs: Dict[str, Any] = dict(
        user_input=question,
        response=answer,
        retrieved_contexts=contexts,
    )
    if ground_truth:
        sample_kwargs["reference"] = ground_truth

    sample = SingleTurnSample(**sample_kwargs)

    # 4. Score every metric
    async def _run_all():
        scores: Dict[str, float] = {
            "faithfulness": await _score_metric(faithfulness, sample),
            "response_relevancy": await _score_metric(response_relevancy, sample),
            "bleu_score": await _score_metric(bleu, sample),
            "rouge_score": await _score_metric(rouge, sample),
        }
        if ground_truth:
            precision = NonLLMContextPrecisionWithReference()
            scores["context_precision"] = await _score_metric(precision, sample)
        return scores

    # Run the async loop
    try:
        loop = asyncio.get_running_loop()
        import nest_asyncio
        nest_asyncio.apply()
        results = loop.run_until_complete(_run_all())
    except RuntimeError:
        results = asyncio.run(_run_all())

    return results


# ---------------------------------------------------------------------------
# Batch evaluation helpers
# ---------------------------------------------------------------------------

def load_test_questions(filepath: str = "test_questions.json") -> List[Dict]:
    """Load evaluation questions from a JSON file.

    Expected format — a JSON array of objects, each with at least:
        { "question": "...", "ground_truth": "..." }
    Optional fields: "id", "category", "mission".

    Args:
        filepath: Path to the JSON file.

    Returns:
        List of question dicts.  Returns [] on any error (never crashes).
    """
    try:
        path = Path(filepath)
        if not path.exists():
            logger.warning(f"Test questions file not found: {filepath}")
            return []

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, list) or len(data) == 0:
            logger.warning("Test questions file must contain a non-empty JSON array")
            return []

        logger.info(f"Loaded {len(data)} test questions from {filepath}")
        return data

    except json.JSONDecodeError as e:
        logger.warning(f"Invalid JSON in {filepath}: {e}")
        return []
    except Exception as e:
        logger.warning(f"Could not load test questions from {filepath}: {e}")
        return []


def evaluate_batch(
    questions: List[Dict],
    retrieve_fn,
    generate_fn,
    openai_api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Run end-to-end evaluation over a list of test questions.

    For each question:  retrieve → generate → evaluate with RAGAS metrics.

    Args:
        questions:      List of dicts with 'question' (required), 'ground_truth' (optional).
        retrieve_fn:    Callable(query: str) → (contexts: List[str], metadatas: List[Dict]).
        generate_fn:    Callable(query: str, context: str) → answer: str.
        openai_api_key: OpenAI key for the RAGAS evaluator LLM.

    Returns:
        {
          "per_question": [ {"id", "category", "question", "answer", "scores"}, ... ],
          "aggregate":    { "metric_name": {"mean", "min", "max", "count"} },
          "summary":      "human-readable summary string"
        }
    """
    if not RAGAS_AVAILABLE:
        return {"error": "RAGAS not installed"}
    if not questions:
        return {"error": "No test questions provided"}

    per_question: List[Dict] = []
    metric_accumulator: Dict[str, List[float]] = {}

    for i, q in enumerate(questions):
        qid = q.get("id", f"q{i+1:02d}")
        question_text = q.get("question", "")
        ground_truth = q.get("ground_truth")
        category = q.get("category", "general")

        # Skip empty questions
        if not question_text:
            per_question.append({
                "id": qid, "question": "", "answer": "",
                "scores": {"error": "empty question"}, "category": category,
            })
            continue

        logger.info(f"[{qid}] Evaluating: {question_text[:80]}...")

        # ---- Step 1: Retrieve relevant documents ----------------------
        try:
            contexts, metadatas = retrieve_fn(question_text)
        except Exception as e:
            per_question.append({
                "id": qid, "question": question_text, "answer": "",
                "scores": {"error": f"retrieval failed: {e}"}, "category": category,
            })
            continue

        # ---- Step 2: Build context string and generate answer ----------
        context_str = "\n\n".join(contexts) if contexts else ""

        try:
            answer = generate_fn(question_text, context_str)
        except Exception as e:
            per_question.append({
                "id": qid, "question": question_text, "answer": "",
                "scores": {"error": f"generation failed: {e}"}, "category": category,
            })
            continue

        # ---- Step 3: Evaluate with RAGAS metrics -----------------------
        scores = evaluate_response_quality(
            question=question_text,
            answer=answer,
            contexts=contexts if contexts else [""],
            openai_api_key=openai_api_key,
            ground_truth=ground_truth,
        )

        per_question.append({
            "id": qid,
            "question": question_text,
            "answer": answer,
            "scores": scores,
            "category": category,
        })

        # Accumulate valid scores for aggregate computation
        for metric, value in scores.items():
            if isinstance(value, (int, float)) and value >= 0:
                metric_accumulator.setdefault(metric, []).append(value)

        logger.info(f"[{qid}] Scores: {scores}")

    # ---- Compute aggregate statistics ---------------------------------
    aggregate: Dict[str, Dict[str, float]] = {}
    for metric, values in metric_accumulator.items():
        aggregate[metric] = {
            "mean": sum(values) / len(values),
            "min": min(values),
            "max": max(values),
            "count": len(values),
        }

    # ---- Build human-readable summary ----------------------------------
    summary_lines = [f"Evaluated {len(per_question)} questions.\n"]
    for metric, stats in aggregate.items():
        summary_lines.append(
            f"  {metric:25s}  mean={stats['mean']:.3f}  "
            f"min={stats['min']:.3f}  max={stats['max']:.3f}  n={int(stats['count'])}"
        )

    return {
        "per_question": per_question,
        "aggregate": aggregate,
        "summary": "\n".join(summary_lines),
    }

from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from typing import Dict, List, Optional
import logging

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
) -> Dict[str, float]:
    """Evaluate response quality using RAGAS metrics.

    Args:
        question:  The user's original question.
        answer:    The RAG-generated answer.
        contexts:  The retrieved context chunks that were sent to the LLM.
        openai_api_key: Optional key; falls back to OPENAI_API_KEY env var.

    Returns:
        Dictionary mapping metric names to scores (0-1, or -1 on error).
    """
    if not RAGAS_AVAILABLE:
        return {"error": "RAGAS library is not installed"}

    import asyncio

    # ------------------------------------------------------------------
    # 1. Create the evaluator LLM and embeddings (lightweight models to
    #    keep evaluation costs low)
    # ------------------------------------------------------------------
    evaluator_llm = LangchainLLMWrapper(
        ChatOpenAI(model="gpt-3.5-turbo", api_key=openai_api_key)
    )
    evaluator_embeddings = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(model="text-embedding-3-small", api_key=openai_api_key)
    )

    # ------------------------------------------------------------------
    # 2. Instantiate each metric and bind the LLM / embeddings it needs
    # ------------------------------------------------------------------
    faithfulness = Faithfulness(llm=evaluator_llm)
    response_relevancy = ResponseRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings)
    bleu = BleuScore()
    rouge = RougeScore()

    # ------------------------------------------------------------------
    # 3. Build a SingleTurnSample — the standard RAGAS evaluation unit
    # ------------------------------------------------------------------
    sample = SingleTurnSample(
        user_input=question,
        response=answer,
        retrieved_contexts=contexts,
    )

    # ------------------------------------------------------------------
    # 4. Score every metric (async under the hood)
    # ------------------------------------------------------------------
    async def _run_all():
        return {
            "faithfulness": await _score_metric(faithfulness, sample),
            "response_relevancy": await _score_metric(response_relevancy, sample),
            "bleu_score": await _score_metric(bleu, sample),
            "rouge_score": await _score_metric(rouge, sample),
        }

    # Run the async loop (works whether or not an event loop is active)
    try:
        loop = asyncio.get_running_loop()
        import nest_asyncio
        nest_asyncio.apply()
        results = loop.run_until_complete(_run_all())
    except RuntimeError:
        results = asyncio.run(_run_all())

    return results
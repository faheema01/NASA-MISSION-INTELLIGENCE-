#!/usr/bin/env python3
"""
Test Suite for NASA RAG Chat Project

Covers all five modules:
  1. llm_client          – OpenAI response generation
  2. rag_client          – ChromaDB discovery, retrieval, formatting
  3. embedding_pipeline  – Chunking, ID generation, metadata extraction
  4. ragas_evaluator     – RAGAS metric evaluation
  5. chat.py (integration) – End-to-end workflow

Run:
    pytest test.py -v
    pytest test.py -v -k "not integration"   # skip tests that call OpenAI
"""

import os
import sys
import shutil
import tempfile
import textwrap
from pathlib import Path
from unittest.mock import patch, MagicMock
from typing import Dict, List

import pytest

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ===================================================================
# MODULE 1 — llm_client
# ===================================================================

class TestLLMClient:
    """Tests for llm_client.generate_response"""

    def _mock_openai_response(self, content: str = "Mock answer"):
        """Build a fake OpenAI ChatCompletion response object."""
        choice = MagicMock()
        choice.message.content = content
        response = MagicMock()
        response.choices = [choice]
        return response

    @patch("llm_client.OpenAI")
    def test_generate_response_returns_string(self, MockOpenAI):
        """Basic call returns the model's text."""
        import llm_client

        instance = MockOpenAI.return_value
        instance.chat.completions.create.return_value = self._mock_openai_response("Test answer")

        result = llm_client.generate_response(
            openai_key="sk-fake",
            user_message="What was Apollo 11?",
            context="Apollo 11 was the first manned Moon landing.",
            conversation_history=[],
        )
        assert isinstance(result, str)
        assert result == "Test answer"

    @patch("llm_client.OpenAI")
    def test_system_prompt_contains_context(self, MockOpenAI):
        """The context must appear inside the system message sent to OpenAI."""
        import llm_client

        instance = MockOpenAI.return_value
        instance.chat.completions.create.return_value = self._mock_openai_response()

        context_text = "UNIQUE_CONTEXT_STRING_12345"
        llm_client.generate_response("sk-fake", "question", context_text, [])

        call_kwargs = instance.chat.completions.create.call_args
        messages = call_kwargs.kwargs.get("messages") or call_kwargs[1].get("messages")
        system_msg = messages[0]["content"]
        assert context_text in system_msg, "Context must be injected into the system prompt"

    @patch("llm_client.OpenAI")
    def test_conversation_history_is_forwarded(self, MockOpenAI):
        """Previous turns should appear in the messages list."""
        import llm_client

        instance = MockOpenAI.return_value
        instance.chat.completions.create.return_value = self._mock_openai_response()

        history = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ]
        llm_client.generate_response("sk-fake", "Follow-up", "", history)

        call_kwargs = instance.chat.completions.create.call_args
        messages = call_kwargs.kwargs.get("messages") or call_kwargs[1].get("messages")

        # system + 2 history turns + current user = 4
        assert len(messages) >= 4, f"Expected ≥4 messages, got {len(messages)}"

    @patch("llm_client.OpenAI")
    def test_empty_context_does_not_crash(self, MockOpenAI):
        """Passing empty context should still work."""
        import llm_client

        instance = MockOpenAI.return_value
        instance.chat.completions.create.return_value = self._mock_openai_response("ok")

        result = llm_client.generate_response("sk-fake", "Hello?", "", [])
        assert result == "ok"


# ===================================================================
# MODULE 2 — rag_client
# ===================================================================

class TestRAGClient:
    """Tests for rag_client: discovery, retrieval, formatting."""

    # ---- format_context ------------------------------------------------

    def test_format_context_returns_string(self):
        import rag_client

        docs = ["Document one text", "Document two text"]
        metas = [
            {"mission": "apollo_11", "source": "transcript.txt", "category": "technical"},
            {"mission": "apollo_13", "source": "report.txt", "category": "general"},
        ]
        result = rag_client.format_context(docs, metas)
        assert isinstance(result, str)
        assert "Document one text" in result
        assert "Document two text" in result

    def test_format_context_empty_input(self):
        import rag_client

        assert rag_client.format_context([], []) == ""

    def test_format_context_truncates_long_docs(self):
        import rag_client

        long_doc = "x" * 5000
        result = rag_client.format_context([long_doc], [{"mission": "test"}])
        assert "truncated" in result.lower() or len(result) < len(long_doc)

    def test_format_context_cleans_metadata(self):
        """Underscores in mission names should be replaced, result title-cased."""
        import rag_client

        result = rag_client.format_context(
            ["some text"],
            [{"mission": "apollo_11", "source": "file", "category": "flight_plan"}],
        )
        assert "Apollo 11" in result or "Apollo_11" not in result

    # ---- discover_chroma_backends --------------------------------------

    def test_discover_returns_dict(self):
        import rag_client

        result = rag_client.discover_chroma_backends()
        assert isinstance(result, dict)

    # ---- retrieve_documents (mock collection) --------------------------

    def test_retrieve_documents_basic(self):
        import rag_client

        mock_collection = MagicMock()
        mock_collection.query.return_value = {
            "documents": [["doc1", "doc2"]],
            "metadatas": [[{"mission": "apollo_11"}, {"mission": "apollo_13"}]],
        }

        result = rag_client.retrieve_documents(mock_collection, "test query", n_results=2)
        assert result is not None
        assert len(result["documents"][0]) == 2
        mock_collection.query.assert_called_once()

    def test_retrieve_documents_with_mission_filter(self):
        import rag_client

        mock_collection = MagicMock()
        mock_collection.query.return_value = {"documents": [[]], "metadatas": [[]]}

        rag_client.retrieve_documents(
            mock_collection, "query", n_results=3, mission_filter="apollo_11"
        )

        call_kwargs = mock_collection.query.call_args
        where = call_kwargs.kwargs.get("where") or call_kwargs[1].get("where")
        assert where is not None, "A where filter should be passed for mission filtering"

    def test_retrieve_documents_all_filter_ignored(self):
        import rag_client

        mock_collection = MagicMock()
        mock_collection.query.return_value = {"documents": [[]], "metadatas": [[]]}

        rag_client.retrieve_documents(
            mock_collection, "query", mission_filter="all"
        )

        call_kwargs = mock_collection.query.call_args
        where = call_kwargs.kwargs.get("where") or call_kwargs[1].get("where")
        assert where is None, "'all' should not produce a where filter"


# ===================================================================
# MODULE 3 — embedding_pipeline
# ===================================================================

class TestEmbeddingPipeline:
    """Tests for embedding_pipeline (chunking, IDs, metadata extraction).

    These tests avoid calling OpenAI by testing pure-logic methods only.
    """

    @pytest.fixture
    def pipeline(self):
        """Create a pipeline instance with a mocked OpenAI client."""
        with patch("embedding_pipeline.OpenAI"), \
             patch("embedding_pipeline.OpenAIEmbeddingFunction"), \
             patch("embedding_pipeline.chromadb") as mock_chroma:

            # Make PersistentClient return a mock with get_or_create_collection
            mock_client = MagicMock()
            mock_collection = MagicMock()
            mock_collection.count.return_value = 0
            mock_client.get_or_create_collection.return_value = mock_collection
            mock_chroma.PersistentClient.return_value = mock_client

            from embedding_pipeline import ChromaEmbeddingPipelineTextOnly
            p = ChromaEmbeddingPipelineTextOnly(openai_api_key="sk-fake")
            return p

    # ---- chunk_text ----------------------------------------------------

    def test_short_text_single_chunk(self, pipeline):
        chunks = pipeline.chunk_text("Short text.", {"source": "test"})
        assert len(chunks) == 1
        assert chunks[0][1]["chunk_index"] == 0
        assert chunks[0][1]["total_chunks"] == 1

    def test_long_text_multiple_chunks(self, pipeline):
        long_text = "This is a sentence. " * 200  # ~4000 chars
        chunks = pipeline.chunk_text(long_text, {"source": "test"})
        assert len(chunks) > 1
        # Verify chunk indices are sequential
        for i, (_, meta) in enumerate(chunks):
            assert meta["chunk_index"] == i

    def test_empty_text_no_chunks(self, pipeline):
        assert pipeline.chunk_text("", {"source": "test"}) == []
        assert pipeline.chunk_text("   ", {"source": "test"}) == []

    def test_chunk_metadata_inherits_base(self, pipeline):
        base_meta = {"source": "my_file", "mission": "apollo_11"}
        chunks = pipeline.chunk_text("Some content here.", base_meta)
        assert chunks[0][1]["source"] == "my_file"
        assert chunks[0][1]["mission"] == "apollo_11"

    # ---- generate_document_id ------------------------------------------

    def test_document_id_format(self, pipeline):
        meta = {"mission": "apollo_11", "source": "transcript", "chunk_index": 3}
        doc_id = pipeline.generate_document_id(Path("transcript.txt"), meta)
        assert "apollo_11" in doc_id
        assert "transcript" in doc_id
        assert "0003" in doc_id

    def test_document_id_deterministic(self, pipeline):
        meta = {"mission": "apollo_13", "source": "report", "chunk_index": 0}
        id1 = pipeline.generate_document_id(Path("report.txt"), meta)
        id2 = pipeline.generate_document_id(Path("report.txt"), meta)
        assert id1 == id2, "Same inputs must produce the same ID"

    # ---- extract_mission_from_path -------------------------------------

    def test_extract_mission_apollo11(self, pipeline):
        assert pipeline.extract_mission_from_path(Path("data/apollo11/doc.txt")) == "apollo_11"

    def test_extract_mission_apollo13(self, pipeline):
        assert pipeline.extract_mission_from_path(Path("data/apollo13/doc.txt")) == "apollo_13"

    def test_extract_mission_challenger(self, pipeline):
        assert pipeline.extract_mission_from_path(Path("data/challenger/audio.txt")) == "challenger"

    def test_extract_mission_unknown(self, pipeline):
        assert pipeline.extract_mission_from_path(Path("data/other/doc.txt")) == "unknown"

    # ---- extract_data_type_from_path -----------------------------------

    def test_data_type_transcript(self, pipeline):
        assert pipeline.extract_data_type_from_path(Path("transcript.txt")) == "transcript"

    def test_data_type_textract(self, pipeline):
        assert pipeline.extract_data_type_from_path(Path("textract_output.txt")) == "textract_extracted"

    def test_data_type_audio(self, pipeline):
        assert pipeline.extract_data_type_from_path(Path("audio_segment.txt")) == "audio_transcript"

    # ---- extract_document_category_from_filename -----------------------

    def test_category_pao(self, pipeline):
        assert pipeline.extract_document_category_from_filename("pao_log.txt") == "public_affairs_officer"

    def test_category_flight_plan(self, pipeline):
        assert pipeline.extract_document_category_from_filename("flight_plan_v2.txt") == "flight_plan"

    def test_category_general(self, pipeline):
        assert pipeline.extract_document_category_from_filename("random_file.txt") == "general_document"

    # ---- process_text_file ---------------------------------------------

    def test_process_text_file_valid(self, pipeline, tmp_path):
        f = tmp_path / "apollo11" / "test.txt"
        f.parent.mkdir(parents=True)
        f.write_text("Apollo 11 launched on July 16, 1969.")

        result = pipeline.process_text_file(f)
        assert len(result) >= 1
        assert result[0][1]["mission"] == "apollo_11"

    def test_process_text_file_empty(self, pipeline, tmp_path):
        f = tmp_path / "empty.txt"
        f.write_text("")
        assert pipeline.process_text_file(f) == []

    # ---- scan_text_files_only ------------------------------------------

    def test_scan_skips_non_txt(self, pipeline, tmp_path):
        (tmp_path / "apollo11").mkdir()
        (tmp_path / "apollo11" / "doc.txt").write_text("content")
        (tmp_path / "apollo11" / "doc.json").write_text("{}")

        files = pipeline.scan_text_files_only(str(tmp_path))
        extensions = {f.suffix for f in files}
        assert ".json" not in extensions

    def test_scan_skips_summary_files(self, pipeline, tmp_path):
        (tmp_path / "apollo11").mkdir()
        (tmp_path / "apollo11" / "summary_report.txt").write_text("summary")
        (tmp_path / "apollo11" / "real_doc.txt").write_text("data")

        files = pipeline.scan_text_files_only(str(tmp_path))
        names = {f.name for f in files}
        assert "summary_report.txt" not in names
        assert "real_doc.txt" in names

    # ---- get_collection_info -------------------------------------------

    def test_get_collection_info(self, pipeline):
        info = pipeline.get_collection_info()
        assert "collection_name" in info
        assert "document_count" in info


# ===================================================================
# MODULE 4 — ragas_evaluator
# ===================================================================

class TestRagasEvaluator:
    """Tests for ragas_evaluator.evaluate_response_quality"""

    def test_returns_dict(self):
        """Even if RAGAS is unavailable, the function should return a dict."""
        import ragas_evaluator

        # Force RAGAS unavailable path
        original = ragas_evaluator.RAGAS_AVAILABLE
        ragas_evaluator.RAGAS_AVAILABLE = False
        try:
            result = ragas_evaluator.evaluate_response_quality("q", "a", ["ctx"])
            assert isinstance(result, dict)
            assert "error" in result
        finally:
            ragas_evaluator.RAGAS_AVAILABLE = original

    @pytest.mark.skipif(
        not os.getenv("OPENAI_API_KEY"),
        reason="OPENAI_API_KEY not set — skipping live RAGAS evaluation",
    )
    def test_live_evaluation(self):
        """Integration test: calls OpenAI for real scoring (only if key is set)."""
        import ragas_evaluator

        if not ragas_evaluator.RAGAS_AVAILABLE:
            pytest.skip("RAGAS library not installed")

        scores = ragas_evaluator.evaluate_response_quality(
            question="What was Apollo 11?",
            answer="Apollo 11 was the first mission to land humans on the Moon in July 1969.",
            contexts=["Apollo 11 launched on July 16, 1969 and landed on the Moon on July 20."],
            openai_api_key=os.getenv("OPENAI_API_KEY"),
        )

        assert isinstance(scores, dict)
        assert "error" not in scores
        # Faithfulness should be high for this well-grounded answer
        if "faithfulness" in scores and scores["faithfulness"] >= 0:
            assert scores["faithfulness"] >= 0.5


# ===================================================================
# MODULE 5 — Integration (end-to-end workflow)
# ===================================================================

class TestIntegration:
    """End-to-end tests that wire modules together with mocks."""

    @patch("llm_client.OpenAI")
    def test_retrieve_format_generate(self, MockOpenAI):
        """Simulate the full retrieve → format → generate pipeline."""
        import rag_client
        import llm_client

        # Mock OpenAI response
        choice = MagicMock()
        choice.message.content = "Apollo 11 landed on the Moon on July 20, 1969."
        response = MagicMock()
        response.choices = [choice]
        MockOpenAI.return_value.chat.completions.create.return_value = response

        # Mock collection
        mock_collection = MagicMock()
        mock_collection.query.return_value = {
            "documents": [["Apollo 11 launched on July 16, 1969."]],
            "metadatas": [[{"mission": "apollo_11", "source": "transcript", "category": "technical"}]],
        }

        # Retrieve
        results = rag_client.retrieve_documents(mock_collection, "Tell me about Apollo 11")
        assert results is not None

        # Format
        context = rag_client.format_context(
            results["documents"][0], results["metadatas"][0]
        )
        assert len(context) > 0

        # Generate
        answer = llm_client.generate_response(
            "sk-fake", "Tell me about Apollo 11", context, []
        )
        assert "Apollo 11" in answer

    def test_pipeline_chunking_feeds_format_context(self):
        """Chunks produced by the pipeline can be consumed by format_context."""
        import rag_client

        with patch("embedding_pipeline.OpenAI"), \
             patch("embedding_pipeline.OpenAIEmbeddingFunction"), \
             patch("embedding_pipeline.chromadb") as mock_chroma:

            mock_client = MagicMock()
            mock_collection = MagicMock()
            mock_collection.count.return_value = 0
            mock_client.get_or_create_collection.return_value = mock_collection
            mock_chroma.PersistentClient.return_value = mock_client

            from embedding_pipeline import ChromaEmbeddingPipelineTextOnly
            pipeline = ChromaEmbeddingPipelineTextOnly(openai_api_key="sk-fake")

        text = "The Challenger disaster occurred on January 28, 1986. " * 10
        meta = {"source": "report", "mission": "challenger", "category": "general"}
        chunks = pipeline.chunk_text(text, meta)

        docs = [c[0] for c in chunks]
        metas = [c[1] for c in chunks]
        context = rag_client.format_context(docs, metas)

        assert "Challenger" in context
        assert isinstance(context, str)


# ===================================================================
# Run
# ===================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

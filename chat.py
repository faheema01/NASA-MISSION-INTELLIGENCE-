#!/usr/bin/env python3
"""
NASA RAG Chat with RAGAS Evaluation Integration
"""

import streamlit as st
import os
from typing import Dict, List, Optional

import ragas_evaluator
import rag_client
import llm_client

# RAGAS imports
try:
    from ragas import SingleTurnSample
    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False

# Page configuration
st.set_page_config(
    page_title="NASA RAG Chat with Evaluation",
    page_icon="🚀",
    layout="wide"
)


def display_evaluation_metrics(scores: Dict[str, float]):
    """Display evaluation metrics in the sidebar"""
    if "error" in scores:
        st.sidebar.error(f"Evaluation Error: {scores['error']}")
        return

    st.sidebar.subheader("📊 Response Quality")

    for metric_name, score in scores.items():
        if isinstance(score, (int, float)) and score >= 0:
            st.sidebar.metric(
                label=metric_name.replace('_', ' ').title(),
                value=f"{score:.3f}",
            )
            st.sidebar.progress(min(score, 1.0))


def main():
    st.title("🚀 NASA Space Mission Chat with Evaluation")
    st.markdown("Chat with AI about NASA space missions with real-time quality evaluation")

    # ---- session state defaults ----
    for key, default in {
        "messages": [],
        "current_backend": None,
        "last_evaluation": None,
        "last_contexts": [],
        "collection": None,
    }.items():
        if key not in st.session_state:
            st.session_state[key] = default

    # ---- sidebar configuration ----
    with st.sidebar:
        st.header("🔧 Configuration")

        available_backends = rag_client.discover_chroma_backends()

        if not available_backends:
            st.error("No ChromaDB backends found!")
            st.info("Run the embedding pipeline first:\n`python embedding_pipeline.py`")
            st.stop()

        # Backend selection
        st.subheader("📊 ChromaDB Backend")
        backend_options = {k: v["display_name"] for k, v in available_backends.items()}

        selected_backend_key = st.selectbox(
            "Select Document Collection",
            options=list(backend_options.keys()),
            format_func=lambda x: backend_options[x],
        )
        selected_backend = available_backends[selected_backend_key]

        # API key
        st.subheader("🔑 OpenAI Settings")
        openai_key = st.text_input(
            "OpenAI API Key",
            type="password",
            value=os.getenv("OPENAI_API_KEY", ""),
        )
        if not openai_key:
            st.warning("Please enter your OpenAI API key")
            st.stop()

        model_choice = st.selectbox(
            "OpenAI Model",
            options=["gpt-3.5-turbo", "gpt-4", "gpt-4-turbo-preview"],
        )

        # Retrieval settings
        st.subheader("🔍 Retrieval Settings")
        n_docs = st.slider("Documents to retrieve", 1, 10, 3)

        # Evaluation toggle
        st.subheader("📊 Evaluation Settings")
        enable_evaluation = st.checkbox("Enable RAGAS Evaluation", value=False)
        if enable_evaluation and not RAGAS_AVAILABLE:
            st.warning("RAGAS is not installed. Run: `pip install ragas`")
            enable_evaluation = False

    # ---- initialize collection when backend changes ----
    if st.session_state.current_backend != selected_backend_key:
        st.session_state.current_backend = selected_backend_key
        st.session_state.collection = None          # force re-init

    if st.session_state.collection is None:
        try:
            # FIX: initialize_rag_system returns a collection, not a tuple
            st.session_state.collection = rag_client.initialize_rag_system(
                selected_backend["path"],               # FIX: was "directory"
                selected_backend["collection_name"],
            )
        except Exception as e:
            st.error(f"Failed to initialize RAG system: {e}")
            st.stop()

    collection = st.session_state.collection

    # ---- show last evaluation in sidebar ----
    if st.session_state.last_evaluation and enable_evaluation:
        display_evaluation_metrics(st.session_state.last_evaluation)

    # ---- render chat history ----
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # ---- handle new user input ----
    if prompt := st.chat_input("Ask about NASA space missions..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating response..."):
                # Retrieve
                docs_result = rag_client.retrieve_documents(collection, prompt, n_docs)

                context = ""
                contexts_list = []
                if docs_result and docs_result.get("documents"):
                    context = rag_client.format_context(
                        docs_result["documents"][0],
                        docs_result["metadatas"][0],
                    )
                    contexts_list = docs_result["documents"][0]

                # Generate
                response = llm_client.generate_response(
                    openai_key, prompt, context,
                    st.session_state.messages[:-1],
                    model_choice,
                )
                st.markdown(response)

                # Evaluate
                if enable_evaluation and RAGAS_AVAILABLE and contexts_list:
                    with st.spinner("Evaluating response quality..."):
                        st.session_state.last_evaluation = (
                            ragas_evaluator.evaluate_response_quality(
                                prompt, response, contexts_list, openai_key
                            )
                        )

        st.session_state.messages.append({"role": "assistant", "content": response})
        st.rerun()


if __name__ == "__main__":
    main()
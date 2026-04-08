import chromadb
from chromadb.config import Settings
from typing import Dict, List, Optional
from pathlib import Path


def discover_chroma_backends() -> Dict[str, Dict[str, str]]:
    """Discover available ChromaDB backends in the project directory"""
    backends = {}
    current_dir = Path(".")

    # Look for directories whose name contains 'chroma' (e.g. chroma_data/, chroma_db/)
    chroma_dirs = [d for d in current_dir.iterdir() if d.is_dir() and "chroma" in d.name.lower()]

    for chroma_dir in chroma_dirs:
        try:
            client = chromadb.PersistentClient(
                path=str(chroma_dir),
                settings=Settings(anonymized_telemetry=False)
            )

            collections = client.list_collections()

            for col in collections:
                key = f"{chroma_dir.name}/{col.name}"
                try:
                    doc_count = col.count()
                except Exception:
                    doc_count = 0

                backends[key] = {
                    "path": str(chroma_dir),
                    "collection_name": col.name,
                    "display_name": f"{col.name} ({doc_count} docs) — {chroma_dir.name}",
                    "doc_count": doc_count,
                }

        except Exception as e:
            backends[chroma_dir.name] = {
                "path": str(chroma_dir),
                "collection_name": "",
                "display_name": f"{chroma_dir.name} (error: {str(e)[:60]})",
                "doc_count": 0,
            }

    return backends


from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
import os

def initialize_rag_system(chroma_dir: str, collection_name: str):
    """Initialize the RAG system with specified backend"""
    client = chromadb.PersistentClient(
        path=chroma_dir,
        settings=Settings(anonymized_telemetry=False)
    )

    # Must use the SAME embedding function that was used to build the collection
    embedding_function = OpenAIEmbeddingFunction(
        api_key=os.environ.get("OPENAI_API_KEY", ""),
        model_name="text-embedding-3-small"
    )

    return client.get_collection(
        name=collection_name,
        embedding_function=embedding_function
    )


def retrieve_documents(collection, query: str, n_results: int = 3,
                       mission_filter: Optional[str] = None) -> Optional[Dict]:
    """Retrieve relevant documents from ChromaDB with optional filtering"""
    where_filter = None

    if mission_filter and mission_filter.lower() not in ("all", "all missions", ""):
        where_filter = {"mission": mission_filter}

    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        where=where_filter,
    )

    return results


def format_context(documents: List[str], metadatas: List[Dict]) -> str:
    """Format retrieved documents into context for the LLM"""
    if not documents:
        return ""

    context_parts = ["=== Retrieved Context ===\n"]

    for i, (doc, meta) in enumerate(zip(documents, metadatas), 1):
        mission = meta.get("mission", "Unknown")
        mission = mission.replace("_", " ").title()

        source = meta.get("source", "Unknown source")
        category = meta.get("category", "General")
        category = category.replace("_", " ").title()

        header = f"[Source {i} | Mission: {mission} | File: {source} | Category: {category}]"
        context_parts.append(header)

        max_len = 2000
        if len(doc) > max_len:
            context_parts.append(doc[:max_len] + "... [truncated]")
        else:
            context_parts.append(doc)

    return "\n\n".join(context_parts)
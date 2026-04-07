#!/usr/bin/env python3
"""
ChromaDB Embedding Pipeline for NASA Space Mission Data - Text Files Only
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import chromadb
from chromadb.config import Settings
import openai
from openai import OpenAI
import hashlib
import time
from datetime import datetime
import argparse
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('chroma_embedding_text_only.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class ChromaEmbeddingPipelineTextOnly:
    """Pipeline for creating ChromaDB collections with OpenAI embeddings - Text files only"""

    def __init__(self,
                 openai_api_key: str,
                 chroma_persist_directory: str = "./chroma_db",
                 collection_name: str = "nasa_space_missions_text",
                 embedding_model: str = "text-embedding-3-small",
                 chunk_size: int = 1000,
                 chunk_overlap: int = 200):

        # Initialize OpenAI client
        self.openai_client = OpenAI(api_key=openai_api_key)

        # Store configuration
        self.embedding_model = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.collection_name = collection_name

        # Initialize ChromaDB with persistent storage
        self.chroma_client = chromadb.PersistentClient(
            path=chroma_persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )

        # Create an embedding function so ChromaDB can also embed queries automatically
        embedding_function = OpenAIEmbeddingFunction(
            api_key=openai_api_key,
            model_name=embedding_model
        )

        # Get or create the collection
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            embedding_function=embedding_function,
            metadata={"description": "NASA space mission documents (text only)"}
        )

        logger.info(
            f"Initialized pipeline — collection '{collection_name}' "
            f"has {self.collection.count()} documents"
        )

    # ------------------------------------------------------------------
    # Chunking
    # ------------------------------------------------------------------
    def chunk_text(self, text: str, metadata: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
        """Split text into overlapping chunks, preferring sentence boundaries."""
        if not text or not text.strip():
            return []

        # Short texts don't need chunking
        if len(text) <= self.chunk_size:
            chunk_meta = {**metadata, "chunk_index": 0, "total_chunks": 1}
            return [(text.strip(), chunk_meta)]

        chunks: List[Tuple[str, Dict[str, Any]]] = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size

            # If we're not at the very end, try to break at a sentence boundary
            if end < len(text):
                # Look backwards from `end` for a period/newline
                search_region = text[start:end]
                for boundary in ['. ', '.\n', '\n\n', '\n', '? ', '! ']:
                    last_boundary = search_region.rfind(boundary)
                    if last_boundary != -1 and last_boundary > self.chunk_size * 0.3:
                        end = start + last_boundary + len(boundary)
                        break

            chunk = text[start:end].strip()
            if chunk:
                chunk_meta = {**metadata, "chunk_index": len(chunks), "total_chunks": -1}
                chunks.append((chunk, chunk_meta))

            # Advance with overlap
            start = end - self.chunk_overlap if end < len(text) else len(text)

        # Back-fill the correct total_chunks count
        for _, meta in chunks:
            meta["total_chunks"] = len(chunks)

        return chunks

    # ------------------------------------------------------------------
    # Document existence check
    # ------------------------------------------------------------------
    def check_document_exists(self, doc_id: str) -> bool:
        """Check if a document ID already exists in the collection."""
        try:
            result = self.collection.get(ids=[doc_id])
            return len(result["ids"]) > 0
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------
    def get_embedding(self, text: str) -> List[float]:
        """Get an OpenAI embedding vector for a piece of text."""
        try:
            response = self.openai_client.embeddings.create(
                input=text,
                model=self.embedding_model
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"Embedding error: {e}")
            raise

    # ------------------------------------------------------------------
    # ID generation
    # ------------------------------------------------------------------
    def generate_document_id(self, file_path: Path, metadata: Dict[str, Any]) -> str:
        """Generate a stable, human-readable document ID."""
        mission = metadata.get("mission", "unknown")
        source = metadata.get("source", file_path.stem)
        chunk_index = metadata.get("chunk_index", 0)
        return f"{mission}_{source}_chunk_{chunk_index:04d}"

    # ------------------------------------------------------------------
    # File processing helpers (unchanged from original)
    # ------------------------------------------------------------------
    def update_document(self, doc_id: str, text: str, metadata: Dict[str, Any]) -> bool:
        try:
            embedding = self.get_embedding(text)
            self.collection.update(
                ids=[doc_id], documents=[text],
                metadatas=[metadata], embeddings=[embedding]
            )
            logger.debug(f"Updated document: {doc_id}")
            return True
        except Exception as e:
            logger.error(f"Error updating document {doc_id}: {e}")
            return False

    def delete_documents_by_source(self, source_pattern: str) -> int:
        try:
            all_docs = self.collection.get()
            ids_to_delete = [
                all_docs['ids'][i]
                for i, meta in enumerate(all_docs['metadatas'])
                if source_pattern in meta.get('source', '')
            ]
            if ids_to_delete:
                self.collection.delete(ids=ids_to_delete)
                logger.info(f"Deleted {len(ids_to_delete)} docs matching '{source_pattern}'")
            return len(ids_to_delete)
        except Exception as e:
            logger.error(f"Error deleting by source: {e}")
            return 0

    def get_file_documents(self, file_path: Path) -> List[str]:
        try:
            source = file_path.stem
            mission = self.extract_mission_from_path(file_path)
            all_docs = self.collection.get()
            return [
                all_docs['ids'][i]
                for i, meta in enumerate(all_docs['metadatas'])
                if meta.get('source') == source and meta.get('mission') == mission
            ]
        except Exception as e:
            logger.error(f"Error getting file documents: {e}")
            return []

    def extract_mission_from_path(self, file_path: Path) -> str:
        path_str = str(file_path).lower()
        if 'apollo11' in path_str or 'apollo_11' in path_str:
            return 'apollo_11'
        elif 'apollo13' in path_str or 'apollo_13' in path_str:
            return 'apollo_13'
        elif 'challenger' in path_str:
            return 'challenger'
        return 'unknown'

    def extract_data_type_from_path(self, file_path: Path) -> str:
        path_str = str(file_path).lower()
        if 'transcript' in path_str:
            return 'transcript'
        elif 'textract' in path_str:
            return 'textract_extracted'
        elif 'audio' in path_str:
            return 'audio_transcript'
        elif 'flight_plan' in path_str:
            return 'flight_plan'
        return 'document'

    def extract_document_category_from_filename(self, filename: str) -> str:
        fl = filename.lower()
        if 'pao' in fl:       return 'public_affairs_officer'
        elif 'cm' in fl:      return 'command_module'
        elif 'tec' in fl:     return 'technical'
        elif 'flight_plan' in fl: return 'flight_plan'
        elif 'mission_audio' in fl: return 'mission_audio'
        elif 'ntrs' in fl:    return 'nasa_archive'
        elif '19900066485' in fl: return 'technical_report'
        elif '19710015566' in fl: return 'mission_report'
        elif 'full_text' in fl:   return 'complete_document'
        return 'general_document'

    def process_text_file(self, file_path: Path) -> List[Tuple[str, Dict[str, Any]]]:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            if not content.strip():
                return []

            metadata = {
                'source': file_path.stem,
                'file_path': str(file_path),
                'file_type': 'text',
                'content_type': 'full_text',
                'mission': self.extract_mission_from_path(file_path),
                'data_type': self.extract_data_type_from_path(file_path),
                'document_category': self.extract_document_category_from_filename(file_path.name),
                'file_size': len(content),
                'processed_timestamp': datetime.now().isoformat()
            }
            return self.chunk_text(content, metadata)
        except Exception as e:
            logger.error(f"Error processing text file {file_path}: {e}")
            return []

    def scan_text_files_only(self, base_path: str) -> List[Path]:
        base_path = Path(base_path)
        files_to_process = []
        for data_dir in ['apollo11', 'apollo13', 'challenger']:
            dir_path = base_path / data_dir
            if dir_path.exists():
                txt_files = list(dir_path.glob('**/*.txt'))
                files_to_process.extend(txt_files)
                logger.info(f"Found {len(txt_files)} text files in {data_dir}")

        filtered = [
            f for f in files_to_process
            if not f.name.startswith('.') and 'summary' not in f.name.lower()
        ]
        logger.info(f"Total text files to process: {len(filtered)}")
        return filtered

    # ------------------------------------------------------------------
    # Batch add / update
    # ------------------------------------------------------------------
    def add_documents_to_collection(self, documents: List[Tuple[str, Dict[str, Any]]],
                                    file_path: Path, batch_size: int = 50,
                                    update_mode: str = 'skip') -> Dict[str, int]:
        """Add documents to ChromaDB in batches with skip/update/replace logic."""
        if not documents:
            return {'added': 0, 'updated': 0, 'skipped': 0}

        stats = {'added': 0, 'updated': 0, 'skipped': 0}

        # In 'replace' mode, delete everything from this file first
        if update_mode == 'replace':
            existing_ids = self.get_file_documents(file_path)
            if existing_ids:
                self.collection.delete(ids=existing_ids)
                logger.info(f"Replaced: deleted {len(existing_ids)} old chunks for {file_path.name}")

        # Process in batches
        for batch_start in range(0, len(documents), batch_size):
            batch = documents[batch_start:batch_start + batch_size]

            ids, texts, metas, embeddings = [], [], [], []

            for text, meta in batch:
                doc_id = self.generate_document_id(file_path, meta)
                exists = self.check_document_exists(doc_id)

                if exists and update_mode == 'skip':
                    stats['skipped'] += 1
                    continue

                if exists and update_mode == 'update':
                    self.update_document(doc_id, text, meta)
                    stats['updated'] += 1
                    continue

                # New document (or replace mode where we already deleted)
                try:
                    embedding = self.get_embedding(text)
                    ids.append(doc_id)
                    texts.append(text)
                    metas.append(meta)
                    embeddings.append(embedding)
                    stats['added'] += 1
                except Exception as e:
                    logger.error(f"Embedding failed for {doc_id}: {e}")

            # Bulk-add the batch
            if ids:
                self.collection.add(
                    ids=ids, documents=texts,
                    metadatas=metas, embeddings=embeddings
                )
                logger.info(f"Added batch of {len(ids)} chunks from {file_path.name}")

            # Respect rate limits
            time.sleep(0.5)

        return stats

    # ------------------------------------------------------------------
    # Main processing loop
    # ------------------------------------------------------------------
    def process_all_text_data(self, base_path: str, update_mode: str = 'skip') -> Dict[str, int]:
        """Process every text file and add to ChromaDB."""
        stats = {
            'files_processed': 0, 'documents_added': 0,
            'documents_updated': 0, 'documents_skipped': 0,
            'errors': 0, 'total_chunks': 0, 'missions': {}
        }

        files = self.scan_text_files_only(base_path)

        for file_path in files:
            try:
                documents = self.process_text_file(file_path)
                if not documents:
                    continue

                result = self.add_documents_to_collection(
                    documents, file_path, update_mode=update_mode
                )

                # Update global stats
                stats['files_processed'] += 1
                stats['documents_added'] += result['added']
                stats['documents_updated'] += result['updated']
                stats['documents_skipped'] += result['skipped']
                stats['total_chunks'] += len(documents)

                # Per-mission stats
                mission = self.extract_mission_from_path(file_path)
                if mission not in stats['missions']:
                    stats['missions'][mission] = {
                        'files': 0, 'chunks': 0,
                        'added': 0, 'updated': 0, 'skipped': 0
                    }
                m = stats['missions'][mission]
                m['files'] += 1
                m['chunks'] += len(documents)
                m['added'] += result['added']
                m['updated'] += result['updated']
                m['skipped'] += result['skipped']

                logger.info(
                    f"Processed {file_path.name}: {len(documents)} chunks "
                    f"(+{result['added']} added, ~{result['updated']} updated, "
                    f"={result['skipped']} skipped)"
                )

            except Exception as e:
                logger.error(f"Error processing {file_path}: {e}")
                stats['errors'] += 1

        return stats

    # ------------------------------------------------------------------
    # Introspection helpers
    # ------------------------------------------------------------------
    def get_collection_info(self) -> Dict[str, Any]:
        return {
            "collection_name": self.collection_name,
            "document_count": self.collection.count(),
            "embedding_model": self.embedding_model,
        }

    def query_collection(self, query_text: str, n_results: int = 5) -> Dict[str, Any]:
        return self.collection.query(
            query_texts=[query_text],
            n_results=n_results
        )

    def get_collection_stats(self) -> Dict[str, Any]:
        try:
            all_docs = self.collection.get()
            if not all_docs['metadatas']:
                return {'error': 'No documents in collection'}

            stats = {
                'total_documents': len(all_docs['metadatas']),
                'missions': {}, 'data_types': {},
                'document_categories': {}, 'file_types': {}
            }
            for meta in all_docs['metadatas']:
                for key in ['mission', 'data_type', 'document_category', 'file_type']:
                    bucket = key + 's' if not key.endswith('s') else key
                    # map to the right stats key
                    stats_key = {
                        'mission': 'missions', 'data_type': 'data_types',
                        'document_category': 'document_categories',
                        'file_type': 'file_types'
                    }[key]
                    val = meta.get(key, 'unknown')
                    stats[stats_key][val] = stats[stats_key].get(val, 0) + 1
            return stats
        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            return {'error': str(e)}


# ------------------------------------------------------------------
# CLI entry point (unchanged from original)
# ------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='ChromaDB Embedding Pipeline for NASA Data')
    parser.add_argument('--data-path', default='.', help='Path to data directories')
    parser.add_argument('--openai-key', required=True, help='OpenAI API key')
    parser.add_argument('--chroma-dir', default='./chroma_db_openai', help='ChromaDB persist directory')
    parser.add_argument('--collection-name', default='nasa_space_missions_text', help='Collection name')
    parser.add_argument('--embedding-model', default='text-embedding-3-small', help='OpenAI embedding model')
    parser.add_argument('--chunk-size', type=int, default=500, help='Text chunk size')
    parser.add_argument('--chunk-overlap', type=int, default=100, help='Chunk overlap size')
    parser.add_argument('--batch-size', type=int, default=50, help='Batch size for processing')
    parser.add_argument('--update-mode', choices=['skip', 'update', 'replace'], default='skip',
                        help='How to handle existing documents')
    parser.add_argument('--test-query', help='Test query after processing')
    parser.add_argument('--stats-only', action='store_true', help='Only show collection statistics')
    parser.add_argument('--delete-source', help='Delete docs matching a source pattern')

    args = parser.parse_args()

    logger.info("Initializing ChromaDB Embedding Pipeline...")
    pipeline = ChromaEmbeddingPipelineTextOnly(
        openai_api_key=args.openai_key,
        chroma_persist_directory=args.chroma_dir,
        collection_name=args.collection_name,
        embedding_model=args.embedding_model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap
    )

    if args.delete_source:
        pipeline.delete_documents_by_source(args.delete_source)
        return

    if args.stats_only:
        stats = pipeline.get_collection_stats()
        for k, v in stats.items():
            logger.info(f"{k}: {v}")
        return

    logger.info(f"Starting processing with update mode: {args.update_mode}")
    start_time = time.time()
    stats = pipeline.process_all_text_data(args.data_path, update_mode=args.update_mode)
    elapsed = time.time() - start_time

    logger.info("=" * 60)
    logger.info("PROCESSING COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Files processed: {stats['files_processed']}")
    logger.info(f"Total chunks: {stats['total_chunks']}")
    logger.info(f"Added: {stats['documents_added']}  Updated: {stats['documents_updated']}  "
                f"Skipped: {stats['documents_skipped']}  Errors: {stats['errors']}")
    logger.info(f"Time: {elapsed:.2f}s")

    for mission, ms in stats['missions'].items():
        logger.info(f"  {mission}: {ms['files']} files, {ms['chunks']} chunks")

    info = pipeline.get_collection_info()
    logger.info(f"Collection total: {info['document_count']} documents")

    if args.test_query:
        results = pipeline.query_collection(args.test_query)
        if results and 'documents' in results:
            for i, doc in enumerate(results['documents'][0][:3]):
                logger.info(f"Result {i+1}: {doc[:200]}...")

    logger.info("Pipeline completed successfully!")


if __name__ == "__main__":
    main()
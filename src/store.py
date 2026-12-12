"""store.py - the ONE shared Chroma index (option A) + metadata filtering.
Responsibility: chunks + metadata -> disk, and question -> top-k chunks.
Everything else (extraction, chunking) lives in its own module.
"""

import hashlib
from pathlib import Path
import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from src.extract import extract_document
from src.chunk import chunk_pages


def content_hash(data):
    """SHA256 of the raw file bytes -> doc_id. Same content, same id, even if renamed."""
    return hashlib.sha256(data).hexdigest()


def chunk_hash(text):
    """SHA256 of the normalised chunk text -> finds duplicate chunks across documents."""
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class HubStore:
    """One collection, shared by every document. Filter with `where` at query time."""

    def __init__(self, path="storage", collection="knowledge"):
        self.client = chromadb.PersistentClient(path=path)
        self.ef = DefaultEmbeddingFunction()
        self.col = self.client.get_or_create_collection(
            collection,
            embedding_function=self.ef,
            metadata={"hnsw:space": "cosine"},
        )

    def add_document(self, path, max_tokens=200, overlap=40):
        """Extract -> chunk -> embed -> store. Returns (doc_id, chunk_count).
        Uses upsert with a deterministic id, so re-ingesting the same file
        replaces its chunks instead of duplicating them.
        """
        path = Path(path)
        doc_id = content_hash(path.read_bytes())
        pages = extract_document(path)
        chunks = chunk_pages(pages, max_tokens=max_tokens, overlap=overlap)
        ids, documents, metadatas = [], [], []
        for c in chunks:
            ids.append(f"{doc_id}:{c['page']}:{c['chunk_index']}")
            documents.append(c["text"])
            metadatas.append(
                {
                    "source": path.name,
                    "doc_id": doc_id,
                    "doc_type": path.suffix.lower().lstrip("."),
                    "page": c["page"],
                    "chunk_index": c["chunk_index"],
                    "char_start": c["char_start"],
                    "chunk_hash": chunk_hash(c["text"]),
                    "token_count": c["token_count"],
                }
            )
        if ids:
            self.col.upsert(ids=ids, documents=documents, metadatas=metadatas)
        return doc_id, len(ids)

    def query(self, question, n=5, where=None, include=None):
        """Top-k chunks for a question. `where` is the metadata filter, e.g.
        {"source": "policy.pdf"} - Chroma applies it BEFORE the vector search."""
        return self.col.query(
            query_texts=[question],
            n_results=n,
            where=where,
            include=include or ["metadatas", "documents", "distances"],
        )

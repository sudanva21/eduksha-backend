"""
RAG Service — Retrieval-Augmented Generation using FAISS.
Chunks text, builds vector index, retrieves top-K relevant chunks.
"""
import os
import re
import logging
import numpy as np
from typing import List, Tuple, Optional

logger = logging.getLogger("eduksha.rag")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "3000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

# Lazy-loaded globals
_embedder = None
_faiss = None


def _get_embedder():
    """Lazy load sentence-transformers model."""
    global _embedder
    if _embedder is None:
        try:
            from sentence_transformers import SentenceTransformer
            model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
            logger.info(f"Loading embedding model: {model_name}")
            _embedder = SentenceTransformer(model_name)
        except Exception as e:
            logger.error(f"Failed to load embedder: {e}")
            raise
    return _embedder


def _get_faiss():
    """Lazy load FAISS."""
    global _faiss
    if _faiss is None:
        import faiss as faiss_lib
        _faiss = faiss_lib
    return _faiss


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split text into overlapping chunks."""
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    # Try to split on paragraph boundaries first
    paragraphs = re.split(r'\n\s*\n', text)

    current_chunk = ""
    for para in paragraphs:
        if len(current_chunk) + len(para) <= chunk_size:
            current_chunk += "\n\n" + para if current_chunk else para
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            # If single paragraph exceeds chunk_size, force-split
            if len(para) > chunk_size:
                words = para.split()
                sub = ""
                for word in words:
                    if len(sub) + len(word) + 1 <= chunk_size:
                        sub += " " + word if sub else word
                    else:
                        chunks.append(sub.strip())
                        # Keep overlap
                        overlap_words = sub.split()[-overlap // 5:] if overlap > 0 else []
                        sub = " ".join(overlap_words) + " " + word
                if sub:
                    current_chunk = sub.strip()
            else:
                # Keep overlap from previous chunk
                if chunks:
                    prev_words = chunks[-1].split()
                    overlap_text = " ".join(prev_words[-overlap // 5:]) if overlap > 0 else ""
                    current_chunk = overlap_text + "\n\n" + para if overlap_text else para
                else:
                    current_chunk = para

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks


def build_index(chunks: List[str]) -> Tuple[any, np.ndarray]:
    """Build a FAISS index from text chunks."""
    embedder = _get_embedder()
    faiss = _get_faiss()

    embeddings = embedder.encode(chunks, convert_to_numpy=True, normalize_embeddings=True)
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)  # Inner product (cosine similarity since normalized)
    index.add(embeddings.astype(np.float32))

    return index, embeddings


def search(query: str, chunks: List[str], index, top_k: int = 3) -> List[str]:
    """Search for top-K most relevant chunks."""
    embedder = _get_embedder()

    query_vec = embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    scores, indices = index.search(query_vec.astype(np.float32), min(top_k, len(chunks)))

    results = []
    for idx in indices[0]:
        if 0 <= idx < len(chunks):
            results.append(chunks[idx])

    return results


# ─── Simple fallback search (no FAISS) ───

def simple_search(query: str, text: str, top_k: int = 3) -> List[str]:
    """Simple keyword-based search fallback when FAISS is unavailable."""
    chunks = chunk_text(text)
    query_words = set(query.lower().split())

    scored = []
    for chunk in chunks:
        chunk_words = set(chunk.lower().split())
        overlap = len(query_words & chunk_words)
        scored.append((overlap, chunk))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [chunk for _, chunk in scored[:top_k]]

"""
RAG Service — Lightweight version (no FAISS, no local models).
Uses keyword-based search for chunk retrieval.
Stays within Render free tier memory limits.
"""
import re
import logging
import os
from typing import List

logger = logging.getLogger("eduksha.rag")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "3000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split text into overlapping chunks."""
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    paragraphs = re.split(r'\n\s*\n', text)

    current_chunk = ""
    for para in paragraphs:
        if len(current_chunk) + len(para) <= chunk_size:
            current_chunk += "\n\n" + para if current_chunk else para
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            if len(para) > chunk_size:
                words = para.split()
                sub = ""
                for word in words:
                    if len(sub) + len(word) + 1 <= chunk_size:
                        sub += " " + word if sub else word
                    else:
                        chunks.append(sub.strip())
                        overlap_words = sub.split()[-overlap // 5:] if overlap > 0 else []
                        sub = " ".join(overlap_words) + " " + word
                if sub:
                    current_chunk = sub.strip()
            else:
                if chunks:
                    prev_words = chunks[-1].split()
                    overlap_text = " ".join(prev_words[-overlap // 5:]) if overlap > 0 else ""
                    current_chunk = overlap_text + "\n\n" + para if overlap_text else para
                else:
                    current_chunk = para

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks


def simple_search(query: str, text: str, top_k: int = 3) -> List[str]:
    """
    Keyword-based search — zero memory overhead.
    Scores chunks by word overlap with query.
    """
    chunks = chunk_text(text)
    query_words = set(query.lower().split())

    # Remove common stop words for better matching
    stop_words = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'in', 'on', 'at', 'to', 'for', 'of', 'and', 'or', 'it', 'this', 'that', 'with'}
    query_words -= stop_words

    scored = []
    for chunk in chunks:
        chunk_words = set(chunk.lower().split())
        overlap = len(query_words & chunk_words)
        # Boost for exact phrase match
        if query.lower() in chunk.lower():
            overlap += 5
        scored.append((overlap, chunk))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [chunk for _, chunk in scored[:top_k]]

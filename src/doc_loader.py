"""Document loading, cleaning, and chunking utilities for Summora."""

from __future__ import annotations

import io
import math
import re
from typing import Dict, List


def clean_academic_text(text: str) -> str:
    """Normalize academic text by stripping dataset artifacts and excess whitespace."""
    if not text:
        return ""
    # Remove arXiv dataset placeholders like @xcite, @xmath0, @xref
    text = re.sub(r"@x(?:cite|math\d*|ref)", "", text)
    # Collapse excessive spaces before punctuation
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    # Normalize multiple newlines and spaces
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def load_text_from_file(uploaded_file, max_pdf_pages: int = 60, max_chars: int = 150_000) -> str:
    """Extract plain text from an uploaded PDF, TXT, or Markdown file-like object."""
    name = getattr(uploaded_file, "name", "").lower()
    raw_bytes = uploaded_file.read()

    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw_bytes))
        pages: List[str] = []
        total_chars = 0
        for page in reader.pages[:max_pdf_pages]:
            page_text = page.extract_text() or ""
            if page_text.strip():
                pages.append(page_text)
                total_chars += len(page_text)
                if total_chars >= max_chars:
                    break
        return clean_academic_text("\n\n".join(pages))[:max_chars]

    for encoding in ("utf-8", "latin-1"):
        try:
            return clean_academic_text(raw_bytes.decode(encoding))[:max_chars]
        except UnicodeDecodeError:
            continue
    return clean_academic_text(raw_bytes.decode("utf-8", errors="ignore"))[:max_chars]


def get_document_stats(text: str) -> Dict[str, int | float]:
    """Compute basic readability and length statistics for a document."""
    cleaned = text.strip()
    if not cleaned:
        return {"words": 0, "chars": 0, "sentences": 0, "reading_minutes": 0.0}

    words = len(cleaned.split())
    sentences = len([s for s in re.split(r"[.!?]+", cleaned) if s.strip()])
    reading_minutes = round(max(0.1, words / 200.0), 1)
    return {
        "words": words,
        "chars": len(cleaned),
        "sentences": sentences,
        "reading_minutes": reading_minutes,
    }


def split_into_sentences(text: str) -> List[str]:
    """Split text into clean sentences suitable for retrieval and chunking."""
    raw_sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in raw_sentences if len(s.strip()) > 15]


def chunk_text_by_words(text: str, max_words: int = 380, overlap_words: int = 40) -> List[str]:
    """Split long documents into overlapping word chunks for seq2seq inference."""
    words = text.split()
    if len(words) <= max_words:
        return [text]

    chunks: List[str] = []
    step = max(1, max_words - overlap_words)
    total_chunks = math.ceil(len(words) / step)
    for idx in range(total_chunks):
        start = idx * step
        end = start + max_words
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        if end >= len(words):
            break
    return chunks

"""Section-aware chunking.

Design decision (justify in report): 10-K filings have a fixed legal structure
(Item 1 Business, Item 1A Risk Factors, Item 7 MD&A, Item 8 Financial Statements).
Chunks never cross a section boundary, so every chunk carries a meaningful section
label that the retriever/router can use, and evidence shown to the examiner stays coherent.
Within a section we pack paragraphs into windows of `chunk_size` words with `overlap` words.
"""
from __future__ import annotations

import re

from ..schema import Chunk, Document

ITEM_RE = re.compile(r"^\s*(item\s+\d{1,2}[a-c]?)\s*[.:\-]?\s*(.{0,90})$", re.I)
PAGE_RE = re.compile(r"^\[page (\d+)\]$")


def _sections(text: str) -> list[tuple[str, list[str]]]:
    sections: list[tuple[str, list[str]]] = [("preamble", [])]
    for para in re.split(r"\n{2,}|\n", text):
        p = para.strip()
        if not p:
            continue
        m = ITEM_RE.match(p) if len(p) < 120 else None
        pm = PAGE_RE.match(p)
        if m:
            name = f"{m.group(1).title()} {m.group(2).strip().rstrip('.')}".strip()
            sections.append((name, []))
            continue
        if pm:
            sections.append((f"page {pm.group(1)}", []))
            continue
        sections[-1][1].append(p)
    return [(n, ps) for n, ps in sections if ps]


def chunk_document(doc: Document, chunk_size: int = 300, overlap: int = 50, min_words: int = 25) -> list[Chunk]:
    chunks: list[Chunk] = []

    def emit(words: list[str], section: str) -> None:
        if len(words) < min_words and chunks and chunks[-1].section == section:
            chunks[-1].text += " " + " ".join(words)      # glue tiny tail onto previous chunk
            return
        if not words:
            return
        chunks.append(Chunk(
            chunk_id=f"{doc.doc_id}::{len(chunks)}", doc_id=doc.doc_id, text=" ".join(words),
            position=len(chunks), section=section, company=doc.company, fiscal_year=doc.fiscal_year,
            fiscal_period=doc.fiscal_period, form=doc.form, doc_type=doc.doc_type, filing_date=doc.filing_date,
        ))

    step = max(1, chunk_size - overlap)
    for section, paras in _sections(doc.text):
        buf: list[str] = []
        fresh = 0                                            # words in buf not yet emitted
        for para in paras:
            words = para.split()
            if fresh and len(buf) + len(words) > chunk_size:
                emit(buf, section)
                buf, fresh = (buf[-overlap:] if overlap else []), 0
            if len(words) > chunk_size:                     # very long paragraph (tables): slide a window
                for i in range(0, len(words), step):
                    emit(words[i:i + chunk_size], section)
                buf, fresh = words[-overlap:] if overlap else [], 0
                continue
            buf.extend(words + ["\n"])                       # keep paragraph/line breaks
            fresh += len(words)
        if fresh:
            emit(buf, section)
    for c in chunks:
        c.text = c.text.replace(" \n ", "\n").replace(" \n", "\n").strip()
    return chunks

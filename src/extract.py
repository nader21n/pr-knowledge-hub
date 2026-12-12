"""extract.py - turn a document file into ordered text with page numbers.
Responsibility: file -> list of (page_number, text). Nothing else.
PDFs keep real page numbers; plain text files get a single page (page 1).
"""

from pathlib import Path
import pymupdf


def extract_document(path, doc_type=None):
    """Return [(page_number, page_text), ...] in document order.
    doc_type defaults to the file extension. Supported: pdf, txt, md.
    """
    path = Path(path)
    doc_type = doc_type or path.suffix.lower().lstrip(".")
    if doc_type == "pdf":
        return _extract_pdf(path)
    if doc_type in ("txt", "text", "md"):
        return _extract_txt(path)
    raise ValueError(f"unsupported doc_type: {doc_type}")


def _extract_pdf(path):
    doc = pymupdf.open(path)
    pages = [(i, page.get_text("text")) for i, page in enumerate(doc, start=1)]
    doc.close()
    return pages


def _extract_txt(path):
    # page 1 for the whole file: page numbers stay meaningful for PDFs
    return [(1, path.read_text(encoding="utf-8"))]

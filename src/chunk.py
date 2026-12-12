"""chunk.py - token-bounded chunks with overlap, measured with a tokenizer.
Responsibility: [(page, text)] -> list of chunk dicts with sizes in TOKENS.
We never count words: 1 word is not 1 token, and the embedding model has a
hard input limit of 256 tokens (Chroma's tokenizer truncates silently above it).
"""

import tiktoken

# cl100k_base is a good general-purpose tokenizer; the exact MiniLM tokenizer
# would be marginally different, so we stay well under the limit (200 vs 256).
_enc = tiktoken.get_encoding("cl100k_base")


def count_tokens(text):
    """How many tokens the model would see for this text."""
    return len(_enc.encode(text, disallowed_special=()))


def chunk_pages(pages, max_tokens=200, overlap=40):
    """Split (page_number, text) pairs into overlapping chunks.
    Returns a list of dicts: page, chunk_index, text, token_count, char_start.
    chunk_index is global across the document (not per page) so chunks can be
    put back in reading order.
    """
    chunks = []
    index = 0
    for page_no, text in pages:
        tokens = _enc.encode(text, disallowed_special=())
        if not tokens:
            continue
        start = 0
        while start < len(tokens):
            piece = tokens[start : start + max_tokens]
            chunks.append(
                {
                    "page": page_no,
                    "chunk_index": index,
                    "text": _enc.decode(piece),
                    "token_count": len(piece),
                    # exact character offset of this chunk inside the page text
                    "char_start": len(_enc.decode(tokens[:start])),
                }
            )
            index += 1
            if start + max_tokens >= len(tokens):
                break
            start += max_tokens - overlap
    return chunks

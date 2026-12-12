"""answer.py - retrieve, dedupe, attribute twins, prompt, answer with Groq."""

import os
import sys
import numpy as np
from dotenv import load_dotenv
from groq import Groq
from src.duplicates import find_twins

MODEL = "openai/gpt-oss-20b"
# ── Agent flag ──────────────────────────────────────────────
USE_AGENT = os.getenv("USE_AGENT", "false").lower() == "true"
if USE_AGENT:
    # Lazy import to avoid hard dependency when flag is off
    from src.agent.graph import agent_answer as _agent_answer
SYSTEM = (
    "You are a knowledge base assistant. Answer ONLY using the excerpts provided. "
    "If the excerpts do not contain the answer, reply with exactly: NOT FOUND. "
    "Cite the excerpts you used with their numbers, like [1] or [2], [3]. "
    "If an excerpt says 'also in', those are other documents containing the same fact - "
    "you may mention them as additional sources. "
    "Never use outside knowledge and never invent a citation."
)


def dedupe(chunks):
    """Drop chunks whose chunk_hash was already seen (exact duplicates)."""
    seen = set()
    kept = []
    for c in chunks:
        h = c["metadata"]["chunk_hash"]
        if h in seen:
            continue
        seen.add(h)
        kept.append(c)
    return kept


def build_prompt(question, chunks):
    blocks = []
    for i, c in enumerate(chunks, start=1):
        meta = c["metadata"]
        label = f"[{i}] Source: {meta['source']} - page {meta['page']}"
        if c.get("twins"):
            extra = "; ".join(f"{s} p{p}" for s, p in c["twins"])
            label += f" (also in: {extra})"
        blocks.append(label + "\n" + c["document"])
    excerpts = "\n\n".join(blocks)
    return f"Question: {question}\n\nExcerpts:\n{excerpts}"


def answer(store, question, n=5, where=None, threshold=0.9):
    """Backward-compatible entry point. Routes to agent or legacy pipeline."""
    if USE_AGENT:
        # agent_answer returns a 6-tuple; take the first 3 for backward compatibility
        result = _agent_answer(store, question, n, where, threshold)
        # Return only first 3 for full backward compatibility
        # Caller can unpack 4th if they want trace
        return result[:3]
    # Legacy pipeline (unchanged)
    return _legacy_answer(store, question, n, where, threshold)


def _legacy_answer(store, question, n=5, where=None, threshold=0.9):
    """Original answer logic, renamed."""
    res = store.query(
        question,
        n=n,
        where=where,
        include=["metadatas", "documents", "distances", "embeddings"],
    )
    chunks = [
        {
            "document": doc,
            "metadata": meta,
            "distance": dist,
            "embedding": np.array(emb),
        }
        for doc, meta, dist, emb in zip(
            res["documents"][0],
            res["metadatas"][0],
            res["distances"][0],
            res["embeddings"][0],
        )
    ]
    chunks = dedupe(chunks)
    # attribute: find every other place in the index that says the same thing
    for c in chunks:
        c["twins"] = find_twins(store, c, threshold=threshold)
    prompt = build_prompt(question, chunks)
    load_dotenv()
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )
    return resp.choices[0].message.content, prompt, chunks

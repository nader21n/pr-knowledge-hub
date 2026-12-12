"""duplicates.py - find duplicated chunks, exact (hash) then fuzzy (similarity)."""

from collections import defaultdict
import re

import numpy as np


def load_chunks(store, limit=10000):
    """Fetch every chunk with its text, metadata and embedding."""
    got = store.col.get(include=["documents", "metadatas", "embeddings"], limit=limit)
    return [
        {"id": i, "document": d, "metadata": m, "embedding": np.array(e)}
        for i, d, m, e in zip(
            got["ids"], got["documents"], got["metadatas"], got["embeddings"]
        )
    ]


def exact_groups(chunks):
    """Group chunks by chunk_hash. Returns (groups, duplicate_count)."""
    by_hash = defaultdict(list)
    for c in chunks:
        by_hash[c["metadata"]["chunk_hash"]].append(c)
    groups = list(by_hash.values())
    dup_count = sum(len(g) - 1 for g in groups)
    return groups, dup_count


def unit_vectors(chunks):
    """L2-normalise every embedding, so cosine similarity is a dot product."""
    M = np.vstack([c["embedding"] for c in chunks])
    return M / np.clip(np.linalg.norm(M, axis=1, keepdims=True), 1e-9, None)


def numbers(text):
    """All numbers in the text, as written (used to block unsafe merges)."""
    return re.findall(r"\d+(?:\.\d+)?", text)


def mergeable(a, b, sim, threshold):
    """Similar enough AND no conflicting numbers."""
    if sim < threshold:
        return False
    return numbers(a["document"]) == numbers(b["document"])


def sample_pairs(chunks, unit, n=400, min_sim=0.5, seed=0):
    """Random sample of chunks -> all pairs with similarity >= min_sim."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(chunks), size=min(n, len(chunks)), replace=False)
    S = unit[idx] @ unit[idx].T
    pairs = []
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            s = float(S[a, b])
            if s >= min_sim:
                pairs.append((s, idx[a], idx[b]))
    pairs.sort(reverse=True)
    return pairs


def cluster_chunks(chunks, unit, threshold=0.9):
    """Greedy clustering: a chunk joins the most similar cluster whose
    representative it is close enough to and numerically compatible with."""
    reps, clusters = [], []
    for i in range(len(chunks)):
        if reps:
            sims = unit[reps] @ unit[i]
            k = int(np.argmax(sims))
            best_sim = float(sims[k])
        else:
            k, best_sim = -1, 0.0
        if k >= 0 and mergeable(chunks[i], chunks[reps[k]], best_sim, threshold):
            clusters[k].append(i)
        else:
            reps.append(i)
            clusters.append([i])
    return clusters


def find_twins(store, chunk, threshold=0.9, n=8):
    """Chunks ELSEWHERE in the index that say the same thing as this one.

    Returns [(source, page), ...] - every other place the fact appears, so the
    answer can cite all of them. Requires the chunk to carry an 'embedding'.
    """
    res = store.col.query(
        query_embeddings=[chunk["embedding"].tolist()],
        n_results=n,
        include=["metadatas", "documents", "distances"],
    )
    twins = []
    seen = {(chunk["metadata"]["source"], chunk["metadata"]["page"])}
    for meta, doc, dist in zip(
        res["metadatas"][0], res["documents"][0], res["distances"][0]
    ):
        sim = 1.0 - float(dist)  # cosine space: distance = 1 - similarity
        if sim < threshold:
            continue
        if (meta["source"], meta["page"]) in seen:
            continue
        if numbers(doc) != numbers(chunk["document"]):
            continue  # numeric guard: different numbers, no merge
        twins.append((meta["source"], meta["page"]))
        seen.add((meta["source"], meta["page"]))
    return twins

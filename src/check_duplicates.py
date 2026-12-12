"""check_duplicates.py - measure exact dedupe, tune the fuzzy threshold, merge."""

import sys
from collections import Counter
import numpy as np
from src.store import HubStore
from src.duplicates import (
    load_chunks,
    exact_groups,
    unit_vectors,
    sample_pairs,
    cluster_chunks,
)

THRESHOLD = float(sys.argv[1]) if len(sys.argv) > 1 else 0.9


def show(chunk):
    return f"{chunk['metadata']['source']} p{chunk['metadata']['page']}"


def main():
    store = HubStore()
    chunks = load_chunks(store)
    groups, dup_count = exact_groups(chunks)
    print(f"total chunks      : {len(chunks)}")
    print(f"unique chunk_hash : {len(groups)}")
    print(f"exact duplicates  : {dup_count} ({dup_count / max(len(chunks), 1):.1%})")
    unit = unit_vectors(chunks)
    pairs = sample_pairs(chunks, unit, n=400, min_sim=0.5)
    print(f"\nsampled pairs with sim >= 0.5 : {len(pairs)}")
    buckets = Counter()
    for s, _, _ in pairs:
        buckets[f"{int(s * 10) / 10:.1f}"] += 1
    for k in sorted(buckets):
        print(f"  {k}-{float(k) + 0.1:.1f}: {buckets[k]}")
    print("\n-- top pairs to inspect --")
    for s, a, b in pairs[:15]:
        print(f"  sim {s:.3f}")
        print(f"    A: {show(chunks[a])} | {chunks[a]['document'][:110]!r}")
        print(f"    B: {show(chunks[b])} | {chunks[b]['document'][:110]!r}")
    clusters = cluster_chunks(chunks, unit, THRESHOLD)
    merged_chunks = sum(len(c) - 1 for c in clusters)
    print(
        f"\nthreshold {THRESHOLD}: clusters {len(clusters)} | "
        f"merged {merged_chunks} ({merged_chunks / len(chunks):.1%})"
    )
    print("-- example merged clusters (all sources kept) --")
    for c in [c for c in clusters if len(c) > 1][:5]:
        print(f"  cluster of {len(c)}:")
        print(f"      text: {chunks[c[0]]['document'][:100]!r}")
        for i in c:
            print(f"    {show(chunks[i])}")


if __name__ == "__main__":
    main()

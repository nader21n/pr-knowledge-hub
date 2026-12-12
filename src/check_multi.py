"""check_multi.py - prove the index is multi-document."""

from collections import Counter
from src.store import HubStore

TARGET = "Attention Is All You Need (Transformer).pdf"
QUESTION = "how do transformer models use attention?"


def main():
    store = HubStore()
    print("total chunks:", store.col.count())
    got = store.col.get(include=["metadatas"], limit=10000)
    per_source = Counter(m["source"] for m in got["metadatas"])
    print("\n-- chunks per document --")
    for source, n in per_source.most_common():
        print(f"  {n:>4}  {source}")
        print(f"\n-- cross-document: {QUESTION!r} --")
    res = store.query(QUESTION, n=5)
    for meta, dist in zip(res["metadatas"][0], res["distances"][0]):
        print(f"  {meta['source'][:44]:<44} p{meta['page']:<3} dist {dist:.3f}")
    print(f"\n-- filtered to {TARGET} --")
    res = store.query(QUESTION, n=5, where={"source": TARGET})
    print(
        "  results:",
        len(res["ids"][0]),
        "| sources:",
        {m["source"] for m in res["metadatas"][0]},
    )


if __name__ == "__main__":
    main()

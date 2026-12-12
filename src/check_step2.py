"""check_step2.py - ingest one file, then ask it a question.
Run from the project root:  python -m src.check_step2 [path-to-file]
Default file: data/pdfs/sample.txt
"""

import sys
from pathlib import Path
from src.store import HubStore


def main():
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/pdfs/sample.txt")
    if not target.exists():
        sys.exit(f"not found: {target}  (create it first, or pass a path)")
    store = HubStore()
    doc_id, n = store.add_document(target)
    print(f"ingested {target.name}: doc_id={doc_id[:12]}... chunks={n}")
    print("total chunks in index:", store.col.count())
    question = "what is this document about?"
    print(f"\nquestion: {question}")
    print("\n-- unfiltered top 3 --")
    res = store.query(question, n=3)
    for meta, doc, dist in zip(
        res["metadatas"][0], res["documents"][0], res["distances"][0]
    ):
        print(
            f"  p{meta['page']} chunk {meta['chunk_index']} | {meta['token_count']} tok | dist {dist:.3f}"
        )
        print(f"    {doc[:90]!r}")
    print("\n-- filtered: source == target.name --")
    res = store.query(question, n=3, where={"source": target.name})
    print(
        "  results:",
        len(res["ids"][0]),
        "| sources:",
        {m["source"] for m in res["metadatas"][0]},
    )


if __name__ == "__main__":
    main()

"""ingest.py - ingest every document in a folder into the one shared index."""

import sys
from pathlib import Path
from src.store import HubStore

SUPPORTED = {".pdf", ".txt", ".md"}


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/pdfs")
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in SUPPORTED)
    store = HubStore()
    print(f"folder: {folder} | documents: {len(files)}")
    for i, path in enumerate(files, 1):
        doc_id, n = store.add_document(path)
        print(f"[{i:>2}/{len(files)}] {path.name:<52} chunks={n}")
    print(f"\ntotal chunks in index: {store.col.count()}")


if __name__ == "__main__":
    main()

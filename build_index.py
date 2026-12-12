"""
build_index.py - build a DEMO index from demo_docs/ (into STORAGE_PATH) and
pre-download the embedding model, so runtime does not need internet for embeddings.

It NEVER touches the default storage/ index. Writes to STORAGE_PATH (default
"storage_demo"); kh_server.py reads STORAGE_PATH (default "storage").
"""
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEMO_DIR = ROOT / "demo_docs"

# Target index: STORAGE_PATH env (default "storage_demo"). NEVER touches default storage/.
STORAGE_PATH = Path(os.getenv("STORAGE_PATH", "storage_demo"))
if not STORAGE_PATH.is_absolute():
    STORAGE_PATH = ROOT / STORAGE_PATH

SUPPORTED = {".pdf", ".txt", ".md"}


def main() -> int:
    if not DEMO_DIR.exists():
        print(f"ERROR: {DEMO_DIR} not found")
        return 1
    files = sorted(p for p in DEMO_DIR.iterdir() if p.suffix.lower() in SUPPORTED)
    if not files:
        print(f"ERROR: no supported files in {DEMO_DIR}")
        return 1

    # Rebuild ONLY the target (storage_demo/ by default). Never touches storage/.
    if STORAGE_PATH.exists():
        shutil.rmtree(STORAGE_PATH)
    STORAGE_PATH.mkdir(parents=True, exist_ok=True)

    from src.store import HubStore

    store = HubStore(path=str(STORAGE_PATH))

    total = 0
    for i, p in enumerate(files, 1):
        _doc_id, n = store.add_document(p)
        total += n
        print(f"[{i}/{len(files)}] {p.name}: chunks={n}")
    print(f"indexed {len(files)} docs -> {total} chunks -> {STORAGE_PATH}")

    # pre-download / warm the embedding model (ONNX MiniLM) so runtime needs no internet for embeddings
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

    ef = DefaultEmbeddingFunction()
    ef(["warmup"])  # triggers model download/caching
    print(f"embedding model warmed (cached). target: {STORAGE_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
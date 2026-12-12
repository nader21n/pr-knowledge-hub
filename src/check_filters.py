"""check_filters.py - prove every combined filter returns ONLY allowed chunks.
The invariant under test: a filtered query must never return a chunk whose
source is outside the allowed set, and never a page outside the allowed range.
"""

from src.store import HubStore
from src.filters import build_filter

QUESTION = "how do transformer models use attention?"
A = "Attention Is All You Need (Transformer).pdf"
XL = "XLNet Generalized Autoregressive Pretraining.pdf"
BERT = "BERT Pre-training of Deep Bidirectional Transformers.pdf"
GPT4 = "GPT-4 Technical Report.pdf"
# (name, where-clause, allowed sources or None, page range or None, allowed doc_types or None)
CASES = [
    ("one source", build_filter(sources=A), {A}, None, None),
    ("two sources ($in)", build_filter(sources=[XL, BERT]), {XL, BERT}, None, None),
    ("doc_type = pdf", build_filter(doc_type="pdf"), None, None, {"pdf"}),
    (
        "source + page range",
        build_filter(sources=GPT4, page_min=5, page_max=10),
        {GPT4},
        (5, 10),
        None,
    ),
]


def main():
    store = HubStore()
    all_ok = True
    for name, where, allowed_sources, page_range, allowed_types in CASES:
        res = store.query(QUESTION, n=10, where=where)
        metas = res["metadatas"][0]
        sources = {m["source"] for m in metas}
        pages = [m["page"] for m in metas]
        types = {m["doc_type"] for m in metas}
        problems = []
        if allowed_sources is not None and not sources <= allowed_sources:
            problems.append(f"wrong sources: {sorted(sources - allowed_sources)}")
        if page_range is not None:
            lo, hi = page_range
            bad = [p for p in pages if not (lo <= p <= hi)]
            if bad:
                problems.append(f"pages outside {lo}-{hi}: {bad}")
        if allowed_types is not None and not types <= allowed_types:
            problems.append(f"wrong doc_types: {sorted(types - allowed_types)}")
        status = "PASS" if not problems else "FAIL"
        all_ok = all_ok and not problems
        print(f"[{status}] {name}: {len(metas)} hits | sources={sorted(sources)}")
        for p in problems:
            print("        " + p)
    print("\nALL FILTERS OK" if all_ok else "\nSOME FILTERS FAILED")


if __name__ == "__main__":
    main()

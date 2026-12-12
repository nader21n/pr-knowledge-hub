"""
test_agent_retry.py - integration test for the retry loop.

Scenario: a question that has NO relevant docs in the store.
Expected flow: retrieve -> grade_docs (drops all) -> rewrite_query -> retrieve ->
grade_docs -> rewrite_query ... until MAX_RETRIES, then generate_answer (NOT FOUND).
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.store import HubStore
from src.agent.graph import agent_answer, MAX_RETRIES


def _make_irrelevant_store(path: Path) -> HubStore:
    """Store with a document about pancakes - nothing to do with transformers."""
    store = HubStore(path=str(path))
    txt = path / "irrelevant.txt"
    txt.write_text(
        "Pancake recipe: mix flour, eggs, milk, and butter. "
        "Cook on a griddle until golden brown. Serve with syrup. "
        "Repeat for a stack of three pancakes. Let cool before eating.",
        encoding="utf-8",
    )
    store.add_document(txt)
    return store


def test_retry_loop():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        store = _make_irrelevant_store(Path(tmp))
        try:
            answer_text, prompt, chunks, trace, citations, sources = agent_answer(
                store, "what is attention in transformers?", n=5
            )
        finally:
            # Release Chroma file locks before tempdir cleanup (Windows locks files)
            try:
                store.client.close()
            except Exception:
                pass

        nodes = [t["node"] for t in trace]
        rewrite_count = nodes.count("rewrite_query")

        # 1. Exactly MAX_RETRIES rewrites happen
        assert rewrite_count == MAX_RETRIES, (
            f"expected {MAX_RETRIES} rewrites, got {rewrite_count}\nnodes={nodes}"
        )
        # 2. Ends with generate_answer
        assert nodes[-1] == "generate_answer", f"last node: {nodes[-1]}"
        # 3. No relevant docs -> NOT FOUND, no citations/sources
        assert answer_text == "NOT FOUND", f"unexpected answer: {answer_text[:120]}"
        assert citations == [], f"expected no citations, got {citations}"
        assert sources == [], f"expected no sources, got {sources}"
        # 4. llm_calls accurate: rewrite_query == 1 each, generate_answer == 0 (no docs)
        for t in trace:
            if t["node"] == "rewrite_query":
                assert t["llm_calls"] == 1, f"rewrite llm_calls={t['llm_calls']}"
        gen = [t for t in trace if t["node"] == "generate_answer"]
        assert gen and gen[-1]["llm_calls"] == 0, "generate_answer should be 0 llm calls (NOT FOUND, no docs)"

        print("RETRY TEST PASSED")
        print(f"  rewrites: {rewrite_count}/{MAX_RETRIES}")
        print(f"  nodes: {nodes}")
        print(f"  answer: {answer_text}")


if __name__ == "__main__":
    test_retry_loop()
    print("ALL RETRY TESTS PASSED")
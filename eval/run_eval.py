"""run_eval.py - evaluate the knowledge base: citation rules + LLM-as-judge.

Run from the project root:   python -m eval.run_eval
Results are appended to eval/results.jsonl (one JSON object per case), so a
re-run resumes instead of paying for the same case twice.
"""
import json
import time
from pathlib import Path

from src.store import HubStore
from src.answer import answer
from src.filters import build_filter
from eval.citations import check_citations
from eval.judge import judge

RESULTS = Path("eval/results.jsonl")

# filter_source: when set, the "n5_filtered" config restricts the search to it
QUESTIONS = [
    {"q": "how do transformer models use attention?", "filter_source": "Attention Is All You Need (Transformer).pdf"},
    {"q": "what is the main security control family in NIST 800-53?", "filter_source": "NIST Security and Privacy Controls.pdf"},
    {"q": "what is the capital of France?", "filter_source": None},
    {"q": "how does BERT pre-train language representations?", "filter_source": "BERT Pre-training of Deep Bidirectional Transformers.pdf"},
    {"q": "what is retrieval-augmented generation?", "filter_source": "Retrieval-Augmented Generation for Knowledge-Intensive NLP (RAG).pdf"},
    {"q": "how many parameters does GPT-4 have?", "filter_source": None},
    {"q": "what is LoRA and why is it used?", "filter_source": None},
    {"q": "how does HTTP caching decide what is fresh?", "filter_source": "HTTP Caching.pdf"},
    {"q": "what is the robots exclusion protocol?", "filter_source": None},
    {"q": "what is chain-of-thought prompting?", "filter_source": None},
    {"q": "what is the role of the Aerospace Safety Advisory Panel?", "filter_source": "sample.txt"},
    {"q": "what is the difference between HTTP/1.1 and HTTP/2?", "filter_source": None},
]

CONFIGS = [
    ("n5", {"n": 5}),
    ("n8", {"n": 8}),
    ("n5_filtered", {"n": 5}),          # filter applied only when filter_source is set
]


def load_done():
    done = set()
    if RESULTS.exists():
        for line in RESULTS.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((row["question"], row["config"]))
    return done


def append(row):
    with RESULTS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def main():
    store = HubStore()
    done = load_done()
    total = len(QUESTIONS) * len(CONFIGS)
    print(f"questions: {len(QUESTIONS)} | configs: {len(CONFIGS)} | cases: {total} | done: {len(done)}")

    for item in QUESTIONS:
        question = item["q"]
        for name, cfg in CONFIGS:
            if (question, name) in done:
                continue

            where = None
            if name == "n5_filtered" and item["filter_source"]:
                where = build_filter(sources=item["filter_source"])

            answer_text, prompt, chunks = answer(store, question, n=cfg["n"], where=where)
            citations = check_citations(answer_text, chunks)
            scores = judge(question, answer_text, chunks)

            row = {
                "question": question,
                "config": name,
                "n": cfg["n"],
                "filter": where,
                "answer": answer_text,
                "sources": [f"{c['metadata']['source']} p{c['metadata']['page']}" for c in chunks],
                "citations": citations,
                "judge": scores,
            }
            append(row)
            done.add((question, name))
            print(
                f"[{len(done)}/{total}] {name:<12} "
                f"g={scores['grounded']} c={scores['citation_accuracy']} a={scores['answered']} "
                f"cite_ok={citations['valid']} :: {question[:52]}"
            )
            time.sleep(1)      # stay friendly to the free rate limits

    summarize()


def summarize():
    rows = [json.loads(l) for l in RESULTS.read_text(encoding="utf-8").splitlines() if l.strip()]
    print("\n================ SUMMARY ================")
    for name, _ in CONFIGS:
        sub = [r for r in rows if r["config"] == name]
        if not sub:
            continue
        k = len(sub)
        avg = lambda key: sum(r["judge"][key] for r in sub) / k
        passed = sum(1 for r in sub if r["judge"]["verdict"] == "pass")
        cite_ok = sum(1 for r in sub if r["citations"]["valid"])
        print(
            f"{name:<12} n={k:>2} | grounded {avg('grounded'):.2f} "
            f"citation {avg('citation_accuracy'):.2f} answered {avg('answered'):.2f} "
            f"| pass {passed}/{k} | citations valid {cite_ok}/{k}"
        )
    models = {r["judge"].get("model") for r in rows}
    print("judge models used:", models)


if __name__ == "__main__":
    main()

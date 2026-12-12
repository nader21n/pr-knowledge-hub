"""rejudge.py - re-run the judge on saved cases whose rubric changed.

Only cases whose stored answer is NOT FOUND are affected by the "answered"
rubric fix, so only those are re-judged (cheap). Usage: python -m eval.rejudge
"""
import json
from pathlib import Path

from src.store import HubStore
from src.filters import build_filter
from eval.judge import judge

RESULTS = Path("eval/results.jsonl")


def main():
    rows = [json.loads(l) for l in RESULTS.read_text(encoding="utf-8").splitlines() if l.strip()]
    store = HubStore()
    changed = 0

    for r in rows:
        if not r["citations"]["is_not_found"]:
            continue

        where = build_filter(sources=r["filter"]["source"]) if r.get("filter") else None
        res = store.query(r["question"], n=r["n"], where=where)
        chunks = [
            {"document": d, "metadata": m}
            for d, m in zip(res["documents"][0], res["metadatas"][0])
        ]
        scores = judge(r["question"], r["answer"], chunks)
        r["judge"] = scores
        changed += 1
        print(f"rejudged: {r['config']:<12} {r['question'][:48]:<48} -> {scores['grounded']}/{scores['citation_accuracy']}/{scores['answered']} {scores['verdict']}")

    RESULTS.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    print(f"\nupdated {changed} cases in {RESULTS}")


if __name__ == "__main__":
    main()

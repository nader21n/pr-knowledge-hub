"""
eval/agent_vs_legacy.py - EVAL-ONLY comparison: LangGraph agent vs legacy pipeline.
Does NOT modify production behavior - adds eval scripts only.

Per question, 2 runs, 2 modes:
  agent  -> agent_answer() directly (gets trace / llm_calls / tokens / citations / sources)
  legacy -> _legacy_answer() (single generation; tokens captured via a tracking wrapper)

Also logs, per agent run, the top-k cosine sims and the judge decision on borderline
docs (reusing graph internals) so the 0.7/0.3 thresholds can be calibrated with real data.

Outputs:
  eval/results_agent_vs_legacy.jsonl   (one row per question/mode/run)
  eval/calibration_sims.jsonl         (per agent run: docs with sim + bucket + judge decision)
  stdout: one comparison table (legacy vs agent)
"""
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.store import HubStore
from src.agent.graph import (
    agent_answer, _groq_client, _safe_llm_call, _parse_relevance_json,
    CHEAP_MODEL, RERANK_THRESHOLD, LOW_SIM,
)
import src.answer as answer_mod
from src.answer import _legacy_answer
from eval.citations import check_citations
from eval.judge import judge

EXISTING_QUESTIONS = [
    "how do transformer models use attention?",
    "what is the main security control family in NIST 800-53?",
    "what is the capital of France?",
    "how does BERT pre-train language representations?",
    "what is retrieval-augmented generation?",
    "how many parameters does GPT-4 have?",
    "what is LoRA and why is it used?",
    "how does HTTP caching decide what is fresh?",
    "what is the robots exclusion protocol?",
    "what is chain-of-thought prompting?",
    "what is the role of the Aerospace Safety Advisory Panel?",
    "what is the difference between HTTP/1.1 and HTTP/2?",
]

# Answers that are NOT in the 16 PDFs (general knowledge / absent topics).
NOT_FOUND_QUESTIONS = [
    "what is the capital of Egypt?",
    "who won the 2024 FIFA World Cup?",
    "what is the boiling point of water in Fahrenheit?",
    "how many sides does a hexagon have?",
    "what is the password for the office Wi-Fi network?",
    "which planet is known as the Red Planet?",
]

ALL_QUESTIONS = EXISTING_QUESTIONS + NOT_FOUND_QUESTIONS
N_RUNS = 2
N_RETRIEVE = 5  # matches the agent's hardcoded retrieve n=5


def normalize_answer(a: str) -> str:
    # models often render citations full-width 【1】; normalize for deterministic checks
    return a.replace("【", "[").replace("】", "]")


# --- capture legacy token usage via a tracking wrapper around answer_mod.Groq ---
_REAL_GROQ = answer_mod.Groq
_LAST_USAGE = {"u": None}


class _TrackingCompletions:
    def __init__(self, real):
        self._real = real

    def create(self, **kw):
        resp = self._real.create(**kw)
        _LAST_USAGE["u"] = getattr(resp, "usage", None)
        return resp


class _TrackingChat:
    def __init__(self, real_chat):
        self._real = real_chat  # the real client.chat object

    @property
    def completions(self):
        return _TrackingCompletions(self._real.completions)


class _TrackingGroq:
    def __init__(self, *a, **k):
        self._real = _REAL_GROQ(*a, **k)

    @property
    def chat(self):
        return _TrackingChat(self._real.chat)


def _usage_tokens(usage):
    if usage is None:
        return None, None
    return (int(getattr(usage, "prompt_tokens", 0) or 0),
            int(getattr(usage, "completion_tokens", 0) or 0))


def run_agent(store, q, n=N_RETRIEVE):
    t0 = time.perf_counter()
    ans, prompt, chunks, trace, cites, sources = agent_answer(store, q, n=n)
    lat = (time.perf_counter() - t0) * 1000
    return {
        "answer": ans, "chunks": chunks, "citations": cites, "sources": sources,
        "trace": trace,
        "llm_calls": sum(t["llm_calls"] for t in trace),
        "tokens_in": sum((t["tokens_in"] or 0) for t in trace),
        "tokens_out": sum((t["tokens_out"] or 0) for t in trace),
        "latency_ms": lat,
    }


def run_legacy(store, q, n=N_RETRIEVE):
    answer_mod.Groq = _TrackingGroq
    _LAST_USAGE["u"] = None
    t0 = time.perf_counter()
    ans, prompt, chunks = _legacy_answer(store, q, n=n)
    lat = (time.perf_counter() - t0) * 1000
    tin, tout = _usage_tokens(_LAST_USAGE["u"])
    return {
        "answer": ans, "chunks": chunks, "citations": None, "sources": None,
        "trace": None, "llm_calls": 1,
        "tokens_in": tin, "tokens_out": tout, "latency_ms": lat,
    }


def _chunks_from_query(store, q, n=N_RETRIEVE):
    res = store.query(q, n=n, include=["metadatas", "documents", "distances"])
    import numpy as np
    return [
        {"document": d, "metadata": m, "distance": dist}
        for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


def calibration(store, q, n=N_RETRIEVE):
    """Log top-k sims + borderline judge decisions (replicates grade_docs' judge)."""
    docs = _chunks_from_query(store, q, n)
    sims = [1.0 - float(d["distance"]) for d in docs]
    borderline = [i for i, s in enumerate(sims) if LOW_SIM <= s < RERANK_THRESHOLD]
    decisions = {}
    if borderline:
        client = _groq_client()
        blocks = [f"[{j}] {docs[i]['document'][:500]}" for j, i in enumerate(borderline)]
        prompt = (
            "You are a relevance judge. For each excerpt, decide whether it answers the question. "
            "Reply with ONLY a JSON object mapping each index to 'RELEVANT' or 'NOT_RELEVANT', "
            "e.g. {\"0\": \"RELEVANT\", \"1\": \"NOT_RELEVANT\"}.\n\n"
            f"Question: {q}\n\n" + "\n\n".join(blocks)
        )
        content, _ = _safe_llm_call(
            client, CHEAP_MODEL,
            [
                {"role": "system", "content": "Relevance judge. Reply with ONLY the JSON object. No explanation, no markdown."},
                {"role": "user", "content": prompt},
            ],
            max_completion_tokens=1024,
        )
        rel = _parse_relevance_json(content, len(borderline))
        for j, i in enumerate(borderline):
            decisions[i] = rel.get(j, False)
    out = []
    for i, d in enumerate(docs):
        s = sims[i]
        bucket = "keep" if s >= RERANK_THRESHOLD else ("drop" if s < LOW_SIM else "borderline")
        out.append({
            "index": i,
            "source": d["metadata"].get("source"),
            "page": int(d["metadata"].get("page", 0)),
            "sim": round(s, 4),
            "bucket": bucket,
            "judge_relevant": decisions.get(i) if bucket == "borderline" else None,
        })
    return out


def is_not_found(ans: str) -> bool:
    return ans.strip().upper().startswith("NOT FOUND")


def main():
    store = HubStore(path=str(ROOT / "storage"))
    rows = []
    calib = []
    total = len(ALL_QUESTIONS) * 2 * N_RUNS
    done = 0
    for q in ALL_QUESTIONS:
        for mode in ("agent", "legacy"):
            for run in range(1, N_RUNS + 1):
                if mode == "agent":
                    r = run_agent(store, q)
                    calib.append({"question": q, "run": run, "docs": calibration(store, q)})
                else:
                    r = run_legacy(store, q)
                ans_norm = normalize_answer(r["answer"])
                cit = check_citations(ans_norm, r["chunks"])
                j = judge(q, ans_norm, r["chunks"])
                nf = is_not_found(r["answer"])
                rows.append({
                    "question": q, "mode": mode, "run": run,
                    "is_not_found_q": q in NOT_FOUND_QUESTIONS,
                    "answer": r["answer"][:400],
                    "is_not_found": nf,
                    "citations": r.get("citations"), "sources": r.get("sources"),
                    "citation_valid": cit["valid"], "cited_numbers": cit["cited_numbers"],
                    "judge": j,
                    "llm_calls": r["llm_calls"],
                    "tokens_in": r["tokens_in"], "tokens_out": r["tokens_out"],
                    "latency_ms": round(r["latency_ms"], 1),
                })
                done += 1
                print(f"[{done}/{total}] {mode:6} run{run} :: {q[:55]}")
                with open(ROOT / "eval/results_agent_vs_legacy.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
        with open(ROOT / "eval/calibration_sims.jsonl", "a", encoding="utf-8") as f:
            for c in calib[-2:]:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")

    _summarize(rows, NOT_FOUND_QUESTIONS)


def _avg(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 3) if xs else None


def _pctl(xs, p):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = max(0, int(round((len(xs) - 1) * p / 100)))
    return round(xs[k], 1)


def _summarize(rows, not_found_qs):
    print("\n================ COMPARISON: legacy vs agent ================")
    hdr = f"{'metric':<26}{'legacy':>12}{'agent':>12}"
    print(hdr)
    print("-" * len(hdr))

    def agg(mode):
        rs = [r for r in rows if r["mode"] == mode]
        absent = [r for r in rs if r["is_not_found_q"]]
        return {
            "quality_grounded": _avg([r["judge"]["grounded"] for r in rs]),
            "quality_citeacc": _avg([r["judge"]["citation_accuracy"] for r in rs]),
            "quality_answered": _avg([r["judge"]["answered"] for r in rs]),
            "pass_rate": round(sum(1 for r in rs if r["judge"]["verdict"] == "pass") / len(rs), 3),
            "cite_valid_rate": round(sum(1 for r in rs if r["citation_valid"]) / len(rs), 3),
            "nf_accuracy": round(sum(1 for r in absent if r["is_not_found"]) / len(absent), 3) if absent else None,
            "avg_llm_calls": _avg([r["llm_calls"] for r in rs]),
            "avg_tokens_in": _avg([r["tokens_in"] for r in rs]),
            "avg_tokens_out": _avg([r["tokens_out"] for r in rs]),
            "lat_p50": _pctl([r["latency_ms"] for r in rs], 50),
            "lat_p95": _pctl([r["latency_ms"] for r in rs], 95),
            "n": len(rs),
        }

    L, A = agg("legacy"), agg("agent")
    def row(label, lv, av):
        print(f"{label:<26}{str(lv):>12}{str(av):>12}")
    row("runs (n)", L["n"], A["n"])
    row("quality: grounded (0-2)", L["quality_grounded"], A["quality_grounded"])
    row("quality: citation_accuracy (0-2)", L["quality_citeacc"], A["quality_citeacc"])
    row("quality: answered (0-2)", L["quality_answered"], A["quality_answered"])
    row("judge pass rate", L["pass_rate"], A["pass_rate"])
    row("citation valid rate", L["cite_valid_rate"], A["cite_valid_rate"])
    row("NOT FOUND accuracy (absent Qs)", L["nf_accuracy"], A["nf_accuracy"])
    row("avg llm_calls", L["avg_llm_calls"], A["avg_llm_calls"])
    row("avg tokens in", L["avg_tokens_in"], A["avg_tokens_in"])
    row("avg tokens out", L["avg_tokens_out"], A["avg_tokens_out"])
    row("latency p50 (ms)", L["lat_p50"], A["lat_p50"])
    row("latency p95 (ms)", L["lat_p95"], A["lat_p95"])
    print("\nNote: agent rows use agent_answer() directly (with trace); legacy uses _legacy_answer().")
    print("Calibration (sims + borderline judge decisions) in eval/calibration_sims.jsonl")


if __name__ == "__main__":
    # reset outputs
    for fn in ("results_agent_vs_legacy.jsonl", "calibration_sims.jsonl"):
        p = ROOT / "eval" / fn
        if p.exists():
            p.unlink()
    main()
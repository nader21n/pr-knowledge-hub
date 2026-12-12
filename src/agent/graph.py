"""
agent/graph.py — LangGraph agent layer for KnowledgeHub.
Reuses existing retrieval (store.query) and citation validation.
Backward-compatible: same answer() signature, optional trace field.
"""

import json
import os
import re
import time
from typing import TypedDict, List, Optional, Literal
from langgraph.graph import StateGraph, END
from groq import Groq
from src.store import HubStore
from src.duplicates import find_twins

# NOTE: dedupe, build_prompt, MODEL imported lazily inside generate_answer()
# to avoid circular import with src.answer (which imports agent_answer from here)

# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────
USE_AGENT = os.getenv("USE_AGENT", "false").lower() == "true"
CHEAP_MODEL = os.getenv("CHEAP_MODEL", "openai/gpt-oss-20b")
FRONTIER_MODEL = os.getenv("FRONTIER_MODEL", "openai/gpt-oss-120b")
RERANK_THRESHOLD = float(os.getenv("RERANK_THRESHOLD", "0.7"))  # cosine sim
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "2"))
LOW_SIM = 0.3  # below this, drop without LLM


# ──────────────────────────────────────────────
# State
# ──────────────────────────────────────────────
class AgentState(TypedDict):
    question: str
    docs: List[dict]  # retrieved chunks with metadata, embeddings
    answer: str  # final answer text
    citations: List[int]  # validated chunk indices (1-based, into final docs)
    sources: List[dict]  # [{"source": str, "page": int}, ...] per citation
    retries: int  # number of rewrite loops
    trace: List[dict]  # [{"node", "latency_ms", "llm_calls", "tokens_in", "tokens_out"}]
    model: Optional[str]  # model override from /ask
    _store: HubStore  # runtime store instance (not serialized)


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────
def _groq_client() -> Groq:
    """Create Groq client. GROQ_API_KEY from os.environ first, .env as fallback."""
    key = os.getenv("GROQ_API_KEY")
    if not key:
        # Fallback: read .env (same pattern as agent_app.py)
        from pathlib import Path

        env = {}
        env_path = Path(".env")
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                if "=" in line and not line.startswith("#"):
                    k, v = line.split("=", 1)
                    env[k.strip()] = v.strip()
            key = env.get("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY not set in environment or .env")
    return Groq(api_key=key)


def _now() -> float:
    return time.perf_counter()


def _record_trace(
    state: AgentState,
    node: str,
    start: float,
    llm_calls: int = 0,
    tokens_in: Optional[int] = None,
    tokens_out: Optional[int] = None,
):
    state["trace"].append(
        {
            "node": node,
            "latency_ms": round((_now() - start) * 1000, 1),
            "llm_calls": llm_calls,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
        }
    )


def _safe_llm_call(
    client: Groq, model: str, messages: list, **kwargs
) -> tuple[Optional[str], Optional[dict]]:
    """Call Groq with error handling. Returns (content, usage) where usage is
    {"input": n, "output": m} or None if unavailable/failed."""
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.2,
            **kwargs,
        )
        content = resp.choices[0].message.content
        usage = None
        if getattr(resp, "usage", None) is not None:
            usage = {
                "input": int(getattr(resp.usage, "prompt_tokens", 0) or 0),
                "output": int(getattr(resp.usage, "completion_tokens", 0) or 0),
            }
        return content, usage
    except Exception:
        return None, None


def _resolve_model(state: AgentState, default: str) -> str:
    return state.get("model") or default


def _parse_relevance_json(content: Optional[str], n: int) -> dict[int, bool]:
    """Parse JSON like {"0": "RELEVANT", ...} from LLM output. Robust to
    surrounding text; falls back to empty dict on failure."""
    if not content:
        return {}
    m = re.search(r"\{.*\}", content, re.DOTALL)
    if not m:
        return {}
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}
    result = {}
    for j in range(n):
        raw = data.get(str(j), data.get(j, ""))
        result[j] = str(raw).upper() == "RELEVANT"
    return result


# ──────────────────────────────────────────────
# Nodes
# ──────────────────────────────────────────────
def route_question(state: AgentState) -> AgentState:
    """
    Cheap heuristic first:
    - Short factual questions (< 10 words, no 'why/how/compare') → direct_answer
    - Everything else → retrieve
    Only calls LLM if heuristic is unclear (ambiguous).
    """
    start = _now()
    q = state["question"].strip()
    words = q.split()
    # Heuristic: simple factual lookup
    is_simple = (
        len(words) < 10
        and not any(
            w in q.lower() for w in ["why", "how", "compare", "explain", "analyze"]
        )
        and q.endswith("?")
    )
    if is_simple:
        state["_route"] = "direct_answer"
    else:
        state["_route"] = "retrieve"
    _record_trace(state, "route_question", start, 0)
    return state


def retrieve(state: AgentState) -> AgentState:
    """Wrap existing store.query + dedupe + find_twins as a tool node."""
    from src.answer import dedupe  # lazy import to avoid circular dependency
    start = _now()
    store: HubStore = state["_store"]
    question = state["question"]
    res = store.query(
        question, n=5, include=["metadatas", "documents", "distances", "embeddings"]
    )
    import numpy as np

    chunks = [
        {
            "document": doc,
            "metadata": meta,
            "distance": dist,
            "embedding": np.array(emb),
        }
        for doc, meta, dist, emb in zip(
            res["documents"][0],
            res["metadatas"][0],
            res["distances"][0],
            res["embeddings"][0],
        )
    ]
    chunks = dedupe(chunks)
    for c in chunks:
        c["twins"] = find_twins(store, c, threshold=0.9)
    state["docs"] = chunks
    _record_trace(state, "retrieve", start, 0)
    return state


def grade_docs(state: AgentState) -> AgentState:
    """
    Threshold first (no LLM): sim >= RERANK_THRESHOLD keep, sim < LOW_SIM drop.
    Only borderline docs (LOW_SIM <= sim < RERANK_THRESHOLD) go to ONE batched
    LLM call that returns JSON relevance per doc. Records llm_calls and tokens.
    """
    start = _now()
    docs = state["docs"]
    question = state["question"]

    keep_idx: List[int] = []
    borderline_idx: List[int] = []
    for i, doc in enumerate(docs):
        dist = doc.get("distance", 1.0)
        sim = 1.0 - float(dist)
        if sim >= RERANK_THRESHOLD:
            keep_idx.append(i)
        elif sim < LOW_SIM:
            pass  # drop without LLM
        else:
            borderline_idx.append(i)

    llm_calls = 0
    tokens_in: Optional[int] = None
    tokens_out: Optional[int] = None
    if borderline_idx:
        client = _groq_client()
        model = _resolve_model(state, CHEAP_MODEL)
        blocks = [
            f"[{j}] {docs[i]['document'][:500]}" for j, i in enumerate(borderline_idx)
        ]
        prompt = (
            "You are a relevance judge. For each excerpt, decide whether it answers the question. "
            "Reply with ONLY a JSON object mapping each index to 'RELEVANT' or 'NOT_RELEVANT', "
            "e.g. {\"0\": \"RELEVANT\", \"1\": \"NOT_RELEVANT\"}.\n\n"
            f"Question: {question}\n\n" + "\n\n".join(blocks)
        )
        content, usage = _safe_llm_call(
            client,
            model,
            [
                {"role": "system", "content": "Relevance judge. Reply with ONLY the JSON object. No explanation, no markdown."},
                {"role": "user", "content": prompt},
            ],
            max_completion_tokens=1024,
        )
        llm_calls = 1
        if usage:
            tokens_in = usage["input"]
            tokens_out = usage["output"]
        relevance = _parse_relevance_json(content, len(borderline_idx))
        for j, i in enumerate(borderline_idx):
            if relevance.get(j, False):
                keep_idx.append(i)

    state["docs"] = [docs[i] for i in sorted(keep_idx)]
    _record_trace(state, "grade_docs", start, llm_calls, tokens_in, tokens_out)
    return state


def rewrite_query(state: AgentState) -> AgentState:
    """Rewrite the query for better retrieval. Uses model override or CHEAP_MODEL."""
    start = _now()
    client = _groq_client()
    model = _resolve_model(state, CHEAP_MODEL)
    question = state["question"]
    prompt = (
        "Rewrite the question to be more specific and searchable for a vector database. "
        "Keep the same intent. Output ONLY the rewritten question.\n\n"
        f"Original: {question}"
    )
    rewritten, usage = _safe_llm_call(
        client,
        model,
        [
            {
                "role": "system",
                "content": "Query rewriter for vector search. Output only the rewritten question.",
            },
            {"role": "user", "content": prompt},
        ],
    )
    tokens_in = usage["input"] if usage else None
    tokens_out = usage["output"] if usage else None
    if rewritten:
        state["question"] = rewritten.strip()
    state["retries"] += 1
    _record_trace(state, "rewrite_query", start, 1 if rewritten else 0, tokens_in, tokens_out)
    return state


def generate_answer(state: AgentState) -> AgentState:
    """Generate answer with validated citations and source attribution."""
    from src.answer import build_prompt  # lazy import to avoid circular dependency
    start = _now()
    client = _groq_client()
    model = _resolve_model(state, FRONTIER_MODEL)
    question = state["question"]
    docs = state["docs"]
    if not docs:
        state["answer"] = "NOT FOUND"
        state["citations"] = []
        state["sources"] = []
        _record_trace(state, "generate_answer", start, 0)
        return state
    prompt = build_prompt(question, docs)
    answer_text, usage = _safe_llm_call(
        client,
        model,
        [
            {
                "role": "system",
                "content": (
                    "You are a knowledge base assistant. Answer ONLY using the excerpts provided. "
                    "If the excerpts do not contain the answer, reply with exactly: NOT FOUND. "
                    "Cite the excerpts you used with their numbers, like [1] or [2], [3]. "
                    "If an excerpt says 'also in', those are other documents containing the same fact - "
                    "you may mention them as additional sources. "
                    "Never use outside knowledge and never invent a citation."
                ),
            },
            {"role": "user", "content": prompt},
        ],
    )
    state["answer"] = answer_text or "NOT FOUND"
    # Extract and validate citations: must be 1..len(docs), dedupe, keep order.
    # Accept both ASCII [n] and full-width 【n】 (models often render it full-width).
    raw = [int(x) for x in re.findall(r"[\[【](\d+)[\]】]", state["answer"])]
    seen = set()
    validated = []
    for c in raw:
        if 1 <= c <= len(docs) and c not in seen:
            seen.add(c)
            validated.append(c)
    state["citations"] = validated
    state["sources"] = [
        {"source": str(docs[c - 1]["metadata"]["source"]), "page": int(docs[c - 1]["metadata"]["page"])}
        for c in validated
    ]
    tokens_in = usage["input"] if usage else None
    tokens_out = usage["output"] if usage else None
    _record_trace(state, "generate_answer", start, 1 if answer_text else 0, tokens_in, tokens_out)
    return state


def direct_answer(state: AgentState) -> AgentState:
    """Answer without retrieval for simple factual questions."""
    start = _now()
    client = _groq_client()
    model = _resolve_model(state, CHEAP_MODEL)
    question = state["question"]
    prompt = f"Answer concisely: {question}"
    answer_text, usage = _safe_llm_call(
        client,
        model,
        [
            {"role": "user", "content": prompt},
        ],
    )
    state["answer"] = answer_text or "NOT FOUND"
    state["citations"] = []
    state["sources"] = []
    state["docs"] = []
    tokens_in = usage["input"] if usage else None
    tokens_out = usage["output"] if usage else None
    _record_trace(state, "direct_answer", start, 1 if answer_text else 0, tokens_in, tokens_out)
    return state


# ──────────────────────────────────────────────
# Conditional edges
# ──────────────────────────────────────────────
def route_after_question(state: AgentState) -> Literal["retrieve", "direct_answer"]:
    return state.get("_route", "retrieve")


def route_after_grade(state: AgentState) -> Literal["generate_answer", "rewrite_query"]:
    if state["retries"] >= MAX_RETRIES:
        return "generate_answer"
    if not state["docs"]:
        return "rewrite_query"
    return "generate_answer"


# ──────────────────────────────────────────────
# Graph builder
# ──────────────────────────────────────────────
def build_graph() -> StateGraph:
    g = StateGraph(AgentState)
    g.add_node("route_question", route_question)
    g.add_node("retrieve", retrieve)
    g.add_node("grade_docs", grade_docs)
    g.add_node("rewrite_query", rewrite_query)
    g.add_node("generate_answer", generate_answer)
    g.add_node("direct_answer", direct_answer)
    g.set_entry_point("route_question")
    g.add_conditional_edges("route_question", route_after_question)
    g.add_edge("retrieve", "grade_docs")
    g.add_conditional_edges("grade_docs", route_after_grade)
    g.add_edge("rewrite_query", "retrieve")
    g.add_edge("generate_answer", END)
    g.add_edge("direct_answer", END)
    return g.compile()


# ──────────────────────────────────────────────
# Public entry point (same signature as answer())
# ──────────────────────────────────────────────
_graph = None


def agent_answer(
    store: HubStore,
    question: str,
    n: int = 5,
    where=None,
    threshold: float = 0.9,
    model: Optional[str] = None,
):
    """
    Drop-in replacement for answer() with optional trace.
    Returns: (answer_text, prompt, chunks, trace, citations, sources)
    """
    from src.answer import build_prompt  # lazy import to avoid circular dependency
    global _graph
    if _graph is None:
        _graph = build_graph()
    initial_state: AgentState = {
        "question": question,
        "docs": [],
        "answer": "",
        "citations": [],
        "sources": [],
        "retries": 0,
        "trace": [],
        "model": model,
        "_store": store,
    }
    final_state = _graph.invoke(initial_state)
    # Rebuild prompt for backward compatibility (same format as old answer())
    prompt = (
        build_prompt(question, final_state["docs"])
        if final_state["docs"]
        else f"Question: {question}\n\nExcerpts:"
    )
    # Return 6-tuple (legacy answer() still takes [:3])
    return (
        final_state["answer"],
        prompt,
        final_state["docs"],
        final_state["trace"],
        final_state.get("citations", []),
        final_state.get("sources", []),
    )

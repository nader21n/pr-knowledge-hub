import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import os

logger = logging.getLogger(__name__)

KH_ROOT = Path(__file__).resolve().parents[1]

# In-memory per-IP rate limit for /ask (default 5 requests / 60s)
RATE_LIMIT_MAX = int(os.getenv("RATE_LIMIT_MAX", "5"))
RATE_WINDOW_SEC = int(os.getenv("RATE_WINDOW_SEC", "60"))
_rate_store: dict[str, list[float]] = {}


def _client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _rate_limit_ok(request: Request) -> bool:
    ip = _client_ip(request)
    now = time.time()
    window = _rate_store.setdefault(ip, [])
    window[:] = [t for t in window if now - t < RATE_WINDOW_SEC]
    if len(window) >= RATE_LIMIT_MAX:
        return False
    window.append(now)
    return True


# Agent flag - lazy import to avoid hard dependency when flag is off
USE_AGENT = os.getenv("USE_AGENT", "false").lower() == "true"
if USE_AGENT:
    from src.agent.graph import agent_answer


@asynccontextmanager
async def lifespan(app: FastAPI):
    from src.store import HubStore

    app.state.store = HubStore(path=os.getenv("STORAGE_PATH") or str(KH_ROOT / "storage"))
    app.state.ready = True
    yield
    app.state.ready = False

app = FastAPI(title="KnowledgeHub service", lifespan=lifespan)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


class ChunkOut(BaseModel):
    text: str
    source: str
    page: int


class SearchResponse(BaseModel):
    chunks: list[ChunkOut]
    count: int


# ──────────────────────────────────────────────
# /ask endpoint (LangGraph agent)
# ──────────────────────────────────────────────
class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    model: str | None = None  # optional model override, passed through to agent
    n: int = Field(default=5, ge=1, le=20)


class SourceOut(BaseModel):
    source: str
    page: int


class TraceEntry(BaseModel):
    node: str
    latency_ms: float
    llm_calls: int
    tokens_in: int | None = None
    tokens_out: int | None = None


class AskResponse(BaseModel):
    answer: str
    citations: list[int]
    sources: list[SourceOut]
    trace: list[TraceEntry]


def _normalize(doc: str, meta: dict) -> ChunkOut:
    return ChunkOut(
        text=doc,
        source=str(meta.get("source", "unknown")),
        page=int(meta.get("page", 0)),
    )


@app.get("/health")
def health(request: Request):
    if not getattr(request.app.state, "ready", False):
        return JSONResponse(status_code=503, content={"status": "index_not_ready"})
    return {"status": "ok"}


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest, request: Request):
    if not getattr(request.app.state, "ready", False):
        return JSONResponse(status_code=503, content={"detail": "index_not_ready"})
    res = request.app.state.store.query(req.query, n=req.top_k)
    chunks = [
        _normalize(d, m) for d, m in zip(res["documents"][0], res["metadatas"][0])
    ]
    return SearchResponse(chunks=chunks, count=len(chunks))


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, request: Request):
    if not getattr(request.app.state, "ready", False):
        return JSONResponse(status_code=503, content={"detail": "index_not_ready"})

    if not _rate_limit_ok(request):
        return JSONResponse(
            status_code=429,
            content={"detail": f"rate limit exceeded ({RATE_LIMIT_MAX}/{RATE_WINDOW_SEC}s per IP)"},
        )

    if not USE_AGENT:
        return JSONResponse(
            status_code=501,
            content={"detail": "Agent not enabled. Set USE_AGENT=true to use /ask endpoint."},
        )

    try:
        # agent_answer returns (answer, prompt, chunks, trace, citations, sources)
        answer_text, _, chunks, trace, citations, sources = agent_answer(
            store=request.app.state.store,
            question=req.question,
            n=req.n,
            model=req.model,
        )

        # Convert trace to response format (tokens come from the graph)
        trace_entries = [
            TraceEntry(
                node=t.get("node", "unknown"),
                latency_ms=t.get("latency_ms", 0.0),
                llm_calls=t.get("llm_calls", 0),
                tokens_in=t.get("tokens_in"),
                tokens_out=t.get("tokens_out"),
            )
            for t in trace
        ]

        return AskResponse(
            answer=answer_text,
            citations=citations,
            sources=[SourceOut(source=s["source"], page=s["page"]) for s in sources],
            trace=trace_entries,
        )

    except Exception:
        # Log the real exception server-side; return a generic message to the client.
        logger.exception("agent_error")
        return JSONResponse(status_code=500, content={"detail": "agent_error"})


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host=host, port=port)

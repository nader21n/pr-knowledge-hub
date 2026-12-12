# KnowledgeHub

Multi-document RAG with a LangGraph agent — ask a question across your documents and get a cited answer, or a clear "not found" instead of a hallucination.

KnowledgeHub is a retrieval-augmented generation (RAG) service over one shared document index. A question runs through a LangGraph agent that retrieves relevant passages, grades them, and either generates a grounded, cited answer or declares the answer is not in the documents. It handles multiple documents in a single index, cites the passages it used, and is built to refuse rather than invent. It also serves as the retrieval backend for the sibling Cost-Aware Agent Router project, which calls it over HTTP.

## Live demo

Live demo: coming soon

The interactive API docs are served by FastAPI's Swagger UI at `/docs` (e.g. `http://localhost:8000/docs` when run locally).

## Architecture

LangGraph flow (`src/agent/graph.py`):

```
route_question
   │
   ├─ (simple factual: <10 words, no why/how/compare) ──► direct_answer
   │                                                        (LLM, no retrieval, no citations)
   ▼
 retrieve ──► grade_docs ──(relevant docs)──► generate_answer  (LLM call → cited answer)
   ▲                 │
   │                 │ no relevant docs AND retries < MAX_RETRIES
   │                 ▼
   │          rewrite_query ──(retry, max 2)──► retrieve
   │                 │
   └─────────────────┘
                      │ retries >= MAX_RETRIES (still no relevant docs)
                      ▼
                generate_answer (empty docs) → "NOT FOUND"  (no LLM call, llm_calls: 0)
```

Key design choices:

- **Cheap-first grading.** Chunks with very high or very low similarity skip the LLM entirely; only borderline chunks are judged (default similarity threshold 0.7, with a low cut around 0.3).
- **One batched judge call.** Borderline chunks are sent together in a single LLM call that returns per-chunk relevance as JSON, instead of one call per chunk.
- **Citation validation.** Citations come from the agent's validated state (the retrieved chunk ids) and are checked against the sources, so an answer cannot cite something that was not retrieved.
- **Per-node trace.** Every node records latency, `llm_calls`, and token usage (when the provider reports it), making cost and latency visible per step.

Ingestion: PDFs are extracted page by page, chunked (200 tokens, 40 overlap, measured with a tokenizer), and upserted into one shared Chroma index with deterministic ids, so re-running never duplicates. An architecture diagram lives in [`docs/architecture.svg`](docs/architecture.svg).

## API

Base URL defaults to `http://127.0.0.1:8000` locally (override with `HOST`/`PORT`; the Docker image serves on 7860 via `ENV PORT`).

- `GET /health` → `200 {"status":"ok"}`, or `503` if the index is not ready.
- `POST /search` `{ "query": "...", "top_k": 5 }` → `{ "chunks": [{"text","source","page"}], "count" }`.
- `POST /ask` `{ "question": "...", "n": 5 }` → `{ "answer", "citations", "sources", "trace" }`. `question` is capped at 500 characters (422 beyond that), and `/ask` is rate-limited to 5 requests per minute per IP (429 beyond that). With `USE_AGENT=false`, `/ask` returns `501`; if the index is not ready it returns `503`.

Example request (real, from a local run against the demo index with the agent enabled):

```http
POST /ask HTTP/1.1
Host: 127.0.0.1:8000
Content-Type: application/json

{"question": "What is Low-Rank Adaptation (LoRA) and what problem does it solve?", "n": 4}
```

Real response (same local run):

```json
{
  "answer": "Low‑Rank Adaptation (LoRA) is a technique for fine‑tuning large neural networks that **freezes the pretrained weights** and adds **small trainable low‑rank matrices** (typically expressed as a product \\(B A\\)) to selected layers. Only these low‑rank matrices are updated, which dramatically reduces the number of trainable parameters and the optimizer's memory usage.\n\nThe method addresses the **high memory and storage cost of full fine‑tuning**, where every weight of a large model must be updated. By using low‑rank updates, LoRA makes it practical to adapt very large models on modest hardware, and the learned updates can be merged back into the original weights at inference with no extra latency.\n\nSource: [1]",
  "citations": [1],
  "sources": [
    {"source": "06_lora_fine_tuning.pdf", "page": 1}
  ],
  "trace": [
    {"node": "route_question", "latency_ms": 0.0, "llm_calls": 0},
    {"node": "retrieve", "latency_ms": 757.4, "llm_calls": 0},
    {"node": "grade_docs", "latency_ms": 1489.0, "llm_calls": 1, "tokens_in": 278, "tokens_out": 439},
    {"node": "generate_answer", "latency_ms": 974.0, "llm_calls": 1, "tokens_in": 329, "tokens_out": 258}
  ]
}
```

(The happy path above has no rewrite; a `rewrite_query` node appears only when the agent retries. When retries are exhausted and no relevant docs remain, the flow goes to `generate_answer` with empty docs, which returns "NOT FOUND" with `llm_calls: 0` — no LLM call.)

## Agent vs legacy evaluation

A separate harness (`eval/agent_vs_legacy.py`) compared the LangGraph agent against the legacy pipeline: 18 questions (12 answerable, 6 not in the documents) × 2 runs × 2 modes = 72 runs.

| Metric (legacy → agent) | Value |
|---|---|
| avg LLM calls | 1 → 3.278 |
| quality: grounded (0–2) | 1.944 → 1.861 |
| quality: citation accuracy (0–2) | 2 → 1.861 |
| quality: answered (0–2) | 2 → 1.889 |
| judge pass rate | 0.944 → 0.917 |
| citation valid rate | 1.0 → 1.0 |
| NOT FOUND accuracy (6 absent questions) | 1.0 → 1.0 |
| avg tokens in / out | 1161/170 → 1512/839 |
| latency p95 | ~12.3s → ~28.4s |

Honest read: quality is roughly equal on this small test set (the agent is marginally lower on grounded/citation scores), NOT FOUND accuracy is 1.0 in both modes — the agent declines instead of hallucinating on absent questions — but the agent costs noticeably more: ~3.3× the LLM calls, more tokens, and much higher p95 latency from the extra retrieve/grade/rewrite steps. Adaptive routing (using the agent only where it earns its cost) is the natural next step.

## Configuration

Environment variables actually read by the code. Secrets are never stored in the image — `GROQ_API_KEY` is supplied at runtime (environment / `--env-file`), never baked in.

| Variable | Default | Read by | Notes |
|---|---|---|---|
| `GROQ_API_KEY` | — | agent / server | Groq API key; required for `/ask` in agent mode |
| `USE_AGENT` | `false` | server | enables `/ask` agent (`false` → 501) |
| `STORAGE_PATH` | `storage` (server) / `storage_demo` (build_index) | server, build_index | path to the Chroma index |
| `HOST` | `0.0.0.0` | server (main) | bind host |
| `PORT` | `8000` (server default) / `7860` (Docker `ENV PORT`) | server (main) | bind port — 8000 matches the Agent Router's client URL |
| `RATE_LIMIT_MAX` | `5` | server | `/ask` per-IP request limit |
| `RATE_WINDOW_SEC` | `60` | server | rate-limit window (seconds) |
| `CHEAP_MODEL` | `openai/gpt-oss-20b` | agent | cheap model for routing/grading |
| `FRONTIER_MODEL` | `openai/gpt-oss-120b` | agent | stronger model |
| `MAX_RETRIES` | `2` | agent | max `rewrite_query` retries |
| `RERANK_THRESHOLD` | `0.7` | agent | similarity at/above which docs skip the LLM judge |

## Run locally and with Docker

Local (Python):

```bash
# demo index into storage_demo (does not touch the default storage/)
python build_index.py

# your own PDFs into the default index
python -m src.ingest data/pdfs

# run the API in agent mode on 0.0.0.0:8000 (needs GROQ_API_KEY in env/.env)
USE_AGENT=true python -m src.kh_server
# interactive docs: http://127.0.0.1:8000/docs
```

Docker (any container runtime; verified locally):

```bash
docker build -t knowledgehub .
docker run --rm -p 7860:7860 --env-file .env.docker knowledgehub
```

The image builds the demo index into `storage_demo` at build time and serves on port 7860 (non-root). Pass your Groq key at runtime via `--env-file` (e.g. `.env.docker` containing `GROQ_API_KEY=...`); it is not baked into the image.

## Docker and deployment

The `Dockerfile` builds a demo index from `demo_docs/` (7 original CC0 documents) at build time, runs as non-root on port 7860, and takes secrets via env only.

Originally planned as a live demo on Hugging Face Spaces (Docker SDK); Docker Spaces now require a paid plan, so the deployment is verified locally with Docker. The same image runs on any container host. There is no live URL.

## Demo data

`demo_docs/` holds 7 small original documents (CC0, 2 pages each, varied and partly related topics) used to build the demo index (`storage_demo`, ~14 chunks).

## Your documents (`data/pdfs`)

The 15 research papers used for development are **not** included in this repository. To use your own documents, drop PDFs into `data/pdfs/` and index them with `python -m src.ingest data/pdfs`, or use the built-in `demo_docs/` via `python build_index.py` (which builds `storage_demo`). The 15 papers were:

1. Attention Is All You Need (Transformer)
2. BERT Pre-training of Deep Bidirectional Transformers
3. Deep contextualized word representations (ELMo)
4. Deep Residual Learning for Image Recognition (ResNet)
5. Exploring the Limits of Transfer Learning (T5)
6. GPT-4 Technical Report
7. HTTP Caching
8. HTTP Semantics
9. Language Models are Few-Shot Learners (GPT-3)
10. NIST Security and Privacy Controls
11. Retrieval-Augmented Generation for Knowledge-Intensive NLP (RAG)
12. RoBERTa A Robustly Optimized BERT Pretraining Approach
13. Sequence to Sequence Learning with Neural Networks
14. Training Language Models to Follow Instructions (InstructGPT)
15. XLNet Generalized Autoregressive Pretraining

## Project layout

```
src/
  kh_server.py      FastAPI service (/health, /search, /ask); default port 8000
  ingest.py         PDF → text → chunk → upsert into the Chroma index
  store.py          Chroma wrapper (query, deterministic ids)
  chunk.py          tokenization-based chunking (200/40)
  agent/graph.py    LangGraph flow (route/retrieve/grade/generate/rewrite/NOT FOUND)
  answer.py, filters.py, duplicates.py, check_*.py   helpers / diagnostics
build_index.py      builds the demo index (STORAGE_PATH, default storage_demo)
tests/              pytest suite (ask hardening, rate-limit/XFF, agent retries, server)
eval/               agent_vs_legacy.py harness + calibration_sims.jsonl (raw logs ignored)
demo_docs/          7 CC0 PDFs for the demo index
docs/architecture.svg
data/pdfs/          (optional) your own PDFs — not committed
```

## Implementation notes / fixes

| Issue | Fix |
|---|---|
| Server default port drifted to 7860 for HF, but the Agent Router calls `http://127.0.0.1:8000` | `kh_server.py` default back to **8000**; Docker still sets `ENV PORT=7860` |
| `build_index.py` risked clobbering the default `storage/` | writes to `STORAGE_PATH` (default `storage_demo`); server reads the same var (default `storage`) |
| Behind a proxy, `request.client.host` is the proxy IP (shared rate-limit bucket) | rate limit keyed by the first `X-Forwarded-For` IP when present, else `client.host` |

## Skills demonstrated

- LangGraph agent design (routing, retrieval, grading, rewriting, grounded "NOT FOUND")
- RAG evaluation (agent vs legacy, LLM-judge, per-node cost/latency tracing)
- Docker (multi-stage-free image, non-root, build-time index)
- FastAPI (typed models, validation, rate limiting, error codes)
- Cost/latency awareness (cheap-first grading, batched judge, token/call accounting)

## Limitations and next steps

- **Retries cost extra.** On borderline/out-of-scope questions the `rewrite_query` loop adds LLM calls, tokens and latency; the agent used ~3.3× the calls of the legacy pipeline for roughly equal quality here.
- **Latency / cold starts.** First calls and p95 latency are high (agent p95 ~28s in the eval) and depend on the model and host; free tiers can be slower.
- **Rate limit is per-process and in-memory.** Fine for a single demo instance, not shared across workers/instances.
- **Next:** a shared rate-limit store, a reranker step, and observability/tracing would harden it for multi-user use.

## License

MIT — see [LICENSE](LICENSE).
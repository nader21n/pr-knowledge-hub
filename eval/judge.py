"""judge.py - LLM-as-judge on a fixed 0-2 rubric, temperature 0, JSON output.

The judge is a DIFFERENT model from the generator when possible, to limit
self-preference bias. It is blind to which model produced the answer.
"""
import json
import os
import time

from dotenv import load_dotenv
from groq import Groq

JUDGE_MODEL = "qwen/qwen3.8-27b"
FALLBACK_MODEL = "openai/gpt-oss-20b"   # used only if the judge model is unavailable

SYSTEM = (
    "You are a strict evaluator of RAG answers. Score the answer against the "
    "excerpts only, never against outside knowledge.\n"
    "Rubric (integer 0, 1 or 2 for each):\n"
    "- grounded: 2 = every claim is supported by the excerpts; 1 = most claims "
    "supported with a few unsupported; 0 = contains claims not in the excerpts.\n"
    "- citation_accuracy: 2 = every citation number points to an excerpt that "
    "supports the claim; 1 = some citations are off; 0 = citations missing or wrong.\n"
    "- answered: 2 = directly and completely answers the question, or correctly "
    "replies NOT FOUND when the excerpts do not contain the answer; 1 = partial or "
    "partly off-topic; 0 = does not answer, or says NOT FOUND when the excerpts DO "
    "contain the answer.\n"
    "Reply with JSON only, no prose: "
    '{"grounded": int, "citation_accuracy": int, "answered": int, "reason": "one short sentence"}'
)


def _call(client, model, messages):
    """One chat call with JSON mode; falls back to plain text if unsupported."""
    try:
        return client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0,
            response_format={"type": "json_object"},
        )
    except Exception:
        return client.chat.completions.create(
            model=model, messages=messages, temperature=0
        )


def _parse(text):
    """Parse the judge's JSON, tolerating stray prose around it."""
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end != -1:
            return json.loads(text[start:end + 1])
        raise


def judge(question, answer, chunks, retries=2):
    """Return {'grounded','citation_accuracy','answered','reason','verdict','model'}.

    chunks = the excerpts that were placed in the prompt, in order.
    """
    load_dotenv()
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    excerpts = "\n\n".join(
        f"[{i}] {c['metadata']['source']} - page {c['metadata']['page']}\n{c['document']}"
        for i, c in enumerate(chunks, start=1)
    )
    messages = [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": (
                f"Question: {question}\n\n"
                f"Answer to evaluate:\n{answer}\n\n"
                f"Excerpts:\n{excerpts}"
            ),
        },
    ]

    last_err = None
    for model in (JUDGE_MODEL, FALLBACK_MODEL):
        for attempt in range(retries):
            try:
                resp = _call(client, model, messages)
                data = _parse(resp.choices[0].message.content)
                scores = {
                    "grounded": int(data["grounded"]),
                    "citation_accuracy": int(data["citation_accuracy"]),
                    "answered": int(data["answered"]),
                    "reason": str(data.get("reason", "")),
                }
                scores["verdict"] = (
                    "pass"
                    if min(scores["grounded"], scores["citation_accuracy"], scores["answered"]) >= 2
                    else "fail"
                )
                scores["model"] = model
                return scores
            except Exception as e:                      # bad JSON, 429, model missing
                last_err = e
                time.sleep(2 * (attempt + 1))
    return {
        "grounded": 0, "citation_accuracy": 0, "answered": 0,
        "reason": f"judge error: {last_err}", "verdict": "error", "model": None,
    }

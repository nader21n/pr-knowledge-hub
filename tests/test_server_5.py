"""
tests/test_server_5.py - the 5 server tests, re-runnable.

Starts two servers itself (USE_AGENT=true on :8010, USE_AGENT=false on :8011),
runs T1-T5 (+ T3 sub-checks: citations, sources, batched grade_docs=1, tokens),
prints a PASS/FAIL summary, and exits nonzero on any failure.

Run from the project root with the project venv:
    python tests/test_server_5.py
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
AGENT_PORT = 8010
LEGACY_PORT = 8011
PY = sys.executable  # the venv python running this test


def _wait_health(url: str, timeout: float = 20.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if httpx.get(f"{url}/health", timeout=2).status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def _start(port: int, use_agent: bool):
    env = os.environ.copy()
    env["USE_AGENT"] = "true" if use_agent else "false"
    return subprocess.Popen(
        [PY, "-m", "uvicorn", "src.kh_server:app",
         "--host", "127.0.0.1", "--port", str(port)],
        cwd=ROOT, env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def main() -> int:
    results = []

    def check(name: str, cond: bool, extra: str = ""):
        results.append((name, bool(cond)))
        print(("PASS" if cond else "FAIL"), "-", name, extra)

    agent = _start(AGENT_PORT, True)
    legacy = _start(LEGACY_PORT, False)
    try:
        ba = f"http://127.0.0.1:{AGENT_PORT}"
        bl = f"http://127.0.0.1:{LEGACY_PORT}"
        if not (_wait_health(ba) and _wait_health(bl)):
            print("FAIL - servers did not start (health check timed out)")
            return 1

        # T1
        r = httpx.get(f"{ba}/health", timeout=10)
        check("T1 /health 200", r.status_code == 200 and r.json().get("status") == "ok", str(r.status_code))

        # T2
        r = httpx.post(f"{ba}/search", json={"query": "what is attention", "top_k": 2}, timeout=10)
        check("T2 /search 200 + 2 chunks", r.status_code == 200 and r.json()["count"] == 2,
              f"count={r.json().get('count')}")

        # T3
        r = httpx.post(f"{ba}/ask", json={"question": "what is attention in transformers?", "n": 5}, timeout=60)
        d = r.json()
        check("T3 /ask 200", r.status_code == 200, str(r.status_code))
        if r.status_code == 200:
            check("T3a citations non-empty", len(d["citations"]) > 0, str(d["citations"]))
            check("T3b sources match citations (source+page)",
                  len(d["sources"]) == len(d["citations"])
                  and all("source" in s and "page" in s for s in d["sources"]),
                  str(d["sources"]))
            gd = [t for t in d["trace"] if t["node"] == "grade_docs"][0]
            check("T3c grade_docs batched = 1 llm call", gd["llm_calls"] == 1, f"llm={gd['llm_calls']}")
            check("T3d tokens filled in trace",
                  any(t["tokens_in"] is not None for t in d["trace"]),
                  str([(t["node"], t["tokens_in"]) for t in d["trace"]]))
            print("   --- trace ---")
            for t in d["trace"]:
                print("     ", t["node"], "| llm:", t["llm_calls"],
                      "| in:", t["tokens_in"], "out:", t["tokens_out"])

        # T4
        r = httpx.post(f"{bl}/ask", json={"question": "test"}, timeout=10)
        check("T4 /ask 501 when USE_AGENT=false", r.status_code == 501, str(r.status_code))

        # T5
        r = httpx.post(f"{bl}/search", json={"query": "test", "top_k": 1}, timeout=10)
        check("T5 /search works on legacy server", r.status_code == 200 and r.json()["count"] >= 1, str(r.status_code))
    finally:
        for p in (agent, legacy):
            p.terminate()
            try:
                p.wait(timeout=5)
            except Exception:
                p.kill()

    failed = [n for n, ok in results if not ok]
    print()
    print("OVERALL:", "ALL 5 PASSED" if not failed else f"FAILED: {failed}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
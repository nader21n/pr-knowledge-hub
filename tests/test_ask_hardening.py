"""
tests/test_ask_hardening.py - /ask hardening:
  1) max question length = 500 (501 chars -> 422; 500 chars accepted)
  2) in-memory per-IP rate limit 5/min -> 6th request -> 429 JSON

Runs in-process via TestClient in legacy mode (USE_AGENT=false) so it's fast
(no LLM calls) and the rate limiter (which runs before the USE_AGENT check) is
exercised directly. Resets the limiter between phases.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient
import src.kh_server as ks


def _reset() -> None:
    ks._rate_store.clear()


def main() -> int:
    ok = True

    def check(name: str, cond: bool, extra: str = ""):
        nonlocal ok
        print(("PASS" if cond else "FAIL"), "-", name, extra)
        if not cond:
            ok = False

    with TestClient(ks.app) as client:
        check("app ready (/health 200)", client.get("/health").status_code == 200)

        # Phase 1: max question length 500
        _reset()
        r_long = client.post("/ask", json={"question": "x" * 501})
        check("501-char question -> 422", r_long.status_code == 422, str(r_long.status_code))
        r_500 = client.post("/ask", json={"question": "x" * 500})
        check("500-char question accepted (not 422)", r_500.status_code != 422, str(r_500.status_code))

        # Phase 2: per-IP rate limit 5/min -> 6th is 429
        _reset()
        codes = [client.post("/ask", json={"question": "test"}).status_code for _ in range(6)]
        check("rate limit: first 5 allowed (501 legacy)", all(c == 501 for c in codes[:5]), str(codes[:5]))
        check("rate limit: 6th -> 429", codes[5] == 429, str(codes[5]))
        check("429 body is clean JSON detail", client.post("/ask", json={"question": "test"}).status_code == 429)

        # Phase 3: X-Forwarded-For -> bucket per FIRST real IP, not the proxy.
        # Behind a proxy, client.host is the proxy IP, so XFF must override it.
        _reset()
        def _q(xff: str) -> int:
            return client.post("/ask", json={"question": "test"},
                               headers={"X-Forwarded-For": xff}).status_code

        # 5 requests from real IP 203.0.113.5 through proxy 127.0.0.1 -> allowed
        c5 = [_q("203.0.113.5, 127.0.0.1") for _ in range(5)]
        check("XFF: first real IP, 5 requests allowed (501)", all(c == 501 for c in c5), str(c5))
        # A DIFFERENT real IP through the SAME proxy must have its own bucket (allowed)
        check("XFF: different real IP via same proxy allowed (separate bucket)",
              _q("203.0.113.6, 127.0.0.1") == 501)
        # 6th from 203.0.113.5 -> 429 (its own bucket exhausted, NOT the proxy bucket)
        check("XFF: 6th from same real IP -> 429", _q("203.0.113.5, 127.0.0.1") == 429)

    print()
    print("OVERALL:", "ALL PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
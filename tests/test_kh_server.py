from fastapi.testclient import TestClient
from src.kh_server import app

client = TestClient(app)
r = client.get("/health")
assert r.status_code == 503, r.text
print("GET /health -> 503 OK")

r = client.post("/search", json={"query": ""})
assert r.status_code == 422, r.text
print("POST /search empty query -> 422 OK")
r = client.post("/search", json={})
assert r.status_code == 422, r.text
print("POST /search missing query -> 422 OK")
print("ALL TESTS PASSED")

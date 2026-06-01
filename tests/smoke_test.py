"""Minimal import smoke test. Run from repo root: python tests/smoke_test.py"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)
r = client.get('/health')
assert r.status_code == 200, r.text
print(r.json())

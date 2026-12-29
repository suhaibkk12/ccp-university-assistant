"""Tests with a fake model, so they run in seconds without Ollama.  Run: cd backend && python -m pytest -q"""
import hashlib
import json
import sys
import time
from pathlib import Path
import httpx
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import config, tools  # noqa: E402
from app.llm import Ollama  # noqa: E402
from app.main import create_app  # noqa: E402
from app.prompts import DECIDE_SYSTEM  # noqa: E402
from app.rag import split, words  # noqa: E402

A, B = {"X-User": "a" * 32}, {"X-User": "b" * 32}


class Fake:
    """Pretends to be the Ollama server: same addresses, same JSON."""
    def __init__(self):
        self.plan, self.answer, self.down = {"action": "chat", "input": ""}, "Hi!", False

    def __call__(self, req):
        if self.down:
            raise httpx.ConnectError("off")
        if req.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": config.CHAT_MODEL + ":latest"}, {"name": config.EMBED_MODEL + ":latest"}]})
        body = json.loads(req.content)
        if req.url.path == "/api/embed":
            out = []
            for t in body["input"]:
                v = [0.001] * 512
                for w in words(t):
                    v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 512] += 1
                out.append(v)
            return httpx.Response(200, json={"embeddings": out})
        planning = body["messages"][0]["content"] == DECIDE_SYSTEM
        text = json.dumps(self.plan) if planning else self.answer(body) if callable(self.answer) else self.answer
        return httpx.Response(200, json={"message": {"content": text}})


def wiki_page(req):
    if "nothing" in req.url.params["gsrsearch"]:
        return httpx.Response(200, json={"batchcomplete": ""})
    return httpx.Response(200, json={"query": {"pages": {"1": {"title": "K2", "extract": "K2 is 8611 metres high.", "fullurl": "https://en.wikipedia.org/wiki/K2"}}}})


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RATE_PER_MINUTE", 100)
    fake = Fake()
    app = create_app(Ollama(transport=httpx.MockTransport(fake)), tools.Wikipedia(httpx.MockTransport(wiki_page)), tmp_path)
    with TestClient(app) as c:
        end = time.time() + 20
        while c.get("/api/health").json()["chunks"] < 26 and time.time() < end:
            time.sleep(.1)
        yield c, fake


def ask(c, text, who=A):
    r = c.post("/api/chat", json={"message": text}, headers=who)
    assert r.status_code == 200, r.text
    return r.json()


def test_dataset_is_indexed_and_page_opens(env):
    c, _ = env
    assert c.get("/api/health").json() == {"ready": True, "model": config.CHAT_MODEL, "chunks": 26}
    assert "AI Chat Assistant" in c.get("/").text


def test_rag_answer_has_source(env):
    c, fake = env
    fake.plan = {"action": "search_documents", "input": "What is overfitting"}
    fake.answer = lambda b: "It memorises data." if "Overfitting happens" in b["messages"][1]["content"] else "NOT_FOUND"
    r = ask(c, "What is overfitting?")
    assert r["text"] == "It memorises data." and "Overfitting" in r["sources"][0]["title"]


def test_invented_number_is_replaced(env):
    c, fake = env
    fake.plan, fake.answer = {"action": "search_documents", "input": "transformer architecture"}, "It came in 1999."
    assert "2017" in ask(c, "Which paper introduced the transformer architecture?")["text"]


def test_falls_back_to_wikipedia(env):
    c, fake = env
    fake.plan = {"action": "search_documents", "input": "K2 height"}
    fake.answer = lambda b: "8611 metres" if "8611" in b["messages"][1]["content"] else "NOT_FOUND"
    r = ask(c, "K2 height")
    assert r["sources"][0]["url"].endswith("K2") and any("Wikipedia" in s for s in r["steps"])


def test_private_upload_and_automatic_answer(env):
    c, fake = env
    fake.plan = {"action": "search_documents", "input": "nothing zebra project deadline"}
    fake.answer = lambda b: "12 March" if "12 March" in b["messages"][1]["content"] else "NOT_FOUND"
    assert "No source found" in ask(c, "zebra project deadline")["text"]
    f = {"file": ("zebra.txt", b"The zebra project deadline is 12 March.")}
    assert c.post("/api/documents", files=f, headers=A).status_code == 200
    got = []
    for _ in range(50):
        got = c.get("/api/updates", headers=A).json()
        if got:
            break
        time.sleep(.1)
    assert got[0]["answer"] == "12 March"                               # answered by itself
    assert c.get("/api/updates", headers=A).json() == []
    assert ask(c, "zebra project deadline")["sources"][0]["title"].startswith("zebra")
    assert "12 March" not in ask(c, "zebra project deadline", B)["text"]  # another user cannot see it
    c.delete("/api/documents/zebra.txt", headers=A)
    assert c.get("/api/documents", headers=A).json()["mine"] == []


def test_tasks_and_calculator(env):
    c, fake = env
    fake.plan = {"action": "save_task", "input": "Call home"}
    ask(c, "remind me to call home")
    fake.plan = {"action": "list_tasks", "input": ""}
    assert "Call home" in ask(c, "my tasks")["text"] and "no saved" in ask(c, "my tasks", B)["text"]
    fake.plan = {"action": "calculate", "input": "(45+55)*2"}
    assert "200" in ask(c, "x")["text"]
    for bad in ("__import__('os')", "9**9**9", "1/0", "a+1", "(" * 90):
        with pytest.raises(ValueError):
            tools.calculate(bad)


def test_bad_input_and_model_off(env):
    c, fake = env
    assert c.post("/api/chat", json={"message": "x"}, headers={"X-User": "short"}).status_code == 400
    assert c.post("/api/chat", json={"message": ""}, headers=A).status_code == 422
    assert c.post("/api/documents", files={"file": ("a.exe", b"x")}, headers=A).status_code == 415
    assert c.post("/api/documents", files={"file": ("a.pdf", b"not a pdf")}, headers=A).status_code == 422
    fake.down = True
    r = c.post("/api/chat", json={"message": "x"}, headers=A)
    assert r.status_code == 503 and "Ollama" in r.json()["detail"]


def test_rate_limit(env, monkeypatch):
    monkeypatch.setattr(config, "RATE_PER_MINUTE", 2)
    c, _ = env
    assert [c.post("/api/chat", json={"message": "x"}, headers=A).status_code for _ in range(3)] == [200, 200, 429]


def test_split_long_text():
    parts = split("word " * 1000)
    assert len(parts) > 4 and all(len(t) <= 900 for _, t in parts)

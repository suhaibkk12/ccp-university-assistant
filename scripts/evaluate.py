"""Measures the project and prints numbers for the report. Ollama must be running.
Run:  python scripts/evaluate.py base-assistant my-assistant"""
import asyncio
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "dataset")]
from app import config  # noqa: E402
from app.llm import Ollama  # noqa: E402
from app.prompts import DECIDE_SCHEMA, DECIDE_SYSTEM  # noqa: E402
from app.rag import Library  # noqa: E402
from source import ROWS  # noqa: E402


async def main(models):
    llm = Ollama()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        lib = Library(llm, tmp)
        await lib.sync_folder()
        for label, col in (("English", 3), ("Roman Urdu", 5)):
            hits = [await lib.search(r[col], "eval") for r in ROWS]
            ok = sum(any(h["heading"] == r[1] for h in hs) for r, hs in zip(ROWS, hits))
            print(f"RAG finds the right passage in the top {config.TOP_K} ({label}): {ok}/{len(ROWS)}")
    val = [json.loads(x)["messages"] for x in (ROOT / "dataset/val.jsonl").read_text(encoding="utf-8").splitlines()]
    decide = [m for m in val if m[0]["content"] == DECIDE_SYSTEM]
    missing = [m for m in val if m[-1]["content"] == "NOT_FOUND"]
    for name in models:
        config.CHAT_MODEL = name
        right = 0
        for m in decide:
            right += (await llm.chat_json(m[:-1], DECIDE_SCHEMA)).get("action") == json.loads(m[-1]["content"])["action"]
        honest = 0
        for m in missing:
            honest += "NOT_FOUND" in await llm.chat(m[:-1], temperature=0)
        print(f"{name}: agent chose the right action {right}/{len(decide)}, admitted missing answers {honest}/{len(missing)}")


asyncio.run(main(sys.argv[1:] or [config.CHAT_MODEL]))

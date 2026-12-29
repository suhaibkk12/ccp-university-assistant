"""Talks to Ollama, the program that runs our model on this computer."""
import asyncio
import json
import httpx
from . import config


class ModelError(Exception):
    """A problem with a message that is safe to show to the user."""


class Ollama:
    def __init__(self, url=config.OLLAMA_URL, transport=None):
        self.http = httpx.AsyncClient(base_url=url, timeout=httpx.Timeout(300, connect=5), transport=transport)
        self.one_at_a_time = asyncio.Semaphore(1)   # a laptop can run one answer at a time

    async def _post(self, path, body):
        try:
            r = await self.http.post(path, json=body)
        except httpx.TimeoutException:
            raise ModelError("The model took too long. Try a shorter question.")
        except httpx.HTTPError:
            raise ModelError("The AI model is not running. Start Ollama and try again.")
        if r.status_code == 404:
            raise ModelError(f"Model '{body['model']}' is not installed in Ollama. See step 2 of the README.")
        if r.status_code >= 400:
            raise ModelError("The AI model returned an error. Try again.")
        return r.json()

    async def chat(self, messages, schema=None, max_tokens=700, temperature=0.3):
        body = {"model": config.CHAT_MODEL, "messages": messages, "stream": False, "keep_alive": "30m",
                "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": 4096}}
        if schema:
            body["format"] = schema          # forces valid JSON
        async with self.one_at_a_time:
            data = await self._post("/api/chat", body)
        return data["message"]["content"].strip()

    async def chat_json(self, messages, schema):
        text = await self.chat(messages, schema, max_tokens=150, temperature=0)
        try:
            data = json.loads(text)
        except ValueError:
            return {}
        return data if isinstance(data, dict) else {}

    async def embed(self, texts):
        out = []
        for i in range(0, len(texts), 16):
            data = await self._post("/api/embed", {"model": config.EMBED_MODEL, "input": texts[i:i + 16]})
            out += data["embeddings"]
        return out

    async def ready(self):
        try:
            r = await self.http.get("/api/tags", timeout=5)
            names = [m["name"] for m in r.json().get("models", [])]
        except (httpx.HTTPError, ValueError):
            return False
        return all(any(n == w or n.split(":")[0] == w for n in names)
                   for w in (config.CHAT_MODEL, config.EMBED_MODEL))

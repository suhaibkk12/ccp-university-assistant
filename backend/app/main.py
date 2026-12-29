"""Web server: the API and the chat page."""
import asyncio
import re
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Literal
from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from . import config
from .agent import Agent
from .llm import ModelError, Ollama
from .rag import Library
from .store import Store
from .tools import Wikipedia


def create_app(llm=None, wiki=None, data=None, watch=True):
    data = data or config.DATA
    data.mkdir(parents=True, exist_ok=True)
    llm = llm or Ollama()
    library, store = Library(llm, data / "chroma"), Store(data / "app.db")
    agent = Agent(llm, library, store, wiki or Wikipedia())
    calls, background = defaultdict(deque), set()

    async def watcher():
        """Runs forever: index changed files, then answer waiting questions."""
        while True:
            try:
                changed = await library.sync_folder()
                if changed:
                    print("Indexed:", ", ".join(changed), "| old questions answered:", await agent.answer_waiting())
            except ModelError as e:
                print("Waiting:", e)
            except Exception as e:                      # one bad file must not stop the automation
                print("Watcher error:", repr(e))
            await asyncio.sleep(config.WATCH_SECONDS)

    def later(coro):
        t = asyncio.create_task(coro)
        background.add(t)
        t.add_done_callback(background.discard)

    async def recheck():
        try:
            await agent.answer_waiting()
        except ModelError as e:
            print("Waiting:", e)

    @asynccontextmanager
    async def lifespan(_):
        if watch:
            later(watcher())
        yield
        for t in list(background):
            t.cancel()

    app = FastAPI(title="AI Chat Assistant", lifespan=lifespan)
    app.state.agent, app.state.library, app.state.store = agent, library, store
    app.add_middleware(CORSMiddleware, allow_origins=config.ORIGINS, allow_methods=["GET", "POST", "DELETE"],
                       allow_headers=["Content-Type", "X-User"])

    @app.exception_handler(ModelError)
    async def model_error(_, e):
        return JSONResponse({"detail": str(e)}, 503)

    def user(x_user: str = Header()):
        """A random secret id made by the browser. It keeps each person's data separate."""
        if not re.fullmatch(r"[A-Za-z0-9-]{20,64}", x_user):
            raise HTTPException(400, "Bad user id")
        return x_user

    def limit(request: Request):
        ip = request.headers.get("cf-connecting-ip") or request.client.host
        now, q = time.monotonic(), calls[ip]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= config.RATE_PER_MINUTE:
            raise HTTPException(429, "Too many messages. Wait a minute, then try again.")
        q.append(now)

    class Turn(BaseModel):
        role: Literal["user", "assistant"]
        content: str = Field(max_length=20000)

    class ChatIn(BaseModel):
        message: str = Field(min_length=1, max_length=config.MAX_MESSAGE)
        history: list[Turn] = Field(default=[], max_length=50)

    @app.get("/api/health")
    async def health():
        return {"ready": await llm.ready(), "model": config.CHAT_MODEL, "chunks": library.db.count()}

    @app.post("/api/chat", dependencies=[Depends(limit)])
    async def chat(body: ChatIn, uid: str = Depends(user)):
        history = [{"role": t.role, "content": t.content[:1500]} for t in body.history[-8:]]
        return await agent.run(body.message.strip(), uid, history)

    @app.get("/api/documents")
    def documents(uid: str = Depends(user)):
        return {"mine": sorted(library.files(uid)), "shared": sorted(t for t, _ in library.files("shared").values())}

    @app.post("/api/documents", dependencies=[Depends(limit)])
    async def upload(file: UploadFile = File(), uid: str = Depends(user)):
        name = re.sub(r"[^\w .()-]", "_", (file.filename or "").replace("\\", "/").split("/")[-1])[-100:]
        if not name.lower().endswith((".pdf", ".md", ".txt")):
            raise HTTPException(415, "Only PDF, TXT and MD files are supported.")
        mine = library.files(uid)
        if name not in mine and len(mine) >= config.MAX_DOCS_PER_USER:
            raise HTTPException(409, "You have reached the document limit. Delete one first.")
        content = await file.read(config.MAX_UPLOAD + 1)
        if len(content) > config.MAX_UPLOAD:
            raise HTTPException(413, "The file is larger than 10 MB.")
        try:
            count = await library.add(name, content, uid)
        except ModelError:
            raise
        except Exception:
            raise HTTPException(422, "This file could not be read.")
        if not count:
            raise HTTPException(422, "No text found. Scanned PDFs are not supported.")
        later(recheck())
        return {"name": name, "chunks": count}

    @app.delete("/api/documents/{name}")
    def delete_document(name: str, uid: str = Depends(user)):
        library.remove(name, uid)
        return {"ok": True}

    @app.get("/api/tasks")
    def tasks(uid: str = Depends(user)):
        return store.tasks(uid)

    @app.delete("/api/tasks/{task_id}")
    def delete_task(task_id: int, uid: str = Depends(user)):
        store.delete_task(uid, task_id)
        return {"ok": True}

    @app.get("/api/updates")
    def updates(uid: str = Depends(user)):
        return store.updates(uid)

    app.mount("/", StaticFiles(directory=config.WEB, html=True), name="web")
    return app

"""RAG: read documents -> split into chunks -> embed -> store in ChromaDB -> search."""
import hashlib
import io
import re
import chromadb
from chromadb.config import Settings
from pypdf import PdfReader
from . import config

SHARED = "shared"
STOP = set("""a an the is are was were be to of in on for and or it this that what which who how why when where do does
did can i you me my we with from as at by about tell explain please kya hai hain ka ki ke ko se me mein aur kaise kyun
kab batao bataen hota hoti hote kis liye""".split())


def words(text):
    return [w for w in re.findall(r"\w+", text.lower()) if w not in STOP and len(w) > 1]


def read_file(name, data: bytes):
    if name.lower().endswith(".pdf"):
        return "\n\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages)
    return data.decode("utf-8", errors="replace")


def split(text, size=900, overlap=150):
    """Split on '## headings' first, then cut long sections into overlapping pieces."""
    out = []
    for part in re.split(r"(?m)^(?=#{1,3} )", text.replace("\x00", "")):
        m = re.match(r"#{1,3} (.+)\n?", part)
        heading, body = (m[1].strip(), part[m.end():].strip()) if m else ("Text", part.strip())
        start = 0
        while start < len(body):
            end = min(start + size, len(body))
            if end < len(body):
                cut = max(body.rfind("\n", start, end), body.rfind(". ", start, end) + 1)
                end = cut if cut > start + size // 2 else end
            piece = body[start:end].strip()
            if piece:
                out.append((heading, piece))
            if end >= len(body):
                break
            start = end - overlap
    return out


class Library:
    def __init__(self, llm, path=None):
        self.llm = llm
        client = chromadb.PersistentClient(str(path or config.DATA / "chroma"), Settings(anonymized_telemetry=False))
        # The model name is part of the name: vectors of different models must never mix.
        name = "docs-" + hashlib.sha1(config.EMBED_MODEL.encode()).hexdigest()[:12]
        self.db = client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"}, embedding_function=None)

    async def add(self, name, data: bytes, owner=SHARED):
        """Returns the number of chunks. The old version of the same document is replaced."""
        chunks = split(read_file(name, data))
        if not chunks:
            return 0
        title = re.sub(r"\.\w+$", "", name).replace("_", " ").replace("-", " ").strip()
        vectors = await self.llm.embed([f"{title} - {h}\n{t}" for h, t in chunks])
        self.remove(name, owner)
        key = hashlib.sha1(f"{owner}/{name}".encode()).hexdigest()
        digest = hashlib.sha1(data).hexdigest()
        self.db.add(ids=[f"{key}-{i}" for i in range(len(chunks))], embeddings=vectors,
                    documents=[t for _, t in chunks],
                    metadatas=[{"owner": owner, "file": name, "title": title, "heading": h, "hash": digest}
                               for h, _ in chunks])
        return len(chunks)

    def remove(self, name, owner):
        self.db.delete(where={"$and": [{"owner": owner}, {"file": name}]})

    def files(self, owner):
        """{file name: (title, hash)}"""
        return {m["file"]: (m["title"], m["hash"]) for m in self.db.get(where={"owner": owner}, include=["metadatas"])["metadatas"]}

    def titles(self, user):
        return [t for t, _ in [*self.files(user).values(), *self.files(SHARED).values()]]

    async def search(self, query, user, k=config.TOP_K):
        """Hybrid search: meaning (vectors) + exact words. Users only see shared and their own documents."""
        if not self.db.count():
            return []
        vector = (await self.llm.embed([query]))[0]
        r = self.db.query(query_embeddings=[vector], n_results=12, where={"owner": {"$in": [SHARED, user]}},
                          include=["documents", "metadatas", "distances"])
        wanted, hits = set(words(query)), []
        for text, meta, dist in zip(r["documents"][0], r["metadatas"][0], r["distances"][0]):
            found = set(words(f"{meta['title']} {meta['heading']} {text}"))
            overlap = len(wanted & found) / len(wanted) if wanted else 0
            hits.append({"title": meta["title"], "heading": meta["heading"], "text": text,
                         "score": round(0.65 * (1 - dist) + 0.35 * overlap, 3)})
        hits.sort(key=lambda h: -h["score"])
        return [h for h in hits[:k] if h["score"] >= config.MIN_SCORE]

    async def sync_folder(self, folder=None):
        """Index new or changed files of the dataset folder. Returns the names that changed."""
        folder, known, changed = folder or config.KNOWLEDGE, self.files(SHARED), []
        names = set()
        for f in sorted(folder.glob("*")):
            if f.suffix.lower() not in (".md", ".txt", ".pdf"):
                continue
            names.add(f.name)
            data = f.read_bytes()
            if known.get(f.name, ("", ""))[1] != hashlib.sha1(data).hexdigest():
                try:
                    if await self.add(f.name, data):
                        changed.append(f.name)
                except (ValueError, KeyError, OSError) as e:
                    print(f"Could not read {f.name}: {e}")
        for gone in set(known) - names:
            self.remove(gone, SHARED)
        return changed

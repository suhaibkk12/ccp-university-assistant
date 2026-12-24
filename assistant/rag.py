"""Retrieval: find the handbook sections that match a question.

Two searches are combined. The vector search (FAISS) finds similar meaning and
the keyword search (BM25) finds exact words such as "XF" or "BBA".
"""
import re
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from .config import EMBEDDING_MODEL, HANDBOOK_DIR, TOP_K


@dataclass
class Section:
    document: str
    title: str
    text: str

    def as_text(self):
        return f"[{self.title}] {self.text}"


def load_sections(folder=HANDBOOK_DIR):
    """Split every handbook file into one chunk per '## ' heading."""
    sections = []
    for path in sorted(folder.glob("*.md")):
        for part in path.read_text(encoding="utf-8").split("\n## ")[1:]:
            title, _, text = part.partition("\n")
            sections.append(Section(path.stem, title.strip(), " ".join(text.split())))
    if not sections:
        raise FileNotFoundError(f"No handbook sections found in {folder}")
    return sections


STOP_WORDS = set("a an and are at be by can do does for from how i if in is it me my "
                 "of on or the there to what when which who will with you your".split())


def words(text):
    found = re.findall(r"[a-z0-9]+", text.lower())
    # Drop a final "s" so that "fees" and "fee" match.
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w
            for w in found if w not in STOP_WORDS]


class Retriever:
    def __init__(self, sections=None, embedder="default"):
        """embedder=None turns the vector search off (keyword search only)."""
        self.sections = sections or load_sections()
        # The title is repeated because it is the best summary of the section.
        self.bm25 = BM25Okapi([words(f"{s.title} {s.title} {s.text}")
                               for s in self.sections])
        self.embedder = embedder
        if embedder is not None:
            import faiss
            if embedder == "default":
                from sentence_transformers import SentenceTransformer
                self.embedder = SentenceTransformer(EMBEDDING_MODEL)
            vectors = self._embed([s.as_text() for s in self.sections])
            self.index = faiss.IndexFlatIP(vectors.shape[1])
            self.index.add(vectors)

    def _embed(self, texts):
        vectors = self.embedder.encode(texts, normalize_embeddings=True)
        return np.asarray(vectors, dtype="float32")

    def search(self, query, k=TOP_K):
        """Merge both rankings with reciprocal rank fusion."""
        scores = np.zeros(len(self.sections))
        keyword = self.bm25.get_scores(words(query))
        for rank, i in enumerate(np.argsort(-keyword, kind="stable")[:10]):
            if keyword[i] > 0:
                scores[i] += 1 / (60 + rank)
        if self.embedder is not None:
            _, ids = self.index.search(self._embed([query]), min(10, len(self.sections)))
            for rank, i in enumerate(ids[0]):
                scores[i] += 1 / (60 + rank)
        best = np.argsort(-scores, kind="stable")[:k]
        return [self.sections[i] for i in best if scores[i] > 0]

"""Local RAG: PDF parsing, chunking, Gemini embeddings, and a NumPy vector store.

Everything is stored locally under ./index so personal documents never leave
your machine except as embedding requests to the Gemini API.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from google import genai
from google.genai import types
from pypdf import PdfReader

EMBED_MODEL = "gemini-embedding-001"
INDEX_DIR = Path("index")
VECTORS_PATH = INDEX_DIR / "vectors.npy"
META_PATH = INDEX_DIR / "meta.json"

# The embeddings endpoint accepts a limited number of inputs per call.
_EMBED_BATCH = 100


# --------------------------------------------------------------------------- #
# PDF -> text -> chunks
# --------------------------------------------------------------------------- #
def extract_pdf_text(file) -> str:
    """Extract text from a PDF. `file` may be a path or a file-like object."""
    reader = PdfReader(file)
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            pages.append(text)
    return "\n\n".join(pages)


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> list[str]:
    """Split text into ~chunk_size character chunks with a sliding overlap.

    Breaks on whitespace near the boundary so words aren't cut in half.
    """
    text = " ".join(text.split())  # normalise whitespace
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            # back up to the last space so we don't split mid-word
            space = text.rfind(" ", start, end)
            if space > start:
                end = space
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


# --------------------------------------------------------------------------- #
# Embeddings
# --------------------------------------------------------------------------- #
def _embed(client: genai.Client, texts: list[str], task_type: str) -> np.ndarray:
    """Embed a list of texts and return L2-normalised vectors (N, dim)."""
    vectors: list[list[float]] = []
    for i in range(0, len(texts), _EMBED_BATCH):
        batch = texts[i : i + _EMBED_BATCH]
        result = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        vectors.extend(e.values for e in result.embeddings)
    arr = np.array(vectors, dtype=np.float32)
    # normalise so cosine similarity == dot product
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def embed_documents(client: genai.Client, texts: list[str]) -> np.ndarray:
    return _embed(client, texts, "RETRIEVAL_DOCUMENT")


def embed_query(client: genai.Client, text: str) -> np.ndarray:
    return _embed(client, [text], "RETRIEVAL_QUERY")[0]


# --------------------------------------------------------------------------- #
# Vector store (on-disk: vectors.npy + meta.json)
# --------------------------------------------------------------------------- #
class VectorStore:
    """A minimal persistent vector store backed by NumPy + JSON."""

    def __init__(self, vectors: np.ndarray | None, meta: list[dict]):
        self.vectors = vectors  # shape (N, dim) or None when empty
        self.meta = meta        # list of {"source", "chunk", "text"}

    # ---- persistence -----------------------------------------------------
    @classmethod
    def load(cls) -> "VectorStore":
        if VECTORS_PATH.exists() and META_PATH.exists():
            vectors = np.load(VECTORS_PATH)
            meta = json.loads(META_PATH.read_text(encoding="utf-8"))
            return cls(vectors, meta)
        return cls(None, [])

    def save(self) -> None:
        INDEX_DIR.mkdir(exist_ok=True)
        if self.vectors is None:
            return
        np.save(VECTORS_PATH, self.vectors)
        META_PATH.write_text(
            json.dumps(self.meta, ensure_ascii=False), encoding="utf-8"
        )

    def clear(self) -> None:
        self.vectors = None
        self.meta = []
        for p in (VECTORS_PATH, META_PATH):
            p.unlink(missing_ok=True)

    # ---- introspection ---------------------------------------------------
    def __len__(self) -> int:
        return 0 if self.vectors is None else len(self.vectors)

    def sources(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for m in self.meta:
            counts[m["source"]] = counts.get(m["source"], 0) + 1
        return counts

    # ---- mutation --------------------------------------------------------
    def add(self, vectors: np.ndarray, metas: list[dict]) -> None:
        if self.vectors is None:
            self.vectors = vectors
        else:
            self.vectors = np.vstack([self.vectors, vectors])
        self.meta.extend(metas)

    # ---- search ----------------------------------------------------------
    def search(self, query_vec: np.ndarray, k: int = 5) -> list[dict]:
        if self.vectors is None or len(self.vectors) == 0:
            return []
        scores = self.vectors @ query_vec  # cosine sim (both normalised)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        results = []
        for idx in top:
            item = dict(self.meta[int(idx)])
            item["score"] = float(scores[idx])
            results.append(item)
        return results


# --------------------------------------------------------------------------- #
# High-level helpers used by the UI
# --------------------------------------------------------------------------- #
def index_pdf(client: genai.Client, store: VectorStore, file, source_name: str) -> int:
    """Parse, chunk, embed and add one PDF to the store. Returns #chunks added."""
    text = extract_pdf_text(file)
    chunks = chunk_text(text)
    if not chunks:
        return 0
    vectors = embed_documents(client, chunks)
    metas = [
        {"source": source_name, "chunk": i, "text": chunk}
        for i, chunk in enumerate(chunks)
    ]
    store.add(vectors, metas)
    return len(chunks)


def build_context(results: list[dict]) -> str:
    """Format retrieved chunks into a context block for the system prompt."""
    blocks = []
    for r in results:
        blocks.append(f"[Source: {r['source']} (chunk {r['chunk']})]\n{r['text']}")
    return "\n\n---\n\n".join(blocks)

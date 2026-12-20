"""Ingest curated programming, CWE, OWASP, and NIST SARD documents into ChromaDB + BM25 store."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from backend.config import BASE_DIR, get_settings

logger = logging.getLogger("loopguard.rag.ingest")


def clean_text(text: str) -> str:
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 520, overlap: int = 90) -> list[str]:
    """Split text into overlapping sentence/word-aware chunks."""
    if len(text) <= chunk_size:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        if end < len(text):
            # Try to break at sentence or space boundary
            split_pos = max(text.rfind(". ", start + chunk_size // 2, end), text.rfind(" ", start + chunk_size // 2, end))
            if split_pos > start:
                end = split_pos + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


class EmbeddingBackend:
    """Wrapper using SentenceTransformer when available, with deterministic TF-IDF fallback."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._st_model = None
        self._tfidf = None
        self.backend_type = "uninitialized"

    def fit_corpus(self, texts: list[str]) -> None:
        try:
            from sentence_transformers import SentenceTransformer

            try:
                self._st_model = SentenceTransformer(self.model_name, local_files_only=True)
            except Exception:
                self._st_model = SentenceTransformer(self.model_name)
            self.backend_type = f"sentence_transformers:{self.model_name}"
        except Exception as exc:
            logger.warning("SentenceTransformer unavailable (%s); fitting TF-IDF dense fallback.", exc)
            from sklearn.feature_extraction.text import TfidfVectorizer

            self._tfidf = TfidfVectorizer(max_features=384, ngram_range=(1, 2), stop_words="english")
            self._tfidf.fit(texts)
            self.backend_type = "tfidf_384_fallback"

    def encode(self, texts: list[str]) -> list[list[float]]:
        if self._st_model is not None:
            vecs = self._st_model.encode(texts, normalize_embeddings=True)
            return vecs.tolist()
        if self._tfidf is not None:
            mat = self._tfidf.transform(texts).toarray()
            # Pad or ensure fixed 384 dims + L2 normalize
            import numpy as np

            if mat.shape[1] < 384:
                pad = np.zeros((mat.shape[0], 384 - mat.shape[1]), dtype=float)
                mat = np.hstack([mat, pad])
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            return (mat / norms).tolist()
        raise RuntimeError("EmbeddingBackend has not been initialized.")


def load_raw_documents(sources_dir: Path | None = None) -> list[dict[str, Any]]:
    src_dir = sources_dir or Path(get_settings().knowledge_sources_dir)
    docs: list[dict[str, Any]] = []
    corpus_file = src_dir / "knowledge_corpus.json"
    if corpus_file.exists():
        docs.extend(json.loads(corpus_file.read_text(encoding="utf-8")))

    # Also support extra .md/.txt files dropped into knowledge_base/sources/
    for extra in sorted(src_dir.glob("*.md")):
        docs.append(
            {
                "doc_id": extra.stem,
                "title": extra.stem.replace("_", " ").title(),
                "url": f"local://{extra.name}",
                "source_org": "Local Curated Knowledge",
                "language": "general",
                "cwe_id": "general",
                "category": "documentation",
                "content": extra.read_text(encoding="utf-8"),
            }
        )
    return docs


def build_knowledge_index(force_rebuild: bool = True) -> dict[str, Any]:
    """Ingest, clean, chunk, embed, and store knowledge chunks in ChromaDB + JSON cache."""
    import chromadb

    settings = get_settings()
    raw_docs = load_raw_documents()
    chunks_payload: list[dict[str, Any]] = []

    for doc in raw_docs:
        cleaned = clean_text(doc["content"])
        for idx, ch in enumerate(chunk_text(cleaned)):
            chunk_id = f"{doc['doc_id']}__chunk_{idx}"
            chunks_payload.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": doc["doc_id"],
                    "title": doc["title"],
                    "url": doc["url"],
                    "source_org": doc.get("source_org", "Curated"),
                    "language": doc.get("language", "general"),
                    "cwe_id": doc.get("cwe_id") or "general",
                    "category": doc.get("category", "general"),
                    "chunk_index": idx,
                    "text": f"{doc['title']} ({doc.get('cwe_id', '')}, {doc.get('language', 'general')}): {ch}",
                    "raw_chunk": ch,
                }
            )

    texts = [c["text"] for c in chunks_payload]
    embedder = EmbeddingBackend(settings.embedding_model)
    embedder.fit_corpus(texts)
    embeddings = embedder.encode(texts)

    client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
    if force_rebuild:
        try:
            client.delete_collection("loopguard_kb")
        except Exception:
            pass
    collection = client.get_or_create_collection(
        name="loopguard_kb",
        metadata={"hnsw:space": "cosine"},
    )

    collection.upsert(
        ids=[c["chunk_id"] for c in chunks_payload],
        documents=[c["raw_chunk"] for c in chunks_payload],
        embeddings=embeddings,
        metadatas=[
            {
                "doc_id": c["doc_id"],
                "title": c["title"],
                "url": c["url"],
                "source_org": c["source_org"],
                "language": c["language"],
                "cwe_id": c["cwe_id"],
                "category": c["category"],
                "chunk_index": c["chunk_index"],
            }
            for c in chunks_payload
        ],
    )

    # Save chunks for BM25 hybrid retrieval + TF-IDF vectorizer state if needed
    cache_path = BASE_DIR / "backend" / "data" / "kb_chunks.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps({"embedding_backend": embedder.backend_type, "chunks": chunks_payload}, indent=2),
        encoding="utf-8",
    )

    return {
        "documents_ingested": len(raw_docs),
        "chunks_indexed": len(chunks_payload),
        "embedding_backend": embedder.backend_type,
        "chroma_persist_dir": settings.chroma_persist_dir,
    }


if __name__ == "__main__":
    summary = build_knowledge_index(force_rebuild=True)
    print(json.dumps(summary, indent=2))

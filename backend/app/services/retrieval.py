import os

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from app.core.config import settings

_vectordb: Chroma | None = None


def load_vector_store() -> Chroma:
    """Load the persisted Chroma vector store + embedding model once at startup."""
    global _vectordb
    if _vectordb is None:
        embedder = HuggingFaceEmbeddings(model_name=settings.embedding_model)
        _vectordb = Chroma(
            persist_directory=settings.vector_store_dir,
            embedding_function=embedder,
        )
    return _vectordb


def retrieve(question: str, k: int = settings.retrieval_k):
    """Return the top-k (chunk, score) pairs for a question."""
    vectordb = load_vector_store()
    return vectordb.similarity_search_with_score(question, k=k)


def build_context(retrieved) -> tuple[str, list[str]]:
    """Format retrieved chunks into a citation-friendly context block + source labels."""
    lines = []
    sources = []
    for doc, _score in retrieved:
        src = os.path.basename(doc.metadata.get("source", "?"))
        page = doc.metadata.get("page_label", "?")
        label = f"{src} p.{page}"
        sources.append(label)
        lines.append(f"[{label}]\n{doc.page_content}")
    return "\n\n".join(lines), sources

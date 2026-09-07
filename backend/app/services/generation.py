from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM

from app.core.config import settings
from app.services.retrieval import build_context, retrieve

RAG_TEMPLATE = """You are a study assistant answering questions about the user's own course material.
Answer using ONLY the context below. If the answer isn't in the context, say "I don't know based on the provided material."
Cite the source file and page for any claim you make, in the form (source, p.N).

Context:
{context}

Question: {question}

Answer:"""

_prompt = PromptTemplate.from_template(RAG_TEMPLATE)
_llm: OllamaLLM | None = None


def get_llm() -> OllamaLLM:
    global _llm
    if _llm is None:
        _llm = OllamaLLM(model=settings.ollama_model, temperature=0.2)
    return _llm


def generate_answer(question: str) -> tuple[str, list[str]]:
    """Retrieve -> build grounded prompt -> call the LLM -> return (answer, sources)."""
    retrieved = retrieve(question, k=settings.retrieval_k)
    context, sources = build_context(retrieved)
    prompt_text = _prompt.format(context=context, question=question)
    answer = get_llm().invoke(prompt_text)
    return answer, sources

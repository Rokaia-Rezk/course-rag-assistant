import os
import re

import streamlit as st

from api_client import ask_question, check_health

# ============================================================
# Config
# ============================================================
st.set_page_config(page_title="Course RAG Assistant", page_icon="📚", layout="wide")

# Where the raw PDFs live, relative to this file (shared with the notebook/backend).
DATA_RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")

SOURCE_META = {
    "LLM_architecture.pdf": {
        "title": "LLM Architecture",
        "attribution": (
            "Course slide deck (57 slides): tokenization, transformers, attention, "
            "KV cache, GQA, LLaMA, prompting. Personal study material — not for redistribution."
        ),
    },
    "Agentic_AI_pptx.pdf": {
        "title": "Agentic AI",
        "attribution": (
            "Course slide deck (21 slides): automation vs. agentic AI, the agent loop, "
            "tools, memory, planning, frameworks, guardrails. Personal study material — not for redistribution."
        ),
    },
    "RAG_Fundamentals_pptx.pdf": {
        "title": "RAG Fundamentals",
        "attribution": (
            "Course slide deck (118 slides): fine-tuning vs. RAG, chunking, embeddings, "
            "vector databases, retrieval & prompting. Personal study material — not for redistribution."
        ),
    },
}

# The 10 questions used in the project's own evaluation (README's Evaluation Results table).
EVAL_QUESTIONS = [
    "What is the agent loop?",
    "What is the difference between automation and agentic AI?",
    "What is KV cache and why does it matter?",
    "What is Grouped Query Attention?",
    "What's the difference between short-term and long-term memory in an agent?",
    "Why might I choose fixed-size chunking over recursive chunking, or vice versa?",
    "What does the ReAct planning strategy do?",
    "What is the difference between CrewAI and AutoGen?",
    "What is a vector database used for in RAG?",
    "What are common guardrails for keeping agents safe?",
]

# A wider practice bank, grouped by deck.
QUESTION_BANK = {
    "LLM Architecture": [
        "What is tokenization and why do LLMs need it?",
        "What's the difference between a token and a word?",
        "How does the self-attention mechanism work?",
        "What is Multi-Head Attention?",
        "What's the difference between Multi-Head and Multi-Query Attention?",
        "Why does KV cache consume GPU memory?",
        "What is a transformer block made of?",
        "What is positional encoding, and why is it needed?",
        "What is the LLaMA architecture known for?",
        "What is prompting, and how does it steer an LLM's output?",
        "What is temperature in LLM sampling?",
        "What's the difference between pretraining and fine-tuning?",
        "Why is attention described as quadratic in sequence length?",
        "What's a context window?",
        "What is greedy decoding vs. sampling?",
        "Why do larger models generally need more KV cache memory?",
        "What is a decoder-only architecture?",
    ],
    "Agentic AI": [
        "What are the four stages of the agent loop?",
        "How is agentic AI different from a simple chatbot?",
        "What role do tools play in an agentic system?",
        "What is the difference between short-term and long-term memory?",
        "What planning strategies do agents use?",
        "What is the Reflection planning strategy?",
        "What is Plan-and-Execute?",
        "What does LangGraph offer that plain LangChain doesn't?",
        "What is CrewAI designed for?",
        "What is AutoGen designed for?",
        "Why do agents need bounded iterations?",
        "What is human-in-the-loop, and when should it be used?",
        "What is least-privilege tool access?",
        "Why validate structured tool output?",
        "What's the risk of an agent with unscoped tool access?",
        "What is observability in the context of agents?",
    ],
    "RAG Fundamentals": [
        "What problem does RAG solve that fine-tuning doesn't?",
        "When would you choose fine-tuning over RAG?",
        "What is a chunking strategy, and why does chunk size matter?",
        "What's the trade-off between small and large chunks?",
        "What is chunk overlap for?",
        "What are embeddings, in plain terms?",
        "What is a vector database used for?",
        "How does similarity search work?",
        "What is retrieval-augmented generation, step by step?",
        "Why is grounding important in a RAG system?",
        "What causes a RAG system to hallucinate?",
        "How does the choice of embedding model affect retrieval quality?",
        "What is the role of the retrieval prompt template?",
        "What is 'k' in top-k retrieval, and how does changing it affect answers?",
        "What is semantic search vs. keyword search?",
        "Why persist a vector store to disk instead of rebuilding it each time?",
        "What's a retrieval-vs-generation gap?",
    ],
}

# ============================================================
# Session state
# ============================================================
if "started" not in st.session_state:
    st.session_state.started = False
if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {"question": str, "answer": str, "sources": list[str]}


def is_refusal(answer: str) -> bool:
    return bool(re.search(r"i don.?t know", answer, re.IGNORECASE))


def parse_source(raw: str):
    """'Agentic_AI_pptx.pdf p.4' -> (file_key, page:int|None)."""
    file_key = next((k for k in SOURCE_META if k in raw), None)
    match = re.search(r"p\.(\d+)", raw)
    page = int(match.group(1)) if match else None
    return file_key, page


def handle_question(question: str):
    with st.spinner("Thinking…"):
        try:
            result = ask_question(question)
            answer = result.get("answer", "")
            sources = result.get("sources", [])
        except Exception as exc:  # noqa: BLE001
            answer = f"Couldn't reach the backend. Is it running? ({exc})"
            sources = []
    st.session_state.messages.append({"question": question, "answer": answer, "sources": sources})


# ============================================================
# Landing screen
# ============================================================
if not st.session_state.started:
    st.title("📚 Course RAG Assistant")
    st.markdown(
        "#### Ask my own lecture slides anything — get back the exact page it came from."
    )
    st.write(
        "This assistant only answers from three of my course decks. If something isn't on a "
        "slide, it says so instead of guessing — every answer is grounded and cited."
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("LLM Architecture", "57 slides")
    col2.metric("Agentic AI", "21 slides")
    col3.metric("RAG Fundamentals", "118 slides")

    st.write("")
    if st.button("Start asking questions →", type="primary"):
        st.session_state.started = True
        st.rerun()

    st.caption("Level 2 Summer Training — graduation project. Built by Rokaia Rezk.")
    st.stop()

# ============================================================
# Main app screen
# ============================================================
API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")
backend_ok = check_health()

top_left, top_right = st.columns([6, 1])
with top_left:
    st.title("📚 Course RAG Assistant")
    st.caption(f"Backend: {API_BASE_URL}")
with top_right:
    if st.button("← Back"):
        st.session_state.started = False
        st.rerun()

if not backend_ok:
    st.error(f"Can't reach the backend at {API_BASE_URL}. Make sure it's running.")

sidebar, chat = st.columns([1, 2.2])

# ----- Sidebar: suggested questions, question bank, sources -----
with sidebar:
    st.subheader("Try one of these")
    st.caption("The 10 questions used to evaluate this project.")
    for q in EVAL_QUESTIONS:
        if st.button(q, key=f"eval_{q}", use_container_width=True):
            handle_question(q)
            st.rerun()

    st.subheader("Browse questions")
    flat_options = ["— pick a study question —"]
    for deck, questions in QUESTION_BANK.items():
        flat_options.extend(f"{deck} — {q}" for q in questions)

    chosen = st.selectbox("50 more study questions", flat_options, label_visibility="collapsed")
    if chosen != flat_options[0]:
        picked_question = chosen.split(" — ", 1)[1]
        if st.button("Ask this", use_container_width=True):
            handle_question(picked_question)
            st.rerun()

    st.subheader("Sources")
    if st.session_state.messages:
        last_sources = st.session_state.messages[-1]["sources"]
        unique_sources = list(dict.fromkeys(last_sources))
        if not unique_sources:
            st.caption("The last answer didn't cite a source.")
        for src in unique_sources:
            file_key, page = parse_source(src)
            meta = SOURCE_META.get(file_key)
            label = meta["title"] if meta else src
            with st.expander(f"{label}" + (f" — p.{page}" if page else "")):
                if meta:
                    st.caption(meta["attribution"])
                else:
                    st.caption("No attribution metadata configured for this file yet.")
                if file_key:
                    pdf_path = os.path.join(DATA_RAW_DIR, file_key)
                    if os.path.exists(pdf_path):
                        with open(pdf_path, "rb") as f:
                            st.download_button(
                                "Open this slide deck",
                                data=f.read(),
                                file_name=file_key,
                                mime="application/pdf",
                                key=f"dl_{src}",
                            )
                        if page:
                            st.caption(f"Jump to page {page} after it opens.")
                    else:
                        st.caption(f"PDF not found at `data/raw/{file_key}` — copy it there to enable this.")
    else:
        st.caption("Ask something — the slides it's grounded in will show up here, with the deck they're from.")

# ----- Chat -----
with chat:
    if not st.session_state.messages:
        st.info("Pick a question on the left, or type your own below.")

    for msg in st.session_state.messages:
        with st.chat_message("user"):
            st.write(msg["question"])
        with st.chat_message("assistant"):
            if is_refusal(msg["answer"]):
                st.warning(msg["answer"])
            else:
                st.write(msg["answer"])
            unique_sources = list(dict.fromkeys(msg["sources"]))
            if unique_sources:
                st.caption("Sources: " + " · ".join(unique_sources))

    user_question = st.chat_input("Ask something about the course material…")
    if user_question:
        handle_question(user_question)
        st.rerun()

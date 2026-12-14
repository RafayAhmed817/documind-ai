import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
TOP_K = 4  # passages retrieved per question (tuned with eval/run_evaluation.py)

st.set_page_config(page_title="DocuChat AI", page_icon="📄", layout="centered")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 820px;}
    .hero h1 {margin-bottom: 0.2rem;}
    .hero p {color: #6b7280; font-size: 1.05rem; margin-top: 0;}
    .source-card {border-left: 3px solid #e63946; padding: 0.4rem 0.8rem;
                  margin-bottom: 0.6rem; background: rgba(127,127,127,0.06); border-radius: 4px;}
    .source-card b {font-size: 0.9rem;}
    .source-card span {font-size: 0.85rem; color: #6b7280;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=10, show_spinner=False)
def backend_is_up() -> bool:
    try:
        return requests.get(f"{API_URL}/health", timeout=3).ok
    except requests.RequestException:
        return False


def friendly_error(action: str, exc: requests.RequestException) -> None:
    if isinstance(exc, requests.ConnectionError):
        st.error(
            f"{action} failed: the backend is not running. "
            "Start it with `uvicorn app.main:app` or `docker compose up`."
        )
        return
    detail = ""
    if getattr(exc, "response", None) is not None:
        try:
            detail = exc.response.json().get("detail", "")
        except ValueError:
            detail = exc.response.text
    st.error(f"{action} failed. {detail or exc}")


if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("### 📄 DocuChat AI")
    if backend_is_up():
        st.success("Backend connected", icon="✅")
    else:
        st.error("Backend offline", icon="⚠️")

    st.markdown("#### Upload a document")
    uploaded = st.file_uploader("Text-based PDF, up to 15 MB", type=["pdf"])
    if st.button("Process document", type="primary", disabled=uploaded is None):
        with st.spinner("Reading and indexing your PDF..."):
            try:
                response = requests.post(
                    f"{API_URL}/documents",
                    files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
                    timeout=300,
                )
                response.raise_for_status()
                result = response.json()
                st.session_state.document_id = result["document_id"]
                st.session_state.document_name = uploaded.name
                st.session_state.messages = []
                if result["status"] == "already_exists":
                    st.info("Already processed. Ready to chat.")
                else:
                    st.success(f"Ready! Split into {result['chunks']} sections.")
            except requests.RequestException as exc:
                friendly_error("Upload", exc)

    if st.session_state.get("document_id"):
        st.caption(f"Chatting with **{st.session_state.document_name}**")
        if st.session_state.messages and st.button("New conversation"):
            st.session_state.messages = []
            st.rerun()

    st.divider()
    st.caption("RAG · LangChain · ChromaDB · Gemini · FastAPI")

# ---------- Main area ----------
st.markdown(
    """
    <div class="hero">
      <h1>Chat with your PDF</h1>
      <p>Answers come only from your document, with the page they were found on.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


def show_sources(sources: list[dict]) -> None:
    pages = sorted({src["page"] for src in sources})
    label = "Source: page " if len(pages) == 1 else "Sources: pages "
    with st.expander(label + ", ".join(str(p) for p in pages)):
        for src in sources:
            excerpt = src["excerpt"].replace("<", "&lt;").replace("\n", " ")
            st.markdown(
                f'<div class="source-card"><b>Page {src["page"]}</b><br>'
                f"<span>{excerpt}...</span></div>",
                unsafe_allow_html=True,
            )


def show_evaluation() -> None:
    st.caption("Tests retrieval only: did the search return the right pages?")
    try:
        response = requests.get(f"{API_URL}/evaluation/documents", timeout=60)
        response.raise_for_status()
    except requests.RequestException as exc:
        friendly_error("Loading documents", exc)
        return

    documents = {doc["name"]: doc["document_id"] for doc in response.json()}
    if not documents:
        st.info("Upload the Attention paper or the Nurpur book from the sidebar first.")
        return

    name = st.selectbox("Document", list(documents))
    k = st.slider("k (chunks retrieved per question)", 1, 10, TOP_K)
    selected = (documents[name], k)

    if st.button("Run evaluation", type="primary"):
        with st.spinner("Running all questions..."):
            try:
                result = requests.post(
                    f"{API_URL}/evaluate/{documents[name]}", params={"k": k}, timeout=300
                )
                result.raise_for_status()
                st.session_state.evaluation = {"selected": selected, "report": result.json()}
            except requests.RequestException as exc:
                friendly_error("Evaluation", exc)

    saved = st.session_state.get("evaluation")
    if not saved or saved["selected"] != selected:
        return

    report = saved["report"]
    baseline = report["random_baseline"]
    metrics = [
        (f"Precision@{report['k']}", "precision_at_k"),
        (f"Recall@{report['k']}", "recall_at_k"),
        ("Hit rate", "hit_rate"),
        ("MRR", "mrr"),
    ]
    for column, (label, key) in zip(st.columns(4), metrics):
        column.metric(label, f"{report[key]:.2f}", f"{report[key] - baseline[key]:+.2f} vs random")
        column.caption(f"Random: {baseline[key]:.2f}")

    st.caption(f"{report['total_questions']} hand-written questions · {report['total_chunks']} chunks")
    st.dataframe(
        [
            {
                "Question": row["question"],
                "Expected pages": ", ".join(map(str, row["expected_pages"])),
                "Retrieved pages": ", ".join(map(str, row["retrieved_pages"])),
                "Hit": "✅" if row["hit"] else "❌",
            }
            for row in report["results"]
        ],
        hide_index=True,
    )


chat_tab, eval_tab = st.tabs(["💬 Chat", "📊 Evaluation"])

with chat_tab:
    if not st.session_state.get("document_id"):
        c1, c2, c3 = st.columns(3)
        c1.markdown("**1. Upload**  \nAdd a PDF from the sidebar.")
        c2.markdown("**2. Process**  \nIt is split and indexed for search.")
        c3.markdown("**3. Ask**  \nGet answers with page references.")
        st.info("Upload a PDF in the sidebar to get started.", icon="👈")

    history = st.container()
    with history:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message.get("sources"):
                    show_sources(message["sources"])

    question = st.chat_input(
        "Ask a question about your document...",
        disabled=not st.session_state.get("document_id"),
    )

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with history:
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Searching the document..."):
                    try:
                        response = requests.post(
                            f"{API_URL}/ask",
                            json={"question": question, "document_id": st.session_state.document_id, "k": TOP_K},
                            timeout=300,
                        )
                        response.raise_for_status()
                        result = response.json()
                        st.markdown(result["answer"])
                        if result["sources"]:
                            show_sources(result["sources"])
                        st.session_state.messages.append(
                            {"role": "assistant", "content": result["answer"], "sources": result["sources"]}
                        )
                    except requests.RequestException as exc:
                        friendly_error("Question", exc)

with eval_tab:
    show_evaluation()

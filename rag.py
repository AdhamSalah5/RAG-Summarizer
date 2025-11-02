# ----------------------------- BOOTSTRAP ---------------------------------
import os
os.environ.setdefault("CHROMA_TELEMETRY_ENABLED", "false")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")

# Stub posthog before import
import sys, types
if "posthog" not in sys.modules:
    _m = types.ModuleType("posthog")
    def _noop(*a, **kw): return None
    _m.capture = _noop
    _m.Client = object
    sys.modules["posthog"] = _m
# ------------------------------------------------------------------------

import pathlib
from typing import List, Set
import streamlit as st

# Optional .env support
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# LangChain core
from langchain.prompts import PromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser

# LLM (OpenRouter)
from langchain_openai import ChatOpenAI

# Vector store + embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ----------------------------- CONFIG ------------------------------------
CORPUS_PATH = pathlib.Path(r"D:\my_project\summaries.txt")
PERSIST_DIR = ".rag_chroma"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5

OR_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OR_BASE_URL = os.getenv("BASE_URL", "https://openrouter.ai/api/v1")
OR_MODEL = os.getenv("MODEL", "openai/gpt-4o-mini")

# ----------------------------- HELPERS -----------------------------------
def read_single_or_folder(corpus: pathlib.Path, exts: Set[str] = {".txt", ".md"}) -> List[dict]:
    items: List[dict] = []
    if corpus.is_file():
        try:
            txt = corpus.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            txt = corpus.read_bytes().decode("utf-8", errors="ignore")
        items.append({"text": txt, "metadata": {"source": str(corpus)}})
        return items
    for p in corpus.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                txt = p.read_bytes().decode("utf-8", errors="ignore")
            items.append({"text": txt, "metadata": {"source": str(p)}})
    return items

def chunk_docs(raw_docs: List[dict], chunk_size=1200, chunk_overlap=200) -> List[dict]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = []
    for d in raw_docs:
        for i, part in enumerate(splitter.split_text(d["text"])):
            chunks.append({"text": part, "metadata": {"source": d["metadata"]["source"], "chunk": i}})
    return chunks

def load_or_build_vs(corpus_path: pathlib.Path, force_rebuild=False) -> Chroma:
    import shutil
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    if force_rebuild:
        shutil.rmtree(PERSIST_DIR, ignore_errors=True)
    if not force_rebuild and pathlib.Path(PERSIST_DIR).exists():
        try:
            vs = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)
            if vs._collection.count() > 0:
                return vs
        except Exception:
            pass
    raw_docs = read_single_or_folder(corpus_path)
    if not raw_docs:
        raw_docs = [{"text": "placeholder", "metadata": {"source": str(corpus_path)}}]
    chunks = chunk_docs(raw_docs)
    if not chunks:
        chunks = [{"text": "placeholder", "metadata": {"source": str(corpus_path), "chunk": 0}}]
    texts = [c["text"] for c in chunks]
    metas = [c["metadata"] for c in chunks]
    return Chroma.from_texts(texts, embedding=embeddings, metadatas=metas, persist_directory=PERSIST_DIR)

def format_docs(docs) -> str:
    out = []
    for d in docs:
        src = d.metadata.get("source", "unknown")
        ch = d.metadata.get("chunk", 0)
        out.append(f"[file://{src}#chunk={ch}]\n{d.page_content}")
    return "\n\n".join(out)

def make_chain(vs: Chroma, model_name=OR_MODEL, top_k=TOP_K):
    retriever = vs.as_retriever(search_kwargs={"k": top_k})
    tmpl = (
        "You are a Retrieval-Augmented QA assistant.\n"
        "Use ONLY the provided context.\n"
        "If not in context, say so.\n"
        "Cite as (file://path#chunk).\n\n"
        "Context:\n{context}\n\nQuestion: {question}"
    )
    prompt = PromptTemplate.from_template(tmpl)
    llm = ChatOpenAI(model=model_name, api_key=OR_API_KEY, base_url=OR_BASE_URL, temperature=0.2)
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain, retriever

# ---- Chat compatibility helpers ----
def render_message(role: str, content: str):
    """Chat bubble if supported; fallback to markdown."""
    if hasattr(st, "chat_message"):
        with st.chat_message(role):
            st.markdown(content)
    else:
        st.markdown(f"**{role.capitalize()}:** {content}")

def query_input(label: str) -> str:
    """Chat input if supported; fallback form otherwise."""
    if hasattr(st, "chat_input"):
        return st.chat_input(label)
    with st.form("chat_form", clear_on_submit=True):
        q = st.text_input(label)
        submit = st.form_submit_button("Send")
    return q.strip() if submit and q.strip() else None

# ----------------------------- UI ---------------------------------------
st.set_page_config(page_title="LangChain RAG", layout="centered")
st.title("💬 Ask your summary")

if not CORPUS_PATH.exists():
    st.error(f"File not found: {CORPUS_PATH}")
    st.stop()

try:
    preview = CORPUS_PATH.read_text(encoding="utf-8", errors="ignore")
except Exception:
    preview = CORPUS_PATH.read_bytes().decode("utf-8", errors="ignore")
st.caption(f"Source: {CORPUS_PATH.name}")
st.code(preview[:1500] if preview.strip() else "(file seems empty)")

rebuild = st.button("Rebuild index")
vs = load_or_build_vs(CORPUS_PATH, force_rebuild=rebuild)
chain, retriever = make_chain(vs)

if "history" not in st.session_state:
    st.session_state.history = []

for role, content in st.session_state.history:
    render_message(role, content)

q = query_input("Ask a question about this summary…")
if q:
    st.session_state.history.append(("user", q))
    render_message("user", q)
    with (st.chat_message("assistant") if hasattr(st, "chat_message") else st.container()):
        with st.spinner("Thinking…"):
            answer = chain.invoke(q)
        st.markdown(answer)
        docs = retriever.invoke(q)
        if docs:
            st.caption("Sources:")
            for d in docs:
                st.markdown(f"- `{d.metadata.get('source','?')}` chunk {d.metadata.get('chunk',0)}")
    st.session_state.history.append(("assistant", answer))

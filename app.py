import hashlib
import os
from typing import Dict, List

import faiss
import fitz
import numpy as np
import streamlit as st
import tiktoken
from groq import Groq
from sentence_transformers import SentenceTransformer


st.set_page_config(page_title="Lumen — PDF Research Assistant", page_icon="✦", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    :root { --ink:#172033; --muted:#76819a; --violet:#7357ff; --aqua:#20c9bc; }
    html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
    .stApp { background: radial-gradient(ellipse at 88% 0%, #edeaff 0, transparent 34%), #f7f8fc; color:var(--ink); }
    [data-testid="stSidebar"] { background:linear-gradient(180deg,#17162b 0%,#242044 100%); }
    [data-testid="stSidebar"] * { color:#f7f6ff; }
    [data-testid="stSidebar"] input { color:#17162b !important; }
    .hero { position:relative; overflow:hidden; border-radius:28px; padding:34px 38px; margin:4px 0 24px;
      color:white; background:linear-gradient(115deg,#4734bd 0%,#7656f5 53%,#18bdb9 130%);
      box-shadow:0 18px 48px #5c50c52b; animation:rise .65s ease both; }
    .hero:after { content:'✦'; position:absolute; font-size:190px; opacity:.11; right:32px; top:-57px; transform:rotate(14deg); }
    .eyebrow { text-transform:uppercase; letter-spacing:.16em; font-size:11px; font-weight:700; opacity:.82; }
    .hero h1 { font:800 clamp(30px,4vw,44px)/1.1 Manrope,sans-serif; margin:12px 0 10px; color:white; }
    .hero p { max-width:620px; font-size:15px; opacity:.9; margin:0; }
    .pill { display:inline-block; border:1px solid #ffffff55; background:#ffffff1c; border-radius:30px; padding:6px 11px; margin-top:20px; font-size:12px; }
    .card { border:1px solid #e8eaf2; background:#ffffffd9; border-radius:20px; padding:22px 24px; box-shadow:0 7px 26px #2832520b; }
    .section-title { font:700 18px Manrope,sans-serif; color:#212944; margin:0 0 5px; }
    .subtle { color:#77819a; font-size:13px; }
    [data-testid="stChatMessage"] { background:white; border:1px solid #edf0f6; border-radius:18px; padding:14px 17px; box-shadow:0 5px 18px #27365b0a; }
    .stButton button { border-radius:12px; border:0; font-weight:700; transition:transform .18s,box-shadow .18s; }
    .stButton button:hover { transform:translateY(-2px); box-shadow:0 8px 22px #7357ff38; }
    @keyframes rise { from {opacity:0; transform:translateY(10px)} to {opacity:1; transform:translateY(0)} }
    @media(max-width:700px) { .hero {padding:26px 23px;border-radius:21px} .hero:after {right:-36px} .card {padding:18px} }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the open-source embedding model…")
def load_embedder(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name, device="cpu")


def split_into_chunks(text: str, page: int, encoder, chunk_tokens: int = 420, overlap: int = 70) -> List[Dict]:
    token_ids = encoder.encode(text)
    chunks = []
    start = 0
    while start < len(token_ids):
        end = min(start + chunk_tokens, len(token_ids))
        piece = encoder.decode(token_ids[start:end]).strip()
        if piece:
            chunks.append({"text": piece, "page": page})
        if end == len(token_ids):
            break
        start = max(end - overlap, start + 1)
    return chunks


def build_index(pdf_bytes: bytes, embedder, chunk_size: int, overlap: int):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    encoder = tiktoken.get_encoding("cl100k_base")
    chunks = []
    for page_no, page in enumerate(doc, start=1):
        text = page.get_text("text")
        if text.strip():
            chunks.extend(split_into_chunks(text, page_no, encoder, chunk_size, overlap))
    doc.close()
    if not chunks:
        raise ValueError("No selectable text was found. This PDF may be scanned; run OCR on it and upload the searchable PDF.")
    vectors = embedder.encode([c["text"] for c in chunks], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    vectors = np.asarray(vectors, dtype="float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index, chunks


def retrieve(question: str, index, chunks, embedder, top_k: int):
    query_vec = embedder.encode([question], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    scores, indices = index.search(query_vec, min(top_k, len(chunks)))
    return [(chunks[int(i)], float(score)) for score, i in zip(scores[0], indices[0]) if i >= 0]


def get_secret_key():
    try:
        return st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        return os.getenv("GROQ_API_KEY", "")


with st.sidebar:
    st.markdown("## ✦ Lumen")
    st.caption("Your private PDF research desk")
    st.markdown("---")
    st.markdown("### Model & access")
    user_groq_key = st.text_input("Groq API key", type="password", placeholder="Optional: enter your own key", help="If your deployment has a Groq key in Streamlit Secrets, it is used by default. Entering a key here overrides it for this session.")
    groq_key = user_groq_key.strip() or get_secret_key()
    if get_secret_key():
        st.caption("A deployment key is configured. You can override it for this session.")
    model_name = st.text_input("Chat model", value="llama-3.3-70b-versatile", help="Enter a model ID currently available to your Groq account.")
    st.markdown("### Retrieval")
    embedding_model = st.selectbox("Open-source embedding model", ["sentence-transformers/all-MiniLM-L6-v2", "sentence-transformers/all-mpnet-base-v2"], help="Downloaded from Hugging Face and run locally on CPU.")
    chunk_tokens = st.slider("Chunk size (tokens)", 200, 800, 420, 20)
    overlap = st.slider("Chunk overlap (tokens)", 0, 160, 70, 10)
    top_k = st.slider("Context passages", 2, 8, 4)
    st.markdown("---")
    st.caption("PDFs and embeddings stay in this app session. Groq receives your question and retrieved excerpts.")

st.markdown(
    '<div class="hero"><div class="eyebrow">Read less. Understand more.</div><h1>Meet your PDF research assistant.</h1><p>Upload a document, ask a question, and get a grounded answer with page references. Your semantic search runs locally with open-source embeddings and FAISS.</p><span class="pill">✦ &nbsp; Local vector search &nbsp;·&nbsp; Groq-powered answers</span></div>',
    unsafe_allow_html=True,
)

left, right = st.columns([1.05, 1.55], gap="large")
with left:
    st.markdown('<div class="card"><div class="section-title">01 &nbsp; Add a document</div><div class="subtle">PDF files with selectable text work best.</div></div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Choose a PDF", type=["pdf"], label_visibility="collapsed")
    if uploaded:
        pdf_bytes = uploaded.getvalue()
        digest = hashlib.sha256(pdf_bytes).hexdigest()
        st.caption(f"📄 {uploaded.name} · {len(pdf_bytes) / 1024:.0f} KB")
        if st.session_state.get("document_digest") != digest:
            if st.button("✦  Process this PDF", type="primary", use_container_width=True):
                try:
                    embedder = load_embedder(embedding_model)
                    with st.spinner("Extracting pages, creating chunks, and building your vector index…"):
                        index, chunks = build_index(pdf_bytes, embedder, chunk_tokens, overlap)
                    st.session_state.update({"document_digest": digest, "document_name": uploaded.name, "faiss_index": index, "chunks": chunks, "messages": []})
                    st.success(f"Ready — indexed {len(chunks)} passages.")
                except Exception as exc:
                    st.error(f"Could not process this PDF: {exc}")
        else:
            st.success(f"Ready — {len(st.session_state['chunks'])} passages indexed.")
    else:
        st.info("Upload a PDF to begin. Scanned PDFs need OCR before upload.")

    if st.session_state.get("chunks"):
        with st.expander("What’s in the index?"):
            st.write(f"**{st.session_state['document_name']}**")
            st.write(f"{len(st.session_state['chunks'])} text passages · FAISS inner-product search")

with right:
    st.markdown('<div class="section-title">02 &nbsp; Ask your document</div><div class="subtle">Answers include the page numbers behind each response.</div>', unsafe_allow_html=True)
    if not st.session_state.get("chunks"):
        st.markdown("<div class='card' style='margin-top:18px;color:#77819a'>Your conversation will appear here once a PDF is processed.</div>", unsafe_allow_html=True)
    else:
        for message in st.session_state.get("messages", []):
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        prompt = st.chat_input("Ask a question about your PDF…")
        if prompt:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            if not groq_key:
                st.warning("Add your Groq API key in the sidebar to ask questions.")
            else:
                try:
                    embedder = load_embedder(embedding_model)
                    matches = retrieve(prompt, st.session_state.faiss_index, st.session_state.chunks, embedder, top_k)
                    context = "\n\n".join(f"[Page {item['page']}] {item['text']}" for item, _ in matches)
                    client = Groq(api_key=groq_key)
                    response = client.chat.completions.create(
                        model=model_name,
                        temperature=0.2,
                        messages=[
                            {"role": "system", "content": "Answer using only the supplied PDF excerpts. If they do not contain the answer, say so. Cite supporting page numbers inline like [p. 3]. Do not invent citations. Keep the answer clear and concise."},
                            {"role": "user", "content": f"PDF excerpts:\n{context}\n\nQuestion: {prompt}"},
                        ],
                    )
                    answer = response.choices[0].message.content or "I couldn't generate an answer."
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                    with st.chat_message("assistant"):
                        st.markdown(answer)
                        with st.expander("Retrieved passages"):
                            for item, score in matches:
                                st.markdown(f"**Page {item['page']}** · similarity {score:.2f}")
                                st.write(item["text"])
                except Exception as exc:
                    st.error(f"The request did not complete: {exc}")

st.markdown("<div style='text-align:center;color:#9aa2b4;font-size:12px;padding:28px 0 8px'>Built with Streamlit · FAISS · Sentence Transformers · Groq</div>", unsafe_allow_html=True)

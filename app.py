import os
import numpy as np
import faiss
import streamlit as st
from pypdf import PdfReader
from google import genai

st.set_page_config(page_title="AI Study Assistant", page_icon="📚")
st.title("📚 Applied AI Study Assistant (RAG)")

api_key = st.sidebar.text_input("Enter Gemini API Key", type="password") or os.getenv("GEMINI_API_KEY")

def extract_and_chunk(uploaded_file, chunk_size=800, overlap=150):
    reader = PdfReader(uploaded_file)
    chunks = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        for i in range(0, len(text), chunk_size - overlap):
            chunk = text[i:i + chunk_size].strip()
            if chunk:
                chunks.append({"text": chunk, "page": page_num})
    return chunks

def build_faiss_index(client, chunks):
    texts = [c["text"] for c in chunks]
    response = client.models.embed_content(
        model="text-embedding-004",
        contents=texts
    )
    vectors = np.array([e.values for e in response.embeddings], dtype="float32")
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)
    return index

uploaded_pdf = st.file_uploader("Upload study notes or textbook chapter (PDF)", type=["pdf"])

if uploaded_pdf and api_key:
    client = genai.Client(api_key=api_key)

    if "index" not in st.session_state or st.session_state.get("file_name") != uploaded_pdf.name:
        with st.spinner("Indexing document chunks..."):
            chunks = extract_and_chunk(uploaded_pdf)
            st.session_state.chunks = chunks
            st.session_state.index = build_faiss_index(client, chunks)
            st.session_state.file_name = uploaded_pdf.name
        st.success(f"Indexed {len(chunks)} chunks from {uploaded_pdf.name}")

    question = st.text_input("Ask a question about your document:")
    if question:
        q_embed = client.models.embed_content(
            model="text-embedding-004",
            contents=question
        ).embeddings[0].values
        q_vec = np.array([q_embed], dtype="float32")

        distances, indices = st.session_state.index.search(q_vec, k=3)
        retrieved = [st.session_state.chunks[i] for i in indices[0] if i < len(st.session_state.chunks)]

        context = "\n\n".join([f"[Page {r['page']}]: {r['text']}" for r in retrieved])
        prompt = f"""Answer the question using ONLY the context below. Cite page numbers.
If the answer isn't in the context, say you don't know.

Context:
{context}

Question: {question}"""

        answer = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )
        st.markdown("### Answer")
        st.write(answer.text)

        with st.expander("View Retrieved Sources"):
            for r in retrieved:
                st.caption(f"Page {r['page']}")
                st.write(r["text"])
elif not api_key:
    st.info("Add a free Google AI Studio API key in the sidebar to begin.")

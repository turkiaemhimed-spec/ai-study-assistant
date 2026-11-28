import streamlit as st
from pypdf import PdfReader
import numpy as np
import faiss
from google import genai

st.set_page_config(page_title="Applied AI Study Assistant", page_icon="📚")
st.title("📚 Applied AI Study Assistant (RAG)")

api_key = st.sidebar.text_input("Enter Gemini API Key", type="password")
uploaded_pdf = st.file_uploader("Upload study notes or textbook chapter (PDF)", type="pdf")


def extract_chunks(pdf_file, chunk_size=800, overlap=150):
    reader = PdfReader(pdf_file)
    chunks = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        for i in range(0, len(text), chunk_size - overlap):
            chunk = text[i:i + chunk_size].strip()
            if chunk:
                chunks.append({"page": page_num, "text": chunk})
    return chunks


def build_faiss_index(client, chunks, batch_size=50):
    texts = [c["text"] for c in chunks]
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        res = client.models.embed_content(
            model="gemini-embedding-001",
            contents=batch
        )
        all_embeddings.extend([e.values for e in res.embeddings])

    embeddings = np.array(all_embeddings, dtype="float32")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index


if uploaded_pdf and api_key:
    client = genai.Client(api_key=api_key)

    if "index" not in st.session_state or st.session_state.get("file_name") != uploaded_pdf.name:
        with st.spinner("Indexing document with FAISS vector embeddings..."):
            chunks = extract_chunks(uploaded_pdf)
            if not chunks:
                st.error("⚠️ No readable text found in this PDF. It appears to be a scanned image or empty file. Please upload a PDF with selectable text.")
                st.stop()
            st.session_state.chunks = chunks
            st.session_state.index = build_faiss_index(client, chunks)
            st.session_state.file_name = uploaded_pdf.name

    question = st.text_input("Ask a question about your notes:")

    if question:
        with st.spinner("Searching notes and generating answer..."):
            q_res = client.models.embed_content(
                model="gemini-embedding-001",
                contents=[question]
            )
            q_vec = np.array([q_res.embeddings[0].values], dtype="float32")
            k = min(3, len(st.session_state.chunks))
            _, indices = st.session_state.index.search(q_vec, k=k)
            retrieved = [st.session_state.chunks[i] for i in indices[0]]

            context = "\n\n".join([f"[Page {r['page']}] {r['text']}" for r in retrieved])
            prompt = f"""Answer the question using ONLY the context below. Cite page numbers.
If the answer isn't in the context, say you don't know.

Context:
{context}

Question: {question}"""

            answer = client.models.generate_content(
                model="gemini-3.5-flash-lite",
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

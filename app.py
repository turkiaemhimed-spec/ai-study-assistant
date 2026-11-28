import streamlit as st
from pypdf import PdfReader
import numpy as np
import faiss
from google import genai

st.set_page_config(page_title="Applied AI Study Assistant", page_icon="📚")
st.title("📚 Applied AI Study Assistant (RAG)")

api_key = st.sidebar.text_input("Enter Gemini API Key", type="password")
uploaded_pdfs = st.file_uploader(
    "Upload study notes or textbook chapters (PDF)",
    type="pdf",
    accept_multiple_files=True
)


def extract_chunks(pdf_files, chunk_size=800, overlap=150):
    chunks = []
    for pdf_file in pdf_files:
        reader = PdfReader(pdf_file)
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            for i in range(0, len(text), chunk_size - overlap):
                chunk = text[i:i + chunk_size].strip()
                if chunk:
                    chunks.append({
                        "doc": pdf_file.name,
                        "page": page_num,
                        "text": chunk
                    })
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
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    return index


if uploaded_pdfs and api_key:
    client = genai.Client(api_key=api_key)
    file_sig = [(f.name, f.size) for f in uploaded_pdfs]

    if "index" not in st.session_state or st.session_state.get("file_sig") != file_sig:
        with st.spinner("Indexing documents with FAISS vector embeddings..."):
            chunks = extract_chunks(uploaded_pdfs)
            if not chunks:
                st.error("⚠️ No readable text found. Please upload PDFs with selectable text.")
                st.stop()
            st.session_state.chunks = chunks
            st.session_state.index = build_faiss_index(client, chunks)
            st.session_state.file_sig = file_sig
            st.session_state.messages = []
            st.session_state.summary = None

    # Sidebar controls: Summarize & Clear Chat
    if st.sidebar.button("✨ Summarize All Notes"):
        with st.spinner("Generating study guide summary..."):
            combined_text = "\n\n".join(
                [f"[{c['doc']} - Page {c['page']}] {c['text']}" for c in st.session_state.chunks[:40]]
            )
            sum_prompt = f"""Create a structured study guide summary with key concepts and bullet points from these notes:

{combined_text}"""
            sum_res = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=sum_prompt
            )
            st.session_state.summary = sum_res.text

    if st.sidebar.button("🗑️ Clear Chat History"):
        st.session_state.messages = []

    if st.session_state.get("summary"):
        with st.expander("📝 Study Guide Summary", expanded=True):
            st.write(st.session_state.summary)

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if "sources" in msg:
                with st.expander("View Retrieved Sources"):
                    for r in msg["sources"]:
                        st.caption(f"{r['doc']} — Page {r['page']}")
                        st.write(r["text"])

    # Chat input
    if question := st.chat_input("Ask a question about your notes..."):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching notes..."):
                q_res = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=[question]
                )
                q_vec = np.array([q_res.embeddings[0].values], dtype="float32")
                k = min(4, len(st.session_state.chunks))
                _, indices = st.session_state.index.search(q_vec, k=k)
                retrieved = [st.session_state.chunks[i] for i in indices[0]]

                context = "\n\n".join(
                    [f"[{r['doc']}, Page {r['page']}] {r['text']}" for r in retrieved]
                )
                history_text = "\n".join(
                    [f"{m['role'].capitalize()}: {m['content']}" for m in st.session_state.messages[-4:-1]]
                )

                prompt = f"""Answer the question using ONLY the context below. Cite the document name and page number.
If the answer isn't in the context, say you don't know.

Recent Chat History:
{history_text}

Context:
{context}

Question: {question}"""

                answer = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=prompt
                )
                st.write(answer.text)
                with st.expander("View Retrieved Sources"):
                    for r in retrieved:
                        st.caption(f"{r['doc']} — Page {r['page']}")
                        st.write(r["text"])

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer.text,
                    "sources": retrieved
                })

elif not api_key:
    st.info("Add a free Google AI Studio API key in the sidebar to begin.")

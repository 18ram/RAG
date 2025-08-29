import streamlit as st
import os
from PyPDF2 import PdfReader
import docx
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.llms import Ollama
from langchain.chains.question_answering import load_qa_chain
from io import StringIO
from pathlib import Path
from fpdf import FPDF

# ------------------------------
# Utility Functions
# ------------------------------

def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

def extract_text_from_docx(docx_path):
    doc = docx.Document(docx_path)
    text = "\n".join([para.text for para in doc.paragraphs])
    return text

def extract_text_from_txt(txt_path):
    with open(txt_path, "r", encoding="utf-8") as f:
        text = f.read()
    return text

def create_faiss_vector_store(text, path="faiss_index"):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_text(text)

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_texts(chunks, embedding=embeddings)
    vector_store.save_local(path)
    return vector_store

def load_faiss_vector_store(path="faiss_index"):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)
    return vector_store

def build_qa_chain(vector_store_path="faiss_index"):
    vector_store = load_faiss_vector_store(vector_store_path)
    retriever = vector_store.as_retriever()
    llm = Ollama(model="llama3.2")
    qa_chain = load_qa_chain(llm, chain_type="stuff")
    qa_chain = RetrievalQA(retriever=retriever, combine_documents_chain=qa_chain)
    return qa_chain

def summarize_text(text, max_tokens=300):
    llm = Ollama(model="llama3.2")
    prompt = f"Summarize the following text in concise form:\n\n{text}"
    summary = llm(prompt)
    return summary

def export_chat_to_pdf(chat_history, output_file="chat_history.pdf"):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    
    for entry in chat_history:
        role = entry["role"]
        text = entry["text"]
        pdf.multi_cell(0, 8, txt=f"{role}: {text}")
        pdf.ln(2)
    
    pdf.output(output_file)
    return output_file

# ------------------------------
# Streamlit App
# ------------------------------

st.set_page_config(page_title="RAG Chatbot with Ollama", layout="wide")
st.title("🦙 RAG Chatbot with Ollama 3.2")
st.write("Upload PDF, DOCX, or TXT files and chat with them locally!")

# Sidebar
st.sidebar.header("Settings")
rebuild_index = st.sidebar.checkbox("Rebuild vector store if exists", value=False)

# File uploader
uploaded_files = st.file_uploader(
    "Upload your file(s)",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True
)

if uploaded_files:
    os.makedirs("uploaded", exist_ok=True)
    combined_text = ""
    for uploaded_file in uploaded_files:
        file_path = f"uploaded/{uploaded_file.name}"
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        # Extract text
        if uploaded_file.name.endswith(".pdf"):
            text = extract_text_from_pdf(file_path)
        elif uploaded_file.name.endswith(".docx"):
            text = extract_text_from_docx(file_path)
        else:
            text = extract_text_from_txt(file_path)
        
        combined_text += text + "\n\n"

        # Show preview
        st.subheader(f"Preview: {uploaded_file.name}")
        st.text(text[:1000] + ("..." if len(text) > 1000 else ""))

    # Summarize
    st.info("Generating summary...")
    summary = summarize_text(combined_text)
    st.success("Summary Generated!")
    st.write(summary)

    # Vector store
    if rebuild_index or not Path("faiss_index").exists():
        st.info("Creating FAISS vector store...")
        create_faiss_vector_store(combined_text)
        st.success("Vector store created!")
    else:
        st.info("Loading existing FAISS vector store...")
    qa_chain = build_qa_chain()
    st.success("Chatbot is ready!")

# ------------------------------
# Chat Interaction + Export
# ------------------------------

if 'qa_chain' in locals():
    st.subheader("Ask a question about the uploaded file(s):")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    question = st.text_input("Your question:")
    if question:
        st.info("Querying the document...")
        answer = qa_chain.run(question)
        st.success(f"Answer: {answer}")

        # Save conversation
        st.session_state.chat_history.append({"role": "User", "text": question})
        st.session_state.chat_history.append({"role": "Bot", "text": answer})

    # Export PDF button
    if st.session_state.chat_history:
        if st.button("Export Conversation as PDF"):
            pdf_file = export_chat_to_pdf(st.session_state.chat_history)
            with open(pdf_file, "rb") as f:
                st.download_button("Download PDF", f, file_name=pdf_file, mime="application/pdf")

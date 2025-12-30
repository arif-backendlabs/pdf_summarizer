import streamlit as st
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
# from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# Streamlit UI
st.header("📚 PDF Chatbot (Free & Local)")

with st.sidebar:
    st.title("Welcome to Chat Bot")
    file = st.file_uploader("Upload a PDF file:", type="pdf")

# PDF reading
if file is not None:
    pdf_reader = PdfReader(file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text()

    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n"],
        chunk_size=1000,
        chunk_overlap=150,
        length_function=len
    )
    chunks = text_splitter.split_text(text)

    # Embeddings (FREE)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # FAISS vector store
    vector_store = FAISS.from_texts(chunks, embeddings)
    retriever = vector_store.as_retriever()

    # Local LLM (FREE via Ollama)
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",  # free + fast
        google_api_key="use your api key"
    )

    # Prompt for QA
    prompt = ChatPromptTemplate.from_template("""
    You are a helpful assistant. Use the following document context to answer the question.
    If you don't know the answer, say you don't know.

    Context:
    {context}

    Question:
    {input}
    """)

    # Build retrieval chain (new API)
    document_chain = create_stuff_documents_chain(llm, prompt)
    retrieval_chain = create_retrieval_chain(retriever, document_chain)

    # User question
    user_question = st.text_input("Ask a question about your PDF:")

    if user_question:
        response = retrieval_chain.invoke({"input": user_question})
        st.write(response["answer"])

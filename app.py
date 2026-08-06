import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import RetrievalQA
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Page Config
st.set_page_config(page_title="Company FAQ Chatbot", page_icon="📚", layout="centered")

# Custom Sleek styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');

/* Apply font to streamlit components */
html, body, [class*="css"], .stMarkdown {
    font-family: 'Outfit', sans-serif;
}

/* Background gradient */
.stApp {
    background: linear-gradient(135deg, #0b0f19 0%, #111827 50%, #1e1b4b 100%);
    color: #f1f5f9;
}

/* Title Styling */
.main-title {
    font-size: 2.8rem;
    font-weight: 700;
    background: linear-gradient(to right, #38bdf8, #818cf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
    text-align: center;
    padding-top: 1rem;
}

.subtitle {
    font-size: 1.1rem;
    color: #94a3b8;
    margin-bottom: 2.5rem;
    text-align: center;
}

/* Inputs and base styling */
div[data-baseweb="input"] {
    background-color: #1e293b !important;
    border: 1px solid #334155 !important;
    border-radius: 12px !important;
    color: #f8fafc !important;
    padding: 2px 6px;
    transition: all 0.3s ease;
}

div[data-baseweb="input"]:focus-within {
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.3) !important;
}

input {
    color: #f8fafc !important;
}

/* Answer Card */
.answer-card {
    background: rgba(30, 41, 59, 0.4);
    border: 1px solid rgba(56, 189, 248, 0.2);
    padding: 1.5rem;
    border-radius: 12px;
    margin-top: 1rem;
    margin-bottom: 2rem;
    box-shadow: 0 4px 20px -2px rgba(0, 0, 0, 0.3);
    backdrop-filter: blur(12px);
    line-height: 1.6;
    font-size: 1.05rem;
}

/* Context Card */
.context-card {
    background: rgba(30, 41, 59, 0.6);
    border: 1px solid rgba(255, 255, 255, 0.05);
    border-left: 4px solid #818cf8;
    padding: 1rem;
    border-radius: 8px;
    margin-bottom: 0.8rem;
    backdrop-filter: blur(8px);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
    font-size: 0.95rem;
    color: #cbd5e1;
}

.context-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 16px -4px rgba(0, 0, 0, 0.4);
}

.section-header {
    font-weight: 600;
    margin-top: 1.5rem;
    margin-bottom: 0.5rem;
}
</style>
""", unsafe_allow_html=True)

# Main Title Display
st.markdown('<h1 class="main-title">📚 Company FAQ Assistant</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Ask any question about working hours, office location, refund policies, password resets, and more.</p>', unsafe_allow_html=True)

# Initialize embeddings and database
embeddings = OpenAIEmbeddings()

db = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings
)

# Use correct modern OpenAI model (gpt-4o-mini instead of gpt-4.1-mini)
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# Session state to track uploaded file names to prevent duplicate ingestion on page reload
if 'uploaded_files' not in st.session_state:
    st.session_state.uploaded_files = []

# Sidebar for uploading FAQ documents
st.sidebar.markdown("""
<style>
.sidebar-header {
    font-size: 1.3rem;
    font-weight: 600;
    color: #818cf8;
    margin-bottom: 0.5rem;
}
.sidebar-sub {
    font-size: 0.85rem;
    color: #94a3b8;
    margin-bottom: 1.2rem;
    line-height: 1.4;
}
.upload-list-item {
    font-size: 0.85rem;
    padding: 6px 10px;
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.05);
    border-radius: 6px;
    margin-bottom: 6px;
    color: #e2e8f0;
}
</style>
""", unsafe_allow_html=True)

st.sidebar.markdown('<div class="sidebar-header">📁 Dynamic FAQ Ingestion</div>', unsafe_allow_html=True)
st.sidebar.markdown('<div class="sidebar-sub">Upload additional text documents to dynamically append questions & answers to the database.</div>', unsafe_allow_html=True)

uploaded_file = st.sidebar.file_uploader("Upload a text FAQ file (.txt):", type=["txt"])

if uploaded_file is not None:
    if uploaded_file.name not in st.session_state.uploaded_files:
        with st.sidebar.spinner(f"Ingesting {uploaded_file.name}..."):
            # Read text content
            file_content = uploaded_file.read().decode("utf-8")
            
            # Split content into chunks
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=300,
                chunk_overlap=50
            )
            docs = splitter.create_documents([file_content], metadatas=[{"source": uploaded_file.name}])
            
            # Add documents to database
            db.add_documents(docs)
            st.session_state.uploaded_files.append(uploaded_file.name)
            st.sidebar.success(f"Added {len(docs)} chunks from '{uploaded_file.name}'!")

# Show list of uploaded files
if st.session_state.uploaded_files:
    st.sidebar.markdown('<div style="font-weight: 600; font-size: 0.95rem; margin-top: 1.5rem; margin-bottom: 0.5rem; color: #38bdf8;">Loaded Documents:</div>', unsafe_allow_html=True)
    for name in st.session_state.uploaded_files:
        st.sidebar.markdown(f'<div class="upload-list-item">📄 {name}</div>', unsafe_allow_html=True)

# Reset option
st.sidebar.markdown("<br><hr style='opacity: 0.15;'><br>", unsafe_allow_html=True)
if st.sidebar.button("Reset to Default FAQ", use_container_width=True):
    try:
        # Delete collection and re-init
        db.delete_collection()
        
        # Load default faq document
        from langchain_community.document_loaders import TextLoader
        loader = TextLoader("company_faq.txt")
        documents = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
        docs = splitter.split_documents(documents)
        
        # Re-create database
        db = Chroma.from_documents(docs, embeddings, persist_directory="chroma_db")
        st.session_state.uploaded_files = []
        st.sidebar.success("Database reset to default FAQ!")
        st.rerun()
    except Exception as e:
        st.sidebar.error(f"Error resetting database: {e}")

retriever = db.as_retriever(search_kwargs={"k": 3})

qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",
    return_source_documents=True
)

question = st.text_input("Ask a question:")

if question:
    with st.spinner("Searching for answers..."):
        result = qa.invoke({"query": question})

    # Render Answer
    st.markdown('<h3 class="section-header" style="color: #38bdf8;">💡 Answer</h3>', unsafe_allow_html=True)
    st.markdown(f'<div class="answer-card">{result["result"]}</div>', unsafe_allow_html=True)

    # Render Retrieved Context
    st.markdown('<h3 class="section-header" style="color: #818cf8;">📖 Retrieved Context</h3>', unsafe_allow_html=True)
    for doc in result["source_documents"]:
        st.markdown(f'<div class="context-card">{doc.page_content}</div>', unsafe_allow_html=True)

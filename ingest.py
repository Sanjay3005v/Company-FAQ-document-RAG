from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

loader = TextLoader("company_faq.txt")
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

docs = splitter.split_documents(documents)

embedding = OpenAIEmbeddings()

vectordb = Chroma.from_documents(
    docs,
    embedding,
    persist_directory="chroma_db"
)

# Gracefully handle persist if available in the installed version of Chroma/LangChain
if hasattr(vectordb, 'persist'):
    try:
        vectordb.persist()
    except Exception:
        pass

print("Vector database created successfully!")

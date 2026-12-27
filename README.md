# Company FAQ Document RAG

A Retrieval-Augmented Generation (RAG) Company FAQ Assistant built with Streamlit, LangChain, OpenAI, and ChromaDB. It answers user questions from company FAQ text documents, displays the retrieved context chunks alongside each response, and supports dynamically ingesting additional `.txt` FAQ files through the sidebar.

## Tech Stack & Dependencies

- **UI Framework:** Streamlit (`streamlit`)
- **LLM & Embeddings:** OpenAI via `langchain-openai` (`ChatOpenAI` with `gpt-4o-mini`, `OpenAIEmbeddings`)
- **RAG Orchestration:** LangChain (`langchain`, `langchain-community`, `langchain-text-splitters`, `langchain_classic.chains.RetrievalQA`)
- **Vector Store:** Chroma (`chromadb`, persisted locally in `chroma_db/`)
- **Tokenization & Config:** `tiktoken`, `python-dotenv`

Dependencies listed in `requirements.txt`:

- `streamlit`
- `langchain`
- `langchain-openai`
- `langchain-community`
- `chromadb`
- `tiktoken`
- `python-dotenv`

## Project Structure

```text
.
├── app.py              # Streamlit chatbot UI, dynamic .txt ingestion, and reset flow
├── ingest.py           # Standalone script to chunk company_faq.txt and build chroma_db/
├── company_faq.txt     # Default company FAQ dataset (hours, location, password, refunds, support)
├── new_faq.txt         # Sample additional FAQ document (holiday & remote work policies)
├── chroma_db/          # Persisted Chroma vector database (chroma.sqlite3 and index files)
├── requirements.txt    # Python package dependencies
└── .gitignore          # Excludes .env
```

## How It Works

1. **Ingestion (`ingest.py`):** Loads `company_faq.txt` using `TextLoader`, splits it with `RecursiveCharacterTextSplitter` (`chunk_size=300`, `chunk_overlap=50`), generates embeddings with `OpenAIEmbeddings`, and persists them to `chroma_db/`.
2. **Question Answering (`app.py`):** Connects to `chroma_db/`, retrieves the top 3 matching chunks (`search_kwargs={"k": 3}`), and runs `RetrievalQA` (`chain_type="stuff"`) with `ChatOpenAI(model="gpt-4o-mini", temperature=0)`. Both the generated answer and the retrieved source chunks are rendered in the UI.
3. **Dynamic Upload & Reset (`app.py` sidebar):**
   - Upload `.txt` files (such as `new_faq.txt`) to chunk and append new Q&As to the active Chroma collection.
   - Click **Reset to Default FAQ** to delete the current collection and rebuild `chroma_db/` from `company_faq.txt`.

## Setup & Usage

1. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**

   Create a `.env` file in the project root with your OpenAI API key (loaded via `python-dotenv`):

   ```env
   OPENAI_API_KEY=your_openai_api_key_here
   ```

3. **(Optional) Rebuild the vector database:**

   A pre-populated `chroma_db/` directory is already included in the repository. To recreate it from `company_faq.txt`, run:

   ```bash
   python ingest.py
   ```

4. **Start the Streamlit application:**

   ```bash
   streamlit run app.py
   ```

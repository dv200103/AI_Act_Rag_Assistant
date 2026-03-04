# EU AI Act RAG System

A 10-step Retrieval-Augmented Generation (RAG) implementation designed to answer questions about the European Union's AI Act. This application uses an entirely local AI pipeline (Ollama and FAISS) configured behind a Streamlit UI interface.

## System Architecture Overview
The system works by extracting the official EU AI Act PDF, chunking and embedding the legal text using HuggingFace models (`sentence-transformers`), and inserting them into a specialized vector database (FAISS). When a user asks a question via Streamlit, LangChain retrieves the most relevant law chunks and injects them as prompt context into the locally running LLM (`llama3` via Ollama).

## Prerequisites
1. **Python 3.8+**
2. **Ollama**: A standalone binary for executing large language models locally.
   - Go to [ollama.com](https://ollama.com) and install it depending on your OS (Mac/Windows/Linux).
   - Once it's installed, download the language model by executing the following in your terminal: `ollama run llama3`.

---

## 🚀 Running the Project Locally

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download EU Legal Data
This will retrieve the official EU AI Act PDF.
```bash
python download_data.py
```

### 3. Build Vector Database
This script parses the PDF, embeds sentences, and writes vector mappings to a local `vectorstore/` folder.
```bash
python vector_store.py
```

### 4. Run the Streamlit User Interface
```bash
streamlit run app.py
```
Open the local browser URL (usually `http://localhost:8501`) and start probing questions.

---

## 📦 Deployment Instructions (HuggingFace / Render)
Deploying this project to cloud hosting environments (like HuggingFace Spaces or Render) primarily involves removing the local `Ollama` constraint. As Ollama requires executing a large underlying GPU/CPU bound language model, you may need a workaround for free-tier deployments:
1. Ensure your `.gitignore` contains `vectorstore/db_faiss/` unless you intentionally want to check-in your built database. Note: It's preferable to bake database creation into the startup logic if hosting.
2. In `rag_pipeline.py`, swap `Ollama` for a cloud LLM provider API structure seamlessly using `langchain_groq` or `langchain_openai`. Replace the `load_llm()` block to securely ingest an API Key instead.

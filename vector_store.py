import os
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from document_processor import load_and_split_document

DB_FAISS_PATH = 'vectorstore/db_faiss'

def create_vector_db():
    """Generates embeddings and stores them in a local FAISS database."""
    # 1. Load and chunk the documents
    chunks = load_and_split_document()
    
    # 2. Initialize the embedding model
    # all-MiniLM-L6-v2 is a relatively small, fast, and capable sentence transformer
    print("Initializing HuggingFace embeddings...")
    embeddings = HuggingFaceEmbeddings(
        model_name='sentence-transformers/all-MiniLM-L6-v2',
        model_kwargs={'device': 'cpu'}
    )
    
    # 3. Create the FAISS vector store
    print("Building FAISS vector store. This may take a moment...")
    db = FAISS.from_documents(chunks, embeddings)
    
    # 4. Save the database locally
    os.makedirs(os.path.dirname(DB_FAISS_PATH), exist_ok=True)
    db.save_local(DB_FAISS_PATH)
    print(f"Vector database built successfully and saved to {DB_FAISS_PATH}!")

def main():
    create_vector_db()

if __name__ == "__main__":
    main()

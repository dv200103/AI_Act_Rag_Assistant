import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_and_split_document(pdf_path="eu_ai_act.pdf"):
    """Loads a PDF document and splits it into discrete chunks."""
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF missing at {pdf_path}. Please run download_data.py first.")
    
    print(f"Loading document from {pdf_path}...")
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    
    print(f"Loaded {len(documents)} pages. Splitting text into chunks...")
    # The text splitter divides documents into chunks for embedding
    # We use 1000 characters with 200 character overlap to ensure context
    # is not lost between adjacent chunks.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        is_separator_regex=False,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Successfully split the document into {len(chunks)} chunks.")
    return chunks

if __name__ == "__main__":
    # Test the processor
    chunks = load_and_split_document()
    if chunks:
        print("\nSample chunk preview:")
        print("-" * 50)
        print(chunks[0].page_content[:300] + "...")
        print("-" * 50)

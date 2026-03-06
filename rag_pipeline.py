import os
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

DB_FAISS_PATH = 'vectorstore/db_faiss'

# Custom prompt template for the RAG system to enforce grounding
custom_prompt_template = """Use the following pieces of information from the EU AI Act to answer the user's question.
If you don't know the answer based on the provided text, just say that you don't know, don't try to make up an answer.

Context: {context}
Question: {question}

Helpful Answer:"""

def set_custom_prompt():
    """Returns a PromptTemplate for QA retrieval"""
    return PromptTemplate(template=custom_prompt_template, input_variables=['context', 'question'])

def load_llm():
    api_key = os.getenv("GROQ_API_KEY")

    if api_key:
        return ChatGroq(
            model="llama-3.1-8b-instant",
            groq_api_key=api_key,
            temperature=0.1
        )
    else:
        return Ollama(model="tinyllama", temperature=0.1)

def build_qa_chain(llm, prompt, retriever):
    """Constructs the LangChain RetrievalQA chain."""
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type='stuff',
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={'prompt': prompt}
    )
    return qa_chain

def setup_rag_pipeline():
    """Main pipeline formulation function tying embeddings, FAISS, and the LLM together."""
    print("Setting up embedding models...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    
    
        
    print("Loading FAISS database...")
    db = FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
    
    # K=3 retrieves the top 3 most relevant chunks based on similarity
    retriever = db.as_retriever(search_kwargs={'k': 3})
    
    print("Initializing Ollama LLM...")
    llm = load_llm()
    qa_prompt = set_custom_prompt()
    qa_chain = build_qa_chain(llm, qa_prompt, retriever)
    
    return qa_chain

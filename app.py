import os
import subprocess
import streamlit as st
from rag_pipeline import setup_rag_pipeline

PDF_PATH = "eu_ai_act.pdf"
VECTOR_DB_PATH = "vectorstore/db_faiss"


def ensure_data_ready():
    """Ensure PDF and FAISS vector DB exist."""

    # Check PDF
    if not os.path.exists(PDF_PATH):
        st.info("EU AI Act PDF not found. Downloading automatically...")
        subprocess.run(["python", "download_data.py"])

    # Check FAISS index
    if not os.path.exists(VECTOR_DB_PATH):
        st.info("Vector database not found. Building embeddings...")
        subprocess.run(["python", "vector_store.py"])

def main():
    st.set_page_config(page_title="EU AI Act Assistant", page_icon="🇪🇺", layout="centered")
    
    st.title("⚖️ EU AI Act AI Assistant")
    st.markdown("Ask anything about the artificial intelligence regulations outlined in the official EU AI Act.")
    
    ensure_data_ready()

    # Initialize the QA chain in Streamlit's session state safely
    if "qa_chain" not in st.session_state:
        with st.spinner("Wait for it... Loading the RAG pipeline! 🚀 (Ensure you've installed Ollama)"):
            try:
                st.session_state.qa_chain = setup_rag_pipeline()
                st.success("Pipeline loaded successfully! Let's chat.")
            except Exception as e:
                st.error(f"Error loading the LangChain pipeline: {e}")
                st.info("Did you forget to install or run Ollama? Make sure `ollama run tinyllama` has been executed.")
                st.stop()

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat messages from history on app rerun
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # React to user input
    if prompt := st.chat_input("What would you like to know about the EU AI Act? (e.g., What is a high-risk AI system?)"):
        # Display user message in chat message container
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})

        # Process the question through the RAG pipeline
        with st.chat_message("assistant"):
            with st.spinner("Analyzing EU AI Act... 🤔"):
                try:
                    # Invoke the LLM QA chain functionality
                    response = st.session_state.qa_chain({"query": prompt})
                    answer = response["result"]
                    sources = response.get("source_documents", [])
                    
                    # Display the final answer dynamically
                    st.markdown(answer)
                    
                    # Optionally display sources as an expander to prove the context
                    if sources:
                        with st.expander("📚 View Source Context from the Act"):
                            for i, doc in enumerate(sources):
                                st.markdown(f"**Source {i+1}:**")
                                st.write(doc.page_content)
                                st.divider()
                                
                    # Add assistant response to chat history
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                    
                except Exception as e:
                    st.error("Failed to generate a response.")
                    st.error(str(e))
                    st.warning("Note: Generating text requires Ollama serving the tinyllama model locally. Open a terminal and run `ollama serve`.")

if __name__ == '__main__':
    main()

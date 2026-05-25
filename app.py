import streamlit as st
import os
from chain import build_chain
from ingest import load_and_index_pdf  # Import your ingestion function
import shutil

st.set_page_config(page_title="PDF Chatbot", page_icon="📄")
st.title("PDF Chatbot")
st.caption("Powered by Mistral (local) + ChromaDB + sentence-transformers")

# Sidebar for document management
with st.sidebar:
    st.header("Document Management")
    uploaded_file = st.file_uploader("Upload a PDF to index", type=["pdf"])
    
    if uploaded_file is not None:
        if st.button("Process & Index PDF"):
            with st.spinner("Processing PDF..."):
                # Save uploaded file temporarily to disk so fitz can read it
                temp_path = f"temp_{uploaded_file.name}"
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.read())  # <-- FIXED: Changed get_buffer() to read()
                
                # Run your indexing pipeline
                load_and_index_pdf(temp_path)
                
                # Clean up the temporary file
                os.remove(temp_path)
                st.success("Indexing complete! You can now chat.")
                st.rerun()

# Check if database exists
if not os.path.exists("./chroma_db"):
    st.warning("No PDF indexed yet. Please upload and process a PDF in the sidebar to begin.")
    st.stop()

@st.cache_resource
def get_chain():
    return build_chain()

chain, retriever = get_chain()

# --- Everything below this remains your exact chat history logic ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"]) 

if question := st.chat_input("Ask something..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)
        
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = chain.invoke(question)
            st.write(answer)

            with st.expander("Sources used"):
                docs = retriever.invoke(question)
                for i, doc in enumerate(docs, 1):
                    st.markdown(f"**Chunk {i}:**")
                    st.caption(doc.page_content[:300] + "...")
                    
    st.session_state.messages.append({"role": "assistant", "content": answer})
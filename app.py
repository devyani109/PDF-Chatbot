import sys
import streamlit as st
import os
import subprocess
import time
import shutil
from pathlib import Path
from chain import build_chain

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Codebase Chat",
    page_icon="💻",
    layout="wide"
)

# ============================================================
# SESSION STATE INITIALIZATION
# ============================================================
# CRITICAL FIX: Force to False on fresh startup so it never assumes readiness automatically
if "indexed_success" not in st.session_state:
    st.session_state.indexed_success = False

if "messages" not in st.session_state:
    st.session_state.messages = []

# ============================================================
# SIDEBAR — folder input + indexing
# ============================================================
with st.sidebar:
    st.title("💻 Codebase Chat")
    st.caption("Ask anything about your code")
    
    st.divider()
    
    # folder path input
    st.subheader("📁 Index a Codebase")
    folder_path = st.text_input(
        "Paste folder path here",
        placeholder="D:/my-project  or  C:/Users/name/project"
    )
    
    index_btn = st.button("🚀 Index Codebase", type="primary", use_container_width=True)
    
    if index_btn:
        if not folder_path:
            st.error("Please enter a folder path first")
        elif not Path(folder_path).exists():
            st.error("Folder not found. Check the path.")
        else:
            with st.spinner("Indexing your codebase... please wait"):
                try:
                    # Step 1: Clear cache & force release handles
                    st.cache_resource.clear()
                    time.sleep(2)  # Give Windows time to release file hooks
                    
                    # Step 2: Safe delete
                    if Path("./chroma_db").exists():
                        shutil.rmtree("./chroma_db", ignore_errors=True)
                    
                    # Step 3: Index via external execution script
                    result = subprocess.run(
                        [sys.executable, "ingest.py", folder_path],
                        capture_output=True,
                        text=True
                    )
                    if result.returncode == 0:
                        # Only set to True when the script explicitly tells us it succeeded
                        st.session_state.indexed_success = True
                        st.success("✅ Codebase indexed successfully!")
                        st.code(result.stdout)
                        st.rerun()
                    else:
                        st.session_state.indexed_success = False
                        st.error("Indexing failed:")
                        st.code(result.stderr)
                except Exception as e:
                    st.session_state.indexed_success = False
                    st.error(f"Error: {e}")
                    
    st.divider()
    
    # Check session state flag instead of checking if the folder exists on disk
    if st.session_state.indexed_success:
        st.success("✅ Codebase is indexed and ready")
        if st.button("🗑️ Clear & Re-index", use_container_width=True):
            st.cache_resource.clear()
            time.sleep(1)
            shutil.rmtree("./chroma_db", ignore_errors=True)
            st.session_state.indexed_success = False
            st.session_state.messages = []  
            st.rerun()
    else:
        st.warning("⚠️ No codebase indexed yet")
        st.info("Paste a folder path above and click Index")
    
    st.divider()
    
    # Example questions layout
    st.subheader("💡 Example Questions")
    example_questions = [
        "Where is the main function?",
        "How does the retrieval work?",
        "Explain the embeddings logic",
        "What does ingest.py do?",
        "Where are the API routes defined?",
        "How is ChromaDB being used?"
    ]
    for q in example_questions:
        if st.button(q, use_container_width=True, key=f"eq_{q}"):
            st.session_state.active_question = q
            st.rerun()

# ============================================================
# MAIN CHAT AREA
# ============================================================
st.title("💻 Codebase Chat Assistant")
st.caption("Powered by Qwen-2.5 (1.5B)+ ChromaDB + LangChain | Runs 100% offline")

# Protect the workspace using our session tracker
if not st.session_state.indexed_success:
    st.info("👈 Paste your project folder path in the sidebar and click **Index Codebase** to get started")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### 📁 Step 1\nPaste your project folder path in the sidebar")
    with col2:
        st.markdown("### 🚀 Step 2\nClick **Index Codebase** and wait for it to finish")
    with col3:
        st.markdown("### 💬 Step 3\nAsk anything about your code in natural language")
    st.stop()

# Load RAG Chain
@st.cache_resource
def get_chain():
    return build_chain()

chain, retriever = get_chain()

# Render Chat History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if "docs" in msg:
            with st.expander("📁 Files referenced", expanded=False):
                seen_files = set()
                for doc_content, source, lang in msg["docs"]:
                    if source not in seen_files:
                        seen_files.add(source)
                        st.markdown(f"**📄 `{source}`**")
                    st.code(doc_content, language=lang)
                    st.divider()

# Check for processing updates
user_query = st.chat_input("Ask about your codebase... e.g. 'Where is the auth logic?'")
if "active_question" in st.session_state:
    user_query = st.session_state.pop("active_question")

# Processing Input Block
if user_query:
    # 1. Render User message immediately
    with st.chat_message("user"):
        st.write(user_query)
    st.session_state.messages.append({"role": "user", "content": user_query})
    
    # 2. Compute Assistant reply
    with st.chat_message("assistant"):
        with st.spinner("🔍 Searching codebase..."):
            answer = chain.invoke(user_query)
            st.write(answer)
            
            docs = retriever.invoke(user_query)
            doc_history_entry = []
            
            if docs:
                with st.expander("📁 Files referenced", expanded=False):
                    seen_files = set()
                    for doc in docs:
                        source = doc.metadata.get('source', 'unknown')
                        lang = doc.metadata.get('language', 'text')
                        snippet = doc.page_content[:400] + "..."
                        
                        doc_history_entry.append((snippet, source, lang))
                        
                        if source not in seen_files:
                            seen_files.add(source)
                            st.markdown(f"**📄 `{source}`**")
                        st.code(snippet, language=lang)
                        st.divider()
                        
            st.session_state.messages.append({
                "role": "assistant", 
                "content": answer, 
                "docs": doc_history_entry
            })
            st.rerun()

# Clear Chat Utility
if st.session_state.messages:
    if st.button("🗑️ Clear Chat", key="clear_chat"):
        st.session_state.messages = []
        st.rerun()
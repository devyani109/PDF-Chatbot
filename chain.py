import streamlit as st
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

@st.cache_resource
def load_embeddings():
    # Keep cpu explicitly declared since you don't have a dedicated discrete GPU
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )

def build_chain():
    embeddings = load_embeddings()

    vectordb = Chroma(
        persist_directory="./chroma_db",
        embedding_function=embeddings
    )

    # Sticking to k=3 so your CPU doesn't choke reading too many code fragments at once
    retriever = vectordb.as_retriever(search_kwargs={"k": 3})

    # CHANGED: Using the ultra-fast 1.5B model instead of phi3.5
    llm = OllamaLLM(model="qwen2.5:1.5b")

    prompt = ChatPromptTemplate.from_template("""
You are an expert code assistant. A developer is asking questions 
about their codebase. Use ONLY the code context below to answer.

Rules:
- Always mention which file the code is from
- If explaining a function, walk through it step by step  
- If asked where something is, give the exact file path
- If the answer is not in the context, say "This doesn't appear in the indexed codebase."

Code context:
{context}

Developer question: {question}

Answer:""")

    def format_docs(docs):
        formatted = []
        for doc in docs:
            source = doc.metadata.get('source', 'unknown')
            formatted.append(f"# File: {source}\n{doc.page_content}")
        return "\n\n---\n\n".join(formatted)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain, retriever
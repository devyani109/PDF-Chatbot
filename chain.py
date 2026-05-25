from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


def build_chain():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectordb= Chroma(
        persist_directory="./chroma_db",
        embedding_function=embeddings
    )
    retriever = vectordb.as_retriever(search_kwargs={"k":4})
    llm = OllamaLLM(model="mistral")
    prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant. Answer the question using ONLY
the context provided below. If the answer is not in the context,
say "I don't have enough information in the document to answer that."

                                              Context:
{context}

Question: {question}

Answer:""")
    
    def format_docs(docs):
        return "\n\n".join([doc.page_content for doc in docs])

    chain =(
        {"context":retriever | format_docs,
         "question": RunnablePassthrough()}
        | prompt 
        | llm
        | StrOutputParser()
    )

    return chain, retriever

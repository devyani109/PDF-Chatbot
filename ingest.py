import fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

def load_and_index_pdf(pdf_path:str):
    doc = fitz.open(pdf_path)
    raw_text="\n".join([page.get_text() for page in doc])
    print(f"Extracted{len(raw_text)} characters from {pdf_path}")


    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_text(raw_text)

    print(f"Split into {len(chunks)} chunks")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectordb = Chroma.from_texts(
        texts = chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    print(f"Indexed{len(chunks)} chunks into ChromaDB")
    return vectordb
if __name__ =="__main__":
    import sys
    if len(sys.argv)<2:
         print("Usage: python ingest.py yourfile.pdf")
    else:
        load_and_index_pdf(sys.argv[1])

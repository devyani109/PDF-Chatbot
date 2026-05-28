from pathlib import Path
import shutil
import time
import sys
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

CODE_EXTENSIONS = ['.py', '.js', '.ts', '.jsx', '.tsx', 
                   '.java', '.cpp', '.c', '.go', '.md', '.txt']

def get_splitter(language: str):
    lang_map = {
        'py': 'python',
        'js': 'js', 'jsx': 'js', 'ts': 'js', 'tsx': 'js',
        'java': 'java',
        'cpp': 'cpp', 'c': 'cpp',
        'go': 'go'
    }
    if language in lang_map:
        try:
            from langchain_text_splitters import Language
            lang_enum = getattr(Language, lang_map[language].upper())
            return RecursiveCharacterTextSplitter.from_language(
                language=lang_enum,
                chunk_size=1000,
                chunk_overlap=100
            )
        except Exception:
            pass
    return RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)

def load_codebase(folder_path: str) -> list:
    files = []
    for ext in CODE_EXTENSIONS:
        for filepath in Path(folder_path).rglob(f"*{ext}"):
            parts = filepath.parts
            if any(skip in parts for skip in ['venv', 'node_modules', '__pycache__', '.git']):
                continue
            try:
                content = filepath.read_text(encoding='utf-8', errors='ignore')
                if content.strip():
                    files.append({
                        "content": content,
                        "source": str(filepath),
                        "language": ext.strip('.')
                    })
            except Exception:
                continue
    print(f"Found {len(files)} code files")
    return files

def index_codebase(folder_path: str):
    files = load_codebase(folder_path)
    if not files:
        print("No code files found. Check the folder path.")
        return

    all_docs = []
    for file in files:
        splitter = get_splitter(file['language'])
        chunks = splitter.split_text(file['content'])
        for i, chunk in enumerate(chunks):
            all_docs.append(Document(
                page_content=chunk,
                metadata={
                    "source": file['source'],
                    "language": file['language'],
                    "chunk_index": i
                }
            ))
    print(f"Created {len(all_docs)} chunks from {len(files)} files")

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    if Path("./chroma_db").exists():
        try:
            shutil.rmtree("./chroma_db")
            print("Cleared old ChromaDB")
        except PermissionError:
            print("ChromaDB locked — waiting 2 seconds...")
            time.sleep(2)
            shutil.rmtree("./chroma_db", ignore_errors=True)
            print("Cleared old ChromaDB with force strategy")

    vectordb = Chroma.from_documents(
        documents=all_docs,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    print(f"Indexed {len(all_docs)} chunks into ChromaDB")
    return vectordb

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ingest.py <path-to-folder>")
    else:
        index_codebase(sys.argv[1])
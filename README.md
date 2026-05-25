# Local Document RAG Chatbot

An end-to-end local Retrieval-Augmented Generation (RAG) system that allows users to upload PDF documents and have a privacy-first conversation with their content. This system runs completely locally, meaning no document data or prompts ever leave your machine.

## 🛠️ Tech Stack
- **Frontend Framework:** Streamlit
- **Orchestration:** LangChain (LCEL)
- **Vector Storage:** ChromaDB (Persistent local instance)
- **Embeddings:** HuggingFace `sentence-transformers/all-MiniLM-L6-v2`
- **Local LLM:** Ollama (Mistral 7B / Llama 3.2)

## 🏗️ System Architecture
1. **Ingestion Pipeline:** Uses `PyMuPDF` (`fitz`) to extract text from a user-uploaded PDF file.
2. **Chunking & Embedding:** Text is token-split via LangChain's `RecursiveCharacterTextSplitter` and converted into vector embeddings.
3. **Storage:** Vector chunks are indexed inside a persistent local directory with `ChromaDB`.
4. **Retrieval & Inference:** A query retrieves relevant text chunks, builds an explicit context-bound prompt wrapper, and runs inference through a local model running on `Ollama`.

## 🚀 Getting Started

Follow these steps to set up and run the application locally on your machine.

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com/) installed and running locally.

### Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git](https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git)
   cd YOUR_REPO_NAME
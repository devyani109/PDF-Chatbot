# 💻 Local Codebase Chat Assistant

An end-to-end, privacy-first Retrieval-Augmented Generation (RAG) system that allows you to index local source code repositories and chat with your codebase. This system runs 100% offline, meaning your intellectual property and source code never leave your machine.

## 🛠️ Tech Stack
- **Frontend Framework:** Streamlit
- **Orchestration:** LangChain (LCEL)
- **Vector Storage:** ChromaDB (Persistent local instance)
- **Embeddings:** HuggingFace `sentence-transformers/all-MiniLM-L6-v2` (Running on CPU)
- **Local LLM:** Ollama (`qwen2.5:1.5b` optimized for non-GPU hardware)

## 🏗️ System Architecture
1. **Ingestion Pipeline:** Scans directory for specific extensions (`.py`, `.js`, `.ts`, `.java`, `.cpp`, etc.) while filtering out noise like `node_modules`, `venv`, and `.git`.
2. **Language-Aware Chunking:** Text is split using LangChain's structure-aware `RecursiveCharacterTextSplitter.from_language` to preserve class and function boundaries.
3. **Storage & Vectorization:** Chunks are vectorized into structural embeddings and stored locally with strict file-source tracking.
4. **Retrieval & Inference:** Fetches contextually relevant code snippets, structures an explicit context-bound code prompt wrapper, and runs generation through your local Ollama instance.

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com/) installed and running locally.

### Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/devyani109/PDF-Chatbot.git](https://github.com/devyani109/PDF-Chatbot.git)
   cd PDF-Chatbot
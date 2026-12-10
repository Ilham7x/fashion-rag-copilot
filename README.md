# Fashion RAG Copilot

**An AI-powered research assistant for fashion and generative AI literature using Retrieval-Augmented Generation (RAG)**

---

## 📌 Project Overview

This project combines **LangChain**, **Hugging Face embeddings** and a **Chroma vector store** into a working RAG pipeline:

- PDFs (research papers, datasets, reports) are ingested and indexed.
- A user can query the index, and the system retrieves the most relevant passages.
- The retrieved chunks are passed to a language model, so answers are grounded in the source documents.

The long-term aim is to build a research copilot for fashion AI, focusing on work such as FashionSD-X and multimodal garment generation.

---

## 🗂️ Project Structure

```
fashion-rag-copilot/
│
├── chroma_index/       # Persisted ChromaDB index
├── build_index.py      # Preprocess PDFs and build the vector index
├── rag.py              # RAG pipeline (query engine)
├── app.py              # (Optional) simple interface for querying
├── requirements.txt    # Dependencies
├── .gitignore          # Ignores PDFs, env files and large binaries
├── LICENSE
└── README.md
```

PDFs are not included in the repository. Create a `data/` folder locally and add your own files.

---

## ⚙️ Installation

```bash
# clone the repository
git clone https://github.com/Ilham7x/fashion-rag-copilot.git
cd fashion-rag-copilot

# create & activate a virtual environment
python -m venv .venv
source .venv/bin/activate     # Linux/Mac
.venv\Scripts\activate        # Windows

# install dependencies
pip install -r requirements.txt
```

---

## 📥 Build the Index

Place your PDFs in `data/` and run:

```bash
python build_index.py
```

This will:
- Load all PDFs from `data/`
- Split them into chunks (500 tokens with overlap)
- Clean the text and validate encodings
- Embed the chunks with `all-mpnet-base-v2`
- Save them to a persistent Chroma index

---

## 🔎 Query the Index

Once the index is built, run the RAG pipeline:

```bash
python rag.py "What does the FashionSD-X paper propose?"
```

The system retrieves the most relevant chunks and generates an answer based on them.

---

## 📊 Example Workflow

1. Add fashion-related papers (e.g., FashionSD-X, SGDiff, StyleGAN).
2. Build the index with `build_index.py`.
3. Ask domain-specific questions with `rag.py`.
4. (Optional) Run `app.py` for a simple querying interface.

---

## 🚀 Future Improvements

- Add re-ranking to improve retrieval quality
- Integrate stronger LLMs (e.g., OpenAI or Llama models) for more fluent answers
- Build a frontend dashboard for interactive querying
- Evaluate retrieval quality on a set of domain-specific questions

---

## 📜 License

MIT License

# Sample Local RAG Engine

This is a minimal retrieval-augmented generation sample that runs locally:

- Vector store: Chroma persisted in `vector_store/`
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`
- Open-source LLM: `google/flan-t5-small`
- Documents: `.txt` files in `sample_docs/`

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The first run downloads the embedding model and LLM weights. After that, the
vector database is stored locally in `vector_store/`.

## Build the Index

```bash
python rag_engine.py --index
```

## Ask a Question

```bash
python rag_engine.py "What data sources does Atlas support?"
```

You can also build the index and ask a question in one command:

```bash
python rag_engine.py --index "When is customer support available?"
```

## Add Your Own Documents

Add more `.txt` files to `sample_docs/`, then run:

```bash
python rag_engine.py --index
```

The script chunks documents, embeds them, stores them in Chroma, retrieves the
most relevant chunks for a question, and asks the local open-source model to
answer using only that retrieved context.

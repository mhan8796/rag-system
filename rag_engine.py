from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path


DOCS_DIR = Path("sample_docs")
VECTOR_STORE_DIR = Path("vector_store")
COLLECTION_NAME = "sample_docs"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "google/flan-t5-small"


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    source: str


def chunk_text(text: str, source: str, max_words: int = 120, overlap: int = 25) -> list[Chunk]:
    words = text.split()
    chunks: list[Chunk] = []
    start = 0

    while start < len(words):
        end = min(start + max_words, len(words))
        chunk = " ".join(words[start:end])
        digest = hashlib.sha1(f"{source}:{start}:{chunk}".encode("utf-8")).hexdigest()[:12]
        chunks.append(Chunk(id=f"{source}:{digest}", text=chunk, source=source))

        if end == len(words):
            break
        start = max(end - overlap, start + 1)

    return chunks


def load_documents(docs_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(docs_dir.glob("*.txt")):
        chunks.extend(chunk_text(path.read_text(encoding="utf-8"), path.name))
    return chunks


def get_collection():
    import chromadb

    client = chromadb.PersistentClient(path=str(VECTOR_STORE_DIR))
    return client.get_or_create_collection(name=COLLECTION_NAME)


def load_embedder():
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(EMBEDDING_MODEL, local_files_only=True)
    except OSError:
        return SentenceTransformer(EMBEDDING_MODEL)


def load_generator():
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL, local_files_only=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL, local_files_only=True)
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
        model = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL)
    return tokenizer, model


def build_index(docs_dir: Path = DOCS_DIR) -> int:
    chunks = load_documents(docs_dir)
    if not chunks:
        raise RuntimeError(f"No .txt files found in {docs_dir}")

    embedder = load_embedder()
    embeddings = embedder.encode([chunk.text for chunk in chunks], normalize_embeddings=True)
    collection = get_collection()

    existing = set(collection.get(ids=[chunk.id for chunk in chunks])["ids"])
    new_items = [
        (chunk, embedding)
        for chunk, embedding in zip(chunks, embeddings, strict=True)
        if chunk.id not in existing
    ]
    if not new_items:
        return 0

    collection.add(
        ids=[chunk.id for chunk, _ in new_items],
        documents=[chunk.text for chunk, _ in new_items],
        metadatas=[{"source": chunk.source} for chunk, _ in new_items],
        embeddings=[embedding.tolist() for _, embedding in new_items],
    )
    return len(new_items)


def retrieve(question: str, top_k: int = 3) -> list[dict[str, str]]:
    embedder = load_embedder()
    question_embedding = embedder.encode([question], normalize_embeddings=True)[0].tolist()
    results = get_collection().query(query_embeddings=[question_embedding], n_results=top_k)

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    return [
        {"text": document, "source": metadata["source"]}
        for document, metadata in zip(documents, metadatas, strict=True)
    ]


def answer(question: str, top_k: int = 3) -> tuple[str, list[dict[str, str]]]:
    contexts = retrieve(question, top_k=top_k)
    context_text = "\n\n".join(
        f"Source: {context['source']}\n{context['text']}" for context in contexts
    )
    prompt = (
        "Answer the question using only the context below. "
        "If the context does not contain the answer, say you do not know.\n\n"
        f"Context:\n{context_text}\n\nQuestion: {question}\nAnswer:"
    )

    tokenizer, model = load_generator()
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
    outputs = model.generate(**inputs, max_new_tokens=160, do_sample=False)
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response.strip(), contexts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a small local RAG engine.")
    parser.add_argument("question", nargs="?", help="Question to ask the local RAG engine.")
    parser.add_argument("--index", action="store_true", help="Build or update the vector index.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to retrieve.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.index:
        added = build_index()
        print(f"Indexed {added} new chunk(s).")

    if args.question:
        response, contexts = answer(args.question, top_k=args.top_k)
        print(f"\nAnswer:\n{response}\n")
        print("Sources:")
        for context in contexts:
            print(f"- {context['source']}: {context['text'][:140]}...")


if __name__ == "__main__":
    main()

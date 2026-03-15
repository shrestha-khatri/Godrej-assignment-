"""
Step 1 of the RAG pipeline

What this does:
Parses all PDFs in ./gcpl_docs/
Splits text into overlapping chunks
Embeds every chunk with BOTH Ollama models
Stores into two separate ChromaDB collections
"""

import os
import time
import hashlib
from pathlib import Path

import fitz                          
import ollama
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tqdm import tqdm

from config import (
    DOCS_DIR, CHROMA_PATH,
    COLLECTION_A, COLLECTION_B,
    EMBED_MODEL_A, EMBED_MODEL_B,
    LLM_MODEL,
    CHUNK_SIZE, CHUNK_OVERLAP,
    BATCH_SIZE, MIN_PAGE_CHARS,
)


# Step 1: Parse PDFs 

def parse_pdf(pdf_path: str) -> list[dict]:
    """
    Extract text page-by-page from a PDF.
    Skips pages with fewer than MIN_PAGE_CHARS characters
    (covers, blank pages, image-only pages).
    Returns list of {text, source, page} dicts.
    """
    doc      = fitz.open(pdf_path)
    filename = Path(pdf_path).name
    pages    = []

    for page_num in range(len(doc)):
        text = doc[page_num].get_text("text").strip()
        if len(text) < MIN_PAGE_CHARS:
            continue
        # Collapse excessive whitespace from PDF extraction artifacts
        text = " ".join(text.split())
        pages.append({"text": text, "source": filename, "page": page_num + 1})

    doc.close()
    print(f"  {filename}: {len(pages)} usable pages extracted")
    return pages


def parse_all_pdfs(docs_dir: str) -> list[dict]:
    pdf_files = sorted(Path(docs_dir).glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(
            f"No PDFs found in '{docs_dir}'.\n"
            f"Download GCPL annual reports from https://www.godrejcp.com/investors "
            f"and place them in that folder."
        )
    print(f"Found {len(pdf_files)} PDF(s) in {docs_dir}/")
    all_pages = []
    for p in pdf_files:
        all_pages.extend(parse_pdf(str(p)))
    print(f"Total pages extracted: {len(all_pages)}")
    return all_pages


# Step 2: Chunk 

def chunk_pages(pages: list[dict]) -> list[dict]:
    """
    Split page texts into overlapping chunks using recursive splitting.
    Tries to split on paragraph → sentence → word boundaries in that order,
    so chunks tend to end at natural language boundaries.

    Each chunk carries metadata: source filename, page number, chunk index.
    A stable MD5 ID is generated from that metadata for idempotent upserts.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE * 4,        # ~512 tokens (4 chars per token)
        chunk_overlap=CHUNK_OVERLAP * 4,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    chunks = []
    for page in pages:
        for i, text in enumerate(splitter.split_text(page["text"])):
            uid = hashlib.md5(
                f"{page['source']}_p{page['page']}_c{i}".encode()
            ).hexdigest()
            chunks.append({
                "id":     uid,
                "text":   text,
                "source": page["source"],
                "page":   page["page"],
            })
    print(f"Total chunks created: {len(chunks)}")
    return chunks


# Step 3: Embed + store 

def embed_batch(texts: list[str], model: str) -> list[list[float]]:
    return [
        ollama.embeddings(model=model, prompt=t)["embedding"]
        for t in texts
    ]


def build_collection(
    client:          chromadb.PersistentClient,
    collection_name: str,
    embed_model:     str,
    chunks:          list[dict],
) -> chromadb.Collection:
    """
    (Re)create a ChromaDB collection and upsert all chunks with their embeddings.
    Deletes any existing collection with the same name so re-runs are clean.
    Uses cosine similarity — appropriate for normalised embedding vectors.
    """
    try:
        client.delete_collection(collection_name)
        print(f"  Replaced existing collection: {collection_name}")
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    print(f"  Embedding {len(chunks)} chunks with {embed_model}...")
    for start in tqdm(range(0, len(chunks), BATCH_SIZE), desc=f"  {embed_model[:20]}"):
        batch      = chunks[start : start + BATCH_SIZE]
        texts      = [c["text"]   for c in batch]
        ids        = [c["id"]     for c in batch]
        metadatas  = [{"source": c["source"], "page": c["page"]} for c in batch]
        embeddings = embed_batch(texts, embed_model)
        collection.upsert(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)

    print(f"  Done — {collection.count()} chunks stored in '{collection_name}'")
    return collection


#Main 

def collection_exists(client: chromadb.PersistentClient, name: str) -> bool:
    """Return True if a ChromaDB collection with this name already exists."""
    try:
        col = client.get_collection(name)
        return col.count() > 0
    except Exception:
        return False


def main():
    # 1. Check Ollama models 
    print("Checking Ollama models...")
    raw_models = ollama.list()
    model_list = raw_models.get("models", [])
    available  = []
    for m in model_list:
        if isinstance(m, dict):
            available.append(m.get("model", m.get("name", "")))
        else:
            available.append(getattr(m, "model", getattr(m, "name", "")))

    for model in [EMBED_MODEL_A, EMBED_MODEL_B, LLM_MODEL]:
        if not any(model in a for a in available):
            print(f"  Pulling '{model}'...")
            ollama.pull(model)
        else:
            print(f"  '{model}' — ready")

    # 2. Parse + chunk 
    print("\nParsing PDFs...")
    pages = parse_all_pdfs(DOCS_DIR)

    print("\nChunking...")
    # NOTE: chunk size is 256 tokens (not 512) to stay within mxbai-embed-large
    # context window. Both collections use the same chunks for a fair comparison.
    chunks = chunk_pages(pages)
    print(f"  Max chunk length: {max(len(c['text']) for c in chunks)} chars")

    os.makedirs(CHROMA_PATH, exist_ok=True)
    client = chromadb.PersistentClient(path=CHROMA_PATH)

    #  one time i ran into and error when A was done and B was running hence i had to add this , although it can happen to anhybody so :) 
    if collection_exists(client, COLLECTION_A):
        col_a = client.get_collection(COLLECTION_A)
        print(f"\nCollection A already exists ({col_a.count()} chunks) — skipping.")
        print("  Delete ./chroma_db/ manually if you want to rebuild from scratch.")
    else:
        print(f"\nBuilding collection A  ({EMBED_MODEL_A})...")
        t0 = time.time()
        build_collection(client, COLLECTION_A, EMBED_MODEL_A, chunks)
        print(f"  Time: {time.time() - t0:.1f}s")

    # same with this 
    if collection_exists(client, COLLECTION_B):
        col_b = client.get_collection(COLLECTION_B)
        print(f"\nCollection B already exists ({col_b.count()} chunks) — skipping.")
    else:
        print(f"\nBuilding collection B  ({EMBED_MODEL_B})...")
        t0 = time.time()
        try:
            build_collection(client, COLLECTION_B, EMBED_MODEL_B, chunks)
            print(f"  Time: {time.time() - t0:.1f}s")
        except Exception as e:
            print(f"\nERROR during collection B embedding: {e}")
            print("  Tip: If you see 'context length exceeded', reduce CHUNK_SIZE in config.py")
            print("  Current CHUNK_SIZE is set to 256 — if error persists try 200.")
            return

    # Summary 
    print("\n" + "="*50)
    print("INGESTION COMPLETE")
    print("="*50)
    col_a = client.get_collection(COLLECTION_A)
    col_b = client.get_collection(COLLECTION_B)
    print(f"  {COLLECTION_A}: {col_a.count()} chunks")
    print(f"  {COLLECTION_B}: {col_b.count()} chunks")
    print(f"\nNext: run  python evaluate_rag.py")


if __name__ == "__main__":
    main()
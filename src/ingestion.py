"""
Document Ingestion Pipeline for the Multi-Agent RAG Knowledge Assistant.

Handles loading documents from a directory (supports .txt, .pdf, .md),
chunking them with overlap, embedding via OpenAI, and persisting a FAISS index.
"""

import os
from pathlib import Path

from langchain_community.document_loaders import (
    DirectoryLoader,
    TextLoader,
    PyPDFLoader,
    UnstructuredMarkdownLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document


# ---------------------------------------------------------------------------
# Document Loading
# ---------------------------------------------------------------------------

def load_documents(docs_dir: str) -> list[Document]:
    """Load .txt, .pdf, and .md files from *docs_dir*.

    Each loader is tried independently so that missing file types do not
    cause errors (e.g. if the folder contains only .txt files).
    """
    docs_path = Path(docs_dir)
    if not docs_path.exists():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")

    all_documents: list[Document] = []

    # --- .txt files ---
    txt_files = list(docs_path.glob("*.txt"))
    if txt_files:
        txt_loader = DirectoryLoader(
            str(docs_path),
            glob="*.txt",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
        )
        all_documents.extend(txt_loader.load())

    # --- .pdf files ---
    pdf_files = list(docs_path.glob("*.pdf"))
    if pdf_files:
        pdf_loader = DirectoryLoader(
            str(docs_path),
            glob="*.pdf",
            loader_cls=PyPDFLoader,
        )
        all_documents.extend(pdf_loader.load())

    # --- .md files ---
    md_files = list(docs_path.glob("*.md"))
    if md_files:
        md_loader = DirectoryLoader(
            str(docs_path),
            glob="*.md",
            loader_cls=UnstructuredMarkdownLoader,
        )
        all_documents.extend(md_loader.load())

    if not all_documents:
        raise ValueError(
            f"No supported documents (.txt, .pdf, .md) found in {docs_dir}"
        )

    print(f"[Ingestion] Loaded {len(all_documents)} document(s) from {docs_dir}")
    return all_documents


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunk_documents(
    documents: list[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[Document]:
    """Split documents into overlapping text chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)
    print(f"[Ingestion] Split into {len(chunks)} chunk(s)")
    return chunks


# ---------------------------------------------------------------------------
# Vector Store Management
# ---------------------------------------------------------------------------

def build_vector_store(
    chunks: list[Document],
    save_path: str = "faiss_index",
) -> FAISS:
    """Embed *chunks* and persist a FAISS index to *save_path*."""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(save_path)
    print(f"[Ingestion] FAISS index saved to {save_path}/")
    return vectorstore


def load_vector_store(save_path: str = "faiss_index") -> FAISS:
    """Load a previously persisted FAISS index from *save_path*."""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = FAISS.load_local(
        save_path,
        embeddings,
        allow_dangerous_deserialization=True,
    )
    print(f"[Ingestion] FAISS index loaded from {save_path}/")
    return vectorstore


# ---------------------------------------------------------------------------
# Convenience: end-to-end ingest
# ---------------------------------------------------------------------------

def ingest(
    docs_dir: str = "docs",
    save_path: str = "faiss_index",
) -> FAISS:
    """Run the full ingestion pipeline: load → chunk → embed → save."""
    documents = load_documents(docs_dir)
    chunks = chunk_documents(documents)
    return build_vector_store(chunks, save_path)

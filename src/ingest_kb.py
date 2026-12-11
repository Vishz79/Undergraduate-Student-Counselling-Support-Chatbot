import os
import re
import sqlite3
import faiss
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

KB_DIR = Path("data/kb_docs")
VECTOR_DIR = Path("vector_store")
FAISS_INDEX_PATH = VECTOR_DIR / "faiss_index.bin"
SQLITE_DB_PATH = VECTOR_DIR / "kb_metadata.sqlite"
EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"


def chunk_markdown(text: str, source_file: str, category: str, chunk_size: int = 500, overlap: int = 80):
    """Split markdown text into overlapping chunks while preserving section context."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks = []
    current_chunk = ""
    current_section = "General"

    for para in paragraphs:
        if para.startswith("#"):
            current_section = para.lstrip("#").strip()

        if len(current_chunk) + len(para) + 2 <= chunk_size:
            current_chunk = f"{current_chunk}\n\n{para}".strip()
        else:
            if current_chunk:
                chunks.append({
                    "source_file": source_file,
                    "category": category,
                    "section": current_section,
                    "content": current_chunk,
                })
            tail = current_chunk[-overlap:] if len(current_chunk) > overlap else current_chunk
            current_chunk = f"{tail}\n\n{para}".strip() if tail else para

    if current_chunk:
        chunks.append({
            "source_file": source_file,
            "category": category,
            "section": current_section,
            "content": current_chunk,
        })

    return chunks


def infer_category(filename: str) -> str:
    name = filename.lower()
    if "academic" in name:
        return "AcademicConcern"
    if "exam" in name or "time" in name:
        return "ExamStressConcern"
    if "adjustment" in name or "wellbeing" in name:
        return "WellbeingConcern"
    if "counselling" in name or "advising" in name or "support" in name:
        return "SupportServices"
    return "GeneralSupport"


def init_sqlite(db_path: Path):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS kb_chunks")
    cur.execute("""
        CREATE TABLE kb_chunks (
            chunk_id INTEGER PRIMARY KEY,
            source_file TEXT NOT NULL,
            category TEXT NOT NULL,
            section TEXT NOT NULL,
            content TEXT NOT NULL
        )
    """)
    conn.commit()
    return conn


def build_knowledge_base():
    VECTOR_DIR.mkdir(parents=True, exist_ok=True)
    if not KB_DIR.exists():
        raise FileNotFoundError(f"Knowledge base folder not found: {KB_DIR}")

    md_files = sorted(KB_DIR.glob("*.md"))
    if not md_files:
        raise ValueError(f"No .md documents found in {KB_DIR}")

    all_chunks = []
    for file_path in md_files:
        raw_text = file_path.read_text(encoding="utf-8")
        category = infer_category(file_path.name)
        file_chunks = chunk_markdown(raw_text, file_path.name, category)
        all_chunks.extend(file_chunks)

    print(f"Loaded {len(md_files)} documents -> generated {len(all_chunks)} chunks.")

    conn = init_sqlite(SQLITE_DB_PATH)
    cur = conn.cursor()
    for idx, ch in enumerate(all_chunks):
        cur.execute(
            "INSERT INTO kb_chunks (chunk_id, source_file, category, section, content) VALUES (?, ?, ?, ?, ?)",
            (idx, ch["source_file"], ch["category"], ch["section"], ch["content"]),
        )
    conn.commit()
    conn.close()

    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    passages = [f"passage: [{ch['category']} | {ch['section']}] {ch['content']}" for ch in all_chunks]
    embeddings = model.encode(passages, normalize_embeddings=True, show_progress_bar=False)
    embeddings = np.asarray(embeddings, dtype="float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    faiss.write_index(index, str(FAISS_INDEX_PATH))

    print(f"Saved SQLite metadata to {SQLITE_DB_PATH}")
    print(f"Saved FAISS IndexFlatIP ({index.ntotal} vectors, dim={dim}) to {FAISS_INDEX_PATH}")


if __name__ == "__main__":
    build_knowledge_base()

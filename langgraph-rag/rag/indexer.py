import hashlib
from pathlib import Path

import chromadb
import fitz  # pymupdf
from sentence_transformers import SentenceTransformer

CHUNK_SIZE = 400
CHUNK_OVERLAP = 50

DB_DIR = Path(__file__).parent.parent / "chroma_db"
COLLECTION_NAME = "bachelard"
EMBED_MODEL = "all-MiniLM-L6-v2"


def _detect_chapter_header(lines: list[str]) -> str:
    """Heurística: busca en las primeras líneas de la página un encabezado corto
    que no sea un número de página.  Esto captura los *running headers*
    que muchos PDFs académicos/literarios colocan en la parte superior."""
    for line in lines[:5]:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.isdigit():          # número de página suelto
            continue
        if 3 < len(stripped) < 80:      # longitud razonable para un título
            return stripped
    return "Desconocido"


def _extract_text_from_pdf(pdf_path: Path) -> list[dict]:
    doc = fitz.open(str(pdf_path))
    pages = []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        if text:
            lines = text.split("\n")
            chapter = _detect_chapter_header(lines)
            pages.append({"page": page_num, "text": text, "chapter": chapter})
    doc.close()
    return pages


def _split_into_chunks(pages: list[dict]) -> list[dict]:
    page_to_chapter = {p["page"]: p["chapter"] for p in pages}

    all_words: list[tuple[str, int]] = []
    for page in pages:
        words = page["text"].split()
        for word in words:
            all_words.append((word, page["page"]))

    chunks = []
    start = 0
    while start < len(all_words):
        end = min(start + CHUNK_SIZE, len(all_words))
        chunk_words = [w for w, _ in all_words[start:end]]
        chunk_pages = sorted({p for _, p in all_words[start:end]})
        chunk_text = " ".join(chunk_words)
        chunk_id = hashlib.md5(chunk_text.encode()).hexdigest()

        # Capítulo más frecuente entre las páginas del chunk
        chapters = [page_to_chapter.get(p, "Desconocido") for p in chunk_pages]
        chapter = max(set(chapters), key=chapters.count)

        chunks.append({
            "id": chunk_id,
            "text": chunk_text,
            "pages": chunk_pages,
            "chapter": chapter,
        })
        start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


def build_index(pdf_path: Path) -> chromadb.Collection:
    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    if collection.count() > 0:
        print(f"[Indexer] Índice ya existente ({collection.count()} fragmentos). Listo.")
        return collection

    print(f"[Indexer] Procesando PDF: {pdf_path.name}")
    pages = _extract_text_from_pdf(pdf_path)
    chunks = _split_into_chunks(pages)

    model = SentenceTransformer(EMBED_MODEL)
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True).tolist()

    batch_size = 500
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        collection.add(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            embeddings=embeddings[i : i + batch_size],
            metadatas=[{"pages": str(c["pages"]), "chapter": c["chapter"]} for c in batch],
        )
    print(f"[Indexer] {len(chunks)} fragmentos indexados correctamente.")
    return collection

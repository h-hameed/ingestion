import uuid
from pathlib import Path

from .Chunkers.recursive_chunker import chunk_recursive
from .Chunkers.story_chunker import chunk_story
from .Parsers.parse_document import parse_document
from .embedding import embed_texts
from .pii import detect_pii, redact_pii
from .vectorstore.qdrant import check_collection_name, save_chunks

SUPPORTED = {".pdf", ".docx", ".html", ".htm", ".md", ".txt"}


def ingest(data_dir, qdrant_client, client, settings):
    """Parse, redact, chunk, embed, and publish a Qdrant snapshot."""
    files = sorted(path for path in Path(data_dir).iterdir()
                   if path.is_file() and path.suffix.lower() in SUPPORTED)
    if not files:
        raise ValueError("No supported documents found in Data.")
    check_collection_name(qdrant_client, settings["qdrant_collection"])
    chunks = []
    for path in files:
        document = parse_document(path)
        if not document["text"].strip():
            raise ValueError(f"No text found in {path.name}; scanned PDFs need OCR.")
        findings = detect_pii(document["text"])
        safe_text = redact_pii(document["text"])
        if settings.get("story_sections"):
            pieces = chunk_story(safe_text, settings["chunk_target"], settings["chunk_max"])
        else:
            pieces = [{"text": piece} for piece in
                      chunk_recursive(safe_text, settings["chunk_target"], settings["chunk_max"])]
        if not pieces:
            raise ValueError(f"No chunks found in {path.name}.")
        print(f"{path.name}: {len(pieces)} chunks, {len(findings)} PII matches redacted")
        for number, piece in enumerate(pieces):
            text = piece["text"]
            chunk_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{path.name}:{number}:{text}"))
            chunks.append({"id": chunk_id, "source": path.name, "doc_type": document["doc_type"],
                           "chunk_number": number, **piece})
    for start in range(0, len(chunks), 50):
        batch = chunks[start:start + 50]
        vectors = embed_texts(client, [chunk["text"] for chunk in batch], settings["embedding_model"])
        for chunk, vector in zip(batch, vectors):
            chunk["embedding"] = vector
    save_chunks(qdrant_client, settings["qdrant_collection"], chunks, settings["embedding_model"])
    return len(chunks)
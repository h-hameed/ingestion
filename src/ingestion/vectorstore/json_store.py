import json
import os
import tempfile
from pathlib import Path


def save_store(path, chunks, embedding_model):
    """Replace the local store only after all documents have been embedded."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"embedding_model": embedding_model, "chunks": chunks}
    name = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         delete=False, suffix=".tmp") as file:
            name = file.name
            json.dump(data, file, ensure_ascii=False)
        os.replace(name, path)
    finally:
        if name and os.path.exists(name):
            os.unlink(name)


def load_store(path, embedding_model):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError("No index found. Run: python mp2_rag.py ingest")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["embedding_model"] != embedding_model:
        raise ValueError("Embedding model changed. Run ingest again.")
    if not data["chunks"]:
        raise ValueError("The index is empty. Add documents and run ingest again.")
    return data["chunks"]

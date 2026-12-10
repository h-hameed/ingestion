"""Store redacted chunks and vectors in Qdrant."""

import os
import uuid
from urllib.parse import urlparse

from qdrant_client import QdrantClient, models


def make_qdrant_client():
    url = os.getenv("QDRANT_URL", "").strip()
    key = os.getenv("QDRANT_API_KEY", "").strip()
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname or "replace-with" in url:
        raise ValueError("Set QDRANT_URL to your Qdrant Cloud HTTPS endpoint in the environment or .env.")
    if not key or key == "replace_with_your_qdrant_key":
        raise ValueError("Set QDRANT_API_KEY in the environment or .env.")
    return QdrantClient(url=url, api_key=key, check_compatibility=False)


def check_collection_name(client, alias):
    """Reserve the configured name for an alias rather than a physical collection."""
    if not alias or not alias.strip():
        raise ValueError("Set qdrant_collection in Config/settings.yml.")
    if any(item.name == alias for item in client.get_collections().collections):
        raise ValueError(f"'{alias}' is an existing collection, not an alias. Choose a new qdrant_collection name.")


def save_chunks(client, alias, chunks, embedding_model):
    """Stage a complete snapshot, then atomically switch its alias."""
    if not chunks or not chunks[0]["embedding"]:
        raise ValueError("Cannot store an empty index or empty embeddings.")
    check_collection_name(client, alias)
    size = len(chunks[0]["embedding"])
    if any(len(chunk["embedding"]) != size for chunk in chunks):
        raise ValueError("Embedding dimensions differ; no collection was created.")
    old_alias = next((item for item in client.get_aliases().aliases if item.alias_name == alias), None)
    collection = f"{alias}_{uuid.uuid4().hex}"
    print(f"Staging Qdrant collection: {collection}")
    created = client.create_collection(
        collection_name=collection,
        vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE),
    )
    if not created:
        raise RuntimeError(f"Qdrant did not create staged collection {collection}.")
    for start in range(0, len(chunks), 50):
        points = []
        for chunk in chunks[start:start + 50]:
            payload = {key: value for key, value in chunk.items() if key != "embedding"}
            payload["embedding_model"] = embedding_model
            points.append(models.PointStruct(id=chunk["id"], vector=chunk["embedding"], payload=payload))
        result = client.upsert(collection_name=collection, points=points, wait=True)
        if result.status != models.UpdateStatus.COMPLETED:
            raise RuntimeError(f"Qdrant did not complete the upload to {collection}; inspect the staged collection.")
    actions = []
    if old_alias:
        actions.append(models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=alias)))
    actions.append(models.CreateAliasOperation(
        create_alias=models.CreateAlias(collection_name=collection, alias_name=alias)))
    # A timeout here may mean the server applied the switch. Never delete this
    # collection automatically: inspect the alias before cleaning up.
    if not client.update_collection_aliases(change_aliases_operations=actions):
        raise RuntimeError(f"Qdrant did not confirm the alias switch. Inspect alias {alias} and collection {collection}.")
    return collection


def load_chunks(client, alias, embedding_model):
    """Read payloads for BM25 and pin the concrete collection for dense search."""
    active = next((item for item in client.get_aliases().aliases if item.alias_name == alias), None)
    if not active:
        raise ValueError("No Qdrant index found. Run: python mp2_rag.py ingest")
    chunks = []
    offset = None
    while True:
        points, offset = client.scroll(collection_name=active.collection_name, limit=100,
                                       offset=offset, with_payload=True, with_vectors=False)
        for point in points:
            payload = point.payload or {}
            if payload.get("embedding_model") != embedding_model:
                raise ValueError("Embedding model changed or collection is incompatible. Run ingest again.")
            if str(point.id) != payload.get("id") or not all(
                    key in payload for key in ("text", "source", "doc_type", "chunk_number")):
                raise ValueError("Qdrant collection contains incompatible chunk data.")
            chunks.append(payload)
        if offset is None:
            break
    if not chunks:
        raise ValueError("The Qdrant index is empty. Add documents and run ingest again.")
    return {"client": client, "collection": active.collection_name, "chunks": chunks}

import os

from openai import OpenAI


def make_client():
    if not os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY") == "replace_with_your_key":
        raise ValueError("Set OPENAI_API_KEY in the environment or .env before using OpenAI.")
    return OpenAI()


def embed_texts(client, texts, model):
    """Create one embedding per text, in input order."""
    if not texts:
        return []
    response = client.embeddings.create(model=model, input=texts)
    vectors = sorted(response.data, key=lambda item: item.index)
    if len(vectors) != len(texts):
        raise ValueError("Embedding response did not contain one vector per text.")
    return [item.embedding for item in vectors]
import math
import re
from collections import Counter

from .embedding import embed_texts

STOP_WORDS = {"a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
              "for", "from", "how", "in", "is", "it", "of", "on", "or", "the", "to",
              "what", "when", "where", "which", "who", "with"}


def tokenize(text):
    return [word for word in re.findall(r"\b\w+\b", text.lower()) if word not in STOP_WORDS]


def bm25_scores(query, chunks):
    """Calculate BM25 scores over the current chunks."""
    documents = [tokenize(chunk["text"]) for chunk in chunks]
    query_words = set(tokenize(query))
    average_length = sum(map(len, documents)) / len(documents) if documents else 0
    counts = [Counter(words) for words in documents]
    scores = []
    for words, frequencies in zip(documents, counts):
        score = 0.0
        for word in query_words:
            frequency = frequencies[word]
            if not frequency:
                continue
            document_frequency = sum(word in item for item in counts)
            idf = math.log(1 + (len(documents) - document_frequency + 0.5) /
                           (document_frequency + 0.5))
            length_factor = len(words) / average_length if average_length else 0
            score += idf * frequency * 2.5 / (frequency + 1.5 * (0.25 + 0.75 * length_factor))
        scores.append(score)
    return scores


def retrieve(question, store, client, settings, k=None):
    """Fuse BM25 and cosine-similarity rankings using reciprocal rank fusion."""
    chunks = store["chunks"]
    if not chunks:
        return []
    limit = k if k is not None else settings["top_k"]
    if limit <= 0:
        raise ValueError("k must be positive.")
    query_vector = embed_texts(client, [question], settings["embedding_model"])[0]
    lexical = bm25_scores(question, chunks)
    candidate_k = max(settings["candidate_k"], limit)
    dense = store["client"].query_points(
        collection_name=store["collection"], query=query_vector, limit=candidate_k,
        score_threshold=settings["min_dense_score"], with_payload=False,
    ).points
    indexes = {chunk["id"]: index for index, chunk in enumerate(chunks)}
    if any(str(hit.id) not in indexes for hit in dense):
        raise ValueError("Qdrant results do not match the loaded snapshot. Reload and retry.")
    dense_ids = [indexes[str(hit.id)] for hit in dense]
    dense_scores = {indexes[str(hit.id)]: hit.score for hit in dense}
    lexical_ids = [i for i in sorted(range(len(chunks)), key=lambda n: -lexical[n])
                   if lexical[i] > 0][:candidate_k]
    fused = {}
    for ranked in (dense_ids, lexical_ids):
        for rank, index in enumerate(ranked, start=1):
            fused[index] = fused.get(index, 0) + 1 / (settings["rrf_k"] + rank)
    ranked = sorted(fused, key=lambda index: (-fused[index], index))[:limit]
    return [{**chunks[i], "score": fused[i], "dense_score": dense_scores.get(i),
             "bm25_score": lexical[i]} for i in ranked]
